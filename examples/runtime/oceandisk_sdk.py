"""Standalone GIDS adapter for the paired 78-layer object layout."""

from bisect import bisect_left
from hashlib import sha256
from itertools import count
from pathlib import Path
from time import perf_counter_ns
import os
import threading

# from probe_mooncake import INDEX_BYTES, KV_BYTES, LAYERS

INDEX_BYTES = 8448
KV_BYTES = 73728
LAYERS = 78
SIZES = (KV_BYTES, ((INDEX_BYTES + 511) // 512) * 512)
LAYERS_PER_ROW = 6  # pack this many layers into one dispatch row
ROW_COUNT = (LAYERS + LAYERS_PER_ROW - 1) // LAYERS_PER_ROW  # dispatch rows per transfer


class OceanDisk:
    def __init__(self, torch, args, payload):

        self.torch = torch
        self.device = args.device
        self.batch_size = args.batch_size
        self.layers_per_get = args.gids_layers_per_call
        self.lock = threading.Lock()
        self.tasks = count(1)
        config_dir = Path(os.environ["GIDS_DIR"]).absolute()
        os.environ["GIDS_DIR"] = str(config_dir) + "/"
        name = ("gids_config.txt" if os.getenv("USE_SINGLE_PORT", "1") == "1"
                else f"gids_config_{self.device}.txt")
        config_path = config_dir / name
        self.routes = self._routes(config_path)
        dpu_connections = [
            int(line.split("=", 1)[1].split(",")[5])
            for line in config_path.read_text().splitlines()
            if line.partition("=")[0].strip() == "ip_config"
        ]
        if len(dpu_connections) != 4 or len(set(dpu_connections)) != 4:
            raise RuntimeError(f"Expected four one-connection DPUs, got {dpu_connections}")
        self.dpu_connections = dpu_connections
        torch.ops.load_library(os.environ["OPEXTENSION"])
        import od_utils

        self.ops = od_utils
        self.payload = payload
        self.pool_bytes = [LAYERS * self.batch_size * size for size in SIZES]
        self.buffers = [
            torch.zeros(2 * length + 512, dtype=torch.uint8, device=payload.device)
            for length in self.pool_bytes
        ]
        self.output = torch.zeros(2, dtype=torch.int64, device=payload.device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.events = [torch.cuda.Event() for _ in range(ROW_COUNT)]
        rows = payload.view(LAYERS, KV_BYTES + INDEX_BYTES)
        for pool, (buffer, size) in enumerate(zip(self.buffers, SIZES, strict=True)):
            logical = (KV_BYTES, INDEX_BYTES)[pool]
            start = (0, KV_BYTES)[pool]
            source = buffer[:self.pool_bytes[pool]].view(LAYERS, self.batch_size, size)
            source[:, :, :logical].copy_(rows[:, None, start:start + logical])
        registration = torch.tensor(
            [b.data_ptr() for b in self.buffers] + [b.nbytes for b in self.buffers],
            dtype=torch.int64, device=payload.device,
        )
        torch.cuda.synchronize(self.device)
        result = torch.ops.my_ops.kvcache_init(registration, self.output)
        torch.cuda.synchronize(self.device)
        if result != 0:
            raise RuntimeError(f"GIDS registration failed: {result}")

    @staticmethod
    def _routes(path):
        try:
            from xxhash3_py import xxh3_64_hexdigest
        except ImportError:
            from xxhash import xxh3_64_hexdigest
        groups = {}
        for line in path.read_text().splitlines():
            if line.partition("=")[0].strip() == "ip_config":
                dpu = int(line.split("=", 1)[1].split(",")[5])
                groups.setdefault(dpu, []).append(sum(map(len, groups.values())))
        if not groups:
            raise RuntimeError(f"No GIDS connections in {path}")
        ring = sorted(
            (int(xxh3_64_hexdigest(f"DPU-{dpu}-V-{slot}".encode()), 16), dpu)
            for dpu in groups for slot in range(50)
        )
        coordinates = [coord for coord, _ in ring]

        def route(key):
            _, dpu = ring[bisect_left(coordinates, key) % len(ring)]
            connections = groups[dpu]
            return connections[key % len(connections)]

        return route

    def _key_meta(self, keys):
        numbers = [
            (int.from_bytes(sha256(key.encode()).digest()[:8], "big") & ((1 << 63) - 1)) or 1
            for key in keys
        ]
        return numbers, [self.routes(key) for key in numbers]

    def balanced_fixture(self, namespace, size):
        quota, remainder = divmod(size, len(self.dpu_connections))
        if remainder:
            raise ValueError("Fixture size must divide evenly among DPUs")
        by_connection = {index: [] for index in range(len(self.dpu_connections))}
        for index in range(size * 50):
            key = f"{namespace}-gids-{index}"
            _, (connection,) = self._key_meta([key])
            if len(by_connection[connection]) < quota:
                by_connection[connection].append(key)
            if all(len(keys) == quota for keys in by_connection.values()):
                return [key for keys in by_connection.values() for key in keys]
        raise RuntimeError("Could not balance fixture across four DPUs")

    def fixture_counts(self, keys):
        _, connections = self._key_meta(keys)
        return {dpu: connections.count(index) for index, dpu in enumerate(self.dpu_connections)}

    def _transfer(self, keys, put):
        torch = self.torch
        numbers, routes = self._key_meta(keys)
        pages = len(keys)
        if pages > self.batch_size:
            raise ValueError("GIDS batch exceeds the registered buffer size")
        sizes = [size for size in SIZES for _ in keys]
        rows = []
        for base in range(0, LAYERS, LAYERS_PER_ROW):
            group = min(LAYERS_PER_ROW, LAYERS - base)
            layers = range(base, base + group)
            number_list, local_list, offset_list, sizes_list, routes_list = [], [], [], [], []
            for pool, size in enumerate(SIZES):
                for layer in layers:
                    number_list += numbers
                    local_list += [
                        (0 if put else self.pool_bytes[pool]) + (layer * self.batch_size + page) * size
                        for page in range(pages)
                    ]
                    offset_list += [layer * size] * pages
                    sizes_list += [size] * pages
                    routes_list += routes
            rows.append(
                [next(self.tasks)]
                + [0] * pages * group + [1] * pages * group
                + number_list + local_list + offset_list + sizes_list + routes_list
            )
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            cpu = torch.tensor(rows, dtype=torch.int64)
            gpu = cpu.to(device=self.payload.device)
            width = cpu.size(1)
            for event in self.events:
                event.record(self.stream)
            count_here = len(rows)
            tail = (
                [e.cuda_event for e in self.events],
                self.stream.stream_id, self.device, 0, count_here, True, False,
            )
            try:
                start = perf_counter_ns()
                if put:
                    lengths = torch.full((count_here,), width, dtype=torch.int64)
                    indices = torch.arange(count_here, dtype=torch.int64)
                    self.ops.batch_dispatch_put(gpu, lengths, indices, cpu, self.output, *tail)
                else:
                    self.ops.batch_dispatch_get(gpu, width, cpu, self.output, *tail)
                # The installed extension is verified with fenced calls on one GPU.
                for event in self.events:
                    event.synchronize()
                print(f"one execute time={(perf_counter_ns() - start) / 1e6}ms")
            except BaseException:
                self.stream.synchronize()
                raise
        return 1

    def put(self, keys, slot):
        with self.lock:
            calls = self._transfer(keys, put=True)
        return {"sdk_calls": calls, "sdk_bytes": len(keys) * LAYERS * sum(SIZES)}

    def get(self, keys, slot, verify=False):
        with self.lock:
            if verify:
                for pool, buffer in enumerate(self.buffers):
                    length = self.pool_bytes[pool]
                    buffer[length:2 * length].fill_(0xA5)
                self.torch.cuda.synchronize(self.device)
            started = perf_counter_ns()
            calls = self._transfer(keys, put=False)
            ready = perf_counter_ns()
            if verify:
                for pool, buffer in enumerate(self.buffers):
                    length = self.pool_bytes[pool]
                    source = buffer[:length].view(LAYERS, self.batch_size, SIZES[pool])
                    dest = buffer[length:2 * length].view_as(source)
                    if not self.torch.equal(source[:, :len(keys)], dest[:, :len(keys)]):
                        raise RuntimeError(f"GIDS GET verification failed for pool {pool}")
        return {"sdk_calls": calls, "sdk_bytes": len(keys) * LAYERS * sum(SIZES),
                "data_ready_ns": ready, "sdk_wait_ns": ready - started}

    def exists(self, keys, slot, per_key=False):
        torch = self.torch
        groups = [[key] for key in keys] if per_key else [keys]
        results = []
        with self.lock, torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            for group in groups:
                keys_int, routes = self._key_meta(group)
                query = torch.tensor(
                    [next(self.tasks), *keys_int, *routes], dtype=torch.int64,
                    device=self.payload.device,
                )
                hits = torch.ops.my_ops.kvcache_exist(query, self.output)
                self.stream.synchronize()
                if not isinstance(hits, int) or not 0 <= hits <= len(group):
                    raise RuntimeError(f"GIDS EXISTS returned {hits!r}")
                results.append(hits)
        return results if per_key else results[0], {"sdk_calls": len(groups), "sdk_bytes": 0}

    def discard(self, keys):
        # This GIDS ABI has no object delete entry point.
        pass

    def close(self):
        self.stream.synchronize()
