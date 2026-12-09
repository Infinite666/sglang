"""Benchmark the native OceanDisk and Mooncake KV Object SDKs."""

import argparse
import hashlib
import importlib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import uuid

from probe_mooncake import LAYERS, OBJECT_BYTES, require_equal, ssd_counters


def percentile(sorted_values, fraction):
    return sorted_values[math.ceil(len(sorted_values) * fraction) - 1] / 1e6


def prefix_length(hits):
    return next((i for i, hit in enumerate(hits) if not hit), len(hits))


def key_batches(keys, size):
    return [keys[index:index + size] for index in range(0, len(keys), size)]


def prepare(backend, args, namespace, fixtures):
    size = args.batch_size
    lanes = args.inflight_batches
    if args.operation == "put":
        return [], {}
    if args.operation.startswith("exists"):
        hits = [f"{namespace}-hit-{i}" for i in range(size)]
        fixtures.extend(hits)
        for batch in key_batches(hits, size):
            backend.put(batch, 0)
        deadline = time.monotonic() + 25
        while True:
            observed, _ = backend.exists(hits, 0)
            if observed in (size, [1] * size):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("EXISTS fixtures did not become visible")
            time.sleep(0.5)
        return [hits], {}

    ssd_count = args.ssd_keys_per_batch
    dram_count = size - ssd_count
    dram = [f"{namespace}-dram-{i}" for i in range(dram_count * lanes)]
    if args.backend == "oceandisk":
        dram = backend.balanced_fixture(namespace, dram_count * lanes)
    fixtures.extend(dram)
    for batch in key_batches(dram, size):
        backend.put(batch, 0)
    placement = {}
    disk = []
    if args.backend == "mooncake":
        disk = [f"{namespace}-ssd-{i}" for i in range(ssd_count * lanes)]
        fixtures.extend(disk)
        for batch in key_batches(disk, size):
            backend.prepare_ssd(batch)
        types = backend.placements(dram + disk)
        placement = {key: "dram" for key in dram} | {key: "ssd" for key in disk}
        require_equal(len(disk), ssd_count * lanes, "SSD-only fixture count")
        require_equal({key: types.get(key) for key in placement}, placement, "GET fixture placement")
    else:
        deadline = time.monotonic() + 25
        while not all(backend.exists(batch, 0)[0] == len(batch)
                      for batch in key_batches(dram, size)):
            if time.monotonic() >= deadline:
                raise RuntimeError("OceanDisk GET fixtures did not become visible")
            time.sleep(0.5)
    work = [dram[i * dram_count:(i + 1) * dram_count] + disk[i * ssd_count:(i + 1) * ssd_count]
            for i in range(lanes)]
    if args.backend == "mooncake":
        endpoints = len(backend.endpoints)
        if dram_count % endpoints or ssd_count % endpoints:
            raise ValueError("The requested media counts must divide evenly among Stores")
        expected = {
            endpoint: {"dram": dram_count // endpoints, "ssd": ssd_count // endpoints}
            for endpoint in backend.endpoints
        }
        for batch_keys in work:
            counts = {endpoint: {"dram": 0, "ssd": 0} for endpoint in backend.endpoints}
            for key in batch_keys:
                counts[backend.key_endpoints[key]][placement[key]] += 1
            require_equal(counts, expected, "per-batch Store allocation")
    for lane, keys in enumerate(work):
        backend.get(keys, lane, verify=True)
    return work, placement


def build_request(args, work, rng, namespace, sequence, slot):
    size = args.batch_size
    if args.operation == "put":
        return [f"{namespace}-put-{sequence}-{index}" for index in range(size)], []
    if args.operation == "get":
        keys = work[slot].copy()
        rng.shuffle(keys)
        return keys, []
    # Carry the fractional remainder across batches, including batch=1.
    ratio = args.exists_hit_ratio
    hits = round((sequence + 1) * size * ratio) - round(sequence * size * ratio)
    request = [(key, 1) for key in rng.sample(work[0], hits)]
    request.extend((f"{namespace}-miss-{sequence}-{index}", 0) for index in range(size - hits))
    rng.shuffle(request)
    keys, expected = zip(*request)
    return list(keys), list(expected)


def execute(backend, args, slot, request, sequence, epoch, submitted):
    keys, expected = request
    start = time.perf_counter_ns()
    error_kind = "sdk_error"
    try:
        if args.operation == "put":
            info = backend.put(keys, slot)
            ready = time.perf_counter_ns()
        elif args.operation == "get":
            info = backend.get(keys, slot)
            ready = info.pop("data_ready_ns", time.perf_counter_ns())
        else:
            per_key = args.operation == "exists-per-key"
            result, info = backend.exists(keys, slot, per_key=per_key)
            ready = time.perf_counter_ns()
            expected_result = prefix_length(expected) if isinstance(result, int) else expected
            error_kind = "exists_mismatch"
            require_equal(result, expected_result, "EXISTS result")
            info["first_miss_index"] = prefix_length(expected)
    except Exception as error:
        end = time.perf_counter_ns()
        return {"batch": sequence, "slot": slot, "start_ns": start - epoch,
                "worker_queue_ns": start - submitted,
                "finished_ns": end - epoch, "latency_ns": end - start,
                "keys": len(keys), "ok": False, "error": str(error),
                "error_kind": "timeout" if isinstance(error, TimeoutError) else error_kind}
    end = time.perf_counter_ns()
    return {"batch": sequence, "slot": slot, "start_ns": start - epoch,
            "worker_queue_ns": start - submitted,
            "finished_ns": end - epoch, "latency_ns": ready - start, "keys": len(keys),
            "ok": True, "expected_exists_hits": sum(expected), **info}


def window(backend, args, work, repeat, namespace, phase):
    warmup = phase == "warmup"
    duration = args.warmup_seconds if warmup else args.duration_seconds
    cap = None
    if args.operation == "put":
        cap = args.warmup_put_batches if warmup else args.max_put_batches
    rng = random.Random(args.seed + repeat + (100_000 if warmup else 0))
    records, written_keys = [], []
    sequence = 0
    epoch = time.perf_counter_ns()
    deadline = epoch + int(duration * 1e9)

    def can_submit():
        return (time.perf_counter_ns() < deadline and (cap is None or sequence < cap)
                and all(record["ok"] for record in records[-args.inflight_batches:]))

    def make(slot):
        nonlocal sequence
        request = build_request(args, work, rng, namespace, sequence, slot)
        if args.operation == "put":
            written_keys.extend(request[0])
        index = sequence
        sequence += 1
        return slot, request, index, epoch, time.perf_counter_ns()

    if args.inflight_batches == 1:
        while can_submit():
            records.append(execute(backend, args, *make(0)))
    else:
        with ThreadPoolExecutor(max_workers=args.inflight_batches) as executor:
            pending = {}
            available = set(range(args.inflight_batches))
            failed = False
            while pending or (not failed and can_submit()):
                while not failed and can_submit():
                    slot = sequence % args.inflight_batches
                    if slot not in available:
                        break
                    available.remove(slot)
                    pending[executor.submit(execute, backend, args, *make(slot))] = slot
                if pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        available.add(pending.pop(future))
                        record = future.result()
                        records.append(record)
                        failed |= not record["ok"]
    # Include SDK/session drain while excluding fixture checks and result writes.
    elapsed = (time.perf_counter_ns() - epoch) / 1e9
    return records, elapsed, written_keys


def summarize(args, records, elapsed, repeat):
    good = [record for record in records if record["ok"]]
    latencies = sorted(record["latency_ns"] for record in good)
    count = sum(record["keys"] for record in good)
    logical_bytes = 0 if args.operation.startswith("exists") else count * OBJECT_BYTES
    return {
        "backend": args.backend, "operation": args.operation, "repeat": repeat,
        "batch_size": args.batch_size, "inflight_batches": args.inflight_batches,
        "ssd_keys_per_batch": args.ssd_keys_per_batch, "exists_hit_ratio": args.exists_hit_ratio,
        "elapsed_seconds": elapsed, "batches": len(records), "successful_batches": len(good),
        "failed_batches": len(records) - len(good), "items_per_second": count / elapsed,
        "exists_mismatches": sum(item.get("error_kind") == "exists_mismatch" for item in records),
        "timeouts": sum(item.get("error_kind") == "timeout" for item in records),
        "effective_gib_per_second": logical_bytes / elapsed / 2**30,
        "sdk_calls": sum(item["sdk_calls"] for item in good),
        "sdk_bytes": sum(item["sdk_bytes"] for item in good),
        "exists_hit_keys": sum(item["expected_exists_hits"] for item in good),
        **{name: percentile(latencies, rank) if latencies else None
           for name, rank in (("p50_ms", .5), ("p95_ms", .95), ("p99_ms", .99))},
    }


def verify_written(backend, args, written):
    if not written:
        return
    sample = written[-args.batch_size:]
    if args.backend == "oceandisk":
        deadline = time.monotonic() + 25
        while backend.exists(sample, 0)[0] != len(sample):
            if time.monotonic() >= deadline:
                raise RuntimeError("Recently written GIDS objects did not become visible")
            time.sleep(0.5)
    backend.get(sample, 0, verify=True)


def wait_for_workers(args, repeat, phase="start"):
    """Align measurement windows for independent processes on one host."""
    if args.workers == 1:
        return
    directory = args.barrier_dir / f"batch-{args.batch_size}-repeat-{repeat}-{phase}"
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / f"worker-{args.worker_id}"
    temporary = directory / f".worker-{args.worker_id}-{uuid.uuid4().hex}"
    temporary.write_text(str(time.perf_counter_ns()))
    try:
        marker.hardlink_to(temporary)
    finally:
        temporary.unlink()

    markers = [directory / f"worker-{worker}" for worker in range(args.workers)]
    deadline = time.monotonic() + 160
    while not all(path.exists() for path in markers):
        if time.monotonic() >= deadline:
            raise TimeoutError("Workers did not reach the measurement barrier")
        time.sleep(0.02)
    release = max(int(path.read_text()) for path in markers) + 500_000_000
    delay = (release - time.perf_counter_ns()) / 1e9
    if delay > 0:
        time.sleep(delay)


def rdma_port_counters(device):
    counters = Path("/sys/class/infiniband") / device / "ports/1/counters"
    return {
        "rx_bytes": int((counters / "port_rcv_data").read_text()) * 4,
        "tx_bytes": int((counters / "port_xmit_data").read_text()) * 4,
    }


def measured_run(backend, args, repeat, namespace, destination):
    fixtures = []
    written = []
    try:
        work, placement = prepare(backend, args, namespace, fixtures)
        if os.getenv("KV_BENCH_SINGLE_BATCH_PROBE") == "1":
            if args.workers != 1 or args.inflight_batches != 1:
                raise ValueError("The single-batch probe requires one worker and one slot")
            urls = args.ssd_metrics_url.split(",")
            expected_keys = dict.fromkeys((url.split("/")[2].split(":")[0] for url in urls), 0)
            for key in work[0]:
                if placement[key] == "ssd":
                    expected_keys[backend.key_endpoints[key].split(":")[0]] += 1
            expected_counts = {
                url: {"mooncake_ssd_read_ops_total": expected_keys[url.split("/")[2].split(":")[0]],
                      "mooncake_ssd_read_bytes_total": expected_keys[url.split("/")[2].split(":")[0]] * OBJECT_BYTES}
                for url in urls
            }
            for _ in range(3):
                first = {url: ssd_counters(url, baseline=True) for url in urls}
                backend.get(work[0], 0, verify=True)
                last = {url: ssd_counters(url, baseline=True) for url in urls}
                observed = {url: {k: last[url][k]-v for k, v in first[url].items()} for url in urls}
                if observed == expected_counts:
                    break
            require_equal(observed, expected_counts, "one-batch SSD read counters")
            evidence = {"key_count": len(work[0]), "ssd_keys_by_store": expected_keys,
                        "counters": observed, "stores": backend.endpoints}
            (destination / "single-batch-probe.json").write_text(json.dumps(evidence, indent=2))
        warm_records, _, warm_keys = window(backend, args, work, repeat, namespace + "-warm", "warmup")
        written.extend(warm_keys)
        failures = [item for item in warm_records if not item["ok"]]
        if failures:
            (destination / f"warmup-errors-{repeat}.json").write_text(json.dumps(failures))
            raise RuntimeError(f"Warmup failed: {failures[0]['error']}")
        if placement:
            require_equal(backend.placements(list(placement)), placement, "Pre-run placement")
        metric_args = args.ssd_metrics_url if args.operation == "get" else None
        if metric_args:
            wait_for_workers(args, repeat, "before-metrics")
        before = {url: ssd_counters(url, baseline=True) for url in metric_args.split(",")} if metric_args else {}
        wait_for_workers(args, repeat)
        port_before = rdma_port_counters(args.rdma_device) if args.measure_rdma_port else {}
        measurement_start = time.perf_counter_ns()
        records, elapsed, measured_keys = window(
            backend, args, work, repeat, namespace + "-measure", "measure"
        )
        written.extend(measured_keys)
        port_after = rdma_port_counters(args.rdma_device) if args.measure_rdma_port else {}
        metric_error = None
        try:
            wait_for_workers(args, repeat, "after-measure")
            after = {url: ssd_counters(url, baseline=True) for url in before}
            wait_for_workers(args, repeat, "after-metrics")
        except Exception as error:
            metric_error = error
            after = {}
        placement_error = None
        if placement:
            try:
                require_equal(backend.placements(list(placement)), placement, "Post-run placement")
            except Exception as error:
                placement_error = error
        with (destination / f"batches-{repeat}.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps(record) + "\n")
        summary = summarize(args, records, elapsed, repeat)
        summary["measurement_start_monotonic_ns"] = measurement_start
        summary["rdma_port_delta"] = {name: port_after[name] - count
                                      for name, count in port_before.items()}
        summary["ssd_counter_delta"] = {url: {name: value - before[url][name]
                                              for name, value in counters.items()}
                                        for url, counters in after.items()}
        if args.backend == "oceandisk":
            summary["keys_per_dpu"] = backend.fixture_counts(work[0])
        if placement:
            summary["fixture_counts_by_owner"] = {
                endpoint: {kind: sum(actual == kind and backend.key_endpoints[key] == endpoint
                                    for key, actual in placement.items()) for kind in ("dram", "ssd")}
                for endpoint in backend.endpoints
            }
        summary["source_verified"] = False if metric_args else None
        try:
            if metric_error is not None:
                raise RuntimeError(f"SSD counter check failed: {metric_error}") from metric_error
            if summary["failed_batches"] or not records:
                raise RuntimeError("Measurement returned failed batches or no batches")
            if placement_error is not None:
                raise RuntimeError(f"SSD placement check failed: {placement_error}") from placement_error
            if metric_args:
                expected_reads = summary["successful_batches"] * args.ssd_keys_per_batch
                expected_bytes = summary["successful_batches"] * args.ssd_keys_per_batch * OBJECT_BYTES
                expected = {
                    "mooncake_ssd_read_ops_total": expected_reads,
                    "mooncake_ssd_read_bytes_total": expected_bytes,
                }
                for counters in summary["ssd_counter_delta"].values():
                    require_equal(set(counters), set(expected), "SSD metric names")
                summary["ssd_counter_expected"] = expected
                summary["source_verified"] = None  # Verified against all workers in the report.
            if args.operation == "get":
                for slot, keys in enumerate(work):
                    backend.get(keys, slot, verify=True)
            elif args.operation == "put":
                verify_written(backend, args, measured_keys)
            summary["verified"] = True
        except Exception as error:
            summary["verified"] = False
            summary["verification_error"] = str(error)
        (destination / f"summary-{repeat}.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        return summary["verified"]
    finally:
        had_error = sys.exc_info()[0] is not None
        try:
            backend.discard(fixtures + written)
        except Exception as error:
            if not had_error:
                raise
            print(f"Cleanup also failed: {error}", file=sys.stderr)


def parse_args():
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("--backend", choices=("oceandisk", "mooncake"), required=True)
    parser.add_argument("--operation", choices=("put", "get", "exists-native", "exists-per-key"),
                        required=True)
    parser.add_argument("--batch-size", default="16",
                        help="Logical objects per batch, single value or comma-separated")
    parser.add_argument("--inflight-batches", type=int, default=1)
    parser.add_argument("--ssd-keys-per-batch", type=int, default=0)
    parser.add_argument("--ssd-keys-file")
    parser.add_argument("--ssd-metrics-url")
    parser.add_argument("--put-segment")
    parser.add_argument("--rdma-device", default="mlx5_2")
    parser.add_argument("--device", type=int, default=5)
    parser.add_argument("--gids-layers-per-call", type=int, default=78)
    parser.add_argument("--exists-hit-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-seconds", type=float, default=10)
    parser.add_argument("--duration-seconds", type=float, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-put-batches", type=int, default=1)
    parser.add_argument("--max-put-batches", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deployment-label", help="Record the server build or test deployment")
    parser.add_argument("--workers", type=int, default=1, help="Synchronize SDK processes on this host")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--barrier-dir", type=Path, help="Fresh shared directory for worker barriers")
    parser.add_argument("--measure-rdma-port", action="store_true",
                        help="Capture port 1 RX/TX on the specified RDMA device")
    args = parser.parse_args()
    try:
        args.batch_sizes = list(dict.fromkeys(int(item) for item in args.batch_size.split(",")))
    except ValueError:
        parser.error("--batch-size expects positive integers")
    if any(size <= 0 for size in args.batch_sizes):
        parser.error("--batch-size expects positive integers")
    if not (args.inflight_batches > 0 and args.repeats > 0 and args.duration_seconds > 0
            and args.warmup_seconds >= 0 and args.max_put_batches > 0
            and args.warmup_put_batches >= 0 and 0 <= args.exists_hit_ratio <= 1
            and 1 <= args.gids_layers_per_call <= LAYERS
            and math.isfinite(args.duration_seconds) and math.isfinite(args.warmup_seconds)):
        parser.error("Invalid concurrency, duration, hit ratio or PUT limit")
    if not 0 <= args.ssd_keys_per_batch <= min(args.batch_sizes):
        parser.error("SSD key count must be between zero and the smallest batch size")
    if not 0 <= args.worker_id < args.workers or (args.workers > 1 and not args.barrier_dir):
        parser.error("Multi-worker runs require distinct IDs and a shared barrier directory")
    if args.ssd_keys_per_batch and (
        args.backend != "mooncake" or args.operation != "get" or
        not args.ssd_metrics_url or not args.put_segment
    ):
        parser.error("SSD batches require Mooncake GET, a preferred segment and owner metrics")
    return args


def main():
    args = parse_args()
    import torch

    from mooncake_sdk import Mooncake
    from oceandisk_sdk import OceanDisk

    torch.cuda.set_device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    fixture_id = os.getenv("KV_BENCH_FIXTURE_ID")
    if fixture_id:
        namespace = f"kv-object-bench-{fixture_id}-w{args.worker_id}"
    else:
        namespace = f"kv-object-bench-{uuid.uuid4().hex}"
    # Match the deterministic payload used to prepare the SSD fixtures.
    payload = torch.arange(OBJECT_BYTES, dtype=torch.int32)
    payload = ((payload ^ (payload >> 11) ^ (payload >> 19)) & 255).to(
        dtype=torch.uint8, device=f"cuda:{args.device}"
    )
    torch.cuda.synchronize(args.device)
    config = vars(args) | {
        "namespace": namespace, "object_bytes": OBJECT_BYTES, "layers": LAYERS,
        "sdk": "mooncake-transfer-engine-cuda13==0.3.14" if args.backend == "mooncake" else "GIDS",
        "gpu": torch.cuda.get_device_name(args.device),
    }
    if args.backend == "mooncake":
        import mooncake.store
        api = mooncake.store
        native = importlib.import_module(api.MooncakeDistributedStore.module)
        path = Path(native.file).resolve()
        mapped = any(line.split()[-1] == str(path) for line in Path("/proc/self/maps").read_text().splitlines())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        config.update(wheel_import=api.file, native_path=str(path), native_sha256=digest, native_mapped=mapped)
        wheel_root = Path(os.environ["KV_BENCH_WHEEL_ROOT"]).resolve()
        if not mapped or not path.is_relative_to(wheel_root) or digest != os.environ["KV_BENCH_NATIVE_SHA"]:
            raise RuntimeError(f"Wheel identity verification failed: {path} sha256={digest} mapped={mapped}")
        print(f"Wheel identity: {path} sha256={digest} mapped={mapped}", flush=True)
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
    args.batch_size = max(args.batch_sizes)
    adapter = (Mooncake if args.backend == "mooncake" else OceanDisk)(torch, args, payload)
    verified = True
    try:
        for size in args.batch_sizes:
            args.batch_size = size
            destination = args.output / f"batch-{size}"
            destination.mkdir()
            for repeat in range(1, args.repeats + 1):
                label = f"{namespace}-{size}-{repeat}"
                verified &= measured_run(adapter, args, repeat, label, destination)
    finally:
        adapter.close()
    return 0 if verified else 1


if name == "main":
    raise SystemExit(main())
