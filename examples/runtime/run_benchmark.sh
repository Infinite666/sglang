#!/bin/bash
# 并行跑 benchmark
# 用法: ./run_benchmark.sh <线程数> <输出根目录> [起始编号，默认0] [batch_size，默认768] [duration_seconds，默认0.1]

NUM_THREADS=$1
OUTPUT_BASE=$2
BATCH_SIZE=${3:-768}
DURATION_SECONDS=${4:-0.1}

# 参数校验
if [[ -z "$NUM_THREADS" || -z "$OUTPUT_BASE" ]]; then
    echo "用法: $0 <线程数> <输出根目录> [起始编号，默认0] [batch_size，默认768] [duration_seconds，默认0.1]"
    echo "示例: $0 8 /home/wq/output 10 768 0.1"
    exit 1
fi

if ! [[ "$NUM_THREADS" =~ ^[0-9]+$ ]] || [[ "$NUM_THREADS" -eq 0 ]]; then
    echo "错误: 线程数必须是正整数，当前为: $NUM_THREADS"
    exit 1
fi

# 防止误删根目录
if [[ "$OUTPUT_BASE" == "/" ]]; then
    echo "错误: 输出目录不能是 /"
    exit 1
fi

# 执行前清空输出根目录下的内容
mkdir -p "$OUTPUT_BASE"
find "$OUTPUT_BASE" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
echo "已清空 ${OUTPUT_BASE} 下的旧内容"

echo "配置: 线程数=${NUM_THREADS} 输出根目录=${OUTPUT_BASE} batch_size=${BATCH_SIZE} duration_seconds=${DURATION_SECONDS}"

# 并行启动任务
pids=()
for i in $(seq 0 $((NUM_THREADS - 1))); do
    device=$i
    out_num=$((0 + i))
    (
        echo "[device ${device}] 开始，输出目录: ${OUTPUT_BASE}/${out_num}"
        python benchmark.py --backend oceandisk --operation get --repeats 1 \
            --batch-size ${BATCH_SIZE} --duration-seconds ${DURATION_SECONDS} \
            --device ${device} \
            --output "${OUTPUT_BASE}/${out_num}" \
            > "${OUTPUT_BASE}/run-${out_num}.log" 2>&1
        echo "[device ${device}] 结束，退出码: $?"
    ) &
    pids+=($!)
done

# 等待所有任务结束并统计失败数
fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=$((fail + 1))
done

echo "全部 ${NUM_THREADS} 个任务已完成，失败 ${fail} 个"
exit "$fail"
