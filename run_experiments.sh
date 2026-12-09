#!/usr/bin/env bash
# 单 seed 的 Figure 2a 三组实验；先测速，再显式执行本脚本启动完整训练。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# 常用设置：可在这里修改，或用同名环境变量覆盖。
PYTHON="${PYTHON:-/c/Users/11402/miniconda3/python.exe}"
KS="${KS:-8 128 1024}"                 # 完整扫描：8 16 32 64 128 256 512 1024
STEPS="${STEPS:-1000000}"
SEED="${SEED:-0}"
DATA_SEED="${DATA_SEED:-0}"
EVAL_SEED="${EVAL_SEED:-1}"
POOL_SIZE="${POOL_SIZE:-1024}"
DEVICE="${DEVICE:-cuda}"
ROOT="${ROOT:-runs/no_BOS_L2_p1_seed${SEED}}" # 更改其他超参时使用新 ROOT

mkdir -p -- "$ROOT"
# 其余超参统一取 train.py 开头配置；每组只改变 K。
common=(--steps "$STEPS" --seed "$SEED" --data-seed "$DATA_SEED"
        --eval-seed "$EVAL_SEED" --pool-size "$POOL_SIZE" --device "$DEVICE")

for k in $KS; do
    [[ "$k" =~ ^[0-9]+$ ]] && (( k >= 1 && k <= POOL_SIZE )) || {
        echo "Invalid K=$k for POOL_SIZE=$POOL_SIZE" >&2; exit 1;
    }
done
# 同一 GPU 上顺序执行，避免并发争抢显存/算力。
for k in $KS; do
    out="$ROOT/K${k}"
    mkdir -p -- "$out"
    resume=()
    [[ ! -f "$out/latest.pt" ]] || resume=(--resume)
    # 日志放在实验目录外，训练器会拒绝覆盖未完成但无 checkpoint 的目录。
    echo "Running K=$k, seed=$SEED, steps=$STEPS"
    "$PYTHON" -u train.py "${common[@]}" --K "$k" --output "$out" "${resume[@]}" \
        2>&1 | tee -a "$ROOT/K${k}.log"
done
