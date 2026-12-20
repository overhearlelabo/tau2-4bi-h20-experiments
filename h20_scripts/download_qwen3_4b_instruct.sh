#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 下载并校验 Qwen/Qwen3-4B-Instruct-2507（约 8 GB）
# 用法：
#   bash h20_scripts/download_qwen3_4b_instruct.sh                     # 默认下载到 ./models/Qwen3-4B-Instruct-2507
#   bash h20_scripts/download_qwen3_4b_instruct.sh /data/models/q4bi   # 指定自定义保存目录
#   USE_HF_MIRROR=1 bash h20_scripts/download_qwen3_4b_instruct.sh     # 国内机器走 hf-mirror.com 加速
#   USE_MODELSCOPE=1 bash h20_scripts/download_qwen3_4b_instruct.sh    # 国内机器走 ModelScope（魔搭）下载
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_DIR="${1:-$ROOT_DIR/models/Qwen3-4B-Instruct-2507}"
REPO_ID="Qwen/Qwen3-4B-Instruct-2507"

mkdir -p "$TARGET_DIR"

echo "[download] 目标模型: $REPO_ID"
echo "[download] 保存路径: $TARGET_DIR"

if [[ "${USE_MODELSCOPE:-0}" == "1" ]]; then
    echo "[download] 使用 ModelScope（魔搭）下载..."
    if command -v modelscope >/dev/null 2>&1; then
        modelscope download --model "$REPO_ID" --local_dir "$TARGET_DIR"
    else
        python3 - <<PY
from modelscope import snapshot_download
snapshot_download("$REPO_ID", local_dir="$TARGET_DIR")
PY
    fi
else
    if [[ "${USE_HF_MIRROR:-0}" == "1" ]]; then
        export HF_ENDPOINT="https://hf-mirror.com"
        echo "[download] 已启用国内镜像: HF_ENDPOINT=$HF_ENDPOINT"
    fi
    export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
    if command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$REPO_ID" \
            --local-dir "$TARGET_DIR" \
            --local-dir-use-symlinks False
    elif command -v hf >/dev/null 2>&1; then
        hf download "$REPO_ID" --local-dir "$TARGET_DIR"
    else
        python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="$REPO_ID", local_dir="$TARGET_DIR")
PY
    fi
fi

echo "[download] 正在校验模型文件完整性..."
python3 - "$TARGET_DIR" <<'PY'
import json
import sys
from pathlib import Path

model_dir = Path(sys.argv[1])
required = ["config.json", "tokenizer.json", "tokenizer_config.json"]
missing = [f for f in required if not (model_dir / f).is_file()]
if missing:
    raise SystemExit(f"[FAIL] 缺少关键文件: {missing}")

cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
shards = sorted(model_dir.glob("*.safetensors"))
if not shards:
    raise SystemExit("[FAIL] 未找到 *.safetensors 权重文件")

total_gb = sum(p.stat().st_size for p in shards) / (1024 ** 3)
print(f"[OK] model_type={cfg.get('model_type')} hidden_size={cfg.get('hidden_size')} "
      f"num_hidden_layers={cfg.get('num_hidden_layers')} vocab_size={cfg.get('vocab_size')}")
print(f"[OK] safetensors 分片数: {len(shards)}，权重总大小: {total_gb:.2f} GB")
if total_gb < 6.0:
    raise SystemExit(f"[FAIL] 权重总大小异常偏小 ({total_gb:.2f} GB < 6.0 GB)，请重新下载")
print(f"[OK] 模型校验通过！请在 h20_scripts/config.env 中设置:\nMODEL_PATH=\"{model_dir.resolve()}\"")
PY
