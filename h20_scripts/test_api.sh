#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 启动前 10 秒 DeepSeek API 连通性与配置防坑自检
# 用法：
#   bash h20_scripts/test_api.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/config.env}"

if [[ -f "$CONFIG_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$CONFIG_FILE"
fi

: "${OPENAI_API_KEY:?请先在 h20_scripts/config.env 或环境变量中设置 OPENAI_API_KEY}"
: "${OPENAI_BASE_URL:?请先设置 OPENAI_BASE_URL}"
: "${SIMULATOR_MODEL:?请先设置 SIMULATOR_MODEL}"
JUDGE_MODEL="${JUDGE_MODEL:-openai/$SIMULATOR_MODEL}"
TAU2_DIRECT_DEEPSEEK="${TAU2_DIRECT_DEEPSEEK:-0}"

echo "[check] OPENAI_BASE_URL      = $OPENAI_BASE_URL"
echo "[check] SIMULATOR_MODEL      = $SIMULATOR_MODEL"
echo "[check] JUDGE_MODEL          = $JUDGE_MODEL"
echo "[check] TAU2_DIRECT_DEEPSEEK = $TAU2_DIRECT_DEEPSEEK"

# 1. 静态防坑检查
if [[ "$TAU2_DIRECT_DEEPSEEK" == "1" ]]; then
    if [[ "${OPENAI_BASE_URL%/}" != "https://api.deepseek.com" || "$SIMULATOR_MODEL" != "deepseek-flash" ]]; then
        echo "[WARN] TAU2_DIRECT_DEEPSEEK=1 仅在 OPENAI_BASE_URL=https://api.deepseek.com（不带 /v1）且 SIMULATOR_MODEL=deepseek-flash 时生效！" >&2
        echo "[WARN] 若使用中转站或其他模型，请把 TAU2_DIRECT_DEEPSEEK 设为 0。" >&2
    fi
fi

if [[ "$JUDGE_MODEL" != openai/* ]]; then
    echo "[FAIL] JUDGE_MODEL 必须以 openai/ 开头（例如 openai/${SIMULATOR_MODEL}），当前为: $JUDGE_MODEL" >&2
    exit 1
fi

if [[ -n "${VLLM_API_KEY:-}" ]]; then
    echo "[WARN] 检测到当前 shell 存在 VLLM_API_KEY（run_arm.sh 会自动 unset，避免本地 vLLM 401）。"
fi

# 2. 实际最小请求测试
ENDPOINT="${OPENAI_BASE_URL%/}/chat/completions"
echo "[check] 正在请求: $ENDPOINT"
RESP=$(curl -sS --max-time 30 -w "\n%{http_code}" "$ENDPOINT" \
    -H "Authorization: Bearer ${OPENAI_API_KEY}" \
    -H "Content-Type: application/json" \
    -d "{
        \"model\": \"${SIMULATOR_MODEL}\",
        \"messages\": [{\"role\": \"user\", \"content\": \"Reply OK\"}],
        \"temperature\": 0,
        \"max_tokens\": 16
    }")

HTTP_CODE="$(echo "$RESP" | tail -n1)"
BODY="$(echo "$RESP" | sed '$d')"

echo "[check] HTTP 状态码: $HTTP_CODE"
if [[ "$HTTP_CODE" != "200" ]]; then
    echo "[FAIL] API 请求失败，响应如下：" >&2
    echo "$BODY" >&2
    exit 1
fi

python3 - "$BODY" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
msg = data["choices"][0]["message"].get("content", "")
usage = data.get("usage", {})
print(f"[OK] API 连通成功！reply={msg!r}, usage={usage}")
PY
