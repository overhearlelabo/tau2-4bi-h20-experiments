#!/usr/bin/env bash
set +x
set -euo pipefail

# ==============================================================================
# H20 (96GB x 4卡/组) τ²-Bench 4B 200-Step 8 组实验统一启动器
#
# 用法示例：
#   # 第一轮（占满 2 台 16 张 H20，全部从 Step 0 跑满 200 步）
#   bash h20_scripts/run_arm.sh G1 --gpus 0,1,2,3 --port 24889
#   bash h20_scripts/run_arm.sh G2 --gpus 4,5,6,7 --port 24890
#   bash h20_scripts/run_arm.sh G3 --gpus 0,1,2,3 --port 24889
#   bash h20_scripts/run_arm.sh G4 --gpus 4,5,6,7 --port 24890
#
#   # 第二轮（全部 4B 完整 8 组消融与创新对照）
#   bash h20_scripts/run_arm.sh G5 --gpus 0,1,2,3 --port 24889
#   bash h20_scripts/run_arm.sh G6 --gpus 4,5,6,7 --port 24890               # 默认叠加在 G4 上，可用 --mode monotone 切换
#   bash h20_scripts/run_arm.sh G7 --gpus 0,1,2,3 --port 24889               # 去退火消融（固定 beta=0.08）
#   bash h20_scripts/run_arm.sh G8 --gpus 4,5,6,7 --port 24890               # 退火归零冲刺（0.15 -> 0.0, t1=140）
#
# 常用可选参数：
#   --gpus 0,1,2,3        指定 4 张 GPU（同一台 8 卡机器跑 2 组时分设 0,1,2,3 和 4,5,6,7）
#   --port 24889          指定本地 vLLM HTTP 端口（同机双任务必须不同！推荐 24889 / 24890）
#   --resume              从该组最新 5-step checkpoint 自动续训（RESUME_MODE=latest）
#   --mode <sls_mode>     仅对 G6/G7/G8 生效，覆盖底层模式（monotone | monotone_fail_only | state_routed_dual）
#   --run-name <name>     自定义 RUN_NAME
#   DRY_RUN=1             仅打印完整解析后的启动命令与环境变量，不真正占卡
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE="${CONFIG_FILE:-$SCRIPT_DIR/config.env}"

usage() {
    sed -n '4,30p' "$0"
    exit 1
}

[[ $# -ge 1 ]] || usage
GROUP_ID="$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')"
shift

CARDS=""
PORT=""
RESUME_FLAG=0
OVERRIDE_MODE=""
CUSTOM_RUN_NAME=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus) CARDS="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --resume) RESUME_FLAG=1; shift ;;
        --mode) OVERRIDE_MODE="$2"; shift 2 ;;
        --run-name) CUSTOM_RUN_NAME="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "[FATAL] 未知参数: $1" >&2; usage ;;
    esac
done

if [[ -f "$CONFIG_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$CONFIG_FILE"
elif [[ "${DRY_RUN:-0}" != "1" ]]; then
    echo "[FATAL] 未找到配置文件 ${CONFIG_FILE}，请先执行: cp h20_scripts/config.env.example h20_scripts/config.env" >&2
    exit 1
fi

# 默认值（支持 DRY_RUN=1 在未创建 config.env 时也可直接自检）
OPSD_PYTHON="${OPSD_PYTHON:-$(command -v python3 || echo python3)}"
MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/models/Qwen3-4B-Instruct-2507}"
CARDS="${CARDS:-${TAU2_TRAIN_GPUS:-0,1,2,3}}"
PORT="${PORT:-24889}"
RUN_ROOT="${RUN_ROOT:-$ROOT_DIR/runs}"

OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.deepseek.com}"
SIMULATOR_MODEL="${SIMULATOR_MODEL:-deepseek-flash}"
EVAL_SIMULATOR_MODEL="${EVAL_SIMULATOR_MODEL:-$SIMULATOR_MODEL}"
JUDGE_MODEL="${JUDGE_MODEL:-openai/$SIMULATOR_MODEL}"
TAU2_DIRECT_DEEPSEEK="${TAU2_DIRECT_DEEPSEEK:-1}"

MAX_CONCURRENCY="${MAX_CONCURRENCY:-40}"
CPU_OFFLOAD="${CPU_OFFLOAD:-false}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.72}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MICRO_BATCH="${MICRO_BATCH:-1}"

CKPT_INTERVAL="${CKPT_INTERVAL:-5}"
MAX_CKPTS_TO_KEEP="${MAX_CKPTS_TO_KEEP:-2}"
OPSD_MILESTONE_HF_STEPS="${OPSD_MILESTONE_HF_STEPS:-150,200}"
OPSD_PINNED_CKPT_STEPS="${OPSD_PINNED_CKPT_STEPS:-}"

EPOCHS="${EPOCHS:-2}"
ROLLOUT_BATCHES="${ROLLOUT_BATCHES:-100}"
EVAL_INTERVAL="${EVAL_INTERVAL:-25}"
EVAL_N_SAMPLES="${EVAL_N_SAMPLES:-4}"
SEED="${SEED:-42}"

# 根据 GPU 列表自动计算卡数
IFS=',' read -r -a _GPU_ARR <<<"$CARDS"
NUM_GPUS="${#_GPU_ARR[@]}"
if [[ "$NUM_GPUS" -le 0 ]]; then
    echo "[FATAL] --gpus 不能为空" >&2
    exit 1
fi

# ======================== 8 组实验精准参数映射 ========================
ARM_ID=""
DEFAULT_RUN_NAME=""
ZERO_VARIANCE_FILTER="false"
EXTRA_CLI=()
EXTRA_HYDRA_GROUP=""

case "$GROUP_ID" in
    G1)
        # G1: 纯 GRPO（DAPO 基线，同 424 题池，200 步）
        ARM_ID="tau2/grpo/4bi/none/seed=1"
        DEFAULT_RUN_NAME="h20_G1_pure_grpo_4bi_200s"
        ZERO_VARIANCE_FILTER="true"
        ;;
    G2)
        # G2: 纯 OPSD（同 424 题池，冻结教师特权自蒸馏，200 步）
        ARM_ID="tau2/main/4bi/glm_aot"
        DEFAULT_RUN_NAME="h20_G2_pure_opsd_4bi_200s"
        ZERO_VARIANCE_FILTER="false"
        ;;
    G3)
        # G3: 现行单调步数退火主方法（w_SD = beta(t)*(1-p_g), beta: 0.08->0.015, 0->150）
        ARM_ID="tau2/sls/4bi/glm_aot"
        DEFAULT_RUN_NAME="h20_G3_monotone_anneal_4bi_200s"
        ZERO_VARIANCE_FILTER="false"
        EXTRA_HYDRA_GROUP="trainer.algorithm.dynamic_sampling.type=filter"
        EXTRA_CLI+=(
            "OPSD_SLS_MODE=monotone"
            "OPSD_SLS_BETA_START=0.08"
            "OPSD_SLS_BETA_END=0.015"
            "OPSD_SLS_ANNEAL_START_STEP=0"
            "OPSD_SLS_ANNEAL_END_STEP=150"
        )
        ;;
    G4)
        # G4: 失败导向退火融合（仅对 R_i=0 失败轨迹加 OPSD，R_i=1 成功轨迹纯 GRPO）
        ARM_ID="tau2/sls/4bi/glm_aot"
        DEFAULT_RUN_NAME="h20_G4_fail_only_anneal_4bi_200s"
        ZERO_VARIANCE_FILTER="false"
        EXTRA_HYDRA_GROUP="trainer.algorithm.dynamic_sampling.type=filter"
        EXTRA_CLI+=(
            "OPSD_SLS_MODE=monotone_fail_only"
            "OPSD_SLS_BETA_START=0.08"
            "OPSD_SLS_BETA_END=0.015"
            "OPSD_SLS_ANNEAL_START_STEP=0"
            "OPSD_SLS_ANNEAL_END_STEP=150"
        )
        ;;
    G5)
        # G5: 状态分流双机制（全败走退火加性 OPSD；分化走 (1-p_g) 保号乘性信用重分配；全胜屏蔽）
        ARM_ID="tau2/sls/4bi/glm_aot"
        DEFAULT_RUN_NAME="h20_G5_state_routed_dual_4bi_200s"
        ZERO_VARIANCE_FILTER="false"
        EXTRA_HYDRA_GROUP="trainer.algorithm.dynamic_sampling.type=filter"
        EXTRA_CLI+=(
            "OPSD_SLS_MODE=state_routed_dual"
            "OPSD_SLS_BETA_START=0.08"
            "OPSD_SLS_BETA_END=0.015"
            "OPSD_SLS_ANNEAL_START_STEP=0"
            "OPSD_SLS_ANNEAL_END_STEP=150"
            "OPSD_SLS_DUAL_ETA_START=0.6"
            "OPSD_SLS_DUAL_ETA_END=0.1"
            "OPSD_SLS_DUAL_CLIP=0.25"
        )
        ;;
    G6)
        # G6: 信任域锚定动态教师（零额外显存缓解后 100 步旧教师滞后）
        _M="${OVERRIDE_MODE:-monotone_fail_only}"
        ARM_ID="tau2/sls/4bi/glm_aot"
        DEFAULT_RUN_NAME="h20_G6_trust_region_${_M}_4bi_200s"
        ZERO_VARIANCE_FILTER="false"
        EXTRA_HYDRA_GROUP="trainer.algorithm.dynamic_sampling.type=filter"
        EXTRA_CLI+=(
            "OPSD_SLS_MODE=$_M"
            "OPSD_SLS_BETA_START=0.08"
            "OPSD_SLS_BETA_END=0.015"
            "OPSD_SLS_ANNEAL_START_STEP=0"
            "OPSD_SLS_ANNEAL_END_STEP=150"
            "OPSD_TEACHER=trust-region"
            "OPSD_TEACHER_ALPHA=0.01"
        )
        ;;
    G7)
        # G7: 消融（去掉退火，固定 beta=0.08）
        _M="${OVERRIDE_MODE:-monotone}"
        ARM_ID="tau2/sls/4bi/glm_aot"
        DEFAULT_RUN_NAME="h20_G7_no_anneal_${_M}_4bi_200s"
        ZERO_VARIANCE_FILTER="false"
        EXTRA_HYDRA_GROUP="trainer.algorithm.dynamic_sampling.type=filter"
        EXTRA_CLI+=(
            "OPSD_SLS_MODE=$_M"
            "OPSD_SLS_BETA_START=0.08"
            "OPSD_SLS_BETA_END=0.08"
            "OPSD_SLS_ANNEAL_START_STEP=0"
            "OPSD_SLS_ANNEAL_END_STEP=0"
        )
        ;;
    G8)
        # G8: 退火归零冲刺（高初值 0.15 -> 第 140 步归零 0.0，后 60 步纯 GRPO 冲刺上限）
        _M="${OVERRIDE_MODE:-monotone_fail_only}"
        ARM_ID="tau2/sls/4bi/glm_aot"
        DEFAULT_RUN_NAME="h20_G8_zero_anneal_${_M}_4bi_200s"
        ZERO_VARIANCE_FILTER="false"
        EXTRA_HYDRA_GROUP="trainer.algorithm.dynamic_sampling.type=filter"
        EXTRA_CLI+=(
            "OPSD_SLS_MODE=$_M"
            "OPSD_SLS_BETA_START=0.15"
            "OPSD_SLS_BETA_END=0.0"
            "OPSD_SLS_ANNEAL_START_STEP=0"
            "OPSD_SLS_ANNEAL_END_STEP=140"
        )
        ;;
    *)
        echo "[FATAL] 不支持的实验组: ${GROUP_ID}（可选: G1 G2 G3 G4 G5 G6 G7 G8）" >&2
        exit 1
        ;;
esac

RUN_NAME="${CUSTOM_RUN_NAME:-$DEFAULT_RUN_NAME}"
REPO_DIR="$ROOT_DIR/PI-OPSD-api"
RUN_DIR="$RUN_ROOT/$RUN_NAME"
RESUME_MODE="none"
if [[ "$RESUME_FLAG" == "1" ]]; then
    RESUME_MODE="latest"
fi

# ======================== 运行环境变量设置 ========================
export OPSD_PYTHON
export PYTHONPATH="$REPO_DIR:$ROOT_DIR/SkyRL:$ROOT_DIR/SkyRL/skyrl-gym"
export SKYRL_PYTHONPATH_EXPORT=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$CARDS"
export RAY_ADDRESS=local
export TAU2_SHARED_HOST=1
export SKYRL_RAY_NUM_CPUS=16
export TAU2_SOURCE_DIR="$ROOT_DIR/cache/skyrl/tau2-bench/1d244f5dca42944b67a379b44bfeb9f5748f189d"
export AREAL_TAU2_DATA_DIR="$ROOT_DIR/cache/skyrl/areal-tau2-data"

export OPENAI_BASE_URL
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export TAU2_DIRECT_DEEPSEEK
export TAU2_AUTO_CONCURRENCY="$MAX_CONCURRENCY"
export TAU2_AUTO_POLICY_GPUS="$CARDS"
export TAU2_DIRECT_TRANSIENT_RETRIES=5
export TAU2_POLICY_CONTEXT_RETRY=1
export TAU2_POLICY_EMPTY_RETRIES=2
export TAU2_API_USAGE_DIR="$RUN_DIR/api_usage"
export TAU2_USER_DIAGNOSTICS_DIR="$RUN_DIR/user_diagnostics"
export TAU2_FAIL_ON_INFRA=1

# 轻量级曲线 & 损失记录（TensorBoard + 零内存开销逐行 JSONL）
export LOGGER=tensorboard
export TENSORBOARD_DIR="$RUN_DIR/tensorboard"
export OPSD_METRICS_JSONL="$RUN_DIR/metrics.jsonl"
export OPSD_EVAL_JSONL="$RUN_DIR/eval_metrics.jsonl"

# 里程碑 HF 权重永久保存（150 步 & 200 步各 ~6.7 GB）与可选 FSDP Pin
export OPSD_MILESTONE_HF_STEPS
export OPSD_PINNED_CKPT_STEPS
export OPSD_PREFLIGHT_MIN_FREE_GB="${OPSD_PREFLIGHT_MIN_FREE_GB:-120}"

# 必清防坑变量（防止污染 hermetic 配方解析与本地 vLLM 401）
unset VLLM_API_KEY WANDB_API_KEY RESUME_PATH TAU2_API_BUDGET_CNY TAU2_API_BUDGET_DIR TAU2_API_BUDGET_INITIAL_CNY
unset TAU2_LOCAL_USER_BASE_URL TAU2_LOCAL_USER_MODEL TAU2_LOCAL_SIM_API_KEY
unset OPSD_SLS_MODE OPSD_SLS_BETA_START OPSD_SLS_BETA_END OPSD_SLS_ANNEAL_START_STEP OPSD_SLS_ANNEAL_END_STEP
unset OPSD_SLS_DUAL_ETA_START OPSD_SLS_DUAL_ETA_END OPSD_SLS_DUAL_CLIP OPSD_TEACHER OPSD_TEACHER_ALPHA

if [[ "${DRY_RUN:-0}" != "1" ]]; then
    if [[ -z "${OPENAI_API_KEY:-}" || "$OPENAI_API_KEY" == "sk-replace-with-your-real-key" ]]; then
        echo "[FATAL] 请先在 h20_scripts/config.env 中填写真实的 OPENAI_API_KEY" >&2
        exit 1
    fi
    if [[ ! -f "$MODEL_PATH/config.json" ]]; then
        echo "[FATAL] 未找到 4B 模型文件: $MODEL_PATH/config.json" >&2
        echo "        请先运行: bash h20_scripts/download_qwen3_4b_instruct.sh" >&2
        exit 1
    fi
fi

# Hydra 96GB H20 专属优化参数
HYDRA_ARGS=(
    "trainer.gradient_checkpointing=true"
    "trainer.gradient_checkpointing_use_reentrant=false"
    "trainer.hf_save_interval=-1"
    "generator.inference_engine.max_num_seqs=$MAX_NUM_SEQS"
    "generator.inference_engine.max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS"
    "generator.inference_engine.engine_init_kwargs.enforce_eager=false"
    "generator.inference_engine.engine_init_kwargs.max_cudagraph_capture_size=$MAX_NUM_SEQS"
    "generator.inference_engine.router_init_kwargs.policy=round_robin"
    "tau2.simulator_enable_thinking=false"
    "tau2.eval_simulator_enable_thinking=true"
    "tau2.judge_model=$JUDGE_MODEL"
)
if [[ -n "$EXTRA_HYDRA_GROUP" ]]; then
    HYDRA_ARGS+=("$EXTRA_HYDRA_GROUP")
fi
HYDRA_STR="${HYDRA_ARGS[*]}"

echo "=============================================================================="
echo "[H20-RUN] Group=$GROUP_ID  Arm=$ARM_ID  Run=$RUN_NAME"
echo "[H20-RUN] GPUs=$CARDS ($NUM_GPUS cards)  Port=$PORT  Resume=$RESUME_MODE"
echo "[H20-RUN] Model=$MODEL_PATH"
echo "[H20-RUN] API=$OPENAI_BASE_URL  Sim=$SIMULATOR_MODEL  Judge=$JUDGE_MODEL  Direct=$TAU2_DIRECT_DEEPSEEK"
echo "[H20-RUN] Ckpt: every ${CKPT_INTERVAL} steps (keep ${MAX_CKPTS_TO_KEEP} rolling FSDP) + HF milestones [${OPSD_MILESTONE_HF_STEPS}]"
echo "[H20-RUN] Logs: TB=$TENSORBOARD_DIR  JSONL=$OPSD_METRICS_JSONL"
echo "=============================================================================="

cd "$REPO_DIR"
exec bash scripts/tau2/run.sh "$ARM_ID" \
    "MODEL_PATH=$MODEL_PATH" \
    "OPSD_DATA_ROOT=$ROOT_DIR/data" \
    "TRAIN_DATA=retail_pi424.jsonl" \
    "VAL_DATA=retail_base.jsonl" \
    "RUN_ROOT=$RUN_ROOT" \
    "RUN_NAME=$RUN_NAME" \
    "NUM_NODES=1" \
    "NUM_GPUS_PER_NODE=$NUM_GPUS" \
    "NUM_INFERENCE_ENGINES=$NUM_GPUS" \
    "INFERENCE_ENGINE_TP_SIZE=1" \
    "GPU_MEMORY_UTILIZATION=$GPU_MEMORY_UTILIZATION" \
    "CPU_OFFLOAD=$CPU_OFFLOAD" \
    "MICRO_BATCH=$MICRO_BATCH" \
    "ZERO_VARIANCE_FILTER=$ZERO_VARIANCE_FILTER" \
    "MAX_CONCURRENCY=$MAX_CONCURRENCY" \
    "TRAIN_BATCH_SIZE=16" \
    "N_SAMPLES=8" \
    "UPDATE_EPOCHS=1" \
    "LEARNING_RATE=1e-6" \
    "SEED=$SEED" \
    "MAX_MODEL_LEN=40000" \
    "MAX_INPUT_LENGTH=31000" \
    "MAX_GENERATE_LENGTH=8000" \
    "MAX_PROMPT_LENGTH=6144" \
    "MAX_RESPONSE_TOKENS=33000" \
    "MAX_STEPS=60" \
    "EPOCHS=$EPOCHS" \
    "ROLLOUT_BATCHES=$ROLLOUT_BATCHES" \
    "EVAL_INTERVAL=$EVAL_INTERVAL" \
    "EVAL_N_SAMPLES=$EVAL_N_SAMPLES" \
    "EVAL_BEFORE_TRAIN=true" \
    "CKPT_INTERVAL=$CKPT_INTERVAL" \
    "MAX_CKPTS_TO_KEEP=$MAX_CKPTS_TO_KEEP" \
    "RESUME_MODE=$RESUME_MODE" \
    "HTTP_ENDPOINT_PORT=$PORT" \
    "SIMULATOR_MODEL=$SIMULATOR_MODEL" \
    "EVAL_SIMULATOR_MODEL=$EVAL_SIMULATOR_MODEL" \
    "TAU2_EXTRA_HYDRA=$HYDRA_STR" \
    ${EXTRA_CLI[@]+"${EXTRA_CLI[@]}"}
