#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 安全清理已完成 200-step 实验的滚动 FSDP checkpoint（释放约 90 GB/组）
# 机制：先强制校验 exports/global_step_150/policy 和 exports/global_step_200/policy
#       的 HF 权重均完整存在，才删除 ckpts/ 下的 45 GB/个 优化器状态！
# 用法：
#   bash h20_scripts/cleanup_completed_fsdp.sh runs/h20_G3_monotone_anneal_4bi_200s
#   bash h20_scripts/cleanup_completed_fsdp.sh --all runs
# ==============================================================================

verify_hf_dir() {
    local d="$1"
    [[ -f "$d/config.json" ]] && ls "$d"/*.safetensors >/dev/null 2>&1
}

clean_one() {
    local run_dir="$1"
    local hf150="$run_dir/exports/global_step_150/policy"
    local hf200="$run_dir/exports/global_step_200/policy"
    local ckpt_dir="$run_dir/ckpts"

    if ! verify_hf_dir "$hf150"; then
        echo "[SKIP] $run_dir 缺少完整的 Step 150 HF 权重 ($hf150)，拒绝清理 ckpts/"
        return 0
    fi
    if ! verify_hf_dir "$hf200"; then
        echo "[SKIP] $run_dir 缺少完整的 Step 200 HF 权重 ($hf200)，拒绝清理 ckpts/"
        return 0
    fi
    if [[ ! -d "$ckpt_dir" ]]; then
        echo "[OK] $run_dir 无 ckpts/ 可清理"
        return 0
    fi
    local sz
    sz="$(du -sh "$ckpt_dir" | awk '{print $1}')"
    echo "[CLEAN] $run_dir: Step 150 & Step 200 HF 权重校验通过！正在清理 $ckpt_dir ($sz)..."
    rm -rf "$ckpt_dir"/global_step_*
    echo "[DONE] 已释放 ${sz}，保留 exports/global_step_150、exports/global_step_200、metrics.jsonl 与 tensorboard。"
}

if [[ "${1:-}" == "--all" ]]; then
    ROOT="${2:-runs}"
    for d in "$ROOT"/*; do
        [[ -d "$d" ]] && clean_one "$d"
    done
elif [[ -n "${1:-}" ]]; then
    clean_one "$1"
else
    echo "用法: bash $0 <run_dir>  或  bash $0 --all [runs_root]"
    exit 1
fi
