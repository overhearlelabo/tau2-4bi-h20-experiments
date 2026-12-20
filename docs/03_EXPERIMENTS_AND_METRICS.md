# 8 组实验算法细节、Checkpoint 策略与低内存曲线记录说明

---

## 一、8 组实验设计与核心改动说明

### 1. 现有主实验（G3）与新算法（G4 / G5）对比

所有混合组均基于**组内二值任务成功率** $p_g = \frac{1}{G} \sum_{i \in g} \mathbb{I}(R_i = 1)$，并遵循 3 态划分（全胜 $p_g=1$ 屏蔽、分化 $0<p_g<1$、全败 $p_g=0$）：

- **G3（`OPSD_SLS_MODE=monotone`，现行主方法）**：
  - $\beta(t)$ 在 `[0, 150]` 步从 `0.08` 线性退火到 `0.015`，后 50 步保持 `0.015` 稳态精修。
  - $w_g^{\text{SD}}(t) = \beta(t)(1 - p_g)$，对组内所有轨迹统一混合 $A_{i,t}^{\text{mix}} = (1 - w_g^{\text{SD}}) A_{i,t}^{\text{GRPO}} + w_g^{\text{SD}} A_{i,t}^{\text{SD}}$。
- **G4（`OPSD_SLS_MODE=monotone_fail_only`，失败导向退火融合）**：
  - 针对 87 服务器日志发现的 **~18%–19% token 符号冲突与 `max(|A_SD|)=20` 尖峰反罚新成功路径**问题：
  - **仅对失败轨迹（$R_i=0$，含全败组 $p_g=0$）施加 $w_i^{\text{SD}} = \beta(t)(1 - p_g)$ 的 OPSD 引导**；
  - **对已经做对的成功轨迹（$R_i=1$）设 $w_i^{\text{SD}} = 0$（纯 GRPO）**，彻底消除冻结旧教师对模型新探索成功路径的负向惩罚。
- **G5（`OPSD_SLS_MODE=state_routed_dual`，状态分流双机制）**：
  - **全败组（$p_g=0$）**：$A^{\text{GRPO}} \equiv 0$，走退火加性 OPSD：$A_{i,t}^{\text{mix}} = \beta(t) A_{i,t}^{\text{SD}}$（教师给方向）。
  - **分化组（$0 < p_g < 1$）**：改用掌握度调制的**保号乘性信用重分配**：
    $$\gamma_g(t) = \eta(t)(1 - p_g), \quad r_{i,t} = \operatorname{clip}\!\left(\exp\big(\operatorname{sign}(A_{i,t}^{\text{GRPO}})\cdot \Delta_{i,t}\big),\; 1-\varepsilon_w,\; 1+\varepsilon_w\right)$$
    $$A_{i,t}^{\text{mix}} = A_{i,t}^{\text{GRPO}} \cdot \Big((1-\gamma_g(t)) + \gamma_g(t) r_{i,t}\Big)$$
    其中 $\eta(t): 0.6 \to 0.1$（`0→150` 步），$\varepsilon_w = 0.25$。由于乘子严格为正，分化组内**所有 token 符号冲突率严格为 `0%`**（`sls/mixed_sign_preserved == 1.0`）。
  - **全胜组（$p_g=1$）**：直接屏蔽（loss mask 置零）。
- **G6（信任域锚定动态教师）**：在 G4（或 `--mode monotone`）上启用 `OPSD_TEACHER=trust-region, OPSD_TEACHER_ALPHA=0.01`，在输出概率空间把冻结教师与在线策略做 `99% + 1%` 锚定混合，**零额外显存**缓解 100–200 步冻结教师滞后。
- **G7（去退火消融）**：固定 $\beta \equiv 0.08$（`ANNEAL_END=0`），量化退火调度对后半段稳定性的净贡献。
- **G8（退火归零冲刺）**：高初值 `0.15` 加速早期爬坡，第 `140` 步线性归零至 `0.0`，最后 `60` 步完全切回纯 GRPO 冲刺上限。

### 2. 代码改动位置清单（全部向后兼容）

| 文件 | 改动内容 |
|---|---|
| `PI-OPSD-api/opsd/trainer/sls_mix.py` | 新增 `monotone_fail_only_task_weights`（G4）、`state_routed_dual_params`（G5）、`summarize_binary_group_states` |
| `PI-OPSD-api/opsd/tau2_bench/distill/trainer.py` | 扩展 `OPSD_SLS_MODE` 支持 `monotone_fail_only` 与 `state_routed_dual`，并上报全败/分化/全胜组占比 |
| `PI-OPSD-api/opsd/trainer/main_opsd_alfworld.py` | 实现 G5 分化组保号乘性信用重分配与 `mix/effective_sign_flip_frac`、`sls/mixed_sign_preserved` 等诊断指标 |
| `PI-OPSD-api/opsd/recipes/resolve.py` | 将 `OPSD_MILESTONE_HF_STEPS`、`OPSD_PINNED_CKPT_STEPS`、`OPSD_METRICS_JSONL`、`OPSD_EVAL_JSONL` 加入白名单 |
| `SkyRL/skyrl/train/trainer.py` | 新增 `OPSD_MILESTONE_HF_STEPS` 钩子：在指定步数（默认 `150,200`）自动导出轻量 BF16 HF 权重且不重复保存 |
| `SkyRL/skyrl/train/utils/trainer_utils.py` | `cleanup_old_checkpoints` 支持 `OPSD_PINNED_CKPT_STEPS` 保护指定 FSDP 步数不被滚动清理 |
| `SkyRL/skyrl/train/utils/tracking.py` | `Tracking.log` 新增零内存开销的逐行追加 `metrics.jsonl` 与 `eval_metrics.jsonl` |

---

## 二、Checkpoint 保存与磁盘占用精确账单

| 保存项 | 单个体积 | 触发策略 | 8 组全部完成后占用 |
|---|---|---|---|
| 滚动 FSDP 续训断点 (`ckpts/global_step_N/`) | ~45 GB | 每 **5 步**更新，仅留最新 **2 个**（`MAX_CKPTS_TO_KEEP=2`） | 跑完后可一键安全清理（保留期间单机 2 组峰值 ~180 GB） |
| 里程碑 HF 权重 (`exports/global_step_150/policy/`, `exports/global_step_200/policy/`) | **~6.7 GB** | **Step 150 & Step 200 自动永久保存** | `8 × 2 × 6.7 GB ≈ 107 GB`（所有 8 组合计！） |
| 曲线、损失、日志、评测与轨迹 (`tensorboard/`, `metrics.jsonl`, `eval_metrics.jsonl`, `logs/`) | ~10–15 MB / 组 | 每步实时落盘、**零常驻内存** | `8 × 15 MB ≈ 120 MB` |

- **中断续训**：任意一组中断后，直接加 `--resume` 即可从最近一次 5-step FSDP 断点无缝恢复：
  ```bash
  bash h20_scripts/run_arm.sh G4 --gpus 4,5,6,7 --port 24890 --resume
  ```
- **安全释放 FSDP 缓存**：第一轮 4 组跑满 200 步后，在启动第二轮前可运行：
  ```bash
  bash h20_scripts/cleanup_completed_fsdp.sh --all runs
  ```
  脚本会先严格验证 `exports/global_step_150/policy` 和 `exports/global_step_200/policy` 的 `config.json` 与 `*.safetensors` 全部存在，确认无误后才清理 45 GB/个 的 `ckpts/` 优化器状态。

---

## 三、低内存指标记录与画图方法

每组训练会自动在 `runs/<RUN_NAME>/` 下实时写入 3 份超轻量监控文件（单组 < 5 MB，零 RAM 累积）：

1. **`tensorboard/`**：标准 TensorBoard 日志，随时启动实时面板查看所有 8 组曲线：
   ```bash
   tensorboard --logdir runs --port 6006 --bind_all
   ```
2. **`metrics.jsonl`**：每步追加一行 JSON，包含全部标量指标：
   - 损失与优化：`policy/policy_loss`、`policy/policy_entropy`、`policy/policy_kl`、`policy/policy_grad_norm`、`policy/clipfrac`
   - 奖励与状态分布：`sls/pass_rate_mean`、`sls/all_fail_frac`、`sls/mixed_frac`、`sls/all_win_frac`、`sls/saturated_fraction`
   - 融合与冲突诊断：`sls/beta`、`mix/lambda`、`mix/a_grpo_abs`、`mix/a_sdpo_abs`、`mix/a_sdpo_max_abs`、`mix/grpo_over_sdpo`、`mix/sign_disagree_frac`、`mix/effective_sign_flip_frac`、`sls/mixed_sign_preserved`
   - 评测指标：`eval/*/avg_score`、`eval/*/pass@1`
3. **`eval_metrics.jsonl`**：仅记录每 25 步的验证集 `pass@1 (avg@4)`，方便一眼看评测走势。

### 一键生成多组汇总表与 6 面板对比曲线图

```bash
python3 h20_scripts/plot_curves.py --runs-dir runs --out-dir runs/analysis
```

输出文件：
- `runs/analysis/summary_eval_table.md` 与 `.csv`（所有组在 Step 0, 25, 50, ..., 200 的测试集分数与最佳步数）
- `runs/analysis/h20_training_curves.png`（Eval pass@1、训练成功率、Policy Loss、Entropy、Grad Norm、符号冲突率 6 面板对比图）
