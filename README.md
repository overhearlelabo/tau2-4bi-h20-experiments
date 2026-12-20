# τ²-Bench 4B 强化学习与特权自蒸馏融合实验套件（H20 200-Step）

本仓库包含在 **2 台 8×H20（96GB HBM3，共 16 卡）** 上运行 **`Qwen3-4B-Instruct-2507`** 在 **`τ²-Bench Retail`（424 题 `glm_aot` 池，114 题官方测试集）** 完整 **8 组 200-step 对比实验**所需的全部代码、数据、`SkyRL` 引擎、一键启动脚本、低开销曲线记录工具与详细交接文档。

> **仓库不含 4B 模型权重**（免大文件上传）；新机器克隆本仓库后，运行一条脚本即可自动下载并适配 `Qwen/Qwen3-4B-Instruct-2507`（约 8 GB）。

---

## 一、快速开始（新机器 5 步开跑）

```bash
# 1. 克隆完整代码与数据仓库
git clone https://github.com/overhearlelabo/tau2-4bi-h20-experiments.git
cd tau2-4bi-h20-experiments

# 2. 按指南配置 Python 训练环境（详见 docs/01_ENV_AND_4B_MODEL_SETUP.md）
#    环境版本快照见 requirements_env_snapshot.txt

# 3. 下载并自动校验 Qwen3-4B-Instruct-2507（国内机器加 USE_HF_MIRROR=1 或 USE_MODELSCOPE=1）
USE_HF_MIRROR=1 bash h20_scripts/download_qwen3_4b_instruct.sh

# 4. 复制配置模板并填入 MODEL_PATH、OPSD_PYTHON 和新 DeepSeek API Key
cp h20_scripts/config.env.example h20_scripts/config.env
vim h20_scripts/config.env

# 5. 先做 10 秒 API 连通性自检 + DRY_RUN 预演，确认无误再正式启动
bash h20_scripts/test_api.sh
DRY_RUN=1 bash h20_scripts/run_arm.sh G3 --gpus 0,1,2,3 --port 24889
bash h20_scripts/run_arm.sh G3 --gpus 0,1,2,3 --port 24889
```

---

## 二、完整 8 组 4B 实验总表（每组 4×H20，统一 200 Step）

全部 8 组均从原始 `Qwen3-4B-Instruct-2507` Step 0 起步，统一 `TRAIN_DATA=retail_pi424.jsonl`、`VAL_DATA=retail_base.jsonl`、`B=16, G=8`、`EPOCHS=2 × ROLLOUT_BATCHES=100 = 200 steps`、每 25 步在 114 题测 `pass@1 (avg@4)`、`SEED=42`。

### 第一轮（4 组同时开跑，占满 2 台 16 张 H20）

| 组别 | 机器 / GPU / 端口 | 核心方法 | 关键参数 | 启动命令 |
|---|---|---|---|---|
| **G1** | 机1 · `0,1,2,3` · `24889` | **纯 GRPO（DAPO 基线）** | `tau2/grpo/4bi/none/seed=1`, `ZERO_VARIANCE_FILTER=true` | `bash h20_scripts/run_arm.sh G1 --gpus 0,1,2,3 --port 24889` |
| **G2** | 机1 · `4,5,6,7` · `24890` | **纯 OPSD（纯特权自蒸馏基线）** | `tau2/main/4bi/glm_aot`, `TRAIN_DATA=retail_pi424.jsonl` | `bash h20_scripts/run_arm.sh G2 --gpus 4,5,6,7 --port 24890` |
| **G3** | 机2 · `0,1,2,3` · `24889` | **单调步数退火（现行主方法）** | `OPSD_SLS_MODE=monotone`, `beta: 0.08 → 0.015 (0→150)` | `bash h20_scripts/run_arm.sh G3 --gpus 0,1,2,3 --port 24889` |
| **G4** | 机2 · `4,5,6,7` · `24890` | **失败导向退火融合（防倒退创新版）** | `OPSD_SLS_MODE=monotone_fail_only`, 仅 $R_i=0$ 加 OPSD、$R_i=1$ 纯 GRPO | `bash h20_scripts/run_arm.sh G4 --gpus 4,5,6,7 --port 24890` |

### 第二轮（4 组完全独立的创新机制赛马，与第一轮无依赖）

| 组别 | 机器 / GPU / 端口 | 核心方法 | 关键参数 | 启动命令 |
|---|---|---|---|---|
| **G5** | 机1 · `0,1,2,3` · `24889` | **状态分流双机制（机制级分流创新）** | `OPSD_SLS_MODE=state_routed_dual`（全败加性 OPSD + 分化保号乘性信用重分配 + 全胜屏蔽） | `bash h20_scripts/run_arm.sh G5 --gpus 0,1,2,3 --port 24889` |
| **G6** | 机1 · `4,5,6,7` · `24890` | **Token 级符号对齐门控（词元级冲突过滤创新）** | `OPSD_SLS_MODE=sign_aligned_gate`, `beta: 0.10 → 0.02 (0→150)`（仅保留与 $A^{\text{GRPO}}$ 同向的教师 token） | `bash h20_scripts/run_arm.sh G6 --gpus 4,5,6,7 --port 24890` |
| **G7** | 机2 · `0,1,2,3` · `24889` | **失败导向 + 信任域动态教师（教师演化创新）** | `OPSD_SLS_MODE=monotone_fail_only` + `OPSD_TEACHER=trust-region, ALPHA=0.01`（零额外显存） | `bash h20_scripts/run_arm.sh G7 --gpus 0,1,2,3 --port 24889` |
| **G8** | 机2 · `4,5,6,7` · `24890` | **光滑 Tanh 软截断 + RMS 尺度对齐（数值校准创新）** | `OPSD_SLS_MODE=softclip_calibrated`, `tau=2.0`, `beta: 0.15 → 0.03 (0→150)`（消除 `max=20` 尖峰并自动同量级校准） | `bash h20_scripts/run_arm.sh G8 --gpus 4,5,6,7 --port 24890` |

> **500 万 TPM 错峰提示**：4 组同时跑时，每组启动时间请相互错开 **5–10 分钟**，且 `config.env` 保持 `MAX_CONCURRENCY=40`。

---

## 三、Checkpoint 与存储空间设计（为什么不会撑爆硬盘）

4B 模型的两类保存文件大小差距高达 **6.7 倍**：
- **完整 FSDP 续训 checkpoint**（含 AdamW FP32 优化器状态，放 `ckpts/global_step_N/`）：**约 45 GB / 个**
- **纯 HF BF16 模型权重**（可直接用于评测、推理、部署或续训，放 `exports/global_step_N/policy/`）：**仅约 6.7 GB / 个**

因此本套件默认采用 **“5 步滚动续训 + 150/200 步永久轻量 HF 权重”** 的双层策略：
1. **每 5 步保存一次 FSDP 断点**（`CKPT_INTERVAL=5`），但只保留最新 2 个（`MAX_CKPTS_TO_KEEP=2`，单组峰值 ~90 GB；磁盘紧时可改 `1` 即 ~45 GB）。
2. **Step 150 与 Step 200 自动永久导出 BF16 HF 权重**（`OPSD_MILESTONE_HF_STEPS="150,200"`，每组仅占 `2 × 6.7 GB ≈ 13.4 GB`）。
3. **8 组全部跑完并运行 `bash h20_scripts/cleanup_completed_fsdp.sh --all runs`**（会先校验 150 & 200 步 HF 权重均完整，再清理 45GB FSDP 优化器缓存）：
   - **全部 8 组最终永久磁盘占用仅约 `107 GB`（16 个里程碑模型）+ `< 120 MB`（全部曲线、日志与指标）！**
   - 训练期间单台 8 卡机器（同时跑 2 组）峰值磁盘占用仅约 **`210 GB`**（`MAX_CKPTS_TO_KEEP=1` 时约 `120 GB`）。

---

## 四、配套详细文档导航

- **新机器环境安装、4B 模型下载与代码适配指南**：[`docs/01_ENV_AND_4B_MODEL_SETUP.md`](docs/01_ENV_AND_4B_MODEL_SETUP.md)
- **DeepSeek API（更换新 Key / 官方直连 vs 中转站 / 500 万 TPM 并发）指南**：[`docs/02_API_AND_500W_TPM_GUIDE.md`](docs/02_API_AND_500W_TPM_GUIDE.md)
- **8 组实验算法细节、低内存指标记录与一键画图指南**：[`docs/03_EXPERIMENTS_AND_METRICS.md`](docs/03_EXPERIMENTS_AND_METRICS.md)
