# 新机器环境搭建、4B 模型下载与代码适配完整指南

本文档面向在新 H20 服务器上首次部署并接手运行实验的同学，涵盖：**Python 依赖安装 → 下载 `Qwen3-4B-Instruct-2507` → 适配代码路径与 `config.env` → 预演验证**。全程无需把 8 GB 模型权重上传到 GitHub。

---

## 一、确认硬件与基础环境

在新机器上先确认 GPU、驱动、CUDA 与磁盘空间：

```bash
nvidia-smi                     # 确认 8 张 H20 (96GB) 可见，驱动支持 CUDA 12.8+
df -h .                        # 确认存放 runs/ 的分区至少有 250~300 GB 可用空间（单机跑 2 组）
python3 --version              # 推荐 Python 3.12（与 87 服务器一致）
```

---

## 二、安装 Python 虚拟环境（与 87 服务器一致）

仓库已包含 `PI-OPSD-api/pyproject.toml`、`PI-OPSD-api/uv.lock` 以及 87 服务器实际跑通的精确版本快照 `requirements_env_snapshot.txt`。

### 方式 A（推荐）：使用 `uv` 从锁文件一键重建

> **关于 `SkyRL` 与 `SkyRL-ecdaa946` 的说明**：`PI-OPSD-api/pyproject.toml` 和 `uv.lock` 引用的是同级目录 `../SkyRL-ecdaa946`。本仓库已在根目录内置修改版 `SkyRL/`（含 Step 150/200 轻量 HF 导出与零内存 JSONL 日志）并自带相对软链接 **`SkyRL-ecdaa946 -> SkyRL`**。**请勿重新 `git clone` 上游 `SkyRL`，也不要跑上游 `scripts/setup/setup_train_env.sh`**（否则会覆盖或拒认本地改动）。

```bash
cd tau2-4bi-h20-experiments

# 确认软链接存在（若通过不支持软链接的方式解压，执行一次即可补建）
[ -e SkyRL-ecdaa946 ] || ln -sfn SkyRL SkyRL-ecdaa946

# 若未安装 uv，先安装：
pip install -U uv

# 在 PI-OPSD-api 下创建 .venv 并安装 FSDP + tau2 全部依赖（PyTorch 2.11 + vLLM + Ray + 本地 SkyRL + tau2）
cd PI-OPSD-api
uv sync --frozen --python 3.12 --extra fsdp --extra tau2
cd ..

# 记录你的 Python 路径（下一步填进 config.env 的 OPSD_PYTHON）
echo "OPSD_PYTHON=$(pwd)/PI-OPSD-api/.venv/bin/python"
```

### 方式 B（备选）：使用已有 Conda / venv + `pip` 安装

如果新机器已经装好了 CUDA 12.8 对应的 `torch`、`vllm`、`flash_attn`、`ray`，可以直接在该环境中补装剩余包：

```bash
conda activate <你的环境名>
# 1. 可编辑安装本地 SkyRL 与 PI-OPSD-api（注意不要装上游旧版）
pip install -e ./SkyRL/skyrl-gym --no-deps
pip install -e ./SkyRL --no-deps
pip install -e ./PI-OPSD-api --no-deps

# 2. 补齐 τ²-Bench 与训练核心依赖（如缺少）
pip install hydra-core omegaconf loguru tensorboard litellm openai datasets \
            pydantic pydantic-settings tenacity deepdiff huggingface_hub hf_transfer matplotlib
```

### 环境快速验收（10 秒）

```bash
$OPSD_PYTHON - <<'PY'
import torch, vllm, ray, transformers, tensorboard, litellm
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "gpus:", torch.cuda.device_count())
print("vllm:", vllm.__version__, "ray:", ray.__version__, "transformers:", transformers.__version__)
PY
```

再验证预打包的 `tau2-bench` 校验标记是否能通过 `verify_checkout`：

```bash
PYTHONPATH="PI-OPSD-api:SkyRL:SkyRL/skyrl-gym" $OPSD_PYTHON - <<'PY'
from opsd.tau2_bench.source import verify_checkout
p = verify_checkout("cache/skyrl/tau2-bench/1d244f5dca42944b67a379b44bfeb9f5748f189d")
print("tau2-bench verified OK:", p)
PY
```

---

## 三、在新机器下载 `Qwen/Qwen3-4B-Instruct-2507`（约 8 GB）

> **注意模型名不要下错**：必须是 **`Qwen/Qwen3-4B-Instruct-2507`**，**不要**用普通 `Qwen/Qwen3-4B`（之前实测普通 `Qwen3-4B` 关思考在 τ²-Bench 上低 22 个点且工具调用易死循环）。

仓库提供了自动下载并校验完整性的脚本 `h20_scripts/download_qwen3_4b_instruct.sh`：

### 1. 国内 H20 机器推荐（走 HuggingFace 国内镜像 `hf-mirror.com`）

```bash
USE_HF_MIRROR=1 bash h20_scripts/download_qwen3_4b_instruct.sh /data/models/Qwen3-4B-Instruct-2507
```

### 2. 备选方案：走 ModelScope（魔搭社区，国内内网通常最快）

```bash
pip install -U modelscope
USE_MODELSCOPE=1 bash h20_scripts/download_qwen3_4b_instruct.sh /data/models/Qwen3-4B-Instruct-2507
```

### 3. 海外机器 / 可直连 HuggingFace

```bash
bash h20_scripts/download_qwen3_4b_instruct.sh /data/models/Qwen3-4B-Instruct-2507
```

下载完成后，脚本会自动检查 `config.json`、`tokenizer.json`、`tokenizer_config.json` 与所有 `*.safetensors` 分片总大小（正常约 `7.5~8.1 GB`），并在最后打印出需要填入 `config.env` 的 `MODEL_PATH="..."`。

> **两台 H20 机器共享建议**：如果两台机器挂载了共享存储（如 NFS / Lustre），只需下载一份到共享盘即可；若磁盘独立，先在机 1 下载完，再 `rsync -avP` 到机 2 同路径。

---

## 四、把下载好的 4B 模型适配到代码中

**不需要修改任何 Python 代码！** 所有路径都已经通过统一配置和启动脚本解耦：

1. **生成本地配置**：
   ```bash
   cp h20_scripts/config.env.example h20_scripts/config.env
   vim h20_scripts/config.env
   ```
2. **只需填好最顶部的 3 组配置**：
   ```bash
   OPSD_PYTHON="/你的虚拟环境/bin/python"
   MODEL_PATH="/data/models/Qwen3-4B-Instruct-2507"   # 上一步下载并校验通过的本地目录
   OPENAI_API_KEY="sk-你的新DeepSeek密钥"
   ```
3. **代码内部是如何自动适配 `MODEL_PATH` 的（供排查理解）**：
   - `h20_scripts/run_arm.sh` 会把 `MODEL_PATH` 自动传给 `PI-OPSD-api/scripts/tau2/run.sh`，后者同时绑定到：
     - 学生策略模型：`trainer.policy.model.path=$MODEL_PATH`
     - 冻结特权教师：`trainer.ref.model.path=$MODEL_PATH`（默认同源，由 `USE_KL_LOSS=true, KL_LOSS_COEF=0.0` 保活）
     - 本地 vLLM 推理引擎：`generator.inference_engine.served_model_name=$MODEL_PATH`
   - 学生模型配方 `opsd/recipes/tau2/students/4bi.env` 已自动配好 `Qwen3-4B-Instruct-2507` 对应的非思考模式（`POLICY_ENABLE_THINKING=false`）、Hermes 工具解析器（`tool_call_parser=hermes`）与 40k 上下文窗口，无需额外改模板。

---

## 五、正式占卡前的 2 步零成本自检（必做）

```bash
# 1. 测试 DeepSeek API 是否通畅（10 秒，不占 GPU）
bash h20_scripts/test_api.sh

# 2. DRY_RUN 预演（打印完整 hydra 启动参数并校验所有路径与配方，不占 GPU）
DRY_RUN=1 bash h20_scripts/run_arm.sh G3 --gpus 0,1,2,3 --port 24889
DRY_RUN=1 bash h20_scripts/run_arm.sh G4 --gpus 4,5,6,7 --port 24890
```

看到完整命令打印且退出码为 `0` 后，去掉 `DRY_RUN=1` 即可正式开跑（推荐放在 `tmux` 或 `screen` 里防止断连）！

---

## 六、常见环境问题速查

| 现象 | 原因 | 解决方法 |
|---|---|---|
| `SourceCheckoutError: Not a git checkout and no .tau2_revision` | `TAU2_SOURCE_DIR` 路径错了或 `.tau2_revision` 被删 | 确认 `cache/skyrl/tau2-bench/1d244f5dca42944b67a379b44bfeb9f5748f189d/.tau2_revision` 存在且内容为该 commit hash |
| `hint content sha256 mismatch` | `data/tau2/` 文件被改坏或下载不完整 | 执行 `git status` 检查 `data/` 目录是否完整 |
| 同机跑第 2 组时端口被占用 | 两组用了相同的 `--port` | 同一台 8 卡机器上，GPU `0,1,2,3` 用 `--port 24889`，GPU `4,5,6,7` 用 `--port 24890` |
| 训练中途中断如何续训 | 机房断电 / API 异常 / OOM | 直接在原命令末尾加 **`--resume`**，自动从最近一次 5-step checkpoint 接着训 |
