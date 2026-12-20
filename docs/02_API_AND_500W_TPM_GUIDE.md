# DeepSeek API 配置与 500 万 TPM 并发调优指南

本框架中，**只有模拟用户（User Simulator）和自然语言断言裁判（NL Judge）调用外部 API**；被训练的学生模型与冻结教师模型完全运行在本地 H20 GPU 上。

---

## 一、如何更换新的 DeepSeek API

编辑 `h20_scripts/config.env`（该文件已被 `.gitignore` 忽略，**切勿把真实 Key 写进脚本或提交到 Git**）。

### 情况 A：使用 DeepSeek 官方 API + `deepseek-flash`（推荐，直连最快）

```bash
OPENAI_API_KEY="sk-你的新密钥"
OPENAI_BASE_URL="https://api.deepseek.com"   # 重要：官方直连末尾绝不能加 /v1 ！
SIMULATOR_MODEL="deepseek-flash"
EVAL_SIMULATOR_MODEL="deepseek-flash"
JUDGE_MODEL="openai/deepseek-flash"          # 重要：Judge 必须带 openai/ 前缀！
TAU2_DIRECT_DEEPSEEK="1"                     # 启用直连 SDK，绕开 LiteLLM 额外开销
```

> **源码硬性条件（`PI-OPSD-api/opsd/tau2_bench/source.py` 第 496–499 行）**：直连快速通道**仅在同时满足** `TAU2_DIRECT_DEEPSEEK=1`、`OPENAI_BASE_URL` 去掉末尾斜杠后精确等于 `https://api.deepseek.com` 且模型名为 `deepseek-flash` 时生效。

### 情况 B：更换为第三方中转站 / 企业网关 / `deepseek-chat` 等其他模型

```bash
OPENAI_API_KEY="sk-你的新密钥"
OPENAI_BASE_URL="https://<新网关域名>/v1"    # OpenAI 兼容中转站通常需要带 /v1
SIMULATOR_MODEL="deepseek-chat"              # 改为新平台实际支持的模型名
EVAL_SIMULATOR_MODEL="deepseek-chat"
JUDGE_MODEL="openai/deepseek-chat"           # 必须保留 openai/ 前缀给 LiteLLM 路由
TAU2_DIRECT_DEEPSEEK="0"                     # 必须设为 0，走标准 OpenAI 兼容通道
```

### 必加防坑保护（`h20_scripts/run_arm.sh` 已全部内置）
- `unset VLLM_API_KEY`：防止本地 vLLM HTTP 引擎因多收到 Authorization 头报 `401 Unauthorized`。
- `TAU2_DIRECT_TRANSIENT_RETRIES=5`：遇到 `408/429/500/502/503/504` 自动指数退避重试。
- `TAU2_FAIL_ON_INFRA=1`：防止 API 彻底中断时把空回复误计成 0 分污染梯度。

---

## 二、10 秒连通性自检（换新 Key 后必跑）

```bash
bash h20_scripts/test_api.sh
```

看到 `[OK] API 连通成功！` 再启动训练。

---

## 三、500 万 TPM（5M TPM）限额下的并发与错峰设置

- **单组消耗估算**：每步 `B=16 × G=8 = 128` 场多轮对话（每场约 8–12 轮、累计约 10k–16k tokens）。在 `MAX_CONCURRENCY=64` 下单组峰值约 **130万–200万 TPM**。
- **2 台 16 卡同时跑 4 组实验（推荐配置）**：
  - 在 `config.env` 中设置 **`MAX_CONCURRENCY="40"`**（范围 `36~44`）。4 组总并发 160，总消耗控制在 **320万–420万 TPM**，稳妥不撞限额。
  - **错峰启动**：4 组启动时间相互错开 **5–10 分钟**，避免 4 组在同一分钟进入 Step 25 / 50 / 75 的 `114 × 4 = 456` 场思考模式评测（`eval_simulator_enable_thinking=true`）导致瞬间撞爆 TPM。
- **若只同时跑 2 组实验**：可直接把 `MAX_CONCURRENCY` 调高到 `64`。

---

## 四、常见 API 报错排查表

| 现象 / 报错 | 原因 | 解决方法 |
|---|---|---|
| 本地 vLLM 报 `401 Unauthorized` | shell 中残留了 `VLLM_API_KEY` | 用 `run_arm.sh` 启动（已内置 `unset VLLM_API_KEY`） |
| 模拟用户报 `404 Not Found` | 中转站漏了 `/v1`，或官方直连多加了 `/v1` | 对照情况 A / 情况 B 检查 `OPENAI_BASE_URL` 和 `TAU2_DIRECT_DEEPSEEK` |
| 频繁 `429 Too Many Requests` | 4 组并发峰值叠加超 500 万 TPM | 把 `MAX_CONCURRENCY` 从 `40` 降到 `32`，并错峰启动 |
| `judge_model` 报 provider 错误 | `JUDGE_MODEL` 漏了 `openai/` 前缀 | 改为 `JUDGE_MODEL="openai/${SIMULATOR_MODEL}"` |
