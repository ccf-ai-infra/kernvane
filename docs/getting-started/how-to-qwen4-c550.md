# How-to Guide · Qwen4-35B-A3B/C550 部署进阶任务

本页假设你已经完成 [第一次部署教程](./tutorial-qwen4-c550.md) 的基础流程，或已经有一个可用的 C550/Kernvane 环境。这里集中解决具体任务：开启完整单卡基线、排查报错、重启与升级。
>
> 返回：[文档总览](./README.md) · 第一次部署：[Tutorial](./tutorial-qwen4-c550.md) · 原理说明：[Explanation](./explanation-kernvane.md)

## 总览与目录

| 任务 | 适用场景 | 完成后你会得到 |
| --- | --- | --- |
| [如何启用 Issue #72 的完整单卡基线配置](#full-baseline) | 需要 MTP、14 GiB CPU KV Offload、524288 上下文和 32 并发 | 完整配置服务启动并通过 `/health` |
| [如何排查常见启动错误](#troubleshooting) | 构建、导入、加载模型或启动服务报错 | 能定位根因并采用最小修复 |
| [如何停止、重启、清理和升级服务](#lifecycle) | 需要换启动参数、清理显存、重建 wheel | 干净地重启或升级到新提交 |

**前提假设：**

- 已有 `/data/kernvane`（已构建并安装三个 wheel）；
- 已有 `/data/kernvane-env`，三件套 `vllm`、`vllm_metax`、`kernvane-kernels` 已安装；
- 已有 `/data/models/Qwen4-35B-A3B-INT8`；
- 当前终端能执行 `mx-smi`，并且知道当前服务的端口（本页以 `18000` 为例）。

<a id="full-baseline"></a>

## 如何启用 Issue #72 的完整单卡基线配置

### 目标

在单张 C550 上使用与 [Issue #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 对应的完整配置：524288 上下文、32 并发、MTP 推测解码、14 GiB Native CPU KV Offload 和 `FULL_DECODE_ONLY` CUDA Graph。

> 本次验证范围：**服务启动成功，`/health` 返回 200**。没有在完整配置上重新发送第一条请求，也没有复测 Issue #72 的性能数据。

### 步骤 1：先停止当前服务

单卡同一时间只能运行一个服务实例。停止旧服务并确认显存释放：

```bash
pkill -TERM -f 'vllm.entrypoints.openai.api_server' || true
for i in $(seq 1 30); do
  pgrep -f 'vllm.entrypoints.openai.api_server' >/dev/null || break
  sleep 2
done
ps -eo pid,stat,cmd | grep -E 'vllm.entrypoints|EngineCore' | grep -v grep || echo "stopped"
mx-smi
```

按项目 `AGENTS.md` 的硬件安全规范，优先用 `SIGTERM` 等待进程自行退出（这里最多等约 60 秒），不要对正在执行 GPU kernel 的进程直接 `kill -9`/`pkill -KILL`。确认没有残留进程且 `mx-smi` 显示显存已释放；如果等待后仍未退出，先检查日志和 `mx-smi` 设备状态，并参考 [C550 kernel 安全指南](../developing/metax_c550_kernel_safety.md) 处理。

### 步骤 2：确认 `/dev/shm` 容量

14 GiB CPU KV Offload 依赖 `/dev/shm`，本次容器为 16 GiB：

```bash
df -h /dev/shm
```

如果 `/dev/shm` 明显小于 15 GiB，需要调小 `--kv-offloading-size` 或调整容器配置。

### 步骤 3：准备完整配置启动脚本

```bash
cat > /data/start_qwen4_full.sh <<'EOS'
#!/bin/bash
set -u
source /data/kernvane-env/bin/activate
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
export HF_HOME=/data/huggingface_home
export HF_HUB_CACHE=$HF_HOME/hub
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_METAX_QSA_INDEX_SHARE=0
export VLLM_METAX_QSA_PREFILL_BLOCK_SHARE=0
export VLLM_METAX_ADAPTIVE_K=1
cd /data/kernvane
exec python tools/kernvane.py serve \
  --model /data/models/Qwen4-35B-A3B-INT8 \
  --port 18000 -- \
  --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 1 \
  --trust-remote-code --tokenizer-mode qwen4 \
  --dtype bfloat16 --kv-cache-dtype nvfp4 \
  --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding \
  --block-size 1120 --prefix-match-unit 16 --enable-prefix-caching \
  --kv-offloading-backend native --kv-offloading-size 14 \
  --max-model-len 524288 --max-num-batched-tokens 32768 --max-num-seqs 32 \
  --gpu-memory-utilization 0.85 --async-scheduling \
  --engram-config '{"cpu_offload":true}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":11,"num_speculative_tokens_per_batch_size":[[1,8,11],[9,16,4],[17,32,3]],"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"int8"}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16,24,32,48,64,96,128,160,192,256,384,512]}'
EOS
chmod +x /data/start_qwen4_full.sh
```

**关键配置说明：**

- **无损长文本算子已默认开启**：`vllm_metax/envs.py` 已默认启用全部 11 个 C550 长文本预填充开关（包括 `VLLM_METAX_QSA_INDEXER_MCTLASS_C550`、`VLLM_METAX_QSA_INDEXER_BM64_U16_C550`、`VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550`、`VLLM_METAX_QSA_SPARSE_HM_BLK4_C550`、`VLLM_METAX_QSA_SPARSE_2ROW_C550`、`VLLM_METAX_GDN_F2_C550_V4`、`VLLM_METAX_GDN_CHUNK_H_C550`、`VLLM_METAX_GDN_CHUNK_O_C550`），单卡 512K 冷 Prefill 可提速 `1.21×` 且严格无损（`VLLM_METAX_QSA_INDEX_SHARE=0`、`VLLM_METAX_QSA_PREFILL_BLOCK_SHARE=0`）。仅在对比基线或排查问题时才需手动将其设为 `0`。
- **官方 W8A8 MTP 权重选档**：`Apsara-Stack/Qwen4-35B-A3B-INT8` 自带官方 W8A8 量化 MTP 权重。如果以稳健低显存为主，可将 `--speculative-config` 简化为固定 `num_speculative_tokens: 3` 或 `4`（如 `{"method":"mtp","num_speculative_tokens":4,"index_share_for_mtp_iteration":true}`，此时无需 `VLLM_METAX_ADAPTIVE_K=1`）；高并发吞吐压测可使用脚本中的 `Adaptive-K` 分档配置。
- **显式限制 `cudagraph_capture_sizes`**：不指定 `cudagraph_capture_sizes` 会默认捕获过多档位，显著拉长首次启动耗时（163 秒以上）并多占显存；按目标并发显式收敛档位（例如上例 17 档，或按 Issue #72 使用 48 档 `1..512`）可同时缩短启动时间并留出更多 HBM KV 空间。
- **SDK/Torch 版本差异**：模力方舟默认镜像为 MACA `3.9.0.31` + Torch `2.13.0+metax3.10.1.3`（可用于功能验证）；长期生产与 512K/高并发压测建议使用 **MACA `3.10.3.x` + Torch `2.13.0+metax3.10.3.3`**。

> [!WARNING]
> **硬件安全红线**：在 MetaX C550 上启用 `--async-scheduling` 时，**必须保持 `cudagraph_mode: "FULL_DECODE_ONLY"`**，切勿改为 `PIECEWISE` 或 `FULL_AND_PIECEWISE`（BreakableCUDAGraph），否则高负载下可能触发驱动硬件队列死锁或 `Xnack(0x8)`，详见 [Issue #77](https://github.com/ccf-ai-infra/kernvane/issues/77)。

### 步骤 4：启动并验收

```bash
setsid nohup /data/start_qwen4_full.sh > /data/qwen4-serve-full.log 2>&1 < /dev/null &
echo "serve pid=$!"
tail -f /data/qwen4-serve-full.log
```

本次完整配置启动成功时观察到的关键日志：

```text
Loading weights took 3.05 seconds
Quantized a int8 copy of the lm_head ...
Model loading took 39.66 GiB memory and 52.0 seconds
Graph capturing finished in 163 secs, took 0.78 GiB
Available KV cache memory: 7.66 GiB
GPU KV cache size: 913,329 tokens, Maximum concurrency for 524,288 tokens per request: 1.74x
Creating v1 connector with name: OffloadingConnector ...
Creating offloading spec with name: CPUOffloadingSpec
Created mmap file /dev/shm/vllm_offload_....mmap (15.03 GB)
Unlinked mmap file /dev/shm/vllm_offload_....mmap
...
INFO:     Application startup complete.
```

本次启动（已有 JIT 缓存后）到健康检查通过约 10 分钟；全新环境还要加上首次 `mxcc` JIT 编译时间。验收命令：

```bash
curl -sS -m 10 -w '\nhttp=%{http_code}\n' http://127.0.0.1:18000/health
curl -sS -m 10 http://127.0.0.1:18000/v1/models
```

预期 `/health` 返回 200，`/v1/models` 包含 `qwen4-35b-a3b`。

**与 Issue #72 的已知差异：** 若未指定 #72 的 48 档 CUDAGraph sizes，默认会使用更多 graph capture 档位，例如捕获后 KV 容量可能为 `7.66 GiB / 913,329 tokens`，与 #72 报告的 `7.32 GiB / 1,135,594 tokens` 有差异；另外 SDK/Torch 版本和权重目录若与 #72 不同，也不要直接把两组容量或性能数字当作等价对比。

<a id="troubleshooting"></a>

## 如何排查常见启动错误

### 通用排查顺序

1. 看日志里的**第一条** `Traceback` / `Error` / `CMake Error`，不要只看最后一条；
2. 确认当前执行环境：`which python`、`python -c 'import torch; print(torch.__file__)'`、`which cmake_maca`；
3. 确认库路径已导出：`echo $LD_LIBRARY_PATH`；
4. 看 GPU 状态与进程：`mx-smi`、`ps -eo pid,cmd | grep -E 'vllm|EngineCore'`；
5. 首次启动慢时区分“正在编译/捕获 CUDA Graph”与“卡死”：看 `EngineCore` CPU 占用、`mx-smi` 显存变化和 `/data/qwen4-serve.log` 的 mtime；
6. 每次重建换新的空 wheel 输出目录，避免旧 CMake 缓存。

### 常见报错表

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `libmpi.so.40: cannot open shared object file` | 当前 shell 没设置沐曦库路径 | 导出 `LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH` |
| 找不到 `CUDA Toolkit`、`CUDA_CUDART_LIBRARY`、`CUDAToolkit_VERSION` 等 | CMake 没加载沐曦兼容模块或缺少兼容变量 | 完成 CMake 兼容层；确认 `which cmake_maca` 指向 `/data/kernvane-cmake-fix/bin/cmake_maca`，换新的空输出目录重建 |
| `Unknown CMake command "cuda_select_nvcc_arch_flags"` | 未加载 `select_compute_arch.cmake` | 检查 `maca.cmake` 的 `include(...)` 和 `CMAKE_PROJECT_vllm_extensions_INCLUDE` |
| `CUDA_DETECT_INSTALLED_GPUS` 的 `try_run` 失败 | 自动探测 GPU 架构不可用 | 设置 `TORCH_CUDA_ARCH_LIST=8.0` |
| `CUDA_nvrtc_LIBRARY-NOTFOUND` / `CUDA::cudart` 不存在 | 无独立 NVRTC 与标准 CUDA 工具链 | 使用兼容层 `maca.cmake` 的库映射和包装脚本 |
| `mcoplib` 提示 `Release maca version incompatibility` | 容器 SDK 3.9.0.31 与私有包构建号不同 | 确认出现 `MACA minimum compatibility check passed`；若出现符号/算子错误再核对 SDK 与包版本 |
| `deep_ep` / `deep_gemm` 缺失，`lmcache` 版本告警 | 沐曦索引缺少 Torch 2.13 对应版本；lmcache 有可选依赖和版本上限 | 本次部署和第一条请求不受影响；启用相关功能时再处理 |
| `ValueError: Qwen4Exp currently requires the native NixlConnector or local CPU OffloadingConnector.` | 配置了不受支持的第三方/自定义 KV connector | 本地 CPU KV 卸载请使用原生 `--kv-offloading-backend native`；跨节点 P/D 使用原生 `NixlConnector` |
| `Unknown vLLM environment variable detected: VLLM_METAX_...` | 环境变量名拼写错误或不在注册表中 | 核对当前源码 `vllm_metax/envs.py` 中的变量名 |
| 开启 `--async-scheduling` 后卡死或出现 `Xnack(0x8)` / 硬件队列超时 | 将 `--async-scheduling` 与 `PIECEWISE` / `FULL_AND_PIECEWISE` CUDAGraph 混用 | 改为 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'`，详见 [Issue #77](https://github.com/ccf-ai-infra/kernvane/issues/77) |
| 启动很久没有新日志 | 首次 `mxcc` JIT 编译或 CUDA Graph capture | 用 `ps`/`mx-smi` 确认仍在工作；本次首次启动超过 10 分钟 |
| `/dev/shm` 空间不足或有残留 `vllm_offload_*.mmap` | CPU KV Offload 需要约 14 GiB `/dev/shm` | 检查 `df -h /dev/shm`；停止服务后清理残留 mmap 文件 |
| 显存不足 OOM | BF16 权重放不下，或上下文/并发/缓存过大 | 使用 INT8 权重与 `--engram-config '{"cpu_offload":true}'`，先降低 `max-model-len`、`max-num-seqs` 验证 |
| 请求超时/模型名错误 | 请求里的 `model` 不等于 `/v1/models` 的 `id`，或服务未就绪 | 先用 `/health` 和 `/v1/models` 确认服务和模型名；再检查客户端超时设置 |

<a id="lifecycle"></a>

## 如何停止、重启、清理和升级服务

### 停止当前服务

```bash
pkill -TERM -f 'vllm.entrypoints.openai.api_server' || true
for i in $(seq 1 30); do
  pgrep -f 'vllm.entrypoints.openai.api_server' >/dev/null || break
  sleep 2
done
ps -eo pid,stat,cmd | grep -E 'vllm.entrypoints|EngineCore' | grep -v grep || echo "stopped"
mx-smi
```

按 `AGENTS.md` 的硬件安全规范，优先使用 `SIGTERM` 并等待进程自行退出（最多约 60 秒），避免对正在执行 GPU kernel 的进程使用 `kill -9`。确认没有残留的 `vllm.entrypoints` / `EngineCore` 进程，GPU 显存已释放后再启动新配置；如果仍未退出，先检查日志和 `mx-smi` 设备状态，参考 [C550 kernel 安全指南](../developing/metax_c550_kernel_safety.md)。

### 清理 `/dev/shm` 残留

启用 CPU KV Offload 后，正常情况下启动映射完成后会自动 `unlink`。如果进程异常退出留下文件，在确认没有服务使用后清理：

```bash
ls -lh /dev/shm/vllm_offload_* 2>/dev/null || true
```

如果确认为旧的残留文件，可删除对应 `vllm_offload_*.mmap` 文件，再重新启动服务。

### 升级 Kernvane 并重新构建

代码更新或切换提交后，需要重新构建并安装三个 wheel，保证引擎、后端和 kernels 来自同一个 commit：

```bash
cd /data/kernvane
git fetch origin
git checkout <需要的提交或最新 main>
git rev-parse HEAD
python tools/kernvane.py plan

# 每次使用新的空输出目录
set -o pipefail
python tools/kernvane.py build \
  --output /data/kernvane-wheels-new \
  --jobs 2 2>&1 | tee /data/kernvane-build-new.log
echo "Build exit code: $?"

source /data/kernvane-env/bin/activate
python -m pip install --no-index --no-deps /data/kernvane-wheels-new/*.whl
python -m pip check
```

注意：

- 升级前先查看 `python tools/kernvane.py plan` 和 `git log`，确认三个 wheel 来自同一个 commit；
- 升级后先按 Tutorial 的简化配置启动并验证第一条请求，再决定是否启用完整基线配置。
