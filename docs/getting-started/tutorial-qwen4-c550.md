# Tutorial · 在一张沐曦 C550 上部署 Qwen4-35B-A3B

这一页带你从源码开始，在一张 MetaX C550 上完成构建、安装、权重准备、服务启动，并发送第一条推理请求。每一步都给出命令、目的和预期输出。
>
> 返回：[文档总览](./README.md) · 遇到问题：[配置与故障排查](./how-to-qwen4-c550.md) · 想理解原理：[技术原理解释](./explanation-kernvane.md)

## 总览与目录

| 章节 | 内容 | 完成后你会得到 |
| --- | --- | --- |
| [Phase 0 · 准备 C550 容器并连接](#phase-0) | 选镜像、设置密码、SSH 登录（已有容器可跳过） | 进入云端的 C550 Linux 终端 |
| [Phase 1 · 检查设备、源码和权重需求](#phase-1) | `mx-smi`、源码、`plan`、权重容量估算 | 确认 GPU 可用，知道需要 INT8 权重 |
| [Phase 2 · 创建 PyTorch 环境并验证 GPU](#phase-2) | venv、Torch 2.13、矩阵乘法 | 一个能在 C550 上计算的 Python 环境 |
| [Phase 3 · 让 CMake 找到沐曦版 PyTorch 和工具链](#phase-3) | `maca.cmake`、`cmake_maca` 包装脚本 | 能通过 Kernvane 构建的 CMake 兼容层 |
| [Phase 4 · 构建 Kernvane、安装依赖与准备权重](#phase-4) | 构建三个 wheel、装依赖、下载并适配 INT8 权重 | 可启动的运行环境和可用模型目录 |
| [Phase 5 · 启动单卡 Qwen4 服务](#phase-5) | 启动参数、日志里程碑、健康检查 | 运行在 `127.0.0.1:18000` 的服务 |
| [Phase 6 · 发送第一条推理请求并验证回答](#phase-6) | `curl` 请求、解析 JSON、确认输出 | 模型返回第一条有效回答 |
| [验收清单](#acceptance) | 检查全链路产物 | 知道哪些已完成、哪些未复测 |

**本次实测环境：** 1 × MetaX C550（64 GiB），MACA `3.9.0.31`，Python 3.12.11，PyTorch `2.13.0+metax3.10.1.3`，Kernvane 提交 `0f80501a10b4a6b3b0026a0b365552d56dc60ed9`（上游 main），模型 `Apsara-Stack/Qwen4-35B-A3B-INT8`。

**约定：** 只需要复制标有 `bash` 的命令块；`text`、`json` 输出块和表格用于对照，不要粘贴进终端。

> [Issue #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 报告的单卡 Qwen4 数据（489K 冷 Prefill 28.99 s、32 并发峰值 1,134.2 tokens/s 等）是项目参考基线，不是本教程环境的实测成绩。本教程的目标是让系统能回答第一个问题；想了解项目原理可看 [对 Kernvane 的介绍](./README.md#about) 和 [技术原理解释](./explanation-kernvane.md)。

<a id="phase-0"></a>

## Phase 0 · 准备 C550 容器并连接（已有容器可跳过）

**如果你已经有可用的 C550 容器和连接方式（Web 终端、SSH、VS Code Remote 等），直接跳过本节，从 Phase 1 开始。**

以下以模力方舟为例：

1. 打开「算力容器」，复用已有运行中的实例，或新建实例。本次选择：

   | 项目 | 选择 |
   | --- | --- |
   | GPU | 沐曦 MetaX C550，64 GiB × 1 |
   | 镜像菜单 | vLLM → 0.30.0 → Python 3.12 → maca 3.9.0.1010 |
   | 系统 | Ubuntu 24.04.1 LTS，x86_64 |
   | 工作目录 | `/data` |

   平台镜像菜单可能更新；关键是确认：一张 C550 64 GiB、Python 3.12、带 MACA SDK。镜像菜单中的 `maca 3.9.0.1010` 是平台镜像标签，容器内 `mx-smi` 实测报告的 `MACA Version` 为 `3.9.0.31`；后续版本以 `mx-smi` 和 `$MACA_PATH/Version.txt` 的输出为准。只有 `/root` 和 `/data` 是持久化目录，统一使用 `/data`；实例销毁时持久化目录也可能清空，重要文件请另存。

2. 在实例列表点击「设置密码」设置容器密码，再点击同一行的 SSH 图标复制完整连接命令（保留用户名中的 `root+vm-` 部分）。在本地 PowerShell 执行，把尖括号内容替换为平台给出的值：

   ```powershell
   ssh -p <端口> <完整用户名>@<主机地址>
   ```

3. 首次连接会显示主机密钥指纹，核对一致后输入 `yes`，再输入刚设置的密码（屏幕不显示字符）。看到类似 `(base) root@容器名:/data#` 的提示符，就进入了远端 Bash。后续所有命令都在这个远端 Bash 中执行。

4. 遇到 `Permission denied` 时核对实例、完整用户名和密码；出现主机密钥变更或 `bad signature` 警告时，先和平台确认主机身份。详细操作请参阅[模力方舟容器准备与连接指南](./moark-container-setup.md)。

<a id="phase-1"></a>

## Phase 1 · 检查设备、源码和权重需求

### 1.1 确认容器里的 GPU 与基础环境

下文命令都在同一个 Linux 容器的 Bash 中执行。如果使用模力方舟，可从实例 Web 终端进入；需要从 Windows 通过 SSH 登录时，请参阅[模力方舟容器准备与连接指南](./moark-container-setup.md)。

先确认 GPU、磁盘和镜像自带的 Python，并记录“出厂状态”，以便判断后面哪些变化来自新建 venv。

```bash
cd /data
mx-smi
df -h /data
python --version
python -c 'import torch; print(torch.__version__, torch.cuda.device_count())'
```

本次预期结果：

```text
0  MetaX C550 ... 860 / 65536 MiB ... Available
Python 3.12.11
2.10.0+metax3.9.0.8 1
```

原镜像自带 Torch 2.10、`vllm_metax 0.30.0` 和一批为 Torch 2.10 编译的沐曦私有算子包。后面会创建独立 venv 安装 Torch 2.13，镜像自带的这些包不会在新 venv 中使用。

如果 `mx-smi` 看不到设备，先核对实例分配；后续任何 CMake 参数都无法让容器获得 GPU。

### 1.2 获取最新源码并读取构建计划

新环境可联网时克隆上游仓库；已有源码则确认当前提交和分支。本教程实测的提交是 `0f80501`。建议先固定到该提交，再运行 `plan`，避免上游 main 在你克隆后前进导致输出与教程不一致：

```bash
git clone https://github.com/ccf-ai-infra/kernvane.git /data/kernvane
cd /data/kernvane
git fetch origin
git checkout 0f80501a10b4a6b3b0026a0b365552d56dc60ed9
git rev-parse HEAD
git status --short
python tools/kernvane.py plan
```

如果 checkout 提示找不到提交，先确认 `git fetch origin` 成功；如果希望跟随最新 main，也可以不 checkout，但要记录自己的 HEAD 并对照后续行为差异。

`plan` 只读取构建锁和检查版本，不安装软件，也不编译。本次 `plan` 输出节选：

```json
{
  "checkout": "0f80501a10b4a6b3b0026a0b365552d56dc60ed9",
  "engine_version": "0.33.0+empty.kernvane.g0f80501a10b4",
  "backend_version_base": "0.33.0+kernvane.g0f80501a10b4.precompiled",
  "provider": "precompiled",
  "runtime": {
    "id": "metax3.10.1.3-torch2.13",
    "status": "validated",
    "torch": "2.13.0+metax3.10.1.3"
  }
}
```

| 计划字段 | 怎样使用 |
| --- | --- |
| `lock.engine.ref = v0.33.0` | 项目基于的 vLLM 版本 |
| `provider = precompiled` | 使用预编译算子方案，仍需构建并安装三个 wheel |
| `lock.build.python = 3.11 / 3.12` | 本次继续使用 3.12 |
| `runtime.torch = 2.13.0+metax3.10.1.3` | 安装 Torch 时必须保留 `+` 后的完整版本标识 |
| `runtime.status = validated` | 项目登记为已验证组合，仍需在目标容器逐项验证 |

`engine_pristine: false` 表示引擎源码相对上游基线做过项目内修改，这是 Kernvane 的正常状态。工作区是否有未提交修改看 `git status --short`。后面的兼容配置和模型适配目录都放在仓库外，避免改动 Kernvane 源码。

> 本次复现使用上游 main 的 `0f80501`，它包含 `Qwen4Renderer` / `--tokenizer-mode qwen4`（PR #80）以及 Qwen4 混合量化相关修复（PR #79）。更早的 `da11b22` 不含 `Qwen4Renderer`。复现时请记录自己的 `git rev-parse HEAD`。

### 1.3 确认权重需求

`Qwen4-35B-A3B` 名称里的 **A3B** 指每个 token 激活约 30 亿参数，不能按这个数字估算全部权重。本次集群共享目录里的公开 BF16 权重 `/mnt/moark-models/Qwen4-35B-A3B` 实测约 **113.6 GB**：

- MoE experts（BF16）约 **64.4 GB**；
- PLE/ngram embedding 约 **41.0 GB**（可通过 `--engram-config '{"cpu_offload":true}'` 放到 CPU）；
- 即使做 PLE offload，剩余权重仍约 **67.7 GiB**，超过 C550 的 64 GiB 显存，无法单卡放下。

因此单卡部署使用 INT8 量化权重。本教程使用 ModelScope 上的公开版本：

```text
https://www.modelscope.cn/models/Apsara-Stack/Qwen4-35B-A3B-INT8
```

它约 **79.3 GB**，带 `quantization_config`（`compressed-tensors`，`int-quantized`，W8A8）；配合 PLE CPU offload 后单卡权重约 35–40 GiB。权重在 Phase 4.4 下载。

如果计划启用 CPU KV Offload，顺便确认 `/dev/shm` 和主机内存：

```bash
df -h /dev/shm
free -h
```

本次 `/dev/shm` 为 16 GiB，CPU 内存 256 GiB。

<a id="phase-2"></a>

## Phase 2 · 创建 PyTorch 环境并验证 GPU

### 2.1 创建独立虚拟环境并安装沐曦版 PyTorch

镜像原有 Torch 2.10 不满足 Kernvane 计划要求的 Torch 2.13，因此新建独立 venv。

```bash
python -m venv /data/kernvane-env
source /data/kernvane-env/bin/activate
python -m pip install 'torch==2.13.0+metax3.10.1.3' \
  --index-url https://repos.metax-tech.com/r/maca-pypi/simple
cd /data/kernvane
python -m pip install -r requirements/build.txt \
  --extra-index-url https://repos.metax-tech.com/r/maca-pypi/simple
```

每条命令的作用：

- `python -m venv /data/kernvane-env`：在持久化目录 `/data` 创建隔离环境。
- `source /data/kernvane-env/bin/activate`：激活 venv；之后的 `python`/`pip` 指向这个环境，这是后续所有安装和构建的前提。
- `pip install 'torch==2.13.0+metax3.10.1.3'`：从沐曦 PyPI 安装项目锁定的运行时。不要省略 `+metax3.10.1.3`，也不要安装普通 NVIDIA CUDA 版 torch。
- `pip install -r requirements/build.txt`：安装项目声明的构建依赖，包括 CMake、ninja、wheel、packaging、`setuptools`、`setuptools-scm`、`setuptools-rust`、`build`、`jinja2`、`regex`、`protobuf` 等。这一步不能省略：Kernvane 构建使用 `--no-build-isolation`，`setup.py` 会直接导入 `setuptools_scm`，引擎构建还需要 `setuptools_rust`；缺少它们会在 Phase 4.1 报缺模块。文件中的 `torch==2.13.0+metax3.10.1.3` 已在上一步安装，会被跳过。

> **注意：这个 venv 没有使用 `--system-site-packages`。** 镜像里为 Torch 2.10 编译的 `mcoplib`、`flash_attn`、`triton` 等在新 venv 不可见，Phase 4.3 会安装与 Torch 2.13 匹配的版本。不要用普通 NVIDIA CUDA 版本覆盖这些包或 Torch。

### 2.2 让 GPU 真正完成一次矩阵乘法

`torch.cuda.synchronize()` 会等待计算完成，避免只看“提交了任务”就误判成功。

```bash
python - <<'PY'
import sys, torch
print("Python", sys.executable)
print("Torch", torch.__version__)
assert torch.cuda.is_available(), "当前环境看不到 GPU"
print("GPU", torch.cuda.get_device_name(0))
print("Capability", torch.cuda.get_device_capability(0))
print("Arch list", torch.cuda.get_arch_list())
a = torch.randn(1024, 1024, device="cuda")
b = a @ a
torch.cuda.synchronize()
print("Matmul OK", b.shape)
PY
```

预期输出（路径、版本以你的环境为准）：

```text
Python /data/kernvane-env/bin/python
Torch 2.13.0+metax3.10.1.3
GPU MetaX C550
Capability (8, 0)
Arch list ['sm_80']
Matmul OK torch.Size([1024, 1024])
```

记下 `Capability (8, 0)` 和 `Arch list ['sm_80']`。这是沐曦 Torch 兼容层返回的架构信息，Phase 3 会把它填给 `TORCH_CUDA_ARCH_LIST=8.0` 跳过自动探测。导入 torch 时出现 `Could not find flash_attn package installed` 警告是正常的，Phase 4.3 会补齐。

### 2.3 重新连接容器后恢复终端环境

如果 SSH 断开后重新连接同一容器，需要把 Phase 3 用到的构建环境也一起恢复，否则中途构建会找不到 `cmake_maca` 或工具链：

```bash
source /data/kernvane-env/bin/activate
export MACA_PATH=/opt/maca
export CUDA_HOME=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$CUDA_HOME
export CUDA_BIN_PATH=$CUDA_HOME
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
export PATH=/data/kernvane-cmake-fix/bin:$CUDA_HOME/bin:$CUDA_HOME/tools:/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.0
```

`LD_LIBRARY_PATH` 让 Python 和构建产物找到沐曦运行时库（例如 `libmpi.so.40`）；`CUDA_HOME`、`cmake_maca` 路径和 `TORCH_CUDA_ARCH_LIST` 是 Phase 3/4 构建所需的环境；非交互脚本不会自动执行 `~/.bashrc`，所以脚本中也要显式导出。

<a id="phase-3"></a>

## Phase 3 · 让 CMake 找到沐曦版 PyTorch 和工具链

### 3.1 为什么需要兼容层

Kernvane 构建时通过 `cmake_maca` 调用沐曦 SDK 的 CMake 兼容模块。直接构建会遇到的问题：

| 现象 | 原因 | 解决位置 |
| --- | --- | --- |
| 找不到 CUDA Toolkit、`CUDA_NVCC_EXECUTABLE`、`CUDA_INCLUDE_DIRS` | 默认模块路径没有沐曦 CUDA 兼容模块 | 把 `$MACA_PATH/tools/cu-bridge/cmake_module/maca` 放到搜索路径最前 |
| `CUDA_CUDART_LIBRARY-NOTFOUND` | 沐曦把 runtime 映射到 `libmcruntime.so` | 显式补 `CUDA_cudart_LIBRARY` |
| `CUDAToolkit_VERSION` 缺失 | Torch 自带 `FindCUDAToolkit.cmake` 会另做版本探测 | 指定兼容版本 `11.6.0`（当前环境临时做法） |
| `Unknown CMake command "cuda_select_nvcc_arch_flags"` | Torch 需要该函数但默认未加载 | 显式 `include` `FindCUDA/select_compute_arch.cmake` |
| `CUDA_DETECT_INSTALLED_GPUS` 的 `try_run` 失败 | 自动探测 GPU 架构不可用 | 设置 `TORCH_CUDA_ARCH_LIST=8.0` 跳过探测 |
| `CUDA_nvrtc_LIBRARY-NOTFOUND` | 本环境没有独立 `libnvrtc` | 按 SDK `link.json` 映射到 `libmcruntime.so` |
| `CUDA::cudart` target 不存在 | Torch CMake 目标需要该导入库 | 通过库变量和兼容模块补齐 |

为了不修改 Kernvane 源码，也不改动 `/opt/maca` 系统 SDK，在仓库外创建两个兼容文件：`maca.cmake` 和包装脚本 `cmake_maca`。

> 手动指定的 `11.6.0` 版本和库映射属于**当前环境的兼容性处理**，不是适用于所有 MACA 环境的官方方案。换容器、换 SDK 或换 Torch 后需要重新核对。

### 3.2 设置构建路径并确认工具存在

```bash
source /data/kernvane-env/bin/activate
export MACA_PATH=/opt/maca
export CUDA_HOME=$MACA_PATH/tools/cu-bridge
export CUDA_PATH=$CUDA_HOME
export CUDA_BIN_PATH=$CUDA_HOME
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
export PATH=/data/kernvane-cmake-fix/bin:$CUDA_HOME/bin:$CUDA_HOME/tools:$PATH
export TORCH_CUDA_ARCH_LIST=8.0
command -v cmake_maca
command -v nvcc
nvcc --version
cmake --version
```

`PATH` 把仓库外的 `cmake_maca` 包装脚本放到最前，这是 Phase 4 构建时使用兼容层的关键。本次 `nvcc` 位于 `/opt/maca/tools/cu-bridge/bin/nvcc`，输出 `mxcc version 1.0.0`。

确认 SDK 的库映射和文件存在：

```bash
grep -n 'set(CUDA_CUDART_LIBRARY ' "$CUDA_HOME/cmake_module/maca/FindCUDA.cmake"
ls -l "$MACA_PATH/lib/libmcruntime.so" "$CUDA_HOME/include/cuda_runtime.h" \
      "$CUDA_HOME/tools/link.json"
```

第一条应看到 SDK 把 `CUDA_CUDART_LIBRARY` 指向 `/opt/maca/lib/libmcruntime.so`。找不到独立的 `libcudart.so` 是正常的，不要创建系统软链接。

### 3.3 创建兼容 CMake 配置

下面的命令写入 `/data/kernvane-cmake-fix/maca.cmake`。正式构建时会通过 `CMAKE_PROJECT_vllm_extensions_INCLUDE` 自动加载它。

```bash
mkdir -p /data/kernvane-cmake-fix/bin
cat > /data/kernvane-cmake-fix/maca.cmake <<'EOF'
list(PREPEND CMAKE_MODULE_PATH
    "$ENV{MACA_PATH}/tools/cu-bridge/cmake_module/maca"
)

include("$ENV{MACA_PATH}/tools/cu-bridge/cmake_module/maca/FindCUDA/select_compute_arch.cmake")

set(CUDA_cudart_LIBRARY
    "$ENV{MACA_PATH}/lib/libmcruntime.so"
    CACHE FILEPATH "MACA CUDA Runtime" FORCE)

set(CUDA_nvrtc_LIBRARY
    "$ENV{MACA_PATH}/lib/libmcruntime.so"
    CACHE FILEPATH "MACA NVRTC" FORCE)

set(CUDA_cuda_driver_LIBRARY
    "$ENV{MACA_PATH}/tools/cu-bridge/lib/libcuda.so"
    CACHE FILEPATH "MACA CUDA Driver" FORCE)

message(STATUS "Kernvane MACA compatibility configuration v6 loaded")
EOF
```

各项作用：

- `list(PREPEND CMAKE_MODULE_PATH ...)`：优先搜索沐曦 SDK 的 `cmake_module/maca`，找到沐曦定制的 `FindCUDA.cmake`。
- `include(.../select_compute_arch.cmake)`：补上 Torch 需要的 `cuda_select_nvcc_arch_flags`。
- `CUDA_cudart_LIBRARY`：CUDA runtime 映射到 `/opt/maca/lib/libmcruntime.so`。
- `CUDA_nvrtc_LIBRARY`：无独立 NVRTC，按 `link.json` 映射指向 `libmcruntime.so`。
- `CUDA_cuda_driver_LIBRARY`：驱动库指向 cu-bridge 的 `libcuda.so`。

### 3.4 创建 `cmake_maca` 包装脚本

Kernvane 的 `setup.py` 会强制传入 `-DCMAKE_CUDA_COMPILER=...`，本环境需要让 `cmake_maca` 自己选择 `cucc`。包装脚本过滤该参数，并为非查询类 CMake 调用追加兼容变量和注入 `maca.cmake`。

```bash
cat > /data/kernvane-cmake-fix/bin/cmake_maca <<'EOF'
#!/bin/bash

REAL_CMAKE=/opt/maca/tools/cu-bridge/tools/cmake_maca

for arg in "$@"; do
    case "$arg" in
        --version|--build|--install|--help*|-E|-P)
            exec "$REAL_CMAKE" "$@"
            ;;
    esac
done

args=()

for arg in "$@"; do
    case "$arg" in
        -DCMAKE_CUDA_COMPILER=*)
            continue
            ;;
        *)
            args+=("$arg")
            ;;
    esac
done

exec "$REAL_CMAKE" "${args[@]}" \
    -DCMAKE_PROJECT_vllm_extensions_INCLUDE=/data/kernvane-cmake-fix/maca.cmake \
    -DCUDA_CUDART=/opt/maca/lib/libmcruntime.so \
    -DCMAKE_CUDA_COMPILER_TOOLKIT_VERSION=11.6.0 \
    -DCMAKE_CUDA_COMPILER_VERSION=11.6.0 \
    -DCUDAToolkit_VERSION=11.6.0 \
    -DTORCH_CUDA_ARCH_LIST=8.0
EOF
chmod +x /data/kernvane-cmake-fix/bin/cmake_maca
```

追加参数说明：

| 参数 | 作用 |
| --- | --- |
| `CMAKE_PROJECT_vllm_extensions_INCLUDE` | 在 `vllm_extensions` 工程解析开始时加载 `maca.cmake` |
| `CUDA_CUDART` | Torch 自带 `FindCUDAToolkit.cmake` 查询这个变量；SDK 设置的 `CUDA_CUDART_LIBRARY` 是另一个变量 |
| 三个 `11.6.0` | 绕过版本探测失败；实际 MACA 版本是 `3.9.0.31`，这里填兼容探测值 |
| `TORCH_CUDA_ARCH_LIST=8.0` | 来自 Phase 2 的兼容架构，跳过 `try_run` |

确认 `PATH` 中最先找到包装脚本：

```bash
which cmake_maca
```

预期输出：

```text
/data/kernvane-cmake-fix/bin/cmake_maca
```

<a id="phase-4"></a>

## Phase 4 · 构建 Kernvane、安装依赖与准备权重

### 4.1 构建三个 wheel

`kernvane.py build` 会把当前提交导出到临时目录构建，不会修改工作区。输出目录要在仓库外且为空的新目录；重建时换新目录避免旧 CMake 缓存干扰。

```bash
cd /data/kernvane

set -o pipefail
python tools/kernvane.py build \
    --output /data/kernvane-wheels-v7 \
    --jobs 2 2>&1 | tee /data/kernvane-build-v7.log
echo "Build exit code: $?"
```

- `set -o pipefail`：管道中构建失败时也能拿到非零退出码。
- `--output ...`：wheel 输出目录，必须在仓库外且未使用过。
- `--jobs 2`：限制并行编译任务数，降低内存压力。
- `tee`：同时输出并保存日志，便于定位第一条 `CMake Error` / `FAILED:`。

构建成功时退出码为 `0`，并看到：

```text
Successfully built vllm
Successfully built vllm_metax
Successfully built kernvane-kernels
```

检查产物：

```bash
ls -lh /data/kernvane-wheels-v7
cat /data/kernvane-wheels-v7/build.json
```

本次应生成：

```text
vllm-0.33.0+empty.kernvane.g0f80501a10b4-cp312-cp312-linux_x86_64.whl
vllm_metax-0.33.0+kernvane.g0f80501a10b4.precompiled.maca3.9.0.31.torch2.13.0-cp312-cp312-linux_x86_64.whl
kernvane_kernels-0.1.0+kernvane.g0f80501a10b4-py3-none-any.whl
build.json
```

`build.json` 记录 commit、provider、Torch 运行时、MACA 版本、架构和 SHA-256：

```json
{
  "checkout": "0f80501a10b4a6b3b0026a0b365552d56dc60ed9",
  "provider": "precompiled",
  "runtime": { "id": "metax3.10.1.3-torch2.13", "torch": "2.13.0+metax3.10.1.3" },
  "environment": { "maca": "3.9.0.31", "arch": "xcore1002", "jobs": 2 }
}
```

构建失败时先看日志里的第一条 `CMake Error` 或 `FAILED:`。如果报的是 Phase 3 处理过的工具链错误，确认 `which cmake_maca`、环境变量，并换一个新的空输出目录重试。

### 4.2 安装三个 wheel

```bash
source /data/kernvane-env/bin/activate
python -m pip install --no-index --no-deps /data/kernvane-wheels-v7/*.whl
```

`--no-index --no-deps` 表示只安装本地 wheel，不从网络解析依赖；运行时依赖在 4.3 单独处理。预期看到：

```text
Successfully installed kernvane-kernels-0.1.0+kernvane.g0f80501a10b4 \
  vllm-0.33.0+empty.kernvane.g0f80501a10b4 \
  vllm-metax-0.33.0+kernvane.g0f80501a10b4.precompiled.maca3.9.0.31.torch2.13.0
```

此时只有三个 Kernvane 包和 `torch`，`pip check` 会报大量缺失，这是下一步的工作。

### 4.3 安装运行时依赖

#### 4.3.1 安装 Torch 2.13 对应的沐曦私有 wheel

`requirements/maca_private.txt` 列出了 `validated` 运行时的私有包，来源是沐曦 PyPI。其中两项在当前索引上无法匹配：

- `deep_gemm==0.5.0+maca3.10.1.0`：索引没有该版本（只有 `1.0.0` 或 Torch 2.10/2.8/2.4 构建）。
- `deep_ep==1.0.0+metax3.9.0.11torch2.10`：只有 Torch 2.10 等构建，没有 Torch 2.13 版本。

先过滤这两行生成临时清单，再用 `--no-deps` 安装其余私有包；它们的 Python 依赖统一交给 4.3.2 的 `kernvane.py deps` 处理。

```bash
cd /data/kernvane
grep -vE '^(deep_gemm|deep_ep)==' requirements/maca_private.txt \
  > /data/kernvane-private-torch213.txt

python -m pip install --no-deps -r /data/kernvane-private-torch213.txt \
  --extra-index-url https://repos.metax-tech.com/r/maca-pypi/simple
```

> [!NOTE]
> 这里保留 pip 默认的 HTTPS 证书校验，不使用 `--trusted-host`。如果遇到证书错误，请先检查容器时间、代理或 CA 证书配置；不建议通过关闭证书校验来长期绕过问题。

这一步会下载数 GB 的算子 wheel（`flash_attn`、`triton`、`flashinfer`、`mamba_ssm` 等），网络慢时需要几分钟到十几分钟；`torch` 已满足会被跳过。完成后核对：

```bash
python -m pip list | grep -Ei "mcoplib|triton|flash|apex|mamba|mctlass|tile|maca"
```

本次版本节选：

```text
mcoplib              0.4.16+g5610668.maca3.10.0.27.torch2.13
triton               3.6.0+metax3.10.1.3torch2.13
flash_attn           2.6.3+metax3.10.1.3torch2.13
flash_attn_3         3.0.0+metax3.10.1.3torch2.13
flash_mla            1.0.1+metax3.10.1.3torch2.13
flashinfer           0.2.6+metax3.10.1.3torch2.13
mamba_ssm            2.2.4+metax3.10.1.3torch2.13
mctlassEx            0.1.1+metax3.10.1.3torch2.13
maca-tile            1.3.0+metax3.10.1.3torch2.13
tilelang             0.1.13+maca
apache-tvm-ffi       0.1.11+maca
```

> **MACA 版本提示。** 当前容器 SDK 是 `3.9.0.31`，Torch 是 `metax3.10.1.3`，索引上 Torch 2.13 的 `mcoplib` 是 `maca3.10.0.27` 构建。导入 `mcoplib` 会打印：
>
> ```text
> WARNING: Release maca version incompatibility, building env maca=3.10, building env maca=3.9.
> INFO: MACA minimum compatibility check passed: 3.9.0 >= 3.8.2.
> ```
>
> 最低兼容检查通过且 `mcoplib._C`、`mcoplib._moe_C` 可以导入，本次部署和第一条请求正常。如果出现算子或符号错误，先回来核对 SDK 与私有包版本。

#### 4.3.2 安装公共运行时依赖

`kernvane.py deps` 读取公共依赖清单，并用已安装私有包版本作为 constraints；使用 precompiled provider 时必须先能看到 `mcoplib`，所以顺序是先 4.3.1 再本步。

```bash
cd /data/kernvane
python tools/kernvane.py deps --provider precompiled
```

网络慢时可放后台并记录日志：

```bash
setsid nohup bash -c '
  source /data/kernvane-env/bin/activate
  cd /data/kernvane
  python tools/kernvane.py deps --provider precompiled
' > /data/kernvane-deps.log 2>&1 < /dev/null &
tail -f /data/kernvane-deps.log
```

它会安装 `transformers`（本次 5.20.2）、`tokenizers`、`fastapi`、`aiohttp`、`compressed-tensors`、`xgrammar`、`openai`、`pydantic`、`safetensors` 等。日志末尾应出现 `Successfully installed ...`。如果报告 `deep_ep`/`deep_gemm` 为 validation gaps，是 4.3.1 已说明的缺口。

#### 4.3.3 补齐几个小依赖

```bash
python -m pip install pybind11 msgpack ml-dtypes 'z3-solver>=4.13.0,<4.15.5'
```

- `pybind11`：`mcoplib` 的依赖。
- `msgpack`：`mooncake-transfer-engine` 的依赖。
- `ml-dtypes`、`z3-solver`：`tilelang` 的依赖，需满足版本约束。

#### 4.3.4 检查导入与依赖状态

```bash
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
export PATH=/opt/maca/mxgpu_llvm/bin:/opt/maca/ompi/bin:/opt/maca/ucx/bin:/opt/mxdriver/bin:$PATH
source /data/kernvane-env/bin/activate
```

逐个模块测试导入：

```bash
for m in torch triton mcoplib flash_attn flash_attn_3 flash_mla flashinfer \
         transformers compressed_tensors vllm_metax kernvane_kernels vllm; do
  echo ">>> $m"
  timeout 40 python -c "import $m; print('OK', getattr($m, '__version__', ''))" 2>&1 | tail -3
  echo "rc=$?"
done
```

所有模块都应输出 `OK` 且 `rc=0`。`mcoplib` 还会打印兼容性检查信息，确认输出 `MACA minimum compatibility check passed`。

```bash
python -m pip check
```

本次仍有以下已知告警：

```text
vllm-metax ... requires deep-ep, which is not installed.
vllm-metax ... requires deep-gemm, which is not installed.
lmcache ... requires aiofile, which is not installed.
... (lmcache 的其他可选依赖与版本上限冲突)
```

`deep_ep`、`deep_gemm` 当前沐曦索引没有 Torch 2.13 版本；`lmcache` 告警是可选连接器与版本上限。本次单卡部署和第一条请求均未受影响。如果导入时报 `libmpi.so.40: cannot open shared object file`，通常是当前 shell 没设置 `LD_LIBRARY_PATH`。

### 4.4 下载 Qwen4-35B-A3B INT8 权重

权重放在 `/data/models/Qwen4-35B-A3B-INT8`，总大小约 79 GB（33 个 safetensors 分片）。确保 `/data` 剩余空间足够。

下面的脚本与本次实际下载一致：从 ModelScope 文件 API 获取列表，用 `curl` 并发下载；已存在文件跳过，`.part` 断点续传，中断后重复执行即可继续。`REV` 用于指定并固定模型版本；当前 ModelScope API 的默认值为 `master`，若平台提供固定 tag 或 commit，请替换成对应值。

```bash
mkdir -p /data/models/Qwen4-35B-A3B-INT8
cat > /data/download_apsara.sh <<'EOS'
#!/bin/bash
set -u
DEST=/data/models/Qwen4-35B-A3B-INT8
REV="${REV:-master}"
BASE="https://www.modelscope.cn/models/Apsara-Stack/Qwen4-35B-A3B-INT8/resolve/${REV}"
LIST=/data/apsara_paths.txt
python3 - "$REV" <<'PY'
import json, sys, urllib.request
rev = sys.argv[1]
api = f'https://www.modelscope.cn/api/v1/models/Apsara-Stack/Qwen4-35B-A3B-INT8/repo/files?Revision={rev}&Recursive=true'
d = json.load(urllib.request.urlopen(api, timeout=60))['Data']['Files']
open('/data/apsara_paths.txt', 'w').write('\n'.join(f['Path'] for f in d if f.get('Type') == 'blob') + '\n')
PY
export DEST BASE
cat "$LIST" | xargs -P 6 -I{} bash -c '
  p="$1"; dest="$DEST/$p"
  if [ -s "$dest" ]; then echo "SKIP $p"; exit 0; fi
  mkdir -p "$(dirname "$dest")"
  echo "START $p"
  curl -sSL --retry 5 --retry-delay 5 -C - -o "$dest.part" "$BASE/$p" \
    && mv "$dest.part" "$dest" && echo "DONE $p $(stat -c%s "$dest")" || echo "FAIL $p"
' _ {}
echo "ALL_DONE"
EOS
chmod +x /data/download_apsara.sh
setsid nohup /data/download_apsara.sh > /data/download_apsara.log 2>&1 < /dev/null &
tail -f /data/download_apsara.log
```

如果出现 `FAIL ...`，等脚本结束后再执行一次 `/data/download_apsara.sh`，它会跳过已完成文件并继续未完成分片。下载完成后先校验索引文件哈希（本次核对版本），再检查分片完整性：

```bash
echo 'ae70b0c6e1dd860601a83bb75f2d6714d5c61dab981a79344c77ef5b4216ee85  /data/models/Qwen4-35B-A3B-INT8/model.safetensors.index.json' | sha256sum -c -
```

预期输出：

```text
/data/models/Qwen4-35B-A3B-INT8/model.safetensors.index.json: OK
```

> [!NOTE]
> 上面的哈希来自本次 ModelScope 模型文件列表。若后续模型维护者更新了仓库而 `master` 指向新版本，哈希校验会失败；这能提醒你重新核对权重和 `config.json` 适配，而不是在不知情时换了模型。如果平台提供固定 tag/commit，使用 `REV=<固定版本> /data/download_apsara.sh` 可以进一步固定下载版本。

再检查分片完整性：

```bash
python3 - <<'PY'
import json, os, struct
D='/data/models/Qwen4-35B-A3B-INT8'
idx=json.load(open(D+'/model.safetensors.index.json'))
wm=idx['weight_map']
files=sorted(set(wm.values()))
bad=[]
for f in files:
    p=os.path.join(D,f)
    with open(p,'rb') as fh:
        n=struct.unpack('<Q', fh.read(8))[0]
        h=json.loads(fh.read(n))
    missing=[k for k in wm if wm[k]==f and k not in h]
    if missing:
        bad.append((f, missing[:2]))
print('shards', len(files), 'bad', bad[:5], 'tensors', len(wm),
      'total_GB', round(idx['metadata']['total_size']/1e9, 3))
PY
ls /data/models/Qwen4-35B-A3B-INT8/*.part 2>/dev/null || echo "no partial files"
```

本次预期结果：

```text
shards 33 bad [] tensors 64617 total_GB 79.325
no partial files
```

### 4.5 让当前 Kernvane 识别这份权重（本地适配）

下载后的 `config.json` 使用公开 Qwen4 命名：

```text
architectures: ["Qwen4MoeForConditionalGeneration"]
model_type: "qwen4_moe"
text_config.model_type: "qwen4_moe_text"
```

当前环境 transformers 5.20.2 只注册了 `qwen4_exp` / `qwen4_exp_text` / `qwen4_exp_vision`，直接加载会报：

```text
Error parsing config for ...: The checkpoint you are trying to load has model type
`qwen4_moe` but Transformers does not recognize this architecture.
```

Kernvane 当前 Qwen4 路径注册的架构是 `Qwen4ExpForConditionalGeneration`。在不修改原始权重和原始目录的前提下，创建一个软链接适配目录，只改写 `config.json`：

```bash
SRC=/data/models/Qwen4-35B-A3B-INT8
DST=/data/models/Qwen4-35B-A3B-INT8-exp
rm -rf "$DST"
mkdir -p "$DST"
for f in "$SRC"/*; do
  b=$(basename "$f")
  if [[ "$b" == *.safetensors ]]; then
    ln -s "$f" "$DST/$b"
  elif [ -d "$f" ]; then
    cp -r "$f" "$DST/$b"
  elif [ "$b" != "config.json" ]; then
    cp "$f" "$DST/$b"
  fi
done
python3 - <<'PY'
import json
c = json.load(open('/data/models/Qwen4-35B-A3B-INT8/config.json'))
c['architectures'] = ['Qwen4ExpForConditionalGeneration']
c['model_type'] = 'qwen4_exp'
c['text_config']['model_type'] = 'qwen4_exp_text'
c['vision_config']['model_type'] = 'qwen4_exp_vision'
json.dump(c, open('/data/models/Qwen4-35B-A3B-INT8-exp/config.json', 'w'), indent=2)
PY
```

验证配置能被 Kernvane 识别，并且 tokenizer mode 自动选择 `qwen4`：

```bash
cd /data/kernvane
python - <<'PY'
from vllm.config import ModelConfig
mc = ModelConfig(
    model="/data/models/Qwen4-35B-A3B-INT8-exp",
    trust_remote_code=True,
    dtype="bfloat16",
    max_model_len=4480,
)
print("arch:", mc.architectures)
print("model_type:", mc.hf_config.model_type)
print("tokenizer_mode:", mc.tokenizer_mode)
print("quant:", mc.quantization)
PY
```

本次预期输出：

```text
arch: ['Qwen4ExpForConditionalGeneration']
model_type: qwen4_exp
tokenizer_mode: qwen4
quant: compressed-tensors
```

说明：这个 `model_type` 改写只是当前版本（transformers 5.20.2 + Kernvane `0f80501`）的兼容做法。以后 Kernvane 或 transformers 原生支持 `qwen4_moe` 后，应优先使用官方配置方式。

> [!WARNING]
> 后面的启动命令使用 `--trust-remote-code`。transformers/vLLM 会执行模型目录中的自定义 Python 代码（tokenizer/processor 等）；只对来源可信、并且已经核对文件列表和索引哈希的模型目录开启，不要把模型路径指向来源不明的目录。

<a id="phase-5"></a>

## Phase 5 · 启动单卡 Qwen4 服务

先启动资源占用较小、最容易验证的配置：长度 4480、单并发、不启用 CPU KV Offload 和 MTP。第一条请求验证通过后，再按 [How-to Guide 的完整基线章节](./how-to-qwen4-c550.md#full-baseline) 决定是否开启完整配置。

### 5.1 准备启动脚本

`kernvane.py serve` 自己的参数（`--model`、`--port` 等）放在 `--` 前，其余 vLLM 引擎参数放在 `--` 后。启动脚本还会显式导出库路径和运行环境。

```bash
cat > /data/start_qwen4.sh <<'EOS'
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
cd /data/kernvane
exec python tools/kernvane.py serve \
  --model /data/models/Qwen4-35B-A3B-INT8-exp \
  --port 18000 -- \
  --served-model-name qwen4-35b-a3b \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --dtype bfloat16 --kv-cache-dtype nvfp4 \
  --mamba-ssm-cache-dtype float16 --enable-mamba-cache-stochastic-rounding \
  --block-size 1120 --prefix-match-unit 16 --enable-prefix-caching \
  --max-model-len 4480 --max-num-batched-tokens 4480 --max-num-seqs 1 \
  --gpu-memory-utilization 0.85 --engram-config '{"cpu_offload":true}' \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
EOS
chmod +x /data/start_qwen4.sh
```

主要参数：

| 参数 | 作用 |
| --- | --- |
| `--served-model-name qwen4-35b-a3b` | API 请求里使用的模型名 |
| `--tensor-parallel-size 1` | 单卡部署，不做张量并行 |
| `--trust-remote-code` | 加载模型目录中的 Qwen4 tokenizer/处理代码；只对可信模型目录使用 |
| `--dtype bfloat16` | 计算精度；INT8 权重由 `quantization_config` 控制，不是把普通权重转成 INT8 |
| `--kv-cache-dtype nvfp4` | C550 上的 KV cache 量化格式，减少显存占用 |
| `--mamba-ssm-cache-dtype float16` + `--enable-mamba-cache-stochastic-rounding` | Qwen4 混合 GDN/Mamba 缓存与随机舍入设置 |
| `--block-size 1120`、`--prefix-match-unit 16`、`--enable-prefix-caching` | KV block 与前缀缓存对齐设置 |
| `--max-model-len 4480`、`--max-num-batched-tokens 4480`、`--max-num-seqs 1` | 先限制上下文、批处理和并发，降低显存与验证难度 |
| `--gpu-memory-utilization 0.85` | 允许 vLLM 使用的 GPU 显存比例 |
| `--engram-config '{"cpu_offload":true}'` | 把 PLE/ngram embedding 放到 CPU，避免单卡权重放不下 |
| `--tool-call-parser qwen3_coder --reasoning-parser qwen3` | 解析 Qwen 系列工具调用和思考字段 |
| `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` | 只对 decode 启用 CUDA Graph |

### 5.2 启动并观察日志

```bash
setsid nohup /data/start_qwen4.sh > /data/qwen4-serve.log 2>&1 < /dev/null &
echo "serve pid=$!"
tail -f /data/qwen4-serve.log
```

启动过程的关键里程碑（路径、时间以实际环境为准）：

```text
Version info: mcoplib_Version = '0.4.16' ...
INFO: Torch version compatibility check passed ...
Resolved architecture: Qwen4ExpForConditionalGeneration
Defaulting to tokenizer_mode='qwen4' for Qwen4ExpForConditionalGeneration
Using max model len 4480
...
Loading safetensors checkpoint shards: 100% Completed | 33/33
Model loading took 35.41 GiB memory and 167.1 seconds
Available KV cache memory: 16.24 GiB
GPU KV cache size: 601,027 tokens
...
INFO:     Application startup complete.
```

首次运行可能较慢：

- 加载 33 个分片（本次约 167 秒）；
- 运行时可能首次用 `mxcc` 编译 C550 扩展（`c550_qwen4_ops`、`c550_gdn_prefill_ops` 等），缓存位于 `/tmp/kernvane_c550_ext`；
- CUDA Graph capture 需要几十秒到几分钟。

首次总耗时可能超过 10 分钟，不要因为日志一段时间没有新输出就误判卡死；可以查看 `ps` 中 `EngineCore` 的 CPU 占用和 `mx-smi` 显存变化确认仍在工作。

### 5.3 检查服务和模型名

```bash
curl -sS -m 10 -w '\nhttp=%{http_code}\n' http://127.0.0.1:18000/health
curl -sS -m 10 http://127.0.0.1:18000/v1/models
```

预期：

```text
http=200
{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model",...}]}
```

`/v1/models` 返回的 `id` 就是后面请求中要填的 `model` 名称。

<a id="phase-6"></a>

## Phase 6 · 发送第一条推理请求并验证回答

以下操作在 Phase 5 的简化配置上完成并已验证成功。

### 6.1 用 curl 调用 `/v1/chat/completions`

把请求 JSON 写到临时文件，避免 shell 引号转义出错；`curl` 将服务返回的 JSON 保存到 `/tmp/first_resp.json`，并输出 HTTP 状态码和耗时。

```bash
cat > /tmp/first_req.json <<'EOF'
{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"你好，请用一句话介绍你自己。"}],"max_tokens":128,"temperature":0}
EOF

curl -sS -m 180 -H 'Content-Type: application/json' \
  -d @/tmp/first_req.json \
  http://127.0.0.1:18000/v1/chat/completions \
  -o /tmp/first_resp.json -w "http=%{http_code} time=%{time_total}s\n"
```

| 字段 | 含义 |
| --- | --- |
| `model` | 必须与服务 `/v1/models` 中的 `id` 一致：`qwen4-35b-a3b` |
| `messages` | OpenAI 风格对话消息数组 |
| `max_tokens` | 最多生成的 token 数 |
| `temperature` | 采样温度；设为 0 方便复现 |

本次返回是 HTTP 200，耗时约 1.67 秒（首次请求耗时不是基准性能数据）：

```text
http=200 time=1.673476s
```

### 6.2 读取模型回答

响应是 JSON，回答位于 `choices[0].message.content`。用 Python 只打印关键字段：

```bash
python3 - <<'PY'
import json
d = json.load(open('/tmp/first_resp.json'))
msg = d['choices'][0]['message']
print('content:', msg.get('content'))
print('reasoning:', msg.get('reasoning'))
print('usage:', d.get('usage'))
print('finish_reason:', d['choices'][0].get('finish_reason'))
PY
```

本次模型返回的内容示例：

```text
content:  你好！我是千问，由阿里巴巴集团自主研发的大语言模型，可以陪你聊天、解答问题、协助创作和分析各种任务。有什么我可以帮你的吗？
```

响应中还能看到：

| 字段 | 本次含义 |
| --- | --- |
| `choices[0].message.content` | 模型最终回答文本 |
| `choices[0].message.reasoning` | 模型思考内容（本次 `reasoning_tokens` 为 66） |
| `usage.prompt_tokens` | 输入 prompt token 数（本次 29） |
| `usage.completion_tokens` | 输出 token 总数（本次 101） |
| `finish_reason` | 结束原因，本次为 `stop` |

看到非空 `content` 且 `finish_reason` 为 `stop`，说明从环境、构建、依赖、权重到 API 服务的整个链路已经跑通。

### 6.3 使用 OpenAI 客户端（可选）

<a id="python-client"></a>

第一条请求用 `curl` 验证最直观，因为能直接看到 HTTP 状态码和原始 JSON。应用代码里也可以使用 OpenAI 兼容客户端访问同一个服务（本服务默认不校验 key，`api_key` 填占位字符串即可）：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18000/v1",
    api_key="EMPTY",
)

response = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "你好，请用一句话介绍你自己。"}],
    max_tokens=128,
    temperature=0,
)

print(response.choices[0].message.content)
```

> [!TIP]
> 使用云端 GPU 时，请在同一个容器内运行上面的 Python 示例。如果希望从本地电脑访问服务，可以使用 SSH 端口转发。

<a id="faq"></a>

## 常见问题

完成上面的首次请求后，如果遇到问题，可以按下表定位：

| 问题 | 去哪里看 |
| --- | --- |
| 模型报 `qwen4_moe` 不被 transformers 识别 | [如何适配模型配置](./how-to-qwen4-c550.md#config-adapt) |
| 启用 CPU KV Offload 报 `requires the native NixlConnector` | [如何启用完整基线配置](./how-to-qwen4-c550.md#full-baseline) |
| `libmpi.so.40` 找不到、CMake 报错、启动很久没日志 | [如何排查常见启动错误](./how-to-qwen4-c550.md#troubleshooting) |
| 需要停止、重启、清理 `/dev/shm` 或升级 Kernvane | [如何停止、重启和升级服务](./how-to-qwen4-c550.md#lifecycle) |
| 为什么需要专用 C550 kernel、CPU KV Offload 难在哪里 | [Kernvane 的主要创新与突破难点](./explanation-kernvane.md#innovation) |

<a id="acceptance"></a>

## 验收清单

| 检查项 | 验收标准 | 本次状态 |
| --- | --- | --- |
| GPU 与基础环境 | `mx-smi` 能看到 C550，GPU 可用 | 已验证 |
| PyTorch 环境 | venv 内 Torch 为 `2.13.0+metax3.10.1.3`，矩阵乘法通过 | 已验证 |
| CMake 兼容层 | `which cmake_maca` 指向 `/data/kernvane-cmake-fix/bin/cmake_maca` | 已验证 |
| 构建产物 | 三个 wheel 和 `build.json` 生成，退出码为 0 | 已验证 |
| 运行时依赖 | 核心包导入 OK；`pip check` 只剩已知可选告警 | 已验证 |
| 权重 | 33 个分片完整性检查通过；配置适配后可被 `ModelConfig` 识别 | 已验证 |
| 服务启动 | `/health` 返回 200，`/v1/models` 列出 `qwen4-35b-a3b` | 已验证 |
| 第一条请求 | `/v1/chat/completions` 返回 200，非空 `content`，`finish_reason=stop` | 已验证 |
| 完整 Issue #72 基线 | 按 How-to 配置启动，健康检查通过 | 仅验证启动/健康检查，未复测性能 |
| 性能数据 | 489K Prefill、C=32 吞吐、CPU Offload 等 | 未在本文环境复测；引用 Issue #72 仅作参考基线 |

## 下一步

- 需要启用 CPU KV Offload、MTP、完整 `#72` 配置或处理启动报错：看 [How-to Guide](./how-to-qwen4-c550.md)。
- 想理解 Kernvane 的架构、主要创新和工程难点：看 [Explanation](./explanation-kernvane.md)。
- 返回文档入口：[总览](./README.md)。
