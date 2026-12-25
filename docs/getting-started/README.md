# 开始使用 Kernvane

**在一张沐曦 C550 上，部署你的第一个 Qwen4 推理服务。**

![GPU](https://img.shields.io/badge/GPU-MetaX%20C550%2064%20GiB-6B9BE8)
![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20INT8-9475D8)
![Status](https://img.shields.io/badge/Status-Verified%20to%20first%20response-45A88B)

Kernvane 是基于 vLLM、面向沐曦 GPU 优化的大模型推理项目。通过硬件适配、算子优化与显存管理，让开发者能够在有限的硬件资源下部署和运行大模型。

本教程以 **Qwen4-35B-A3B INT8** 为例，带你完成从源码构建到第一次模型对话的全过程。

**[开始部署 →](./tutorial-qwen4-c550.md)**　·　[配置与排错](./how-to-qwen4-c550.md)　·　[技术原理](./explanation-kernvane.md)

<a id="about"></a>

## 认识 Kernvane

Kernvane 将 vLLM 推理引擎、MetaX 后端与 GPU 算子集成在统一的版本体系中：

| 特性 | 说明 |
| --- | --- |
| 面向 MetaX GPU 的硬件适配 | 覆盖 MACA/CMake 工具链、私有算子包，以及 C550 上的关键 Prefill/Decode kernel（内置 512K 无损长文本 QSA + GDN Prefill 内核与官方 `qwen4_moe` 原生支持） |
| 面向有限显存的内存优化 | 支持 INT8 权重、PLE CPU offload、KV cache 量化，以及原生锁页 Native CPU KV Offload（详见 [How-to](./how-to-qwen4-c550.md#full-baseline)） |
| 版本锁定与可复现构建 | `plan` / `build` / `deps` 将引擎、后端、kernel 与运行时版本绑定，`build.json` 记录 commit、环境和校验信息 |

架构概览（概念示意）：

```mermaid
flowchart TD
    A["Application · OpenAI API"] --> B["vLLM Inference Engine"]
    B --> C["MetaX Backend"]
    C --> D["Optimized GPU Kernels"]
    C --> E["Memory Management"]
    D --> F["MACA Software Stack"]
    E --> F
    F --> G["MetaX C550"]

    style A fill:#EAF2FF,stroke:#739CE6,color:#183B70
    style B fill:#EAF2FF,stroke:#739CE6,color:#183B70
    style C fill:#F0EBFF,stroke:#9475D8,color:#483080
    style D fill:#F0EBFF,stroke:#9475D8,color:#483080
    style E fill:#F0EBFF,stroke:#9475D8,color:#483080
    style F fill:#E3F5EF,stroke:#45A88B,color:#155D47
    style G fill:#E3F5EF,stroke:#45A88B,color:#155D47
```

进一步了解 [Kernvane 架构与优化原理](./explanation-kernvane.md)。

## 完成教程后你将获得

完成教程后，你将在 GPU 所在的 Linux 环境中启动一个兼容 OpenAI API 的推理服务：地址 `http://127.0.0.1:18000`，模型名 `qwen4-35b-a3b`。

Tutorial 中使用 `curl` 请求 `/v1/chat/completions`，本次实际得到的回答是：

```text
你好！我是千问，由阿里巴巴集团自主研发的大语言模型，可以陪你聊天、解答问题、协助创作和分析各种任务。有什么我可以帮你的吗？
```

响应还会包含 `reasoning`（思考内容）和 `usage`（token 统计）。Python 客户端示例见 [Tutorial 6.3](./tutorial-qwen4-c550.md#python-client)。

> [!TIP]
> 使用云端 GPU 时，请在同一容器内运行教程示例。如果希望从本地电脑访问服务，可以使用 SSH 端口转发。

## 开始之前

| 资源 | 本教程验证配置 |
| --- | --- |
| GPU | 1 × MetaX C550 |
| GPU 显存 | 64 GiB HBM |
| 主机内存 | 256 GiB RAM |
| 共享内存 | 16 GiB `/dev/shm` |
| 可用磁盘 | 建议 ≥ 100 GB（`/data`） |
| 模型权重 | Qwen4-35B-A3B INT8，约 79.3 GB |
| 操作系统 | Linux / Bash |
| 网络 | ModelScope、沐曦 PyPI、PyPI 镜像 |
| 基础知识 | Python 虚拟环境、基础终端操作 |

本表列出实际验证环境，最低硬件配置尚未单独测试。

> [!TIP]
> 如果你已经拥有可用的 C550 容器和连接方式（Web 终端、SSH、VS Code Remote 等），可以跳过 Phase 0，直接从设备检查开始。

<details>
<summary>查看验证环境与生产推荐环境</summary>

| 项目 | 模力方舟云镜像环境 | 生产推荐环境（Issue #72） |
| --- | --- | --- |
| 镜像 Python | 3.12.11（原镜像 Torch 为 2.10 系列） | 3.12 |
| MACA SDK | 3.9.0.31（需配置 Phase 3 CMake 兼容层） | `3.10.3.x` |
| venv PyTorch | `2.13.0+metax3.10.1.3` | `2.13.0+metax3.10.3.3` |
| Kernvane 分支 | `main` | `main` |
| 模型 | `Apsara-Stack/Qwen4-35B-A3B-INT8`（ModelScope，33 个 safetensors 分片，约 79.3 GB） | 同左 |
| Kernel provider | `precompiled` | `precompiled` / `source` |

</details>

> [!IMPORTANT]
> 本教程使用 INT8 权重。公开的完整 BF16 权重约 113.6 GB（仅 MoE experts 就约 64.4 GB），无法直接放进单卡 64 GiB 显存，不能沿用本配置。

**环境隔离提醒**：请勿直接覆盖镜像中已有的 MACA SDK 和 PyTorch 环境。本教程使用独立 venv 和仓库外的兼容配置；修改依赖或 SDK 前先确认可以回滚。

## 开始部署

按下面的顺序从 Phase 0 开始。需要启用完整基线配置或排查报错时，查 [配置与故障排查](./how-to-qwen4-c550.md)。

| 阶段 | 你将完成 | 验收标志 |
| --- | --- | --- |
| [Phase 0 · 准备容器](./tutorial-qwen4-c550.md#phase-0) | 选择 C550 与镜像，连接容器（已有容器可跳过） | `mx-smi` 显示 `MetaX C550 / Available` |
| [Phase 1 · 设备与源码](./tutorial-qwen4-c550.md#phase-1) | 检查 GPU、源码和构建计划，确认权重需求 | `plan` 输出 runtime 与 commit |
| [Phase 2 · 运行时配置](./tutorial-qwen4-c550.md#phase-2) | 创建 venv，安装指定 PyTorch 和构建依赖，验证 GPU | 输出 `Matmul OK` |
| [Phase 3 · 编译环境（旧镜像可选）](./tutorial-qwen4-c550.md#phase-3) | 仅在旧版 MACA 3.9 镜像 CMake 探测失败时配置 `maca.cmake` 与 `cmake_maca` | `which cmake_maca` 指向可用包装脚本或系统 SDK |
| [Phase 4 · 构建与权重](./tutorial-qwen4-c550.md#phase-4) | 构建三个 wheel、安装依赖、下载并校验官方 INT8 权重 | 成功生成三个 wheel 和 `build.json`，安装后 `ModelConfig` 原生识别 `Qwen4MoeForConditionalGeneration` |
| [Phase 5 · 启动服务](./tutorial-qwen4-c550.md#phase-5) | 加载 Qwen4 并启动 API 服务 | `/health` 返回 `HTTP 200` |
| [Phase 6 · 第一次推理](./tutorial-qwen4-c550.md#phase-6) | 发送 Chat Completion 请求并读取回答 | 收到非空 `content`，`finish_reason=stop` |
