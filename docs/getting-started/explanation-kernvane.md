# Explanation · Kernvane 的技术创新与工程难点

本页解释 Kernvane 为什么存在、整体结构是什么、在 MetaX C550 上优化了哪些关键路径，以及这些工作为什么困难。它不提供操作步骤；动手部署请看 [Tutorial](./tutorial-qwen4-c550.md)，处理具体问题请看 [How-to Guide](./how-to-qwen4-c550.md)，文档入口见 [总览](./README.md)。

## 总览与目录

| 章节 | 回答的问题 |
| --- | --- |
| [Kernvane 是什么、为什么存在](#why) | 它和普通 vLLM / vLLM-metax 有什么区别？要解决什么问题？ |
| [整体架构与版本组织](#architecture) | 三个包、`precompiled` / `source` provider 和 `plan`/`build` 如何配合？ |
| [主要创新与突破技术难点](#innovation) | C550 算子和 Qwen4 适配做了哪些关键工作？ |
| [为什么这些工作在 C550 上很难](#difficulty) | 硬件、软件栈和模型结构分别带来了什么挑战？ |
| [关键术语速查](#terms) | Prefill、KV cache、QSA、GDN、PLE、MTP 等术语是什么？ |
| [资料依据与边界](#boundary) | 本文哪些内容来自项目文档，哪些是本次环境实测？ |

<a id="why"></a>

## Kernvane 是什么、为什么存在

在大模型推理中，请求分为两个阶段：

- **Prefill**：一次性处理输入 prompt，计算所有输入 token 的表示并建立 KV cache。长文档、长上下文会显著增加这一阶段的工作量，用户感受到的是首 token 延迟（TTFT）。
- **Decode**：逐 token 自回归生成后续输出，反复读取模型权重和 KV cache。它决定后续 token 的生成速度（TPOT）以及并发请求下的总吞吐。

Kernvane 的目标是在沐曦（MetaX）GPU（尤其是 C550）上把这两个阶段都优化好，并且让优化结果可构建、可测量、可复现。它把三部分放在同一个仓库、同一套提交里：

1. 负责调度和提供 OpenAI 兼容 API 的 vLLM 引擎（`engine/`）；
2. 对接沐曦 MACA 平台的 `vllm_metax` 后端和模型实现；
3. 独立的 C550 算子包 `kernvane_kernels`。

这并不是简单地把上游 vLLM 装到沐曦卡上。上游 vLLM 默认面向 NVIDIA CUDA 生态，模型实现、编译脚本和算子假设都依赖 CUDA 工具链；沐曦的 MACA 平台虽然在接口上提供 CUDA 兼容层，但驱动、运行时库、编译器和性能关键 kernel 都有自身特点。Kernvane 要做的是：

- 锁定可验证的 vLLM、Torch、MACA SDK 组合；
- 让构建流程适配沐曦工具链；
- 为 C550 编写或替换真正影响 Prefill/Decode 的关键算子；
- 让 Qwen4 这类新架构能在单卡 64 GiB 显存下运行，并在长上下文和并发场景下保持可用性能。

<a id="architecture"></a>

## 整体架构与版本组织

### 三个包，同一个提交

| 包 | 作用 | 为什么必须版本一致 |
| --- | --- | --- |
| `vllm` | 引擎、调度器、API server、渲染器/分词器 | 引擎行为决定 KV cache 管理、图捕获、投机解码接口 |
| `vllm_metax` | MetaX 平台适配、Qwen4 等模型实现、C550 算子调用 | 模型实现必须匹配引擎接口和算子版本 |
| `kernvane_kernels` | 可独立安装的 C550 算子库 | 方便复用和测试，但仍按同一 commit 一起构建 |

`tools/kernvane.py` 提供几个关键子命令：

- `plan`：读取 `kernvane.lock.json`，显示当前提交对应的引擎版本、后端版本、kernel 版本，以及选中的运行时（例如 `metax3.10.1.3-torch2.13`，状态 `validated`）和 provider。
- `build`：把当前提交导出到临时目录，构建三个 wheel 并生成 `build.json`（包含 commit、provider、Torch 运行时、MACA 版本、架构和各 wheel 的 SHA-256）。
- `deps`：根据 `requirements/` 安装公共运行时依赖，并用当前环境里已安装的私有包版本做 constraints。
- `serve`：统一启动入口，负责检查已安装包是否与当前 checkout 匹配，再把引擎参数传给 vLLM；还支持 `--dry-run`、`--profile`、CPU KV Offload 等启动管理。

### `precompiled` 与 `source` provider

- **`precompiled`（默认，本次部署使用）**：使用项目整理好的预编译算子包/路径，仍需要构建并安装 Kernvane 自己的三个 wheel，但不必在目标机器上从源码重编全部 C++/CUDA 风格算子。
- **`source`**：在目标机器上编译后端源码 kernel，适合修改了 native kernel 的开发者；要求 `plan`、`build`、`serve` 都带 `--provider source`，不能和 `precompiled` 混用。

`kernvane.lock.json` 记录引擎和后端对应的上游 commit，以及可用运行时。`build.json` 记录构建时的实际环境，是排查“装错 wheel / 选错运行时”的关键证据。

### 模型和算子分层

- `engine/vllm`：上游引擎源码，加上 Kernvane 需要的补丁（例如 Qwen4Renderer、CPU KV Offload 管理、UVA 缓冲等）。
- `vllm_metax`：平台层和模型层。`models/qwen4_exp/` 针对 Qwen4 的 QSA/GDN/PLE/MTP 结构实现；`ops/`、`patch/` 包含 C550 专用算子与优化开关。
- `packages/kernvane-kernels/`：按 DeepGEMM/FlashInfer 风格组织的独立算子库，具有自己的运行时、JIT/预编译加载器、安全契约和 shape 路由策略，尽量不依赖 vLLM，方便 SGLang、独立 PyTorch 脚本和其他下游复用。

<a id="innovation"></a>

## 主要创新与突破技术难点

下面这些内容主要依据仓库 `docs/developing/` 中的项目文档和 [Issue #72](https://github.com/ccf-ai-infra/kernvane/issues/72)。它们是项目/团队记录的设计与优化结果；本次教程环境只实测了部署到第一条请求的链路，没有重新验证全部性能数字。

### 1. 面向 C550 的 native kernel 组合与严格 fallback

沐曦 C550（`xcore1000`、wave64、约 104 APs、64 GiB HBM）上，很多通用算子并不能自动跑到硬件 roofline。Kernvane 的思路不是盲目重写所有算子，而是按“硬件 roofline + 实测收益 + 安全边界”筛选出一组真正值得的 native kernel，并为每个算子设置严格的 shape/类型 guard；不满足条件时回退到供应商库（如 `mcblas`、`mctlassEx`）或 Triton 路径。

项目文档中记录的典型优化包括：

- **W8A8 MoE 小批量 `sdot4` 零填充路径**：在 Decode 和极小批量（例如 `M <= 8`）下，`mctlassEx` 按 `BM=16` 对齐会产生大量零填充浪费；Kernvane 用专用路径避免无效计算，并在 `M >= 16` 时回退，文档记录在 `M=1/4/8` 上有数倍收益。
- **`FusedRMSNormGated` 的 HalfWave32 + Triton 混合路径**：在不同行数下选择 `mxcc` 或 Triton，减少 RMSNorm 与门控激活多次 kernel launch 的开销。
- **KDA/GDN 等线性注意力 Decode 路径**：针对 wave64 和小规模状态更新编写专用 recurrent decode kernel，并只在收益明确的并发区间启用。
- **稀疏 MLA/Indexer、Fused MoE Align+Sort、Wave64 RMSNorm/SwiGLU+INT8/Router MMA、mHC Decode** 等 Decode 优化；通过 shape guard 保证不触发错误路径。
- **Block-skipping Masked MHA**：在 Prefill 阶段跳过稀疏注意力中的空块，减少无效计算，并通过上下文长度上限控制回退。
- **Prefill 组合算子**：把 KDA KKT、`solve_tril`、mHC、MoE Sum 等组合优化，在长上下文 Prefill 中降低 kernel 开销。
- **Qwen4 无损长文本 QSA + GDN Prefill 内核栈（PR #83）**：面向 C550 编写 MCTlass FP16 `u16` 评分 + `tmax16` 两阶段剪枝精确 Top-K（带确定性最小列下标 tie-break）、128-bit 向量化索引展开、Head-Major NVFP4 预转置重排与 2-row/4-row 稀疏 MMA，以及 GDN `F2 v4` / Wave64 `chunk_delta_h` 与 `chunk_fwd_o`；在严格无损（`VLLM_METAX_QSA_INDEX_SHARE=0`、`VLLM_METAX_QSA_PREFILL_BLOCK_SHARE=0`）前提下，将单卡 512K（524,256 tokens）代码语料冷 Prefill 从 `39.657 s` 降至 **`32.765 s`（`16,065 tok/s`，`1.211×`）**，全套 11 个公开开关均已注册在 `vllm_metax/envs.py` 并默认开启。
- **多模型低比特 KV Cache 家族与状态自动调优（PR #88 / #90 / #91）**：新增 C550 原生 `MX-MLA-288/320 INT4`、`MX-GQA-K8V4` 分页 KV 内核与统一 `--kv-policy` L1/L2/L3 状态自动调优框架。

更重要的是，项目文档还记录了**负向证明（negative proofs）**：例如手写 P2P AllReduce、手写 `mxcc` MMA 替代 `mcblas`/`mctlassEx`、在 `M >= 32` 重写 W8A8 MoE 等方向实测更慢或不安全，因此明确不再重试。这种“实测后记录为什么不做”对后来开发者非常有价值。

### 2. 面向 Qwen4 混合架构的模型适配与缓存管理

Qwen4-35B-A3B 不是标准 Transformer，它混合了多种结构，给推理实现带来一系列联动难点：

- **线性注意力（GDN/Mamba 类）与全注意力（QSA 稀疏注意力/indexer）混合**：不同层需要不同的状态缓存；KV cache 不再只是一种 paged KV，而是混合管理。
- **QSA 稀疏注意力/Indexer**：需要预计算/选择索引，维护压缩的 QSA key 行、环形缓冲区、paged block 布局和对齐规则；与传统 dense attention 的 KV cache 形状和访问方式不同。
- **PLE/ngram embedding（Engram）**：模型包含约 41 GB 的 PLE/ngram 表；Kernvane 支持 `--engram-config '{"cpu_offload":true}'`，把这类嵌入放到主机内存并通过 UVA 访问，否则单卡 64 GiB 显存放不下完整模型。
- **Hyper-connection、MTP（Multi-Token Prediction）**：Qwen4 带 MTP draft 层，用于投机解码（`method: mtp`，`num_speculative_tokens` 等）；MTP 会引入额外的 draft cache/状态和 batch-size 相关的接收长度权衡，项目使用 `Adaptive-K` 等策略在不同并发下调整投机深度。
- **混合量化与官方权重兼容**：Qwen4 checkpoint 可能是 W8A8 INT8，同时 QKV/indexer 与 MTP 子模块量化策略不完全相同；项目修复了混合 QKV/indexer 量化检测问题（PR #79），并在 **PR #85** 中原生注册了官方 `Qwen4MoeForConditionalGeneration` / `qwen4_moe` 架构与 W8A8 MTP 权重映射，实现公开权重零改动加载。
- **前缀缓存与混合状态**：prefix caching 需要和 GDN/Mamba 状态、QSA 压缩状态、MTP scratch 对齐，不能简单按普通 attention KV 处理；block size 还要满足 QSA/Mamba page 对齐（例如本次跑出的对齐后 attention block 为 2240）。

这些结构决定了 Qwen4 不能只靠“套个通用模型实现”跑好；缓存几何、量化分支、MTP、offload 和 tokenizer 都需要一起适配。

### 3. Qwen4 Native Tokenizer / Renderer 快路径

Qwen4 的对话编码协议由模型目录中的 `Qwen4Tokenizer` / `Qwen4Renderer` 负责。如果仍然走通用的 Python/Jinja 模板渲染或慢速分词，超长输入的预处理时间会非常明显。Kernvane 移植了上游 `vllm#71659` 的 `Qwen4Renderer`（PR #80）并加入 `--tokenizer-mode qwen4` 和 `tiktoken` 直通快路径：

- 自动为 `Qwen4MoeForConditionalGeneration` / `Qwen4ExpForConditionalGeneration` 选择 `qwen4` tokenizer mode；
- 对简单文本 encode 走原生 fast path，复杂参数安全回退；
- 对工具调用结果按工具调用顺序重排，保持与原生编码器一致的 token 序列。

Issue #72 记录该快路径把 489K 原始文本冷 Prefill 的 TTFT 从约 30.06 s 降到 28.99 s，其中 418K 分词耗时从约 1.31 s 降到 0.090 s。这是“模型外的预处理也会影响 TTFT”的典型例子。

### 4. Native CPU KV Offload 与锁页 DMA

单卡 64 GiB 下，Qwen4 INT8 权重加激活后能给 KV cache 的 HBM 空间有限；长上下文/多轮对话需要更多缓存容量。Kernvane 支持 vLLM 原生 `OffloadingConnector`（PR #68）：

- 在 MetaX 环境下，上游 host register 查找 `libcudart.so` 的路径不存在；项目增加 `libmcruntime.so` 的 `mcHostRegister` / `mcHostUnregister` fallback，把 CPU offload 区域注册为锁页内存，避免退化成可页化内存导致 DMA 变慢。
- 使用 `/dev/shm/vllm_offload_*.mmap` 存放 offload 区域，并在映射完成后及时 `unlink`、注册退出清理，避免多 GB 文件残留。
- 对 Qwen4 本地 `OffloadingConnector`（`CPUOffloadingSpec`）放行（PR #107），使其可以与 QSA/GDN/PLE 的混合缓存一起开箱工作，同时仍拦截非本地或自定义 connector。

Issue #72 报告该机制下 75K 上下文从 CPU 回载只需 0.35 s（冷启 4.52 s 的 12.9 倍），并给出 CPU→GPU 44.04 GB/s、GPU→CPU 50.19 GB/s 的实测 DMA 吞吐（参考基线，本次未复测）。

### 5. 构建与依赖矩阵工程化

在沐曦环境里复现一个 vLLM 栈，难点不只在算子：

- **MACA SDK 与 cu-bridge**：CMake 默认按 NVIDIA CUDA Toolkit 查找工具、版本和库；沐曦用 `cmake_maca`、compatible CMake 模块和 `libmcruntime.so` 映射，需要正确处理 `CUDA_CUDART_LIBRARY`、`CUDAToolkit_VERSION`、`cuda_select_nvcc_arch_flags`、`CUDA::cudart` 等变量和目标。
- **私有 wheel 矩阵**：`mcoplib`、`triton`、`flash_attn`、`flashinfer`、`mamba_ssm` 等包有 `+metax...torch2.13` 之类版本标识，必须与 Torch、MACA SDK、Python ABI 匹配；普通 NVIDIA CUDA wheel 或镜像里 Torch 2.10 的包不能直接复用。
- **运行时与 lock**：项目通过 `kernvane.lock.json`、`plan`、`build.json` 把引擎、后端、kernel 和运行时绑定；升级时要重新构建三个 wheel，不能只换其中一个包。
- **预构建 provider 与源码 provider 分离**：既让普通用户不必自己从源码编译全部 kernel，又保留修改 kernel 后从头构建的路径。

### 6. CUDAGraph 安全与硬件安全契约

CUDAGraph 对推理延迟很重要（减少 Python/launch 开销），但它对算子实现有严格限制：

- 分派策略只能基于**主机侧张量元数据**（shape、dtype、stride、device、连续性等），不能在 forward 中做会触发 D2H 同步的判断（例如 `.item()`、设备侧 min/max 统计再决定分支），否则会破坏图捕获或引入同步开销。
- 设备侧自旋等待必须有 bounded watchdog，避免异常时把 GPU 硬件队列卡死；跨 GPU/P2P 场景需要使用正确的 fine-grained 内存分配标志并分阶段验证。
- 在 C550 上启用 `--async-scheduling` 时，单卡 Qwen4 必须使用 `FULL_DECODE_ONLY` CUDAGraph，不可与 `PIECEWISE` / `FULL_AND_PIECEWISE`（BreakableCUDAGraph）混用，避免触发驱动硬件队列死锁与 `Xnack(0x8)`（见 [Issue #77](https://github.com/ccf-ai-infra/kernvane/issues/77)）。
- 项目把安全规则写入 `docs/developing/metax_c550_kernel_safety.md`，并要求做单 GPU → 双 GPU → 多 GPU 的阶梯式 bring-up。

### 7. 测量方法本身也是工程的一部分

Kernvane 强调区分：

- 冷 Prefill 与热前缀缓存（prefix cache 命中）；
- 单请求 TTFT/TPOT 与并发总吞吐/有效吞吐（goodput）；
- 单个算子延迟与端到端服务延迟；
- 配置 A/B 实验只改变一个变量，固定权重、输入 token、并发和输出预算。

`docs/developing/production_serving_benchmark.md` 和 `serve_profiles.md` 定义了对比流程、指标口径和多种 profile；这也是为什么不能把不同模型、卡数、输入长度、精度甚至缓存状态下的数字直接横向比较。

<a id="difficulty"></a>

## 为什么这些工作在 C550 上很难

| 层面 | 难点 |
| --- | --- |
| 硬件 | C550 是 wave64、多 AP 架构，HBM 带宽有明确 roofline；小批量 MoE padding 浪费、稀疏注意力的不规则访存、不同 KV 布局都会让通用 kernel 跑不满带宽或算力 |
| 软件栈 | 上游 vLLM / PyTorch / CMake 默认假设 NVIDIA CUDA Toolkit；MACA 使用 cu-bridge 兼容层和私有包生态，工具链发现、ABI、wheel 版本都要重新对齐 |
| 模型结构 | Qwen4 同时包含线性注意力、QSA 稀疏注意力、PLE/ngram 表、hyper-connection 和 MTP，缓存类型多、状态多、量化分支多，牵一发动全身 |
| 显存容量 | 完整 BF16 权重约 113.6 GB，单卡 64 GiB 放不下；必须用 INT8 权重（约 79.3 GB）、PLE CPU offload 和 KV cache 量化，并在长上下文/并发下平衡 KV 空间 |
| 运行时 | JIT 编译/预热、CUDAGraph capture、异步调度、CPU KV offload 和 `/dev/shm` 清理互相关联；启动时间长，错误信息可能在引擎子进程里 |
| 可复现性 | 项目迭代快，模型权重命名/配置格式、transformers 支持、环境变量、Kernvane 提交都可能造成“同一份命令在不同时间跑出不同结果” |

<a id="terms"></a>

## 关键术语速查

| 术语 | 含义 |
| --- | --- |
| Prefill / Decode | 处理输入 prompt / 逐 token 生成后续输出两个推理阶段 |
| TTFT / TPOT | Time To First Token（首 token 延迟）/ Time Per Output Token（后续每 token 时间） |
| TP / TP1 | Tensor Parallelism（张量并行） / 单卡张量并行度为 1 |
| KV cache | 缓存注意力 Key/Value 以加速 Decode；qwen4 还混合 GDN/QSA/Mamba 状态 |
| QSA | Qwen4 的稀疏注意力/索引选择机制 |
| GDN / Mamba | 线性注意力/状态空间类结构，维护递推状态而非完整 KV |
| PLE / Engram | Qwen4 的 n-gram/嵌入增强结构，权重很大，可放 CPU（`--engram-config`） |
| MTP | Multi-Token Prediction，模型自带多 token 预测/投机解码草稿层 |
| `precompiled` / `source` | 使用预编译算子 / 从源码编译算子的两种 provider |
| CUDAGraph | 捕获并重放计算图以降低 Decode launch 开销；要求分派不依赖设备同步 |
| Native CPU KV Offload | 把部分 KV cache 放到主机内存并通过锁页 DMA 与 GPU 交换 |

<a id="boundary"></a>

## 资料依据与边界

- 项目设计、算子收益、负向证明、profile 和测量方法主要来自仓库文档：
    - [Kernvane 栈说明](../developing/kernvane_stack.md)
    - [C550 优化指南](../developing/metax_c550_optimization_guide.md)
    - [Kernvane kernels RFC](../developing/kernvane_kernels_rfc.md)
    - [C550 kernel 安全指南](../developing/metax_c550_kernel_safety.md)
    - [生产服务基准方法](../developing/production_serving_benchmark.md)
    - [Serve profiles](../developing/serve_profiles.md)
- Qwen4 单卡基线数据与长文本加速数据引用自 [Issue #72](https://github.com/ccf-ai-infra/kernvane/issues/72) 与 [PR #83](https://github.com/ccf-ai-infra/kernvane/pull/83)（运行环境为 MACA `3.10.3.x` / Torch `2.13.0+metax3.10.3.3`）；原始教程在模力方舟容器上（MACA `3.9.0.31` / Torch `2.13.0+metax3.10.1.3`）验证了从构建、安装到首次推理的端到端流程，PR #85 实机验证了官方 `Apsara-Stack/Qwen4-35B-A3B-INT8` 零改动原生加载与 W8A8 MTP 推理。
