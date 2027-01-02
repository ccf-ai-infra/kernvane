# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import os
from typing import TYPE_CHECKING, Any
from collections.abc import Callable

if TYPE_CHECKING:
    VLLM_TARGET_DEVICE: str = "cuda"
    MAX_JOBS: str | None
    NVCC_THREADS: str | None
    VLLM_USE_PRECOMPILED: bool = False
    VLLM_TEST_USE_PRECOMPILED_NIGHTLY_WHEEL: bool = False
    CMAKE_BUILD_TYPE: str | None
    VERBOSE: bool = False
    USE_PRECOMPILED_KERNEL: bool = True
    VLLM_METAX_QSA_FUSED_QK_NORM: bool = True
    VLLM_METAX_QSA_FUSED_PREPARE: bool = True
    VLLM_METAX_QSA_HIST_TOPK: bool = True
    VLLM_METAX_QSA_INDEXER_FP8: str | None
    VLLM_METAX_QSA_INDEX_SHARE: bool = False
    VLLM_METAX_QSA_NVFP4_FAST3OP: bool = True
    VLLM_METAX_QSA_D64: bool = True
    VLLM_METAX_QSA_FP8_SCALED256: bool = True
    VLLM_METAX_QSA_SPLITK_SCRATCH: bool = True
    VLLM_METAX_QSA_INDEXER_COALESCED: bool = True
    VLLM_METAX_QSA_INDEXER_FAST_PAGE: bool = True
    VLLM_METAX_QSA_SCORE_EARLY_EXIT: bool = True
    VLLM_METAX_QSA_TRITON_TOPK: bool = True
    VLLM_METAX_QSA_DECODE_CLAMP: bool = True
    VLLM_METAX_QSA_SKIP_LE_TOPK: bool = True
    VLLM_METAX_QSA_OPTIMIZED: bool = True
    VLLM_METAX_QSA_MQ_PACK: int = 4
    VLLM_METAX_OPTIMIZED_DP_ALL2ALL: bool = True
    VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64: bool = False
    MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE: bool = True
    USE_VLLM_TRITON_EXPERT: bool = False
    VLLM_METAX_ENABLE_FA_SPLIT_FORWARD: bool = True
    VLLM_METAX_USE_FP8_WO_A: bool = True
    VLLM_METAX_USE_QUANT_MAIN_PROJ: bool = True
    VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK: bool = False
    VLLM_METAX_USE_FLASHINFER_SAMPLER: bool = False
    VLLM_METAX_DISABLE_ASYNC_OUTPUT: bool = True
    VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING: bool = False
    VLLM_METAX_MASKED_INT8_MOE: bool = True
    VLLM_METAX_SOURCE_PACKED_MOE: bool = False
    VLLM_METAX_NATIVE_MASKED_ACT: bool = False
    VLLM_METAX_MOONCAKE_EARLY_READY: bool = True
    VLLM_METAX_GDN_FP16_SR: bool = True
    VLLM_METAX_WY_GDN: bool = True
    VLLM_METAX_GDN_MTP_TRITON: bool = True
    VLLM_METAX_GDN_DEFERRED_CONV: bool = True
    VLLM_METAX_GDN_FUSED_CONV_POST: bool = True
    VLLM_METAX_GDN_C550_PREFILL_TUNE: bool = True
    VLLM_METAX_GDN_WY_SPEC_BLKS0: bool = False
    VLLM_METAX_GDN_NO_ZEROS: bool = True
    VLLM_METAX_HC_FAST: bool = True
    VLLM_METAX_PLE_SYNC_IN_GRAPH: bool = True
    VLLM_METAX_MERGE_MOE_GATE: bool = False
    VLLM_METAX_FUSED_SHARED_EXPERT: bool = False
    VLLM_METAX_FUSED_MOE_FINALIZE: bool = False
    VLLM_METAX_TARGET_LM_HEAD_INT8: bool = False
    VLLM_METAX_MTP_W8A8: bool = False
    VLLM_METAX_ADAPTIVE_K: bool = False
    VLLM_METAX_ADAPTIVE_K_TIERS: str = "4,5,6,7,9,11"
    VLLM_METAX_ADAPTIVE_K_MAX_BS: int = 8
    VLLM_METAX_ADAPTIVE_K_GAMMA: float = 0.115
    VLLM_METAX_ADAPTIVE_K_DECAY: float = 0.65
    VLLM_METAX_ADAPTIVE_K_HYST: float = 0.003
    VLLM_METAX_ADAPTIVE_K_PRIOR_P: float = 0.80
    VLLM_METAX_ADAPTIVE_K_PRIOR_W: float = 1.5
    VLLM_METAX_PRUNE_DYNAMIC_SD_CG: bool = False
    VLLM_METAX_MTP_SKIP_DEAD_KV: bool = False
    VLLM_METAX_MTP_S1_PRUNE: bool = True
    VLLM_METAX_MTP_S1_PRUNE_PW_BYPASS: bool = True
    VLLM_METAX_FUSED_INT8_LM_HEAD_ARGMAX: bool = True
    VLLM_METAX_FAST_DRAFT_ARGMAX: bool = True
    VLLM_METAX_FAST_KV_COPY: bool = True
    VLLM_METAX_GDN_WY_FUSED_C550: bool = True
    VLLM_METAX_GDN_MERGE16_C550: bool = True
    VLLM_METAX_GDN_CHUNK_H_C550: bool = True
    VLLM_METAX_GDN_CHUNK_O_C550: bool = True
    VLLM_METAX_GDN_F2_C550_V3: bool = True
    VLLM_METAX_GDN_F2_C550_V4: bool = True
    VLLM_METAX_HC_COMBINE_NORM_QUANT_V2: bool = True
    VLLM_METAX_HC_COMBINE_NORM_QUANT_V2_NT: int = 512
    VLLM_METAX_QSA_INDEX_QK_SPLITK: bool = True
    VLLM_METAX_QSA_INDEXER_MCTLASS_C550: bool = True
    VLLM_METAX_QSA_INDEXER_BM64_U16_C550: bool = True
    VLLM_METAX_QSA_PREFILL_BLOCK_SHARE: bool = False
    VLLM_METAX_QSA_SPARSE_2ROW_C550: bool = True
    VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550: bool = True
    VLLM_METAX_QSA_SPARSE_HM_BLK4_C550: bool = True
    VLLM_METAX_QSA_SPARSE_HM_NVFP4_MIN_KV: int = 65536
    VLLM_METAX_QWEN4_C550_OPS: bool = True
    VLLM_METAX_GDN_FUSE_QKVZ_BA: bool = False
    VLLM_METAX_QSA_FUSE_QKV_INDEX: bool = False
    VLLM_METAX_MOE_FUSE_SHARED_GATE: bool = False
    VLLM_METAX_HC_UP_W8A8: bool = False
    VLLM_METAX_HC_DOWN_OPT: bool = False
    VLLM_METAX_ALLOW_PIECEWISE_CUDAGRAPH_WITH_ASYNC: bool = False
    VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER: bool = True
    VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB: bool = False

environment_variables: dict[str, Callable[[], Any]] = {
    # ================== Installation Time Env Vars ==================
    # Target device of vLLM, supporting [cuda (by default),
    # rocm, neuron, cpu]
    "VLLM_TARGET_DEVICE": lambda: os.getenv("VLLM_TARGET_DEVICE", "cuda").lower(),
    # Maximum number of compilation jobs to run in parallel.
    # By default this is the number of CPUs
    "MAX_JOBS": lambda: os.getenv("MAX_JOBS", None),
    # Number of threads to use for nvcc
    # By default this is 1.
    # If set, `MAX_JOBS` will be reduced to avoid oversubscribing the CPU.
    "NVCC_THREADS": lambda: os.getenv("NVCC_THREADS", None),
    # CMake build type
    # If not set, defaults to "Debug" or "RelWithDebInfo"
    # Available options: "Debug", "Release", "RelWithDebInfo"
    "CMAKE_BUILD_TYPE": lambda: os.getenv("CMAKE_BUILD_TYPE"),
    # If set, vllm will print verbose logs during installation
    "VERBOSE": lambda: bool(int(os.getenv("VERBOSE", "0"))),
    # path to cudatoolkit home directory, under which should be bin, include,
    # and lib directories.
    "CUDA_HOME": lambda: os.environ.get("CUDA_HOME", None),
    # Path to the NCCL library file. It is needed because nccl>=2.19 brought
    # by PyTorch contains a bug: https://github.com/NVIDIA/nccl/issues/1234
    "VLLM_MCCL_SO_PATH": lambda: os.environ.get("VLLM_MCCL_SO_PATH", None),
    # when `VLLM_NCCL_SO_PATH` is not set, vllm will try to find the nccl
    # library file in the locations specified by `LD_LIBRARY_PATH`
    "LD_LIBRARY_PATH": lambda: os.environ.get("LD_LIBRARY_PATH", None),
    # if set, vllm-metax kernels would be imported from mcoplib and won't compile
    # during building
    "USE_PRECOMPILED_KERNEL": lambda: bool(
        int(os.environ.get("USE_PRECOMPILED_KERNEL", "1"))
    ),
    # ================== Runtime Env Vars ==================
    # Enable fused QSA QK-norm + RoPE + output-gate kernel.
    "VLLM_METAX_QSA_FUSED_QK_NORM": lambda: (
        os.environ.get("VLLM_METAX_QSA_FUSED_QK_NORM", "1") != "0"
    ),
    # Enable fused single-launch QSA prepare (indexer + QK-norm/RoPE + KV write).
    "VLLM_METAX_QSA_FUSED_PREPARE": lambda: (
        os.environ.get("VLLM_METAX_QSA_FUSED_PREPARE", "1") != "0"
    ),
    # Enable Wave64-safe 2-pass histogram TopK kernel for QSA indexer.
    "VLLM_METAX_QSA_HIST_TOPK": lambda: (
        os.environ.get("VLLM_METAX_QSA_HIST_TOPK", "1") != "0"
    ),
    # Override scale-free FP8 E4M3 storage for QSA indexer KV cache ("0"/"1").
    "VLLM_METAX_QSA_INDEXER_FP8": lambda: os.environ.get(
        "VLLM_METAX_QSA_INDEXER_FP8", None
    ),
    # Enable 3-op register unpack path for NVFP4 QSA KV attention kernels.
    "VLLM_METAX_QSA_NVFP4_FAST3OP": lambda: (
        os.environ.get("VLLM_METAX_QSA_NVFP4_FAST3OP", "1") != "0"
    ),
    # Opt in to the exact eager Wave64 Gemma RMSNorm kernel.
    "VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64": lambda: (
        os.getenv("VLLM_METAX_ENABLE_GEMMA_RMSNORM_WAVE64", "0") == "1"
    ),
    # Opt in to anchor-shared QSA decode indexing across speculative query rows.
    # Defaults to False so target verification always uses exact per-row selection.
    "VLLM_METAX_QSA_INDEX_SHARE": lambda: (
        os.getenv("VLLM_METAX_QSA_INDEX_SHARE", "0") == "1"
    ),
    # Use zero-spill D64/D128 sub-tiled QSA attention kernels for HEAD_DIM == 256.
    "VLLM_METAX_QSA_D64": lambda: bool(int(os.getenv("VLLM_METAX_QSA_D64", "1"))),
    # Use bit-exact E4M3FN -> FP16 * 2^-8 decoder in QSA attention.
    "VLLM_METAX_QSA_FP8_SCALED256": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_FP8_SCALED256", "1"))
    ),
    # Reuse per-device Split-K scratch buffer outside CUDAGraph capture.
    "VLLM_METAX_QSA_SPLITK_SCRATCH": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_SPLITK_SCRATCH", "1"))
    ),
    # Use coalesced-write QSA indexer prefill kernel.
    "VLLM_METAX_QSA_INDEXER_COALESCED": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_INDEXER_COALESCED", "1"))
    ),
    # Use fast single-page lookup when block_n <= page_size in QSA indexer.
    "VLLM_METAX_QSA_INDEXER_FAST_PAGE": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_INDEXER_FAST_PAGE", "1"))
    ),
    # Skip score tiles beyond visible_blocks in QSA indexer.
    "VLLM_METAX_QSA_SCORE_EARLY_EXIT": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_SCORE_EARLY_EXIT", "1"))
    ),
    # Use Triton TopK kernels instead of torch.topk in QSA indexer.
    "VLLM_METAX_QSA_TRITON_TOPK": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_TRITON_TOPK", "1"))
    ),
    # Clamp decode indexer logits columns to max_seq_len outside CUDAGraph capture.
    "VLLM_METAX_QSA_DECODE_CLAMP": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_DECODE_CLAMP", "1"))
    ),
    # Bypass TopK when visible blocks <= block_topk in QSA decode indexer.
    "VLLM_METAX_QSA_SKIP_LE_TOPK": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_SKIP_LE_TOPK", "1"))
    ),
    # Use optimized fallback score kernel in qsa_indexer_fallback.
    "VLLM_METAX_QSA_OPTIMIZED": lambda: bool(
        int(os.getenv("VLLM_METAX_QSA_OPTIMIZED", "1"))
    ),
    # Packed multi-query decode width for anchor-shared QSA decode attention (0 disables).
    "VLLM_METAX_QSA_MQ_PACK": lambda: int(os.getenv("VLLM_METAX_QSA_MQ_PACK", "4")),
    # Enable mctlass fused MoE kernels.
    "MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE": lambda: bool(
        int(os.getenv("MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE", "1"))
    ),
    # if set, enable combine allreduce all2all
    "VLLM_METAX_OPTIMIZED_DP_ALL2ALL": lambda: bool(
        int(os.environ.get("VLLM_METAX_OPTIMIZED_DP_ALL2ALL", "1"))
    ),
    # if set, enable FA split forward into
    # prefill and decode for better latency
    # and memory usage during decoding
    "VLLM_METAX_ENABLE_FA_SPLIT_FORWARD": lambda: bool(
        int(os.environ.get("VLLM_METAX_ENABLE_FA_SPLIT_FORWARD", "1"))
    ),
    # if set, use fp8 wo_a
    "VLLM_METAX_USE_FP8_WO_A": lambda: bool(
        int(os.environ.get("VLLM_METAX_USE_FP8_WO_A", "1"))
    ),
    # if set, quant config of main_proj is set to default
    "VLLM_METAX_USE_QUANT_MAIN_PROJ": lambda: bool(
        int(os.environ.get("VLLM_METAX_USE_QUANT_MAIN_PROJ", "1"))
    ),
    # if set, enable sglang fused grouped topk ops on deepseek and kimi model
    "VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK": lambda: bool(
        int(os.getenv("VLLM_METAX_USE_SGL_FUSED_MOE_GROUPED_TOPK", "0"))
    ),
    # if set, enable upstream FlashInfer top-k/top-p sampler on Maca.
    # Defaults to the upstream env only when explicitly set; otherwise disabled.
    "VLLM_METAX_USE_FLASHINFER_SAMPLER": lambda: bool(
        int(
            os.getenv(
                "VLLM_METAX_USE_FLASHINFER_SAMPLER",
                os.getenv("VLLM_USE_FLASHINFER_SAMPLER", "0"),
            )
        )
    ),
    # if set, disable MRV2 asyc output stream
    "VLLM_METAX_DISABLE_ASYNC_OUTPUT": lambda: bool(
        int(os.environ.get("VLLM_METAX_DISABLE_ASYNC_OUTPUT", "1"))
    ),
    # Opt in to MACA queue balancing with MRV2 asynchronous output.
    "VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING": lambda: (
        os.environ.get("VLLM_METAX_ENABLE_MRV2_HWQ_BALANCING", "0") == "1"
    ),
    # Enable masked MoE with per-token INT8 activations for INT8 and INT4
    # weights. Set to 0 to disable it for both weight formats.
    "VLLM_METAX_MASKED_INT8_MOE": lambda: bool(
        int(os.environ.get("VLLM_METAX_MASKED_INT8_MOE", "1"))
    ),
    # Opt in to source-ranked fused norm/quant/pack transport. The legacy
    # W4A8 spelling remains an input alias.
    "VLLM_METAX_SOURCE_PACKED_MOE": lambda: (
        bool(int(os.environ.get("VLLM_METAX_SOURCE_PACKED_MOE", "0")))
        or bool(int(os.environ.get("VLLM_METAX_W4A8_SOURCE_PACKED_MOE", "0")))
    ),
    # Use mcoplib's native fused activation/quant/pack kernel when available.
    "VLLM_METAX_NATIVE_MASKED_ACT": lambda: bool(
        int(os.environ.get("VLLM_METAX_NATIVE_MASKED_ACT", "0"))
    ),
    # Notify Mooncake P workers as soon as a request becomes ready to send,
    # without waiting for the next batch metadata.
    "VLLM_METAX_MOONCAKE_EARLY_READY": lambda: bool(
        int(os.environ.get("VLLM_METAX_MOONCAKE_EARLY_READY", "1"))
    ),
    # Enable deterministic fused FP16 stochastic rounding for GDN SSM state.
    "VLLM_METAX_GDN_FP16_SR": lambda: (
        os.environ.get("VLLM_METAX_GDN_FP16_SR", "1") != "0"
    ),
    # Enable WY-GDN BK=64 fused spec-decode kernel with deferred SR commit.
    "VLLM_METAX_WY_GDN": lambda: (os.environ.get("VLLM_METAX_WY_GDN", "1") != "0"),
    # Enable spec_blks=0 fast path in WY-GDN kernel.
    # Enable MetaX Triton MTP GDN verify/commit path.
    "VLLM_METAX_GDN_MTP_TRITON": lambda: bool(
        int(os.getenv("VLLM_METAX_GDN_MTP_TRITON", "1"))
    ),
    # Enable 0-bit-diff 3-slot deferred GDN conv_state commit (locks block_size=1120).
    "VLLM_METAX_GDN_DEFERRED_CONV": lambda: bool(
        int(os.getenv("VLLM_METAX_GDN_DEFERRED_CONV", "1"))
    ),
    # Enable 0-bit-diff fused GDN conv1d + post-conv Triton prefill kernel.
    "VLLM_METAX_GDN_FUSED_CONV_POST": lambda: bool(
        int(os.getenv("VLLM_METAX_GDN_FUSED_CONV_POST", "1"))
    ),
    # Enable C550 warp tuning in chunk_delta_h (0-bit-diff).
    "VLLM_METAX_GDN_C550_PREFILL_TUNE": lambda: bool(
        int(os.getenv("VLLM_METAX_GDN_C550_PREFILL_TUNE", "1"))
    ),
    # Opt in to collapsing Mamba speculative state slots to 0 on supported GDN layers.
    # Defaults to False so all fallback paths keep multi-slot accepted-prefix recovery.
    "VLLM_METAX_GDN_WY_SPEC_BLKS0": lambda: (
        os.getenv("VLLM_METAX_GDN_WY_SPEC_BLKS0", "0") == "1"
    ),
    # Skip redundant zero-initialization before fused GDN update kernels.
    "VLLM_METAX_GDN_NO_ZEROS": lambda: (
        os.environ.get("VLLM_METAX_GDN_NO_ZEROS", "1") != "0"
    ),
    # Enable lossless fused HyperConnection kernels.
    "VLLM_METAX_HC_FAST": lambda: (os.environ.get("VLLM_METAX_HC_FAST", "1") != "0"),
    # Synchronize PLE gather inside CUDA graph for HWQ safety.
    "VLLM_METAX_PLE_SYNC_IN_GRAPH": lambda: bool(
        int(os.getenv("VLLM_METAX_PLE_SYNC_IN_GRAPH", "1"))
    ),
    # Opt in to merged MoE router + shared-expert gate projection.
    "VLLM_METAX_MERGE_MOE_GATE": lambda: (
        os.getenv("VLLM_METAX_MERGE_MOE_GATE", "0") == "1"
    ),
    # Opt in to fused shared-expert execution path for Qwen4Exp MoE layers.
    "VLLM_METAX_FUSED_SHARED_EXPERT": lambda: (
        os.getenv("VLLM_METAX_FUSED_SHARED_EXPERT", "0") == "1"
    ),
    # Opt in to fused MoE finalize accumulation in Triton MoE kernels.
    "VLLM_METAX_FUSED_MOE_FINALIZE": lambda: (
        os.getenv("VLLM_METAX_FUSED_MOE_FINALIZE", "0") == "1"
    ),
    # Opt in to sharing online per-row symmetric INT8 lm_head with target model.
    "VLLM_METAX_TARGET_LM_HEAD_INT8": lambda: (
        os.getenv("VLLM_METAX_TARGET_LM_HEAD_INT8", "0") == "1"
    ),
    # Opt in to online symmetric W8A8 quantization for MTP draft linears and MoE.
    "VLLM_METAX_MTP_W8A8": lambda: (os.getenv("VLLM_METAX_MTP_W8A8", "0") == "1"),
    # Opt in to dynamic Adaptive-K speculative decoding horizon (k <= 11).
    "VLLM_METAX_ADAPTIVE_K": lambda: (os.getenv("VLLM_METAX_ADAPTIVE_K", "0") == "1"),
    # Comma-separated candidate speculative decoding tiers for Adaptive-K.
    "VLLM_METAX_ADAPTIVE_K_TIERS": lambda: os.getenv(
        "VLLM_METAX_ADAPTIVE_K_TIERS", "4,5,6,7,9,11"
    ),
    # Maximum batch size eligible for dynamic Adaptive-K horizon adjustment.
    "VLLM_METAX_ADAPTIVE_K_MAX_BS": lambda: int(
        os.getenv("VLLM_METAX_ADAPTIVE_K_MAX_BS", "8")
    ),
    # Draft-to-verify cost ratio (gamma) used by the Adaptive-K controller.
    "VLLM_METAX_ADAPTIVE_K_GAMMA": lambda: float(
        os.getenv("VLLM_METAX_ADAPTIVE_K_GAMMA", "0.115")
    ),
    # EMA decay factor for per-request acceptance probability in Adaptive-K.
    "VLLM_METAX_ADAPTIVE_K_DECAY": lambda: float(
        os.getenv("VLLM_METAX_ADAPTIVE_K_DECAY", "0.65")
    ),
    # Hysteresis margin for switching speculative decoding tiers in Adaptive-K.
    "VLLM_METAX_ADAPTIVE_K_HYST": lambda: float(
        os.getenv("VLLM_METAX_ADAPTIVE_K_HYST", "0.003")
    ),
    # Prior acceptance probability for new requests in Adaptive-K.
    "VLLM_METAX_ADAPTIVE_K_PRIOR_P": lambda: float(
        os.getenv("VLLM_METAX_ADAPTIVE_K_PRIOR_P", "0.80")
    ),
    # Prior pseudo-count weight for new requests in Adaptive-K.
    "VLLM_METAX_ADAPTIVE_K_PRIOR_W": lambda: float(
        os.getenv("VLLM_METAX_ADAPTIVE_K_PRIOR_W", "1.5")
    ),
    # Opt in to pruning non-active dynamic speculative decoding CUDA graph sizes.
    "VLLM_METAX_PRUNE_DYNAMIC_SD_CG": lambda: (
        os.getenv("VLLM_METAX_PRUNE_DYNAMIC_SD_CG", "0") == "1"
    ),
    # Opt in to skipping dead KV positions in MTP draft steps s2..sk.
    "VLLM_METAX_MTP_SKIP_DEAD_KV": lambda: (
        os.getenv("VLLM_METAX_MTP_SKIP_DEAD_KV", "0") == "1"
    ),
    # Prune rejected/padding tokens after step-1 QSA indexer update in MTP drafting.
    "VLLM_METAX_MTP_S1_PRUNE": lambda: (
        os.getenv("VLLM_METAX_MTP_S1_PRUNE", "1") != "0"
    ),
    # Allow piecewise graph bypass when MTP step-1 pruning shrinks active rows.
    "VLLM_METAX_MTP_S1_PRUNE_PW_BYPASS": lambda: (
        os.getenv("VLLM_METAX_MTP_S1_PRUNE_PW_BYPASS", "1") != "0"
    ),
    # Enable fused INT8 lm_head + argmax path in speculative draft sampling.
    "VLLM_METAX_FUSED_INT8_LM_HEAD_ARGMAX": lambda: (
        os.getenv("VLLM_METAX_FUSED_INT8_LM_HEAD_ARGMAX", "1") != "0"
    ),
    # Enable fast C550 argmax path for greedy draft token selection.
    "VLLM_METAX_FAST_DRAFT_ARGMAX": lambda: (
        os.getenv("VLLM_METAX_FAST_DRAFT_ARGMAX", "1") != "0"
    ),
    # Enable fast vectorized KV cache copy helper in worker utilities.
    "VLLM_METAX_FAST_KV_COPY": lambda: (
        os.getenv("VLLM_METAX_FAST_KV_COPY", "1") != "0"
    ),
    # Enable fused C550 4-in-1 WY prefill kernel in Flash Linear Attention.
    "VLLM_METAX_GDN_WY_FUSED_C550": lambda: (
        os.getenv("VLLM_METAX_GDN_WY_FUSED_C550", "1") != "0"
    ),
    # Enable C550 16x16->64x64 triangular solve merge kernel in FLA.
    "VLLM_METAX_GDN_MERGE16_C550": lambda: (
        os.getenv("VLLM_METAX_GDN_MERGE16_C550", "1") != "0"
    ),
    # Enable native C550 Wave64 GDN chunk_delta_h prefill kernel.
    "VLLM_METAX_GDN_CHUNK_H_C550": lambda: (
        os.getenv("VLLM_METAX_GDN_CHUNK_H_C550", "1") != "0"
    ),
    # Enable native C550 Wave64 GDN chunk_fwd_o prefill kernel.
    "VLLM_METAX_GDN_CHUNK_O_C550": lambda: (
        os.getenv("VLLM_METAX_GDN_CHUNK_O_C550", "1") != "0"
    ),
    # Enable C550 F2 v3 fused conv1d + post_conv_prep GDN prefill kernel.
    "VLLM_METAX_GDN_F2_C550_V3": lambda: (
        os.getenv("VLLM_METAX_GDN_F2_C550_V3", "1") != "0"
    ),
    # Enable C550 F2 v4 fused conv1d + post_conv_prep GDN prefill kernel.
    "VLLM_METAX_GDN_F2_C550_V4": lambda: (
        os.getenv("VLLM_METAX_GDN_F2_C550_V4", "1") != "0"
    ),
    # Enable v2 fused HyperConnection combine+norm+INT8-quant C550 kernel.
    "VLLM_METAX_HC_COMBINE_NORM_QUANT_V2": lambda: (
        os.getenv("VLLM_METAX_HC_COMBINE_NORM_QUANT_V2", "1") != "0"
    ),
    # Maximum token threshold for v2 fused HyperConnection combine+norm+quant.
    "VLLM_METAX_HC_COMBINE_NORM_QUANT_V2_NT": lambda: int(
        os.getenv("VLLM_METAX_HC_COMBINE_NORM_QUANT_V2_NT", "512")
    ),
    # Enable split-K QSA indexer QK scoring path for long decode contexts.
    "VLLM_METAX_QSA_INDEX_QK_SPLITK": lambda: (
        os.getenv("VLLM_METAX_QSA_INDEX_QK_SPLITK", "1") != "0"
    ),
    # Enable C550 mctlassEx FP16 GEMM QSA indexer prefill scorer.
    "VLLM_METAX_QSA_INDEXER_MCTLASS_C550": lambda: (
        os.getenv("VLLM_METAX_QSA_INDEXER_MCTLASS_C550", "1") != "0"
    ),
    # Enable C550 Wave64 BM64/U16 exact QSA indexer prefill scorer + top-k.
    "VLLM_METAX_QSA_INDEXER_BM64_U16_C550": lambda: (
        os.getenv("VLLM_METAX_QSA_INDEXER_BM64_U16_C550", "1") != "0"
    ),
    # Opt in to block-aligned query sharing in long-context QSA prefill indexer.
    "VLLM_METAX_QSA_PREFILL_BLOCK_SHARE": lambda: (
        os.getenv("VLLM_METAX_QSA_PREFILL_BLOCK_SHARE", "0") == "1"
    ),
    # Enable C550 2-row fused QSA sparse prefill MMA kernel.
    "VLLM_METAX_QSA_SPARSE_2ROW_C550": lambda: (
        os.getenv("VLLM_METAX_QSA_SPARSE_2ROW_C550", "1") != "0"
    ),
    # Enable C550 HM-NVFP4 QSA sparse prefill MMA kernel for long contexts.
    "VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550": lambda: (
        os.getenv("VLLM_METAX_QSA_SPARSE_HM_NVFP4_C550", "1") != "0"
    ),
    # Enable C550 blk4-packed HM-NVFP4 QSA sparse prefill MMA kernel.
    "VLLM_METAX_QSA_SPARSE_HM_BLK4_C550": lambda: (
        os.getenv("VLLM_METAX_QSA_SPARSE_HM_BLK4_C550", "1") != "0"
    ),
    # Minimum KV token count to activate HM-NVFP4 QSA sparse prefill kernel.
    "VLLM_METAX_QSA_SPARSE_HM_NVFP4_MIN_KV": lambda: int(
        os.getenv("VLLM_METAX_QSA_SPARSE_HM_NVFP4_MIN_KV", "65536")
    ),
    # Legacy alias for KERNVANE_C550_QWEN4_OPS native decode kernels.
    "VLLM_METAX_QWEN4_C550_OPS": lambda: (
        os.getenv("VLLM_METAX_QWEN4_C550_OPS", "1") != "0"
    ),
    # Opt in to FULL-CG decode linear fusion of GDN in_proj_qkvz + in_proj_ba.
    "VLLM_METAX_GDN_FUSE_QKVZ_BA": lambda: (
        os.getenv("VLLM_METAX_GDN_FUSE_QKVZ_BA", "0") == "1"
    ),
    # Opt in to FULL-CG decode linear fusion of QSA QKV + indexer projection.
    "VLLM_METAX_QSA_FUSE_QKV_INDEX": lambda: (
        os.getenv("VLLM_METAX_QSA_FUSE_QKV_INDEX", "0") == "1"
    ),
    # Opt in to FULL-CG decode linear fusion of MoE shared gate + router.
    "VLLM_METAX_MOE_FUSE_SHARED_GATE": lambda: (
        os.getenv("VLLM_METAX_MOE_FUSE_SHARED_GATE", "0") == "1"
    ),
    # Opt in to FULL-CG W8A8 HyperConnection up-projection fusion.
    "VLLM_METAX_HC_UP_W8A8": lambda: (os.getenv("VLLM_METAX_HC_UP_W8A8", "0") == "1"),
    # Opt in to FULL-CG HyperConnection down-projection fusion.
    "VLLM_METAX_HC_DOWN_OPT": lambda: (os.getenv("VLLM_METAX_HC_DOWN_OPT", "0") == "1"),
    # Opt in to keeping piecewise CUDAGraph modes (FULL_AND_PIECEWISE /
    # PIECEWISE) enabled when async_scheduling is active on MetaX. By default,
    # MacaPlatform downgrades piecewise modes (FULL_AND_PIECEWISE ->
    # FULL_DECODE_ONLY, PIECEWISE -> NONE) to avoid hardware command queue
    # deadlocks under async scheduling (see
    # https://github.com/ccf-ai-infra/kernvane/issues/77).
    "VLLM_METAX_ALLOW_PIECEWISE_CUDAGRAPH_WITH_ASYNC": lambda: (
        os.getenv("VLLM_METAX_ALLOW_PIECEWISE_CUDAGRAPH_WITH_ASYNC", "0") == "1"
    ),
    # Wait for a preceding FULL graph replay before submitting a non-FULL
    # (eager/PIECEWISE) DP batch. Keeps multi-node MCCL mixed graph/eager
    # submissions from overlapping a FULL replay's host/proxy work.
    "VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER": lambda: bool(
        int(os.environ.get("VLLM_METAX_MRV2_SYNC_GRAPH_BEFORE_EAGER", "1"))
    ),
    # Use exact in-flight base scores for internal DP routing with one frontend.
    "VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB": lambda: (
        os.environ.get("VLLM_METAX_SINGLE_CLIENT_INFLIGHT_LB", "0") == "1"
    ),
    # =================== Debug Env Vars ==================
    # if set, use vllm's fused_moe implementation instead of maca's one for debugging and comparison
    "USE_VLLM_TRITON_EXPERT": lambda: bool(
        int(os.getenv("USE_VLLM_TRITON_EXPERT", "0"))
    ),
}


# end-env-vars-definition
def maybe_override_vllm_env(
    env_name: str, value: Any, reason: str | None, forced: bool = False
) -> None:
    """
    Override a vLLM environment variable at runtime.

    Args:
        env_key: environment variable name (e.g. "VLLM_USE_TRTLLM_ATTENTION")
                 or the callable from envs.environment_variables.
        value: new value. If None, the env var is removed from os.environ and
               the env resolver will return None.
    """
    from vllm import envs
    from vllm.logger import logger

    if not isinstance(env_name, str):
        raise TypeError("env_name must be a string")

    if env_name not in list(envs.environment_variables.keys()) and env_name not in list(
        environment_variables.keys()
    ):
        raise KeyError(f"{env_name} is not a recognized vLLM environment variable")

    logger.info(
        "vllm-metax would try to sets %s default to %s. Reason: %s",
        env_name,
        value,
        reason,
    )

    # Skip if it was manually set by user
    if ori_value := os.environ.get(env_name):
        logger.warning(
            "Detected %s was manually set to %s.",
            env_name,
            ori_value,
        )
        if not forced:
            logger.warning(
                "Not overriding %s to %s because it was manually set. "
                "If you want to override it, set `forced=True`.",
                env_name,
                value,
            )
            return

        logger.warning(
            "Forced override is enabled. Overriding %s to %s.",
            env_name,
            value,
        )

    # Replace the resolver with a callable that returns the desired value.
    envs.environment_variables[env_name] = lambda v=value: v

    # Update os.environ for code that reads it directly.
    if value is None:
        os.environ.pop(env_name, None)
    else:
        if isinstance(value, bool):
            os.environ[env_name] = "1" if value else "0"
        else:
            os.environ[env_name] = str(value)


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in environment_variables:
        return environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(environment_variables.keys())


def is_set(name: str):
    """Check if an environment variable is explicitly set."""
    if name in environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def any_w9_decode_fusion_enabled() -> bool:
    """Check opt-in flags without importing optional model bindings."""
    return any(
        environment_variables[name]()
        for name in (
            "VLLM_METAX_GDN_FUSE_QKVZ_BA",
            "VLLM_METAX_QSA_FUSE_QKV_INDEX",
            "VLLM_METAX_MOE_FUSE_SHARED_GATE",
            "VLLM_METAX_HC_UP_W8A8",
            "VLLM_METAX_HC_DOWN_OPT",
        )
    )
