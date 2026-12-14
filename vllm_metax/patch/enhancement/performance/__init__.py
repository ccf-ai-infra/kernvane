# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
#
# -----------------------------------------------------------------------------
# Note: Load MetaX grouped-topk dispatch and speculative-decode batch ordering at plugin
#     initialization. This initializer applies the patches by importing the child
#     modules.
#
# Affected versions: vLLM 0.30.0 (ced6857afa0e), reviewed 2026-10-12.
#
# Remove at: All performance patches imported here have been removed or migrated to
#     native extension points.
# -----------------------------------------------------------------------------

from . import grouped_topk_router  # noqa: F401
from . import speculative_decode_perf  # noqa: F401
from . import gumbel_sample  # noqa: F401
from . import pp_batch_balance  # noqa: F401

from . import mrv2_hwq_balancing  # noqa: F401
from . import mla_int8_masked_prefill  # noqa: F401
from . import gate_linear_mma  # noqa: F401
from . import fast_moe_align  # noqa: F401
from . import mtp_local_argmax  # noqa: F401

from vllm_metax import envs as mx_envs

if mx_envs.VLLM_METAX_MOONCAKE_EARLY_READY:
    from . import mooncake_early_ready_loader  # noqa: F401

if mx_envs.VLLM_METAX_SOURCE_PACKED_MOE:
    from . import packed_moe_adapter  # noqa: F401

from . import gdn_mtp_triton  # noqa: F401
from . import gdn_fp16_sr_patch  # noqa: F401
from . import gdn_deferred_conv  # noqa: F401
from . import int8_lm_head_patch  # noqa: F401
