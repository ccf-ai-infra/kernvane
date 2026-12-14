# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Zero-overhead-when-off precision audit and registry diagnostics."""

from .precision_audit import (
    compute_tensor_diff,
    install_layer_hash_hooks,
    is_layer_hash_enabled,
    is_manifest_verbose_enabled,
    is_precision_audit_active,
    is_shadow_enabled,
    record_layer_fingerprint,
    reload_audit_config,
    report_shadow_diff,
)
from .precision_registry import (
    MASTER_SWITCH_FLAGS,
    NON_PRECISION_FLAGS,
    PRECISION_REGISTRY,
    PrecisionPoint,
    all_registered_env_flags,
    build_manifest_records,
    format_precision_manifest,
    get_precision_point,
    log_precision_manifest_once,
)

__all__ = [
    "MASTER_SWITCH_FLAGS",
    "NON_PRECISION_FLAGS",
    "PRECISION_REGISTRY",
    "PrecisionPoint",
    "all_registered_env_flags",
    "build_manifest_records",
    "compute_tensor_diff",
    "format_precision_manifest",
    "get_precision_point",
    "install_layer_hash_hooks",
    "is_layer_hash_enabled",
    "is_manifest_verbose_enabled",
    "is_precision_audit_active",
    "is_shadow_enabled",
    "log_precision_manifest_once",
    "record_layer_fingerprint",
    "reload_audit_config",
    "report_shadow_diff",
]
