# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

DynamicSDSchedule = list[tuple[int, int, int]]


def adaptive_k_enabled() -> bool:
    return os.environ.get("VLLM_METAX_ADAPTIVE_K", "0") == "1"


def dynamic_sd_graph_pruning_enabled() -> bool:
    """Prune target and draft graph grids only when explicitly requested.

    The active batch may shrink between scheduling and verification. By
    default, keep exact FULL graph candidates for every scheduled query length.
    """
    return os.environ.get("VLLM_METAX_PRUNE_DYNAMIC_SD_CG") == "1"


def get_adaptive_k_config(
    max_num_spec_tokens: int,
) -> tuple[tuple[int, ...], int, float, float, float, float, float]:
    """Return (tiers, max_bs, gamma, decay, hyst, prior_p, prior_w) for Adaptive-K."""
    raw_tiers = os.environ.get("VLLM_METAX_ADAPTIVE_K_TIERS", "4,5,6,7,9,11")
    tiers_list: list[int] = []
    for tok in raw_tiers.split(","):
        tok = tok.strip()
        if not tok:
            continue
        val = int(tok)
        if 2 <= val <= max_num_spec_tokens:
            tiers_list.append(val)
    tiers = tuple(sorted(set(tiers_list)))
    max_bs = int(os.environ.get("VLLM_METAX_ADAPTIVE_K_MAX_BS", "8"))
    gamma = float(os.environ.get("VLLM_METAX_ADAPTIVE_K_GAMMA", "0.115"))
    decay = float(os.environ.get("VLLM_METAX_ADAPTIVE_K_DECAY", "0.65"))
    hyst = float(os.environ.get("VLLM_METAX_ADAPTIVE_K_HYST", "0.003"))
    prior_p = float(os.environ.get("VLLM_METAX_ADAPTIVE_K_PRIOR_P", "0.80"))
    prior_w = float(os.environ.get("VLLM_METAX_ADAPTIVE_K_PRIOR_W", "1.5"))
    return tiers, max_bs, gamma, decay, hyst, prior_p, prior_w


def _adaptive_k_score(k: int, p: float, gamma: float) -> float:
    if p >= 0.9999:
        expected_tau = float(k + 1)
    else:
        expected_tau = (1.0 - (p ** (k + 1))) / (1.0 - p)
    return expected_tau / (1.0 + gamma * k)


def select_adaptive_k(
    p_hat: float,
    tiers: tuple[int, ...],
    gamma: float,
    last_k: int | None = None,
    hyst: float = 0.003,
) -> int:
    """Choose throughput-optimal k in `tiers` via SpecDec++ marginal cost-benefit."""
    p = min(max(p_hat, 0.05), 0.9999)
    best_k = tiers[0]
    best_score = _adaptive_k_score(best_k, p, gamma)
    for k in tiers[1:]:
        sc = _adaptive_k_score(k, p, gamma)
        if sc > best_score:
            best_score = sc
            best_k = k
    if last_k is not None and last_k in tiers:
        last_score = _adaptive_k_score(last_k, p, gamma)
        if best_score <= (1.0 + hyst) * last_score:
            return last_k
    return best_k


def validate_and_normalize_dynamic_sd_schedule(
    num_speculative_tokens_per_batch_size: object,
) -> DynamicSDSchedule:
    """Validate and normalize a Dynamic SD batch-size schedule.

    The schedule is expressed as a list of inclusive ranges:

    ``[(range_start, range_end, num_speculative_tokens), ...]``
    """
    if num_speculative_tokens_per_batch_size is None:
        raise ValueError(
            "num_speculative_tokens_per_batch_size is required for "
            "dynamic speculative decoding."
        )
    if not isinstance(num_speculative_tokens_per_batch_size, list):
        raise ValueError(
            "num_speculative_tokens_per_batch_size must be a non-empty list of "
            "(range_start, range_end, num_speculative_tokens) entries."
        )
    if not num_speculative_tokens_per_batch_size:
        raise ValueError("num_speculative_tokens_per_batch_size must not be empty.")

    parsed_schedule: DynamicSDSchedule = []
    for entry in num_speculative_tokens_per_batch_size:
        if not isinstance(entry, list | tuple) or len(entry) != 3:
            raise ValueError(
                "Each num_speculative_tokens_per_batch_size entry must be a "
                "3-item sequence: (range_start, range_end, num_speculative_tokens)."
            )

        range_start, range_end, num_speculative_tokens = (
            int(entry[0]),
            int(entry[1]),
            int(entry[2]),
        )

        if range_start <= 0 or range_end <= 0:
            raise ValueError(
                f"Batch-size range ({range_start}, {range_end}) must be positive."
            )
        if range_start > range_end:
            raise ValueError(
                "Batch-size range start must be <= end for "
                f"({range_start}, {range_end}, {num_speculative_tokens})."
            )
        if num_speculative_tokens < 0:
            raise ValueError(
                "num_speculative_tokens_per_batch_size values must be >= 0."
            )

        parsed_schedule.append((range_start, range_end, num_speculative_tokens))

    parsed_schedule.sort(key=lambda entry: entry[0])

    previous_end = 0
    for range_start, range_end, _ in parsed_schedule:
        if range_start <= previous_end:
            raise ValueError("Batch-size ranges must be non-overlapping and sorted.")
        previous_end = range_end

    first_range_start = parsed_schedule[0][0]
    if first_range_start != 1:
        raise ValueError(
            "The first batch-size range must start at 1 so every runtime "
            "batch size has a defined schedule."
        )

    return parsed_schedule


def build_dynamic_sd_schedule_lookup(
    num_speculative_tokens_per_batch_size: object,
    vllm_max_batch_size: int,
    vllm_num_speculative_tokens: int,
) -> list[int]:
    """Expand the configured schedule into a dense batch_size -> K lookup.

    "dense_schedule" means a 1-indexed lookup table where index ``batch_size``
    stores the exact K to use for that runtime batch size. This lets the
    scheduler do a simple array lookup instead of searching the configured
    ranges on every scheduling step.
    """
    if vllm_max_batch_size <= 0:
        raise ValueError("vllm_max_batch_size must be > 0.")
    if vllm_num_speculative_tokens <= 0:
        raise ValueError("vllm_num_speculative_tokens must be > 0.")

    parsed_schedule = validate_and_normalize_dynamic_sd_schedule(
        num_speculative_tokens_per_batch_size
    )

    # Index 0 is intentionally unused so that valid runtime batch sizes can be
    # looked up directly as dense_schedule[batch_size].
    dense_schedule = [0] * (vllm_max_batch_size + 1)
    next_batch_size = 1
    last_num_speculative_tokens: int | None = None

    for range_start, range_end, num_speculative_tokens in parsed_schedule:
        if range_start > next_batch_size and last_num_speculative_tokens is not None:
            # Fill any gap before the next configured range by carrying forward
            # the previous K. For example, [(1, 16, 3), (32, 128, 2)] should map
            # batch sizes 17-31 to K=3.
            for batch_size in range(
                next_batch_size,
                min(range_start, vllm_max_batch_size + 1),
            ):
                dense_schedule[batch_size] = min(
                    vllm_num_speculative_tokens,
                    last_num_speculative_tokens,
                )

        # Fill the current configured inclusive range with its K value.
        for batch_size in range(
            max(range_start, next_batch_size),
            min(range_end, vllm_max_batch_size) + 1,
        ):
            dense_schedule[batch_size] = min(
                vllm_num_speculative_tokens,
                num_speculative_tokens,
            )

        next_batch_size = max(next_batch_size, range_end + 1)
        last_num_speculative_tokens = num_speculative_tokens

        if next_batch_size > vllm_max_batch_size:
            break

    if last_num_speculative_tokens is None:
        raise ValueError(
            "num_speculative_tokens_per_batch_size must contain at least "
            "one valid batch-size range."
        )

    # Fill the tail after the final configured range by carrying forward the
    # last K through vllm_max_batch_size.
    for batch_size in range(next_batch_size, vllm_max_batch_size + 1):
        dense_schedule[batch_size] = min(
            vllm_num_speculative_tokens,
            last_num_speculative_tokens,
        )

    return dense_schedule
