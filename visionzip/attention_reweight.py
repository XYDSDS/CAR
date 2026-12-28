#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
attention_reweight.py

Layer-wise count-aware text-key attention logit reweighting + per-layer V/NV statistics for
LLaVA / VisionZip.

This file supports three independent functions:

1. Reweighting selected decoder layers only:
       attn_logits[..., text_key_positions] = x - beta * log(N0 / N)

   The selected layers are controlled by `reweight_layers`, e.g.
       all / none / early / mid / late / mid_late / last / 20-31 / 0,1,20-31

2. Collecting per-layer V/NV statistics for all patched layers:
       V/NV = visual-key attention mass / non-visual-key attention mass

3. Dropping visual-token keys from the final N decoder layers:
       attn_logits[..., visual_key_positions] = -inf

   This can be used together with reweighting.

Important:
  - All decoder layers are patched so that V/NV can be collected for every layer.
  - Reweighting is applied only when:
        beta * log(N0 / N) > 0
        and the current layer has a positive reweight profile weight
  - V/NV statistics are collected after softmax, regardless of whether that
    specific layer is selected for reweighting.
  - The optimized reweight path uses contiguous in-place slices and does not
    allocate a full attention-sized boolean mask or clone the attention logits.
"""

import csv
import glob
import math
import os
import types
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

try:
    from transformers.models.llama.modeling_llama import repeat_kv
except Exception:
    repeat_kv = None


# =========================================================
# 1. Robust accessors
# =========================================================

def get_by_path(obj: Any, path: str) -> Optional[Any]:
    cur = obj
    for part in path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def get_llm_decoder(model) -> Any:
    for path in [
        "language_model.model",
        "language_model.base_model.model",
        "language_model",
        "model.language_model.model",
        "model.language_model",
        "model.model",
        "model",
    ]:
        obj = get_by_path(model, path)
        if obj is not None and hasattr(obj, "layers"):
            return obj

    for _, module in model.named_modules():
        if hasattr(module, "layers") and isinstance(getattr(module, "layers"), torch.nn.ModuleList):
            name = module.__class__.__name__.lower()
            if not any(bad in name for bad in ["vision", "clip", "siglip"]):
                return module

    raise AttributeError("Cannot find underlying LLM decoder with .layers")


def get_layer_self_attention(layer) -> Any:
    for name in ["self_attn", "self_attention", "attention"]:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise AttributeError(f"Cannot find self-attention module in {layer.__class__.__name__}")


# =========================================================
# 2. Layer selection
# =========================================================

def parse_layer_selection(layer_spec: str, num_layers: int) -> Set[int]:
    """
    Parse layer selection string into a set of 0-based layer indices.

    Supported:
      all
      none
      early       first 1/3
      mid         middle 1/3
      late        last 1/3
      mid_late    last 1/2
      last        final layer
      20-31
      0,1,20-31
    """
    spec = str(layer_spec or "all").strip().lower()
    spec = spec.replace(" ", "")
    spec = spec.replace("+", ",")  # allow lmms-eval-safe layer separator

    if spec in {"", "all"}:
        return set(range(num_layers))

    if spec == "none":
        return set()

    if spec == "early":
        end = max(1, num_layers // 3)
        return set(range(0, end))

    if spec == "mid":
        start = num_layers // 3
        end = max(start + 1, (2 * num_layers) // 3)
        return set(range(start, end))

    if spec == "late":
        start = (2 * num_layers) // 3
        return set(range(start, num_layers))

    if spec in {"mid_late", "mid-late", "middle_late", "middle-late"}:
        start = num_layers // 2
        return set(range(start, num_layers))

    if spec == "last":
        return {num_layers - 1}

    selected: Set[int] = set()

    for part in spec.split(","):
        if not part:
            continue

        if "-" in part:
            left, right = part.split("-", 1)
            if left == "" or right == "":
                raise ValueError(f"Invalid layer range: {part!r}")
            a = int(left)
            b = int(right)
            if a > b:
                a, b = b, a
            for i in range(a, b + 1):
                if 0 <= i < num_layers:
                    selected.add(i)
                else:
                    raise ValueError(f"Layer index {i} out of range [0, {num_layers - 1}]")
        else:
            i = int(part)
            if 0 <= i < num_layers:
                selected.add(i)
            else:
                raise ValueError(f"Layer index {i} out of range [0, {num_layers - 1}]")

    if not selected and spec not in {"none"}:
        raise ValueError(f"No valid layers selected from spec={layer_spec!r}")

    return selected




# =========================================================
# 2.1 Causal Gaussian profile estimation
# =========================================================

def _env_first(names: List[str], default: Optional[str] = None) -> Optional[str]:
    """Return the first non-empty environment variable among names."""
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip() != "":
            return str(value).strip()
    return default


def _env_float(names: List[str], default: float) -> float:
    value = _env_first(names, None)
    if value is None:
        return float(default)
    return float(value)


def _split_dataset_prefix(layer_spec: str) -> Tuple[Optional[str], str]:
    """
    Allow a compact syntax such as:
        gqa:12-17
        chartqa:24-29

    If no dataset prefix is found, return (None, layer_spec).
    """
    spec = str(layer_spec or "").strip()
    if ":" not in spec:
        return None, spec

    left, right = spec.split(":", 1)
    left = left.strip()
    right = right.strip()

    # A normal layer range should not contain a dataset prefix. Treat numeric left
    # sides as part of the layer spec rather than a dataset name.
    if left and not left.replace("_", "").replace("-", "").isdigit():
        return left.lower(), right

    return None, spec


def _parse_contiguous_layer_range(layer_spec: str, num_layers: int) -> Tuple[int, int]:
    """Parse a layer range used for causal Gaussian fitting."""
    selected = sorted(parse_layer_selection(layer_spec, num_layers))
    if not selected:
        raise ValueError(f"No valid layer range selected from {layer_spec!r}.")

    expected = list(range(selected[0], selected[-1] + 1))
    if selected != expected:
        raise ValueError(
            "Causal Gaussian fitting expects one contiguous layer range, "
            f"but got {layer_spec!r} -> {selected}."
        )
    return int(selected[0]), int(selected[-1])


def _find_causal_summary_file(dataset: Optional[str], causal_root: str) -> str:
    """
    Locate vdrop_summary.csv for a dataset without changing the model wrapper.

    Priority:
      1. Explicit env path: ATTN_CAUSAL_SUMMARY / ATTN_REWEIGHT_CAUSAL_SUMMARY.
      2. Exact d/c env path when ATTN_CAUSAL_DOMINANT and ATTN_CAUSAL_CONTEXTUAL exist.
      3. Glob under causal_root: vdrop_{dataset}_*/vdrop_summary.csv.

    This intentionally lives in attention_reweight.py, so the registered model class
    does not need to be modified.
    """
    explicit = _env_first(
        [
            "ATTN_CAUSAL_SUMMARY",
            "ATTN_REWEIGHT_CAUSAL_SUMMARY",
            "ATTN_CAUSAL_SUMMARY_CSV",
            "ATTN_REWEIGHT_CAUSAL_SUMMARY_CSV",
        ],
        None,
    )
    if explicit:
        explicit = os.path.expanduser(explicit)
        if os.path.isfile(explicit):
            return explicit
        raise FileNotFoundError(f"Explicit causal summary file does not exist: {explicit}")

    if dataset is None or str(dataset).strip() == "":
        raise ValueError(
            "Causal Gaussian profile requires a dataset name. Set one of: "
            "ATTN_REWEIGHT_DATASET, ATTN_CAUSAL_DATASET, or use reweight_layers='gqa:12-17'."
        )

    dataset = str(dataset).strip().lower()
    root = os.path.expanduser(str(causal_root or "outputs"))

    dominant = _env_first(["ATTN_CAUSAL_DOMINANT", "ATTN_DOMINANT", "DOMINANT"], None)
    contextual = _env_first(["ATTN_CAUSAL_CONTEXTUAL", "ATTN_CONTEXTUAL", "CONTEXTUAL"], None)
    if dominant is not None and contextual is not None:
        exact = os.path.join(
            root,
            f"vdrop_{dataset}_d{dominant}_c{contextual}",
            "vdrop_summary.csv",
        )
        if os.path.isfile(exact):
            return exact

    patterns = [
        os.path.join(root, f"vdrop_{dataset}_*", "vdrop_summary.csv"),
        os.path.join(root, f"vdrop_{dataset}*", "vdrop_summary.csv"),
        os.path.join(root, "**", f"vdrop_{dataset}_*", "vdrop_summary.csv"),
        os.path.join(root, "**", f"vdrop_{dataset}*", "vdrop_summary.csv"),
    ]

    matches: List[str] = []
    for pattern in patterns:
        matches.extend(glob.glob(pattern, recursive=True))

    # Deduplicate and sort for deterministic behavior.
    matches = sorted(set(os.path.abspath(m) for m in matches if os.path.isfile(m)))

    if len(matches) == 1:
        return matches[0]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Cannot locate vdrop_summary.csv for dataset={dataset!r} under root={root!r}. "
            "Set ATTN_CAUSAL_SUMMARY to the exact CSV path if needed."
        )

    raise RuntimeError(
        "Multiple causal summary files matched. Please set ATTN_CAUSAL_SUMMARY explicitly.\n"
        + "\n".join(matches[:20])
        + ("\n..." if len(matches) > 20 else "")
    )


def _read_vdrop_accuracy_rows(summary_path: str) -> List[Tuple[int, float]]:
    """
    Read rows as (drop_v_layers, acc). Supports common column aliases.
    """
    k_aliases = [
        "drop_v_layers",
        "vdrop_final_layers",
        "drop_final_visual_layers",
        "drop_last_visual_layers",
        "drop_final_v_layers",
        "drop_layers",
        "drop",
        "k",
    ]
    acc_aliases = ["acc", "accuracy", "score", "mean_acc", "exact_match", "em"]

    with open(summary_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {summary_path}")

        lower_to_orig = {name.strip().lower(): name for name in reader.fieldnames}
        k_col = next((lower_to_orig[a] for a in k_aliases if a in lower_to_orig), None)
        acc_col = next((lower_to_orig[a] for a in acc_aliases if a in lower_to_orig), None)

        if k_col is None or acc_col is None:
            raise ValueError(
                f"Cannot find required columns in {summary_path}. "
                f"Found columns={reader.fieldnames}. "
                f"Need one of k={k_aliases}, acc={acc_aliases}."
            )

        rows: List[Tuple[int, float]] = []
        for row in reader:
            if row.get(k_col, None) in {None, ""} or row.get(acc_col, None) in {None, ""}:
                continue
            k = int(float(str(row[k_col]).strip()))
            acc = float(str(row[acc_col]).strip())
            rows.append((k, acc))

    # If a CSV has repeated k values, keep the last occurrence after sorting by input order.
    dedup: Dict[int, float] = {}
    for k, acc in rows:
        dedup[int(k)] = float(acc)

    rows = sorted(dedup.items(), key=lambda x: x[0])
    if len(rows) < 2:
        raise ValueError(f"Need at least two vdrop rows to estimate causal Gaussian: {summary_path}")
    return rows


def _estimate_causal_moments_from_vdrop(
    rows: List[Tuple[int, float]],
    fit_range: Tuple[int, int],
    num_layers: int,
    fit_min_layer: int,
    coverage_z: float,
    sigma_min: float,
) -> Tuple[float, float, float, float, Dict[int, float]]:
    """
    Estimate Gaussian center and width from marginal causal drops.

    The user-provided range is used only as the causal observation region for
    moment estimation. The final Gaussian profile is still evaluated on *all*
    layers, so out-of-range layers receive small but non-zero weights.
    """
    layer_mass: Dict[int, float] = {int(i): 0.0 for i in range(num_layers)}

    for (prev_k, prev_acc), (cur_k, cur_acc) in zip(rows[:-1], rows[1:]):
        prev_k = int(prev_k)
        cur_k = int(cur_k)
        if cur_k <= prev_k:
            continue

        lo = max(0, int(num_layers) - cur_k)
        hi = min(int(num_layers) - 1, int(num_layers) - prev_k - 1)
        if lo > hi:
            continue

        # Positive marginal accuracy degradation caused by newly suppressing this block.
        effect = max(float(prev_acc) - float(cur_acc), 0.0)
        if effect <= 0.0:
            continue

        per_layer = effect / float(hi - lo + 1)
        for layer_idx in range(lo, hi + 1):
            layer_mass[int(layer_idx)] += float(per_layer)

    a, b = fit_range
    a = max(int(a), int(fit_min_layer), 0)
    b = min(int(b), int(num_layers) - 1)
    if a > b:
        raise ValueError(
            f"Causal fit range is empty after applying fit_min_layer={fit_min_layer}: {fit_range}"
        )

    layers = list(range(a, b + 1))
    masses = [max(float(layer_mass.get(l, 0.0)), 0.0) for l in layers]
    total = float(sum(masses))

    if total <= 1e-12:
        # Robust fallback: if all marginal drops in the range are non-positive,
        # use the geometric center and a range-based bandwidth.
        mu = 0.5 * (float(a) + float(b))
        sigma_moment = 0.0
    else:
        mu = sum(float(l) * m for l, m in zip(layers, masses)) / total
        variance = sum(m * ((float(l) - mu) ** 2) for l, m in zip(layers, masses)) / total
        sigma_moment = math.sqrt(max(float(variance), 0.0))

    z = max(float(coverage_z), 1e-6)
    sigma_band = max(abs(mu - float(a)), abs(float(b) - mu)) / z
    sigma = max(float(sigma_moment), float(sigma_band), float(sigma_min))

    return float(mu), float(sigma), float(sigma_moment), float(sigma_band), layer_mass


def build_causal_gaussian_reweight_weights(
    num_layers: int,
    reweight_layers: str,
    reweight_min_weight: float = 0.0,
) -> Dict[int, float]:
    """
    Build causal truncated Gaussian reweight profile.

    Difference from original causal_gaussian:

    Original:
        Gaussian is applied to all decoder layers.

    New:
        Gaussian is only activated inside causal range.

    Example:
        reweight_layers="8-17"

    Result:

        layer:
        0-7       -> 0
        8-17      -> Gaussian weight
        18-31     -> 0

    Formula:

        w_l =
        exp(-(l-mu)^2/(2*sigma^2)),  l in [a,b]

        0, otherwise

    """

    dataset_from_spec, range_spec_from_spec = _split_dataset_prefix(
        str(reweight_layers or "")
    )

    dataset = dataset_from_spec or _env_first(
        [
            "ATTN_REWEIGHT_DATASET",
            "ATTN_CAUSAL_DATASET",
            "CAUSAL_DATASET",
            "DATASET",
        ],
        None,
    )


    causal_range_spec = _env_first(
        [
            "ATTN_REWEIGHT_CAUSAL_RANGE",
            "ATTN_CAUSAL_RANGE",
            "ATTN_GAUSSIAN_RANGE",
        ],
        range_spec_from_spec,
    )


    causal_root = _env_first(
        [
            "ATTN_CAUSAL_ROOT",
            "ATTN_REWEIGHT_CAUSAL_ROOT"
        ],
        "outputs",
    )


    fit_min_layer = int(
        _env_float(
            [
                "ATTN_CAUSAL_MIN_LAYER",
                "ATTN_REWEIGHT_CAUSAL_MIN_LAYER"
            ],
            4.0,
        )
    )


    coverage_z = _env_float(
        [
            "ATTN_CAUSAL_COVERAGE_Z",
            "ATTN_REWEIGHT_CAUSAL_COVERAGE_Z"
        ],
        2.0,
    )


    sigma_min = _env_float(
        [
            "ATTN_CAUSAL_SIGMA_MIN",
            "ATTN_REWEIGHT_CAUSAL_SIGMA_MIN"
        ],
        1.0,
    )


    if causal_range_spec is None:
        raise ValueError(
            "Causal truncated Gaussian requires range, "
            "e.g. 8-17"
        )


    fit_range = _parse_contiguous_layer_range(
        str(causal_range_spec),
        int(num_layers)
    )


    summary_path = _find_causal_summary_file(
        dataset=dataset,
        causal_root=str(causal_root)
    )


    rows = _read_vdrop_accuracy_rows(summary_path)


    mu, sigma, sigma_moment, sigma_band, layer_mass = (
        _estimate_causal_moments_from_vdrop(
            rows=rows,
            fit_range=fit_range,
            num_layers=int(num_layers),
            fit_min_layer=int(fit_min_layer),
            coverage_z=float(coverage_z),
            sigma_min=float(sigma_min),
        )
    )


    range_a, range_b = fit_range


    # ================================================
    # New:
    # causal truncated Gaussian
    # ================================================

    weights = {}

    for layer in range(num_layers):

        if layer < range_a or layer > range_b:

            # outside causal region
            weights[layer] = 0.0

        else:

            w = math.exp(
                -(
                    (float(layer)-mu)**2
                )
                /
                (
                    2.0*sigma*sigma
                )
            )

            weights[layer] = float(w)



    # normalize peak = 1

    max_w = max(weights.values())

    if max_w > 0:

        for layer in weights:

            weights[layer] /= max_w



    # optional tiny-weight pruning
    min_w = float(reweight_min_weight)

    for layer in weights:

        if weights[layer] < min_w:

            weights[layer] = 0.0



    preview = ", ".join(
        f"{i}:{weights[i]:.4f}"
        for i in range(num_layers)
    )


    print(
        "[CausalTruncatedGaussianReweight] "
        f"dataset={dataset} | "
        f"summary={summary_path} | "
        f"causal_range={range_a}-{range_b} | "
        f"mu={mu:.4f} | "
        f"sigma={sigma:.4f} | "
        f"sigma_moment={sigma_moment:.4f} | "
        f"sigma_band={sigma_band:.4f} | "
        f"weights=[{preview}]",
        flush=True,
    )


    return {
        int(k):float(v)
        for k,v in weights.items()
    }


def build_layer_reweight_weights(
    num_layers: int,
    reweight_layers: str = "all",
    reweight_profile: str = "hard",
    reweight_mean: Optional[float] = None,
    reweight_variance: Optional[float] = None,
    reweight_sigma: Optional[float] = None,
    reweight_min_weight: float = 0.0,
) -> Dict[int, float]:
    """
    Build a layer-wise reweight profile w_l in [0, 1].

    The actual logit suppression used in layer l is:
        gamma_l = base_text_bias * w_l

    In the lmms-eval wrapper, base_text_bias is normally:
        beta * log(N0 / N)

    Supported profiles:
      hard:
        w_l = 1 for layers selected by `reweight_layers`, otherwise 0.
        This exactly reproduces the old behavior.

      gaussian / normal / rbf:
        w_l = exp(-(l - mu)^2 / (2 * sigma^2)), normalized so max_l w_l = 1.
        `reweight_mean` chooses the center layer mu.
        Either `reweight_variance` (=sigma^2) or `reweight_sigma` can be provided.

      causal_gaussian / causal_normal / causal_rbf:
        Estimate mu and sigma automatically from a causal vdrop_summary.csv and
        a user-provided causal range. The range is used only to estimate the
        moments; the final Gaussian is evaluated on all layers, so out-of-range
        layers receive small but non-zero weights by default.

    `reweight_min_weight` can be used to prune tiny Gaussian tails to zero.
    Keep it at 0.0 if every layer should keep a non-zero Gaussian value.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")

    profile = str(reweight_profile or "hard").strip().lower().replace("-", "_")
    min_w = float(reweight_min_weight)
    if min_w < 0:
        raise ValueError("reweight_min_weight must be non-negative.")

    if profile in {"hard", "window", "rect", "rectangle", "rectangular"}:
        selected = parse_layer_selection(reweight_layers, num_layers)
        return {int(i): (1.0 if i in selected else 0.0) for i in range(num_layers)}

    if profile in {"causal_gaussian", "causal_normal", "causal_rbf","causal_truncated_gaussian",
    "causal_tgaussian"}:
        return build_causal_gaussian_reweight_weights(
            num_layers=num_layers,
            reweight_layers=reweight_layers,
            reweight_min_weight=min_w,
        )

    if profile in {"gaussian", "normal", "rbf"}:
        if reweight_mean is None:
            # Fall back to the center of reweight_layers if the user did not pass mu.
            selected = sorted(parse_layer_selection(reweight_layers, num_layers))
            if not selected:
                return {int(i): 0.0 for i in range(num_layers)}
            mu = 0.5 * (float(selected[0]) + float(selected[-1]))
        else:
            mu = float(reweight_mean)

        if reweight_sigma is not None:
            sigma = float(reweight_sigma)
        elif reweight_variance is not None:
            variance = float(reweight_variance)
            if variance <= 0:
                raise ValueError("reweight_variance must be positive for Gaussian profile.")
            sigma = math.sqrt(variance)
        else:
            raise ValueError(
                "Gaussian reweight profile requires either reweight_sigma or reweight_variance."
            )

        if sigma <= 0:
            raise ValueError("reweight_sigma must be positive for Gaussian profile.")

        layers = list(range(num_layers))
        weights = [math.exp(-((float(i) - mu) ** 2) / (2.0 * sigma * sigma)) for i in layers]
        max_w = max(weights) if weights else 0.0
        if max_w <= 0:
            return {int(i): 0.0 for i in layers}

        # Normalize so that text_bias remains the maximum beta/gamma at the peak layer.
        weights = [w / max_w for w in weights]
        weights = [w if w >= min_w else 0.0 for w in weights]
        return {int(i): float(w) for i, w in zip(layers, weights)}

    raise ValueError(
        f"Unknown reweight_profile={reweight_profile!r}. "
        "Use hard/window, gaussian/normal/rbf, or causal_gaussian/causal_normal/causal_rbf."
    )


def _layer_is_selected_for_reweight(root_model, layer_idx: int) -> bool:
    weights = getattr(root_model, "_vzip_reweight_layer_weights", None)
    if weights is not None:
        return float(weights.get(int(layer_idx), 0.0)) > 0.0

    selected = getattr(root_model, "_vzip_reweight_layer_set", None)
    if selected is None:
        return True
    return int(layer_idx) in selected


def _get_layer_reweight_gamma(root_model, ctx: Dict[str, Any], layer_idx: int) -> float:
    """
    Return the actual gamma_l for the current layer.

    Old hard-window behavior:
        gamma_l = ctx["text_bias"] if layer is selected else 0

    New Gaussian behavior:
        gamma_l = ctx["text_bias"] * w_l
    """
    base_gamma = float(ctx.get("text_bias", 0.0))
    if base_gamma <= 0:
        return 0.0

    weights = getattr(root_model, "_vzip_reweight_layer_weights", None)
    if weights is not None:
        return base_gamma * float(weights.get(int(layer_idx), 0.0))

    if not _layer_is_selected_for_reweight(root_model, int(layer_idx)):
        return 0.0
    return base_gamma


def build_final_layer_drop_set(num_layers: int, final_layers: int = 0) -> Set[int]:
    """
    Select the final N decoder layers for visual-token key dropping.

    final_layers=4 on a 32-layer model means layers {28, 29, 30, 31}.
    final_layers<=0 disables visual dropping.
    If final_layers exceeds num_layers, it is clamped to num_layers.
    """
    n = int(final_layers or 0)
    if n <= 0:
        return set()
    n = min(n, int(num_layers))
    return set(range(int(num_layers) - n, int(num_layers)))


def _layer_is_selected_for_visual_drop(root_model, layer_idx: int) -> bool:
    selected = getattr(root_model, "_vzip_visual_drop_layer_set", None)
    if not selected:
        return False
    return int(layer_idx) in selected


# =========================================================
# 3. Per-call context
# =========================================================

def find_image_token_span(input_ids: torch.Tensor, image_token_index: int) -> Tuple[int, int]:
    """
    Locate the <image> placeholder span in unmerged input_ids.
    """
    ids = input_ids[0] if input_ids.dim() == 2 else input_ids
    image_pos = torch.nonzero(ids == image_token_index, as_tuple=False).squeeze(-1)

    if image_pos.numel() == 0:
        raise RuntimeError(
            "No IMAGE_TOKEN_INDEX found in input_ids. "
            "Please check prompt construction and tokenizer_image_token()."
        )

    if image_pos.numel() > 1:
        diffs = image_pos[1:] - image_pos[:-1]
        if not torch.all(diffs == 1):
            raise RuntimeError(f"Non-contiguous image token positions: {image_pos[:30].tolist()}")

    return int(image_pos[0].item()), int(image_pos[-1].item()) + 1


def make_text_bias_context(
    input_ids: torch.Tensor,
    image_token_index: int,
    num_visual_tokens: int,
    prompt_input_len: Optional[int],
    text_bias: float,
    key_scope: str,
    query_scope: str,
    collect_vnv: bool = False,
    stats_query_scope: str = "answer",
) -> Dict[str, Any]:
    """
    Construct merged-sequence spans from unmerged input_ids.

    After LLaVA multimodal merge:
      [tokens before <image>] + [visual tokens] + [tokens after <image>]

    prompt_end is the end position of prompt tokens after visual-token insertion.
    In teacher-forcing NTP forward, answer tokens start at prompt_end.
    """
    if num_visual_tokens <= 0:
        raise ValueError(f"num_visual_tokens must be positive, got {num_visual_tokens}")

    image_start, image_end = find_image_token_span(input_ids, image_token_index)
    image_span_len = image_end - image_start

    if prompt_input_len is None:
        prompt_input_len = int(input_ids.shape[-1])

    visual_start = image_start
    visual_end = visual_start + int(num_visual_tokens)
    prompt_end = int(prompt_input_len) - image_span_len + int(num_visual_tokens)

    return {
        "enabled": True,
        "visual_start": int(visual_start),
        "visual_end": int(visual_end),
        "prompt_end": int(prompt_end),
        "text_bias": float(text_bias),
        "key_scope": str(key_scope).lower(),
        "query_scope": str(query_scope).lower(),
        "collect_vnv": bool(collect_vnv),
        "stats_query_scope": str(stats_query_scope).lower(),
    }


def set_text_attention_bias_context(
    model,
    input_ids: torch.Tensor,
    image_token_index: int,
    num_visual_tokens: int,
    prompt_input_len: Optional[int] = None,
    text_bias: Optional[float] = None,
    key_scope: Optional[str] = None,
    query_scope: Optional[str] = None,
    collect_vnv: Optional[bool] = None,
    stats_query_scope: Optional[str] = None,
) -> Dict[str, Any]:
    defaults = getattr(model, "_vzip_text_bias_defaults", {})
    ctx = make_text_bias_context(
        input_ids=input_ids,
        image_token_index=image_token_index,
        num_visual_tokens=num_visual_tokens,
        prompt_input_len=prompt_input_len,
        text_bias=float(text_bias if text_bias is not None else defaults.get("text_bias", 0.0)),
        key_scope=str(key_scope if key_scope is not None else defaults.get("key_scope", "all_text")),
        query_scope=str(query_scope if query_scope is not None else defaults.get("query_scope", "all_queries")),
        collect_vnv=bool(collect_vnv if collect_vnv is not None else defaults.get("collect_vnv", False)),
        stats_query_scope=str(
            stats_query_scope if stats_query_scope is not None else defaults.get("stats_query_scope", "answer")
        ),
    )
    model._vzip_text_bias_context = ctx
    return ctx


@contextmanager
def text_attention_bias_context(
    model,
    input_ids: torch.Tensor,
    image_token_index: int,
    num_visual_tokens: int,
    prompt_input_len: Optional[int] = None,
    text_bias: Optional[float] = None,
    key_scope: Optional[str] = None,
    query_scope: Optional[str] = None,
    collect_vnv: Optional[bool] = None,
    stats_query_scope: Optional[str] = None,
):
    old_ctx = getattr(model, "_vzip_text_bias_context", None)

    set_text_attention_bias_context(
        model=model,
        input_ids=input_ids,
        image_token_index=image_token_index,
        num_visual_tokens=num_visual_tokens,
        prompt_input_len=prompt_input_len,
        text_bias=text_bias,
        key_scope=key_scope,
        query_scope=query_scope,
        collect_vnv=collect_vnv,
        stats_query_scope=stats_query_scope,
    )

    try:
        yield
    finally:
        model._vzip_text_bias_context = old_ctx


# =========================================================
# 4. Reweight masks
# =========================================================

def _build_key_text_mask(ctx: Dict[str, Any], key_len: int, device) -> torch.Tensor:
    """
    Return [key_len] bool mask. True means this key logit is penalized.
    """
    visual_start = int(ctx["visual_start"])
    visual_end = int(ctx["visual_end"])
    prompt_end = int(ctx["prompt_end"])
    key_scope = str(ctx.get("key_scope", "all_text")).lower()

    mask = torch.zeros((key_len,), dtype=torch.bool, device=device)

    if key_scope == "prompt_text":
        if visual_start > 0:
            mask[:min(visual_start, key_len)] = True

        right_start = max(visual_end, 0)
        right_end = min(prompt_end, key_len)
        if right_start < right_end:
            mask[right_start:right_end] = True

    elif key_scope == "all_text":
        mask[:] = True
        v0 = max(0, min(visual_start, key_len))
        v1 = max(0, min(visual_end, key_len))
        if v0 < v1:
            mask[v0:v1] = False

    else:
        raise ValueError(f"Unknown key_scope={key_scope!r}. Use prompt_text or all_text.")

    return mask


def _build_key_visual_mask(ctx: Dict[str, Any], key_len: int, device) -> torch.Tensor:
    """
    Return [key_len] bool mask. True means this key is a visual token.
    Used by visual-token dropping in the selected final layers.
    """
    visual_start = int(ctx["visual_start"])
    visual_end = int(ctx["visual_end"])

    mask = torch.zeros((key_len,), dtype=torch.bool, device=device)
    v0 = max(0, min(visual_start, key_len))
    v1 = max(0, min(visual_end, key_len))
    if v0 < v1:
        mask[v0:v1] = True
    return mask


def _apply_visual_key_drop(root_model, attn_weights: torch.Tensor, layer_idx: int) -> torch.Tensor:
    """
    Completely remove visual-token keys from attention in selected final layers.

    Optimized implementation:
      - visual tokens form one contiguous key span;
      - update that slice in-place;
      - avoid allocating a full [B, H, Q, K] boolean mask and avoid cloning the
        complete attention-logit tensor.

    The patched module is intended for evaluation/inference, where attn_weights
    is a fresh matmul result and is not shared elsewhere before softmax.
    """
    if not _layer_is_selected_for_visual_drop(root_model, int(layer_idx)):
        return attn_weights

    ctx = getattr(root_model, "_vzip_text_bias_context", None)
    if not ctx or not ctx.get("enabled", False):
        return attn_weights

    key_len = int(attn_weights.shape[-1])
    visual_start = max(0, min(int(ctx["visual_start"]), key_len))
    visual_end = max(0, min(int(ctx["visual_end"]), key_len))
    if visual_start >= visual_end:
        return attn_weights

    neg_value = torch.finfo(attn_weights.dtype).min if torch.is_floating_point(attn_weights) else -1e9
    attn_weights[..., visual_start:visual_end].fill_(neg_value)
    return attn_weights


def _build_query_mask(ctx: Dict[str, Any], q_len: int, key_len: int, device) -> torch.Tensor:
    """
    Return [q_len] bool mask. True means this query row is modified by reweighting.

    query_scope:
      all_queries:
        modify every query row.
      text_queries:
        modify every non-visual query row.
      answer_queries:
        modify only query rows responsible for predicting answer tokens.

    Causal-LM alignment:
      If the first answer token is at merged position prompt_end, it is predicted
      by the query/logits at prompt_end - 1. Therefore answer_queries must include
      prompt_end - 1, otherwise one-token answers such as A/B/C/D in MMBench will
      not be affected during teacher-forcing NTP.
    """
    query_scope = str(ctx.get("query_scope", "all_queries")).lower()

    if query_scope == "all_queries":
        return torch.ones((q_len,), dtype=torch.bool, device=device)

    visual_start = int(ctx["visual_start"])
    visual_end = int(ctx["visual_end"])
    prompt_end = int(ctx["prompt_end"])

    q_start = max(0, key_len - q_len)
    q_positions = torch.arange(q_start, q_start + q_len, device=device)

    if query_scope == "text_queries":
        is_visual_query = (q_positions >= visual_start) & (q_positions < visual_end)
        return ~is_visual_query

    if query_scope == "answer_queries":
        first_answer_predictor = max(prompt_end - 1, 0)

        if key_len <= prompt_end:
            # Generation prefill: only prompt tokens are present, and the first
            # answer token is predicted by the final prompt query.
            return q_positions == first_answer_predictor

        if q_len == key_len:
            # Teacher-forcing full forward: sequence contains prompt + answer.
            # Supervised answer tokens at [prompt_end, ..., key_len-1] are
            # predicted by query rows [prompt_end-1, ..., key_len-2].
            return (q_positions >= first_answer_predictor) & (q_positions < key_len - 1)

        # Incremental generation with KV cache: q_len is usually 1 and the current
        # query predicts the next generated token. Once generation has started,
        # every such query is answer-related.
        return q_positions >= first_answer_predictor

    raise ValueError(
        f"Unknown query_scope={query_scope!r}. "
        "Use all_queries, text_queries, or answer_queries."
    )

def _clip_global_range_to_local(
    global_start: int,
    global_end: int,
    q_start: int,
    q_len: int,
) -> Optional[Tuple[int, int]]:
    """Map a half-open global sequence range to local query-row indices."""
    local_start = max(int(global_start) - int(q_start), 0)
    local_end = min(int(global_end) - int(q_start), int(q_len))
    if local_start >= local_end:
        return None
    return int(local_start), int(local_end)


def _get_text_key_ranges(ctx: Dict[str, Any], key_len: int) -> List[Tuple[int, int]]:
    """
    Return disjoint half-open key ranges receiving the text penalty.

    Using compact ranges avoids allocating a key mask and a broadcasted
    [B, H, Q, K] boolean tensor on every decoder layer.
    """
    visual_start = max(0, min(int(ctx["visual_start"]), int(key_len)))
    visual_end = max(0, min(int(ctx["visual_end"]), int(key_len)))
    prompt_end = max(0, min(int(ctx["prompt_end"]), int(key_len)))
    key_scope = str(ctx.get("key_scope", "all_text")).lower()

    ranges: List[Tuple[int, int]] = []
    if key_scope == "prompt_text":
        if visual_start > 0:
            ranges.append((0, visual_start))
        if visual_end < prompt_end:
            ranges.append((visual_end, prompt_end))
    elif key_scope == "all_text":
        if visual_start > 0:
            ranges.append((0, visual_start))
        if visual_end < key_len:
            ranges.append((visual_end, int(key_len)))
    else:
        raise ValueError(f"Unknown key_scope={key_scope!r}. Use prompt_text or all_text.")

    return [(a, b) for a, b in ranges if a < b]


def _get_query_ranges(ctx: Dict[str, Any], q_len: int, key_len: int) -> List[Tuple[int, int]]:
    """
    Return disjoint half-open local query-row ranges receiving reweighting.

    This is equivalent to `_build_query_mask`, but it represents the selected
    rows as at most two contiguous ranges and therefore avoids device-side mask
    construction, `torch.arange`, boolean comparisons, and mask broadcasting.
    """
    q_len = int(q_len)
    key_len = int(key_len)
    if q_len <= 0:
        return []

    query_scope = str(ctx.get("query_scope", "all_queries")).lower()
    if query_scope == "all_queries":
        return [(0, q_len)]

    visual_start = int(ctx["visual_start"])
    visual_end = int(ctx["visual_end"])
    prompt_end = int(ctx["prompt_end"])
    q_start = max(0, key_len - q_len)
    q_end = q_start + q_len

    if query_scope == "text_queries":
        ranges: List[Tuple[int, int]] = []
        left = _clip_global_range_to_local(q_start, min(q_end, visual_start), q_start, q_len)
        right = _clip_global_range_to_local(max(q_start, visual_end), q_end, q_start, q_len)
        if left is not None:
            ranges.append(left)
        if right is not None:
            ranges.append(right)
        return ranges

    if query_scope == "answer_queries":
        first_answer_predictor = max(prompt_end - 1, 0)

        if key_len <= prompt_end:
            # Generation prefill: one final prompt row predicts the first answer token.
            return_range = _clip_global_range_to_local(
                first_answer_predictor,
                first_answer_predictor + 1,
                q_start,
                q_len,
            )
            return [] if return_range is None else [return_range]

        if q_len == key_len:
            # Teacher-forcing full forward: exclude the final unsupervised row.
            answer_range = _clip_global_range_to_local(
                first_answer_predictor,
                key_len - 1,
                q_start,
                q_len,
            )
            return [] if answer_range is None else [answer_range]

        # Incremental generation: every current row at/after the answer boundary
        # predicts another generated token.
        answer_range = _clip_global_range_to_local(
            first_answer_predictor,
            q_end,
            q_start,
            q_len,
        )
        return [] if answer_range is None else [answer_range]

    raise ValueError(
        f"Unknown query_scope={query_scope!r}. "
        "Use all_queries, text_queries, or answer_queries."
    )


def _apply_text_key_bias(root_model, attn_weights: torch.Tensor, layer_idx: int) -> torch.Tensor:
    """
    Apply the layer-scaled text-key penalty before softmax.

    Optimized path:
      1. compute scalar gamma_l = base_gamma * GaussianWeight_l;
      2. represent selected query rows and text keys as a few contiguous slices;
      3. subtract gamma_l directly from those views in-place.

    Compared with the previous implementation, this avoids:
      - cloning the full [B, H, Q, K] attention tensor;
      - creating key/query boolean tensors on the GPU;
      - broadcasting a full four-dimensional boolean mask;
      - boolean gather/subtract/scatter operations.

    The mathematical operation is unchanged. Gaussian tails remain active on
    every layer whose weight is strictly positive; no layer is forced to zero
    unless `reweight_min_weight` was explicitly set by the caller.
    """
    ctx = getattr(root_model, "_vzip_text_bias_context", None)
    if not ctx or not ctx.get("enabled", False):
        return attn_weights

    gamma = _get_layer_reweight_gamma(root_model, ctx, int(layer_idx))
    if gamma <= 0.0:
        return attn_weights

    q_len = int(attn_weights.shape[-2])
    key_len = int(attn_weights.shape[-1])
    query_ranges = _get_query_ranges(ctx, q_len=q_len, key_len=key_len)
    if not query_ranges:
        return attn_weights

    key_ranges = _get_text_key_ranges(ctx, key_len=key_len)
    if not key_ranges:
        return attn_weights

    # attn_weights is a fresh QK^T result. The model patch is evaluation-oriented,
    # so changing it in-place before softmax is safe and saves one full-tensor copy.
    for q0, q1 in query_ranges:
        for k0, k1 in key_ranges:
            attn_weights[..., q0:q1, k0:k1].sub_(gamma)

    return attn_weights


# =========================================================
# 5. Per-layer V/NV statistics
# =========================================================

def reset_attention_vnv_stats(model) -> None:
    """Clear accumulated layer-wise V/NV statistics."""
    model._vzip_layer_vnv_stats = {}


def _ensure_stats_dict(root_model) -> Dict[int, Dict[str, float]]:
    if not hasattr(root_model, "_vzip_layer_vnv_stats") or root_model._vzip_layer_vnv_stats is None:
        root_model._vzip_layer_vnv_stats = {}
    return root_model._vzip_layer_vnv_stats


def _build_stats_query_mask(ctx: Dict[str, Any], q_len: int, key_len: int, device) -> torch.Tensor:
    """
    Return [q_len] bool mask. True means this query row is included in V/NV stats.

    stats_query_scope:
      answer:
        query rows that predict answer tokens. This includes prompt_end - 1,
        because the first answer token is predicted by the final prompt query.
      text_queries:
        all non-visual query positions.
      all_queries:
        every query position.
    """
    scope = str(ctx.get("stats_query_scope", "answer")).lower()

    if scope == "all_queries":
        return torch.ones((q_len,), dtype=torch.bool, device=device)

    visual_start = int(ctx["visual_start"])
    visual_end = int(ctx["visual_end"])
    prompt_end = int(ctx["prompt_end"])

    q_start = max(0, key_len - q_len)
    q_positions = torch.arange(q_start, q_start + q_len, device=device)

    if scope == "answer":
        first_answer_predictor = max(prompt_end - 1, 0)

        if key_len <= prompt_end:
            # Generation prefill: first answer token is predicted by the final
            # prompt query.
            return q_positions == first_answer_predictor

        if q_len == key_len:
            # Teacher-forcing full forward: supervised answer tokens are predicted
            # by query rows ending at key_len - 2. Exclude the final row because it
            # predicts the next token after the provided answer and is not supervised.
            return (q_positions >= first_answer_predictor) & (q_positions < key_len - 1)

        # Incremental generation with KV cache.
        return q_positions >= first_answer_predictor

    if scope == "text_queries":
        is_visual_query = (q_positions >= visual_start) & (q_positions < visual_end)
        return ~is_visual_query

    raise ValueError(f"Unknown stats_query_scope={scope!r}. Use answer/text_queries/all_queries.")

def _collect_layer_vnv_stats(root_model, layer_idx: int, attn_probs: torch.Tensor) -> None:
    """
    Accumulate visual-vs-nonvisual key attention mass for one layer.

    attn_probs: [B, H, Q, K], after softmax.
    """
    ctx = getattr(root_model, "_vzip_text_bias_context", None)
    if not ctx or not ctx.get("collect_vnv", False):
        return

    key_len = attn_probs.shape[-1]
    q_len = attn_probs.shape[-2]
    device = attn_probs.device

    visual_start = int(ctx["visual_start"])
    visual_end = int(ctx["visual_end"])

    v0 = max(0, min(visual_start, key_len))
    v1 = max(0, min(visual_end, key_len))
    if v0 >= v1:
        return

    q_mask = _build_stats_query_mask(ctx, q_len=q_len, key_len=key_len, device=device)
    if not bool(q_mask.any().item()):
        return

    key_visual_mask = torch.zeros((key_len,), dtype=torch.bool, device=device)
    key_visual_mask[v0:v1] = True
    key_nonvisual_mask = ~key_visual_mask

    selected = attn_probs[:, :, q_mask, :]  # [B, H, Q_selected, K]
    if selected.numel() == 0:
        return

    visual_mass = selected[..., key_visual_mask].sum().detach().float().cpu().item()
    nonvisual_mass = selected[..., key_nonvisual_mask].sum().detach().float().cpu().item()
    rows = int(selected.shape[0] * selected.shape[1] * selected.shape[2])

    stats = _ensure_stats_dict(root_model)
    slot = stats.setdefault(
        int(layer_idx),
        {"visual_mass": 0.0, "nonvisual_mass": 0.0, "rows": 0, "calls": 0},
    )
    slot["visual_mass"] += float(visual_mass)
    slot["nonvisual_mass"] += float(nonvisual_mass)
    slot["rows"] += int(rows)
    slot["calls"] += 1


def get_attention_vnv_stats(model) -> List[Dict[str, float]]:
    """
    Return layer-wise statistics as rows.
    """
    stats = getattr(model, "_vzip_layer_vnv_stats", {}) or {}
    rows = []
    for layer_idx in sorted(stats.keys()):
        s = stats[layer_idx]
        vis = float(s.get("visual_mass", 0.0))
        nonvis = float(s.get("nonvisual_mass", 0.0))
        row_count = int(s.get("rows", 0))
        calls = int(s.get("calls", 0))
        rows.append(
            {
                "layer": int(layer_idx),
                "A_vis": vis / max(row_count, 1),
                "A_nonvis": nonvis / max(row_count, 1),
                "VNV": vis / max(nonvis, 1e-12),
                "visual_mass": vis,
                "nonvisual_mass": nonvis,
                "rows": row_count,
                "calls": calls,
            }
        )
    return rows


def print_attention_vnv_stats(model) -> None:
    rows = get_attention_vnv_stats(model)

    print("\n" + "=" * 100)
    print("[Layer-wise Attention V/NV]")
    print(f"{'layer':>6} {'A_vis':>12} {'A_nonvis':>12} {'V/NV':>12} {'rows':>12} {'calls':>8}")
    print("-" * 100)

    for r in rows:
        print(
            f"{int(r['layer']):6d} "
            f"{float(r['A_vis']):12.6f} "
            f"{float(r['A_nonvis']):12.6f} "
            f"{float(r['VNV']):12.6f} "
            f"{int(r['rows']):12d} "
            f"{int(r['calls']):8d}"
        )

    print("=" * 100)


def save_attention_vnv_stats(model, path: str) -> None:
    rows = get_attention_vnv_stats(model)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    fieldnames = [
        "layer",
        "A_vis",
        "A_nonvis",
        "VNV",
        "visual_mass",
        "nonvisual_mass",
        "rows",
        "calls",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# =========================================================
# 6. Patched LLaMA attention forward
# =========================================================

def _fallback_repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(bsz, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(bsz, num_kv_heads * n_rep, slen, head_dim)


def _call_rotary_emb(self_attn, value_states, position_ids, kv_seq_len: int):
    try:
        return self_attn.rotary_emb(value_states, seq_len=kv_seq_len)
    except TypeError:
        try:
            return self_attn.rotary_emb(value_states, position_ids)
        except TypeError:
            return self_attn.rotary_emb(value_states)


def _apply_rope(query_states, key_states, cos, sin, position_ids):
    try:
        return apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    except TypeError:
        try:
            return apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids, unsqueeze_dim=1)
        except TypeError:
            return apply_rotary_pos_emb(query_states, key_states, cos, sin)


def _make_patched_llama_attention_forward(root_model, layer_idx: int):
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.size()

        num_heads = int(getattr(self, "num_heads"))
        head_dim = int(getattr(self, "head_dim"))
        hidden_size = int(getattr(self, "hidden_size"))
        num_key_value_heads = int(getattr(self, "num_key_value_heads", num_heads))
        num_key_value_groups = int(
            getattr(
                self,
                "num_key_value_groups",
                max(1, num_heads // num_key_value_heads),
            )
        )

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, num_heads, head_dim
        ).transpose(1, 2)

        key_states = key_states.view(
            bsz, q_len, num_key_value_heads, head_dim
        ).transpose(1, 2)

        value_states = value_states.view(
            bsz, q_len, num_key_value_heads, head_dim
        ).transpose(1, 2)

        # =========================================================
        # 1. Cache compatibility
        # =========================================================
        # Three possible cases:
        #   1) past_key_value is None
        #   2) past_key_value is old-style tuple: (key_states, value_states)
        #   3) past_key_value is new Transformers Cache / DynamicCache object
        #
        # The old patch only supported case 2.
        # This version supports both case 2 and case 3.
        is_tuple_cache = isinstance(past_key_value, tuple)
        is_transformers_cache = (
            past_key_value is not None
            and not is_tuple_cache
            and hasattr(past_key_value, "update")
        )

        kv_seq_len = key_states.shape[-2]

        if past_key_value is not None:
            if is_tuple_cache:
                kv_seq_len += past_key_value[0].shape[-2]
            elif is_transformers_cache:
                # New HF Cache API.
                # Different transformers versions have slightly different signatures.
                usable_len = 0
                if hasattr(past_key_value, "get_usable_length"):
                    try:
                        usable_len = past_key_value.get_usable_length(
                            kv_seq_len,
                            layer_idx,
                        )
                    except TypeError:
                        usable_len = past_key_value.get_usable_length(kv_seq_len)
                    except Exception:
                        usable_len = 0
                kv_seq_len += int(usable_len)
            else:
                # Unknown cache type. Fall back to no cache for safety.
                past_key_value = None
                use_cache = False
                is_tuple_cache = False
                is_transformers_cache = False

        # =========================================================
        # 2. RoPE
        # =========================================================
        cos, sin = _call_rotary_emb(
            self_attn=self,
            value_states=value_states,
            position_ids=position_ids,
            kv_seq_len=kv_seq_len,
        )

        query_states, key_states = _apply_rope(
            query_states=query_states,
            key_states=key_states,
            cos=cos,
            sin=sin,
            position_ids=position_ids,
        )

        # =========================================================
        # 3. Apply / update cache
        # =========================================================
        present_key_value = None

        if past_key_value is not None:
            if is_tuple_cache:
                key_states = torch.cat([past_key_value[0], key_states], dim=2)
                value_states = torch.cat([past_key_value[1], value_states], dim=2)
                present_key_value = (key_states, value_states) if use_cache else None

            elif is_transformers_cache:
                # New HF Cache API.
                # update() normally returns the full cached key/value for this layer.
                cache_kwargs = {"sin": sin, "cos": cos}

                try:
                    key_states, value_states = past_key_value.update(
                        key_states,
                        value_states,
                        layer_idx,
                        cache_kwargs,
                    )
                except TypeError:
                    try:
                        key_states, value_states = past_key_value.update(
                            key_states,
                            value_states,
                            layer_idx,
                            cache_kwargs=cache_kwargs,
                        )
                    except TypeError:
                        key_states, value_states = past_key_value.update(
                            key_states,
                            value_states,
                            layer_idx,
                        )

                present_key_value = past_key_value if use_cache else None

        else:
            present_key_value = (key_states, value_states) if use_cache else None

        # =========================================================
        # 4. Repeat KV heads if needed
        # =========================================================
        if num_key_value_groups != 1:
            if repeat_kv is not None:
                key_states = repeat_kv(key_states, num_key_value_groups)
                value_states = repeat_kv(value_states, num_key_value_groups)
            else:
                key_states = _fallback_repeat_kv(
                    key_states,
                    num_key_value_groups,
                )
                value_states = _fallback_repeat_kv(
                    value_states,
                    num_key_value_groups,
                )

        kv_seq_len_after_cache = key_states.shape[-2]

        # =========================================================
        # 5. Attention logits
        # =========================================================
        attn_weights = torch.matmul(
            query_states,
            key_states.transpose(2, 3),
        ) / math.sqrt(head_dim)

        if attn_weights.size() != (
            bsz,
            num_heads,
            q_len,
            kv_seq_len_after_cache,
        ):
            raise ValueError(
                f"Attention weights should be "
                f"{(bsz, num_heads, q_len, kv_seq_len_after_cache)}, "
                f"but got {attn_weights.size()}."
            )

        if attention_mask is not None:
            # Some transformers versions may produce masks whose last dimensions
            # are longer than the current q/k length. Crop safely.
            if attention_mask.size(-1) != kv_seq_len_after_cache:
                attention_mask = attention_mask[..., -kv_seq_len_after_cache:]

            if attention_mask.size(-2) != q_len:
                attention_mask = attention_mask[..., -q_len:, :]

            if attention_mask.size() != (
                bsz,
                1,
                q_len,
                kv_seq_len_after_cache,
            ):
                raise ValueError(
                    f"Attention mask should be "
                    f"{(bsz, 1, q_len, kv_seq_len_after_cache)}, "
                    f"but got {attention_mask.size()}."
                )

            attn_weights = attn_weights + attention_mask

        # =========================================================
        # 6. Optional visual-token key dropping and text-key reweight before softmax
        # =========================================================
        attn_weights = _apply_visual_key_drop(
            root_model,
            attn_weights,
            layer_idx=layer_idx,
        )

        attn_weights = _apply_text_key_bias(
            root_model,
            attn_weights,
            layer_idx=layer_idx,
        )

        attn_probs = F.softmax(
            attn_weights,
            dim=-1,
            dtype=torch.float32,
        ).to(query_states.dtype)

        # =========================================================
        # 7. Optional V/NV statistics
        # =========================================================
        _collect_layer_vnv_stats(
            root_model,
            layer_idx=layer_idx,
            attn_probs=attn_probs,
        )

        attn_output = torch.matmul(attn_probs, value_states)

        if attn_output.size() != (bsz, num_heads, q_len, head_dim):
            raise ValueError(
                f"attn_output should be {(bsz, num_heads, q_len, head_dim)}, "
                f"but got {attn_output.size()}."
            )

        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .reshape(bsz, q_len, hidden_size)
        )

        pretraining_tp = int(
            getattr(
                getattr(self, "config", None),
                "pretraining_tp",
                1,
            )
        )

        if pretraining_tp > 1:
            attn_output_slices = attn_output.split(
                hidden_size // pretraining_tp,
                dim=2,
            )
            o_proj_slices = self.o_proj.weight.split(
                hidden_size // pretraining_tp,
                dim=1,
            )
            attn_output = sum(
                F.linear(attn_output_slices[i], o_proj_slices[i])
                for i in range(pretraining_tp)
            )
        else:
            attn_output = self.o_proj(attn_output)

        attn_weights_out = attn_probs if output_attentions else None

        return attn_output, attn_weights_out, present_key_value

    return forward


# =========================================================
# 7. Public patch API
# =========================================================

def enable_text_attention_reweight_all_layers(
    model,
    text_bias: float = 0.0,
    key_scope: str = "all_text",
    query_scope: str = "all_queries",
    collect_vnv: bool = False,
    stats_query_scope: str = "answer",
    reweight_layers: str = "all",
    reweight_profile: str = "hard",
    reweight_mean: Optional[float] = None,
    reweight_variance: Optional[float] = None,
    reweight_sigma: Optional[float] = None,
    reweight_min_weight: float = 0.0,
    visual_drop_final_layers: int = 0,
) -> int:
    """
    Patch decoder layers. This enables optional selected-layer reweighting,
    optional final-layer visual-token dropping, and optional all-layer V/NV
    statistics collection.

    Set text_bias=0.0 and collect_vnv=True to measure V/NV without changing attention.
    Use reweight_layers to select which layers actually receive text-key reweighting.
    Use visual_drop_final_layers=N to mask visual-token keys in the final N layers.
    """
    if text_bias < 0:
        raise ValueError("text_bias must be non-negative.")

    key_scope = str(key_scope).lower()
    query_scope = str(query_scope).lower()
    stats_query_scope = str(stats_query_scope).lower()

    if key_scope not in {"prompt_text", "all_text"}:
        raise ValueError("key_scope must be prompt_text or all_text.")
    if query_scope not in {"text_queries", "all_queries", "answer_queries"}:
        raise ValueError("query_scope must be text_queries, all_queries, or answer_queries.")
    if stats_query_scope not in {"answer", "text_queries", "all_queries"}:
        raise ValueError("stats_query_scope must be answer, text_queries, or all_queries.")

    decoder = get_llm_decoder(model)
    num_layers = len(decoder.layers)

    layer_weights = build_layer_reweight_weights(
        num_layers=num_layers,
        reweight_layers=reweight_layers,
        reweight_profile=reweight_profile,
        reweight_mean=reweight_mean,
        reweight_variance=reweight_variance,
        reweight_sigma=reweight_sigma,
        reweight_min_weight=reweight_min_weight,
    )
    selected_layers = {int(i) for i, w in layer_weights.items() if float(w) > 0.0}
    visual_drop_layer_set = build_final_layer_drop_set(
        num_layers=num_layers,
        final_layers=int(visual_drop_final_layers or 0),
    )

    model._vzip_text_bias_defaults = {
        "enabled": True,
        "text_bias": float(text_bias),
        "key_scope": key_scope,
        "query_scope": query_scope,
        "collect_vnv": bool(collect_vnv),
        "stats_query_scope": stats_query_scope,
    }
    model._vzip_text_bias_context = None
    model._vzip_reweight_layer_spec = str(reweight_layers)
    model._vzip_reweight_profile = str(reweight_profile)
    model._vzip_reweight_mean = None if reweight_mean is None else float(reweight_mean)
    model._vzip_reweight_variance = None if reweight_variance is None else float(reweight_variance)
    model._vzip_reweight_sigma = None if reweight_sigma is None else float(reweight_sigma)
    model._vzip_reweight_min_weight = float(reweight_min_weight)
    model._vzip_reweight_layer_weights = {int(i): float(w) for i, w in layer_weights.items()}
    model._vzip_reweight_layer_set = set(int(x) for x in selected_layers)
    model._vzip_visual_drop_final_layers = int(visual_drop_final_layers or 0)
    model._vzip_visual_drop_layer_set = set(int(x) for x in visual_drop_layer_set)

    reset_attention_vnv_stats(model)

    patch_layer_set = set(range(num_layers)) if collect_vnv else (set(selected_layers) | set(visual_drop_layer_set))

    patched = 0
    for layer_idx, layer in enumerate(decoder.layers):
        if layer_idx not in patch_layer_set:
            continue
        attn = get_layer_self_attention(layer)

        if getattr(attn, "_vzip_text_bias_patched", False):
            # If the layer was already patched, update the layer-set on the root model;
            # no need to replace the forward again.
            patched += 1
            continue

        attn._vzip_original_forward = attn.forward
        attn.forward = types.MethodType(
            _make_patched_llama_attention_forward(model, layer_idx=layer_idx),
            attn,
        )
        attn._vzip_text_bias_patched = True
        attn._vzip_text_bias_layer_idx = layer_idx
        patched += 1

    nonzero_weights = {i: w for i, w in layer_weights.items() if float(w) > 0.0}
    preview = ", ".join(
        f"{i}:{w:.3f}" for i, w in sorted(nonzero_weights.items())[:8]
    )
    if len(nonzero_weights) > 8:
        preview += ", ..."

    print(
        f"[TextAttentionReweight/VNV] patched decoder layers: {patched}/{num_layers} | "
        f"default_logit_penalty={text_bias:.6f} | key_scope={key_scope} | query_scope={query_scope} | "
        f"collect_vnv={collect_vnv} | stats_query_scope={stats_query_scope} | "
        f"profile={reweight_profile} | layers={reweight_layers} -> {sorted(selected_layers)} | "
        f"visual_drop_final_layers={int(visual_drop_final_layers or 0)} -> {sorted(visual_drop_layer_set)} | "
        f"patched_layers={sorted(patch_layer_set)} | "
        f"mu={reweight_mean} | sigma={reweight_sigma} | variance={reweight_variance} | "
        f"min_weight={float(reweight_min_weight):.6f} | weights_preview=[{preview}]",
        flush=True,
    )

    return patched


def disable_text_attention_reweight(model) -> int:
    decoder = get_llm_decoder(model)
    restored = 0

    for layer in decoder.layers:
        attn = get_layer_self_attention(layer)
        if getattr(attn, "_vzip_text_bias_patched", False):
            attn.forward = attn._vzip_original_forward
            attn._vzip_text_bias_patched = False
            restored += 1

    model._vzip_text_bias_context = None
    model._vzip_reweight_layer_set = set()
    model._vzip_reweight_layer_weights = {}
    model._vzip_visual_drop_final_layers = 0
    model._vzip_visual_drop_layer_set = set()

    print(f"[TextAttentionReweight/VNV] restored layers: {restored}", flush=True)
    return restored
