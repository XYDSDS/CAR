#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Select a causal decoder-layer interval from cumulative V-Drop curves.

Each input ``vdrop_summary.csv`` must contain ``drop_v_layers`` and ``acc``.
The rows describe cumulative removal of equal-sized decoder-layer blocks.

For every intervention block, the selector computes the marginal accuracy
drop ``m(k) = A(k-step) - A(k)``. The reference mean is estimated on the
interior candidate domain, and blocks above that mean are active. Supported
non-recovery phases are merged across weak recoveries; the widest remaining
phase is selected, with the earliest phase breaking an equal-width tie. No
model-specific threshold, scale, or boundary-tail rule is used.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Iterable, Optional, Sequence


EPS = 1e-12


@dataclass(frozen=True)
class CurvePoint:
    k: int
    accuracy: float
    marginal: float


@dataclass
class CandidatePhase:
    left_index: int
    right_index: int
    active_indices: tuple[int, ...]

    @property
    def active_blocks(self) -> int:
        return len(self.active_indices)


@dataclass(frozen=True)
class Selection:
    dataset: str
    source_csv: str
    decoder_layers: int
    step: int
    baseline_accuracy: float
    final_accuracy: float
    mean_marginal: float
    minimum_candidate_layer: int
    minimum_candidate_k: int
    maximum_candidate_k: int
    selected_layers: str
    layer_start: Optional[int]
    layer_end: Optional[int]
    start_k: Optional[int]
    end_k: Optional[int]
    active_blocks: int
    active_k: str
    status: str


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def read_curve(path: str) -> list[tuple[int, float]]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = {"drop_v_layers", "acc"} - fields
        if missing:
            raise ValueError(
                f"{path}: missing required column(s): {', '.join(sorted(missing))}"
            )
        values: dict[int, float] = {}
        for row_number, row in enumerate(reader, start=2):
            raw_k = (row.get("drop_v_layers") or "").strip()
            raw_accuracy = (row.get("acc") or "").strip()
            if not raw_k and not raw_accuracy:
                continue
            if not raw_k or not raw_accuracy:
                raise ValueError(f"{path}:{row_number}: incomplete curve row")
            try:
                k = int(raw_k)
                accuracy = float(raw_accuracy)
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{row_number}: invalid k/accuracy: {raw_k}, {raw_accuracy}"
                ) from exc
            if k < 0 or not math.isfinite(accuracy):
                raise ValueError(f"{path}:{row_number}: invalid finite curve point")
            if k in values:
                raise ValueError(f"{path}: duplicate drop_v_layers={k}")
            values[k] = accuracy

    if 0 not in values:
        raise ValueError(f"{path}: baseline row with drop_v_layers=0 is required")
    if len(values) < 3:
        raise ValueError(f"{path}: at least baseline plus two interventions required")
    curve = sorted(values.items())
    differences = [
        curve[index][0] - curve[index - 1][0]
        for index in range(1, len(curve))
    ]
    step = int(median(differences))
    if step <= 0 or any(difference != step for difference in differences):
        raise ValueError(
            f"{path}: drop_v_layers must use one constant positive step; "
            f"observed differences={differences}"
        )
    return curve


def infer_dataset_name(path: str) -> str:
    return Path(path).parent.name or Path(path).stem


def empty_selection(
    path: str,
    curve: Sequence[tuple[int, float]],
    decoder_layers: int,
    step: int,
    mean_marginal: float,
    minimum_candidate_layer: int,
    minimum_candidate_k: int,
    maximum_candidate_k: int,
    status: str,
) -> Selection:
    return Selection(
        dataset=infer_dataset_name(path),
        source_csv=os.path.abspath(path),
        decoder_layers=decoder_layers,
        step=step,
        baseline_accuracy=curve[0][1],
        final_accuracy=curve[-1][1],
        mean_marginal=mean_marginal,
        minimum_candidate_layer=minimum_candidate_layer,
        minimum_candidate_k=minimum_candidate_k,
        maximum_candidate_k=maximum_candidate_k,
        selected_layers="none",
        layer_start=None,
        layer_end=None,
        start_k=None,
        end_k=None,
        active_blocks=0,
        active_k="",
        status=status,
    )


def select_causal_region(
    path: str,
    *,
    minimum_layer_fraction: float = 0.20,
    excluded_output_blocks: int = 1,
    minimum_active_blocks: int = 2,
    fallback: str = "none",
) -> Selection:
    if not 0.0 <= minimum_layer_fraction < 1.0:
        raise ValueError("minimum_layer_fraction must be in [0, 1)")
    if excluded_output_blocks < 0:
        raise ValueError("excluded_output_blocks must be non-negative")
    if minimum_active_blocks < 2:
        raise ValueError("minimum_active_blocks must be at least 2")
    if fallback not in {"none", "strongest-block"}:
        raise ValueError("fallback must be 'none' or 'strongest-block'")

    curve = read_curve(path)
    ks = [k for k, _ in curve]
    step = ks[1] - ks[0]
    decoder_layers = ks[-1] + step
    baseline = curve[0][1]
    final_accuracy = curve[-1][1]
    full_marginals = [
        curve[index - 1][1] - curve[index][1]
        for index in range(1, len(curve))
    ]
    minimum_candidate_layer = max(
        step,
        math.floor(minimum_layer_fraction * decoder_layers / step) * step,
    )
    minimum_candidate_k = step * (excluded_output_blocks + 1)
    maximum_candidate_k = decoder_layers - minimum_candidate_layer
    if minimum_candidate_k > maximum_candidate_k:
        raise ValueError(
            f"{path}: empty candidate domain: "
            f"k={minimum_candidate_k}..{maximum_candidate_k}"
        )

    all_points = [
        CurvePoint(curve[index][0], curve[index][1], full_marginals[index - 1])
        for index in range(1, len(curve))
    ]
    eligible = [
        point
        for point in all_points
        if minimum_candidate_k <= point.k <= maximum_candidate_k
    ]
    if not eligible:
        return empty_selection(
            path, curve, decoder_layers, step, math.nan,
            minimum_candidate_layer, minimum_candidate_k, maximum_candidate_k,
            "no_eligible_blocks",
        )
    # Use the same interior domain both to estimate the reference contribution
    # and to select phases, so excluded boundary blocks cannot bias the mean.
    mean_marginal = sum(point.marginal for point in eligible) / len(eligible)
    if mean_marginal <= EPS:
        return empty_selection(
            path, curve, decoder_layers, step, mean_marginal,
            minimum_candidate_layer, minimum_candidate_k, maximum_candidate_k,
            "no_global_degradation",
        )

    runs: list[tuple[int, int]] = []
    run_start: Optional[int] = None
    for index, point in enumerate(eligible):
        if point.marginal >= -EPS:
            if run_start is None:
                run_start = index
        elif run_start is not None:
            runs.append((run_start, index - 1))
            run_start = None
    if run_start is not None:
        runs.append((run_start, len(eligible) - 1))

    candidates: list[CandidatePhase] = []
    for run_left, run_right in runs:
        active = tuple(
            index
            for index in range(run_left, run_right + 1)
            if eligible[index].marginal > mean_marginal + EPS
        )
        if len(active) < minimum_active_blocks:
            continue
        first_active, last_active = active[0], active[-1]
        left_index = next(
            (
                index
                for index in range(run_left, first_active + 1)
                if eligible[index].accuracy < baseline - EPS
            ),
            first_active,
        )
        right_index = last_active
        for index in range(last_active + 1, run_right + 1):
            if eligible[index].marginal <= EPS:
                break
            right_index = index
        candidates.append(CandidatePhase(left_index, right_index, active))

    # Avoid depending on construction order when future support rules are added.
    candidates.sort(key=lambda phase: (phase.left_index, phase.right_index))

    if not candidates:
        if fallback == "strongest-block":
            strongest_index = max(
                range(len(eligible)), key=lambda index: eligible[index].marginal
            )
            strongest = eligible[strongest_index]
            if strongest.marginal > EPS:
                layer_start = decoder_layers - strongest.k
                layer_end = layer_start + step - 1
                return Selection(
                    infer_dataset_name(path), os.path.abspath(path), decoder_layers,
                    step, baseline, final_accuracy, mean_marginal,
                    minimum_candidate_layer, minimum_candidate_k,
                    maximum_candidate_k, f"{layer_start}-{layer_end}",
                    layer_start, layer_end, strongest.k, strongest.k,
                    int(strongest.marginal > mean_marginal + EPS),
                    str(strongest.k), "fallback_strongest_block",
                )
        return empty_selection(
            path, curve, decoder_layers, step, mean_marginal,
            minimum_candidate_layer, minimum_candidate_k, maximum_candidate_k,
            "no_two_block_supported_phase",
        )

    merged: list[CandidatePhase] = [candidates[0]]
    for candidate in candidates[1:]:
        previous = merged[-1]
        if candidate.left_index <= previous.right_index:
            previous.right_index = max(previous.right_index, candidate.right_index)
            previous.active_indices = tuple(
                sorted(set(previous.active_indices + candidate.active_indices))
            )
            continue
        gap = eligible[previous.right_index + 1 : candidate.left_index]
        recovery = sum(max(-point.marginal, 0.0) for point in gap)
        if recovery <= mean_marginal + EPS:
            previous.right_index = candidate.right_index
            previous.active_indices = tuple(
                sorted(set(previous.active_indices + candidate.active_indices))
            )
        else:
            merged.append(candidate)

    # Prefer the most spatially persistent supported phase. Earlier phases are
    # preferred only when two phases span the same number of intervention
    # blocks.
    chosen = max(
        merged,
        key=lambda phase: (
            phase.right_index - phase.left_index + 1,
            -phase.left_index,
        ),
    )
    start_k = eligible[chosen.left_index].k
    end_k = eligible[chosen.right_index].k
    layer_start = decoder_layers - end_k
    layer_end = decoder_layers - start_k + step - 1
    active_ks = [str(eligible[index].k) for index in chosen.active_indices]
    return Selection(
        infer_dataset_name(path),
        os.path.abspath(path),
        decoder_layers,
        step,
        baseline,
        final_accuracy,
        mean_marginal,
        minimum_candidate_layer,
        minimum_candidate_k,
        maximum_candidate_k,
        f"{layer_start}-{layer_end}",
        layer_start,
        layer_end,
        start_k,
        end_k,
        chosen.active_blocks,
        ";".join(active_ks),
        "selected_supported_phase",
    )


def expand_inputs(inputs: Iterable[str]) -> list[str]:
    discovered: set[str] = set()
    for raw_input in inputs:
        expanded = os.path.abspath(os.path.expanduser(raw_input))
        if os.path.isdir(expanded):
            matches = glob.glob(
                os.path.join(expanded, "**", "vdrop_summary.csv"), recursive=True
            )
        elif os.path.isfile(expanded):
            matches = [expanded]
        else:
            matches = glob.glob(expanded, recursive=True)
        discovered.update(
            os.path.abspath(path) for path in matches if os.path.isfile(path)
        )
    return sorted(discovered)


def write_results(rows: Sequence[Selection], output_csv: Optional[str]) -> None:
    fieldnames = list(Selection.__dataclass_fields__)
    destination = sys.stdout
    close_destination = False
    if output_csv:
        output_path = os.path.abspath(os.path.expanduser(output_csv))
        output_parent = os.path.dirname(output_path)
        if output_parent:
            os.makedirs(output_parent, exist_ok=True)
        destination = open(output_path, "w", newline="", encoding="utf-8")
        close_destination = True
    try:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    finally:
        if close_destination:
            destination.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select causal decoder regions from cumulative V-Drop curves."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="CSV files, recursively searched directories, or quoted globs.",
    )
    parser.add_argument(
        "--output_csv", "--output-csv", default=None,
        help="Optional destination CSV. Results are printed to stdout when omitted.",
    )
    parser.add_argument(
        "--minimum_layer_fraction", "--minimum-layer-fraction",
        type=float, default=0.20,
    )
    parser.add_argument(
        "--excluded_output_blocks", "--excluded-output-blocks",
        type=int, default=1,
    )
    parser.add_argument(
        "--minimum_active_blocks", "--minimum-active-blocks",
        type=int, default=2,
    )
    parser.add_argument(
        "--fallback", choices=("none", "strongest-block"), default="strongest-block"
    )
    parser.add_argument(
        "--fail_on_empty", "--fail-on-empty", type=parse_bool, default=False
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = expand_inputs(args.inputs)
    if not paths:
        raise SystemExit("No input vdrop_summary.csv files matched.")
    results: list[Selection] = []
    for path in paths:
        try:
            results.append(
                select_causal_region(
                    path,
                    minimum_layer_fraction=args.minimum_layer_fraction,
                    excluded_output_blocks=args.excluded_output_blocks,
                    minimum_active_blocks=args.minimum_active_blocks,
                    fallback=args.fallback,
                )
            )
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
    write_results(results, args.output_csv)
    if args.output_csv:
        print(f"Saved {len(results)} result(s) to {os.path.abspath(args.output_csv)}")
    if args.fail_on_empty and any(row.selected_layers == "none" for row in results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
