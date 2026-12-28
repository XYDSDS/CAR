#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dataset utilities for POPE / GQA / MME / MMBench evaluation.

MMBench support:
  - generation uses the local HF dataset item, not the answer TSV;
  - supports mm-eval/MMBench-en-V11 format: media + messages JSON + id;
  - format_question_for_eval() constructs a VLMEvalKit-like MMBench multiple-choice prompt;
  - answer normalization maps predictions/labels to option letters A-H;
  - metrics report both expanded-row accuracy and CircularEval accuracy grouped by recovered original id.
"""

import argparse
import ast
import csv
import json
import os
import re
import string
from collections import defaultdict
from typing import Any, Dict, List

from visionzip.Llava.llava.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from visionzip.Llava.llava.conversation import conv_templates


MME_CATEGORIES = {
    "existence",
    "count",
    "position",
    "color",
    "posters",
    "celebrity",
    "scene",
    "landmark",
    "artwork",
    "ocr",
    "commonsense_reasoning",
    "numerical_calculation",
    "text_translation",
    "code_reasoning",
}

POPE_CATEGORIES = {"random", "popular", "adversarial"}
MMB_OPTION_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _norm_category_name(x: Any) -> str:
    return str(x).strip().lower().replace("-", "_").replace(" ", "_")


def _sample_column_values(ds, key: str, n: int = 50) -> List[str]:
    if key not in ds.column_names:
        return []
    vals = []
    for i in range(min(n, len(ds))):
        try:
            vals.append(str(ds[i][key]).strip())
        except Exception:
            continue
    return vals


def _valid_text_value(val: Any) -> bool:
    if val is None:
        return False
    s = str(val).strip()
    return s != "" and s.lower() not in {"nan", "none", "null"}


def _image_like_identifier(val: Any) -> str:
    """Return a stable identifier for image/media fields when a path is available."""
    if val is None:
        return ""

    if isinstance(val, dict):
        for k in ["path", "file_name", "filename", "image_path", "img_path"]:
            if k in val and _valid_text_value(val.get(k)):
                return str(val.get(k)).strip()
        return ""

    if isinstance(val, str) and _valid_text_value(val):
        return val.strip()

    filename = getattr(val, "filename", None)
    if _valid_text_value(filename):
        return str(filename).strip()

    return ""


def _has_mmb_option_columns(cols) -> bool:
    cols = set(cols)
    direct = {"A", "B", "C", "D"}.issubset(cols)
    lower = {"a", "b", "c", "d"}.issubset(cols)
    option_prefix = {"option_A", "option_B", "option_C", "option_D"}.issubset(cols)
    option_prefix_lower = {"option_a", "option_b", "option_c", "option_d"}.issubset(cols)
    return direct or lower or option_prefix or option_prefix_lower or "choices" in cols or "options" in cols


# =========================================================
# 1. Boolean / dataset helpers
# =========================================================

def str2bool(v):
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def infer_dataset_type(ds, explicit: str) -> str:
    """
    Infer dataset type from HF Dataset columns.

    POPE:
      question / answer / image / category, with random/popular/adversarial categories.

    MME:
      question / answer / image, usually yes/no answers, often with category names.

    MMB/MMBench:
      question / image plus option columns such as A/B/C/D, choices, or options.

    GQA:
      question / answer / image, usually open-ended short answers.
    """
    if explicit != "auto":
        return explicit

    cols = set(ds.column_names)

    # MMB test sets may not contain answer in the generation dataset.
    # mm-eval/MMBench-en-V11 uses columns: media, messages, id.
    if "messages" in cols and ("media" in cols or "image" in cols or "image_path" in cols):
        return "mmb"

    if "question" in cols and ("image" in cols or "image_path" in cols) and _has_mmb_option_columns(cols):
        return "mmb"

    if {"question", "answer", "image"}.issubset(cols):
        sample_answers = [a.lower().strip() for a in _sample_column_values(ds, "answer", n=50)]
        all_yes_no = bool(sample_answers) and all(a in {"yes", "no"} for a in sample_answers)

        if all_yes_no:
            cats = {_norm_category_name(x) for x in _sample_column_values(ds, "category", n=100)}
            if cats & MME_CATEGORIES:
                return "mme"
            if cats & POPE_CATEGORIES:
                return "pope"
            if "category" in cols:
                return "pope"
            return "mme"

        return "gqa"

    raise ValueError(f"Cannot infer dataset_type from columns: {ds.column_names}")


def filter_dataset(ds, dataset_type: str, category: str):
    """
    For POPE/MME/MMB, --category filters category values when a category-like column exists.
    For GQA, category is ignored unless there is a same-named column.
    """
    if category == "all":
        return ds

    if dataset_type in {"pope", "mme", "mmb"}:
        for key in ["category", "l2-category", "l2_category", "task", "sub_task", "subset", "type"]:
            if key in ds.column_names:
                return ds.filter(lambda x: str(x.get(key, "")).lower() == category.lower())
        raise ValueError(f"Dataset has no category-like column, cannot filter {dataset_type.upper()} by category.")

    if category in ds.column_names:
        return ds.filter(lambda x: str(x[category]).lower() == category.lower())

    print(f"[Warn] --category {category!r} is ignored for GQA.", flush=True)
    return ds


def get_question_id(item: Dict[str, Any], idx: int) -> str:
    for k in ["question_id", "questionId", "id", "index"]:
        if k in item and item[k] is not None:
            return str(item[k])
    return str(idx)


def get_image_id(item: Dict[str, Any]) -> str:
    for k in [
        "image_id",
        "imageId",
        "image_source",
        "image_path",
        "img_path",
        "path",
        "image_name",
        "file_name",
        "filename",
        "img_id",
    ]:
        if k in item and _valid_text_value(item[k]):
            return str(item[k]).strip()

    # Some HF-style converted datasets store the path inside image/media dicts
    # or PIL.Image.filename. Use it if available so MME Accuracy+ can pair the
    # two yes/no questions for the same image.
    for k in ["image", "media"]:
        if k in item:
            image_id = _image_like_identifier(item.get(k))
            if image_id:
                return image_id

    # Do not use `index` here for MME: each question usually has a different
    # index, while Accuracy+ must group the two questions of the same image.
    if "index" in item and item["index"] is not None:
        return str(item["index"]).strip()

    return ""

def _normalize_mme_pair_id_from_question_id(qid: str) -> str:
    s = str(qid).strip()
    if not s:
        return ""

    patterns = [
        r"([/_\-])question[_\-]?[01]$",
        r"([/_\-])q[_\-]?[12]$",
        r"([/_\-])[01]$",
    ]
    for pat in patterns:
        t = re.sub(pat, "", s, flags=re.IGNORECASE)
        if t != s:
            return t

    if re.fullmatch(r"\d+", s):
        return ""

    return s


def get_pair_id(item: Dict[str, Any], idx: int, dataset_type: str) -> str:
    """
    For MME, Accuracy+ is computed at image-pair level: the two yes/no
    questions that belong to the same image must both be correct.
    """
    if dataset_type != "mme":
        return ""

    for k in [
        "pair_id",
        "image_id",
        "imageId",
        "image_source",
        "image_path",
        "img_path",
        "path",
        "image_name",
        "file_name",
        "filename",
    ]:
        if k in item and _valid_text_value(item[k]):
            return str(item[k]).strip()

    for k in ["image", "media"]:
        if k in item:
            image_id = _image_like_identifier(item.get(k))
            if image_id:
                return image_id

    # If the question id has a structured suffix like xxx_q1 / xxx_q2, strip it.
    # Pure numeric ids are usually per-question, so do not use them as pair ids.
    qid = get_question_id(item, idx)
    qid_pair = _normalize_mme_pair_id_from_question_id(qid)
    if qid_pair:
        return qid_pair

    # Last-resort fallback for official MME order: two consecutive rows form
    # one image pair. This is safe only when the dataset has not been shuffled.
    return f"idxpair_{idx // 2}"

def get_group_value(item: Dict[str, Any], dataset_type: str, gqa_group_field: str) -> str:
    if dataset_type == "pope":
        return str(item["category"]) if "category" in item else "all"

    if dataset_type in {"mme", "mmb"}:
        for k in ["category", "l2-category", "l2_category", "task", "sub_task", "subset", "type"]:
            if k in item:
                val = item[k]
                if _valid_text_value(val):
                    return str(val)
        return "all"

    if gqa_group_field and gqa_group_field.lower() != "none":
        if gqa_group_field in item:
            val = item[gqa_group_field]
            if _valid_text_value(val):
                return str(val)

    return "all"


# =========================================================
# 2. Prompt builders
# =========================================================


def parse_mmb_message(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse mm-eval/MMBench-en-V11 style `messages`.

    Expected example:
      item["messages"] = '[{"role":"user","question":"...","options":{"A":"..."}, ...}]'

    Returns the first user message dict when available; otherwise returns an empty dict.
    """
    raw = item.get("messages", None)
    if raw is None:
        return {}

    if isinstance(raw, list):
        messages = raw
    elif isinstance(raw, dict):
        messages = [raw]
    else:
        s = str(raw).strip()
        if not s:
            return {}
        try:
            messages = json.loads(s)
        except Exception:
            try:
                messages = ast.literal_eval(s)
            except Exception:
                return {}

    if isinstance(messages, dict):
        messages = [messages]

    if not isinstance(messages, list):
        return {}

    for msg in messages:
        if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
            return msg

    for msg in messages:
        if isinstance(msg, dict):
            return msg

    return {}


def get_mmb_question_text(item: Dict[str, Any]) -> str:
    """Return the original MMB question text, independent of circular option rotation."""
    msg = parse_mmb_message(item)
    for source in [msg, item]:
        if "question" in source and _valid_text_value(source.get("question")):
            return str(source.get("question")).strip()
    return ""


def normalize_mmb_base_question(text: Any) -> str:
    s = str(text or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_mmb_base_id_from_id(raw_id: Any) -> str:
    """
    Recover the original MMBench question id from a CircularEval-expanded row id.

    Observed mm-eval/MMBench-en-V11 pattern:
      original id 361   -> circular rows 1000361 / 2000361 / 3000361
      original id 2345  -> circular rows 1002345 / 2002345 / 3002345

    Rule:
      - if the id is a 7-digit numeric string starting with 1/2/3, remove the
        first digit and strip leading zeros from the remaining six digits;
      - otherwise keep the numeric id itself, also stripping leading zeros.
    """
    s = str(raw_id or "").strip()
    if not s:
        return ""

    if not re.fullmatch(r"\d+", s):
        return s

    if len(s) == 7 and s[0] in {"1", "2", "3"}:
        return str(int(s[1:]))

    return str(int(s))


def make_mmb_base_id(item: Dict[str, Any]) -> str:
    """
    CircularEval group id for mm-eval/MMBench-en-V11.

    In this dataset, `id` / answer TSV `index` is a unique expanded-row id.
    Circular variants can be recovered by removing the leading 1/2/3 marker
    from 7-digit ids, e.g. 1000361 -> 361.

    We therefore group by recovered original id first. If no id-like field is
    available, fall back to the original question text.
    """
    for key in ["id", "index", "question_id", "questionId"]:
        if key in item and _valid_text_value(item.get(key)):
            return normalize_mmb_base_id_from_id(item.get(key))

    q = normalize_mmb_base_question(get_mmb_question_text(item))
    if q:
        return q

    return ""

def _option_value_from_mapping(item: Dict[str, Any], letter: str) -> Any:
    candidate_keys = [
        letter,
        letter.lower(),
        f"option_{letter}",
        f"option_{letter.lower()}",
        f"option{letter}",
        f"option{letter.lower()}",
        f"choice_{letter}",
        f"choice_{letter.lower()}",
    ]
    for k in candidate_keys:
        if k in item and _valid_text_value(item[k]):
            return item[k]
    return None


def get_mmb_options(item: Dict[str, Any]) -> Dict[str, str]:
    options: Dict[str, str] = {}

    msg = parse_mmb_message(item)
    sources = [msg, item]

    # mm-eval format: message["options"] is a dict like {"A": "...", "B": "..."}.
    for source in sources:
        raw_options = source.get("options", None)
        if isinstance(raw_options, dict):
            for letter in MMB_OPTION_LETTERS:
                for kk in [letter, letter.lower()]:
                    if kk in raw_options and _valid_text_value(raw_options[kk]):
                        options[letter] = str(raw_options[kk]).strip()
                        break
        elif isinstance(raw_options, (list, tuple)):
            for i, val in enumerate(raw_options[: len(MMB_OPTION_LETTERS)]):
                if _valid_text_value(val):
                    options[MMB_OPTION_LETTERS[i]] = str(val).strip()

    # Other converted formats: A/B/C/D columns or option_A style columns.
    for source in sources:
        for letter in MMB_OPTION_LETTERS:
            if letter in options:
                continue
            val = _option_value_from_mapping(source, letter)
            if val is not None:
                options[letter] = str(val).strip()

    # If choices exists, keep that order/subset when possible.
    choices = None
    for source in sources:
        raw_choices = source.get("choices", None)
        if isinstance(raw_choices, (list, tuple)):
            choices = [str(x).strip().upper() for x in raw_choices if str(x).strip()]
            break

    if choices:
        options = {letter: options[letter] for letter in choices if letter in options}

    return options


def format_question_for_eval(item: Dict[str, Any], dataset_type: str) -> str:
    """Build the dataset-specific question string passed into build_prompt()."""
    if dataset_type != "mmb":
        return str(item.get("question", "")).strip()

    # mm-eval/MMBench-en-V11 stores all textual fields in messages JSON.
    msg = parse_mmb_message(item)
    question = get_mmb_question_text(item)

    hint = ""
    for source in [msg, item]:
        if "hint" in source and _valid_text_value(source.get("hint")):
            hint = str(source.get("hint")).strip()
            break

    options = get_mmb_options(item)

    parts: List[str] = []
    if hint and hint.lower() not in {"nan", "none", "null"}:
        parts.append(f"Hint: {hint}")

    parts.append(f"Question: {question}" if not question.lower().startswith("question:") else question)

    if options:
        parts.append("Options:")
        for letter in MMB_OPTION_LETTERS:
            if letter in options:
                parts.append(f"{letter}. {options[letter]}")

    parts.append("Please answer with only the option letter.")
    return "\n".join(parts).strip()


def build_prompt(question: str, model, dataset_type: str, conv_mode: str = "llava_v1") -> str:
    question = str(question).strip()

    if dataset_type == "pope":
        qs = question + "\nPlease answer this question with yes or no."
    elif dataset_type == "gqa":
        qs = question + "\nAnswer the question using a single word or phrase."
    elif dataset_type == "mmb":
        qs = question + "\nOutput only one letter, such as A, B, C, or D."
    elif dataset_type == 'mme':
        qs = question
    else:
        raise ValueError(f"Unknown dataset_type={dataset_type}")

    if getattr(model.config, "mm_use_im_start_end", False):
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)

    return conv.get_prompt()


def build_full_prompt(question: str, answer: str, model, dataset_type: str, conv_mode: str = "llava_v1") -> str:
    prompt = build_prompt(
        question=question,
        model=model,
        dataset_type=dataset_type,
        conv_mode=conv_mode,
    )
    return prompt + " " + str(answer).strip()


# =========================================================
# 3. Answer normalization
# =========================================================

def normalize_yes_no_start(text: Any) -> str:
    """
    Official-style MME answer extraction.

    MME judges an answer correct only when yes/no appears at the beginning of
    the generated response. Therefore, strings such as "The answer is yes" or
    "It is no" are treated as unknown/wrong, even though they contain yes/no.
    """
    if text is None:
        return "unknown"

    s = str(text).strip()
    if not s:
        return "unknown"

    # Only inspect the beginning of the generated response. Allow harmless
    # leading whitespace/quotes/brackets, then require a yes/no word boundary.
    m = re.match(
        r"^\s*[\(\[\{\"'`\u201c\u201d\u2018\u2019]*\s*(yes|no)\b",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).lower()

    return "unknown"


def normalize_yes_no(text: Any) -> str:
    """
    Legacy yes/no normalization used by POPE.

    Keep this permissive behavior for POPE to avoid changing non-MME results.
    For MME, use normalize_yes_no_start().
    """
    if text is None:
        return "unknown"

    s = str(text).lower().strip()
    s = s.replace("\n", " ")
    s = re.sub(r"[^a-zA-Z\s]", " ", s)
    s = " ".join(s.split())

    if s.startswith("yes"):
        return "yes"
    if s.startswith("no"):
        return "no"

    if re.search(r"\byes\b", s):
        return "yes"
    if re.search(r"\bno\b", s):
        return "no"

    return "unknown"

def truncate_short_answer(text: Any) -> str:
    s = str(text).strip()

    for sep in ["\n", "</s>", "<|endoftext|>"]:
        if sep in s:
            s = s.split(sep)[0]

    s = s.strip()

    s = re.sub(r"^\s*assistant\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^\s*answer\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^\s*the answer is\s+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^\s*it is\s+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"^\s*it's\s+", "", s, flags=re.IGNORECASE).strip()

    return s


def normalize_gqa_answer(text: Any) -> str:
    s = truncate_short_answer(text)
    s = s.lower().strip()
    s = s.replace("\n", " ").replace("\t", " ")

    table = str.maketrans("", "", string.punctuation)
    s = s.translate(table)

    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())

    number_map = {
        "zero": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
        "ten": "10",
    }

    return number_map.get(s, s)


def normalize_mmb_answer(text: Any) -> str:
    """Normalize MMBench prediction/answer to an option letter A-H."""
    if text is None:
        return "unknown"

    s = truncate_short_answer(text).strip()
    if not s:
        return "unknown"

    m = re.match(r"^\s*\(?\s*([A-Ha-h])\s*\)?\s*([\.:\)\]\s]|$)", s)
    if m:
        return m.group(1).upper()

    m = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\s*([A-Ha-h])\s*\)?", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()

    m = re.search(r"\b([A-Ha-h])\b", s)
    if m:
        return m.group(1).upper()

    return "unknown"


def normalize_answer(text: Any, dataset_type: str) -> str:
    if dataset_type == "mme":
        return normalize_yes_no_start(text)
    if dataset_type == "pope":
        return normalize_yes_no(text)
    if dataset_type == "gqa":
        return normalize_gqa_answer(text)
    if dataset_type == "mmb":
        return normalize_mmb_answer(text)
    raise ValueError(f"Unknown dataset_type={dataset_type}")


def answer_for_loss(raw_answer: Any, dataset_type: str) -> str:
    if dataset_type == "mme":
        a = normalize_yes_no_start(raw_answer)
        return a if a in {"yes", "no"} else str(raw_answer).strip()

    if dataset_type == "pope":
        a = normalize_yes_no(raw_answer)
        return a if a in {"yes", "no"} else str(raw_answer).strip()

    if dataset_type == "mmb":
        a = normalize_mmb_answer(raw_answer)
        return a if a != "unknown" else str(raw_answer).strip()

    return str(raw_answer).strip()


# =========================================================
# 4. Metrics
# =========================================================

def compute_basic_acc_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    eval_rows = [
        r for r in rows
        if r.get("correct", "") not in ["", None]
    ]
    n = len(eval_rows)
    acc = sum(int(r["correct"]) for r in eval_rows) / max(n, 1)

    return {
        "n": len(rows),
        "acc_n": n,
        "acc": acc,
    }


def compute_pope_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    tp = fp = tn = fn = 0
    unknown = 0
    correct = 0

    for r in rows:
        pred = r.get("pred_norm", "unknown")
        gt = r.get("answer_norm", "unknown")

        if pred == gt:
            correct += 1

        if pred not in {"yes", "no"}:
            unknown += 1

        if gt == "yes" and pred == "yes":
            tp += 1
        elif gt == "no" and pred == "yes":
            fp += 1
        elif gt == "no" and pred == "no":
            tn += 1
        elif gt == "yes" and pred == "no":
            fn += 1
        elif gt == "yes" and pred == "unknown":
            fn += 1
        elif gt == "no" and pred == "unknown":
            pass

    acc = correct / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    yes_ratio = sum(1 for r in rows if r.get("pred_norm") == "yes") / max(total, 1)
    unknown_ratio = unknown / max(total, 1)

    return {
        "n": total,
        "acc_n": total,
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": yes_ratio,
        "unknown_ratio": unknown_ratio,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_mmb_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    MMBench metrics for expanded rows.

    row_acc: accuracy over all expanded rows.
    acc / circular_acc: group by recovered original id; an original question is correct only if
    all CircularEval rows with the same recovered original id are correct.
    """
    labeled_rows = [r for r in rows if r.get("correct", "") not in ["", None]]
    unknown = sum(1 for r in rows if r.get("pred_norm") not in set(MMB_OPTION_LETTERS))

    row_acc = (
        sum(int(r["correct"]) for r in labeled_rows) / max(len(labeled_rows), 1)
        if labeled_rows else float("nan")
    )

    # Group by recovered original id when available. In mm-eval/MMBench-en-V11,
    # expanded row ids can be 1000361 / 2000361 / 3000361 for original id 361.
    # question_id alone would make circular_acc degenerate to row_acc.
    index_groups = defaultdict(list)
    for r in labeled_rows:
        base_id = str(r.get("mmb_base_id") or r.get("question") or r.get("question_id", r.get("idx", "")))
        index_groups[base_id].append(r)

    circular_n = len(index_groups)
    circular_correct = 0
    for group_rows in index_groups.values():
        if group_rows and all(int(x.get("correct", 0)) == 1 for x in group_rows):
            circular_correct += 1

    circular_acc = circular_correct / max(circular_n, 1) if labeled_rows else float("nan")

    return {
        "n": len(rows),
        "acc_n": circular_n,
        "acc": circular_acc,
        "row_acc": row_acc,
        "circular_n": circular_n,
        "circular_acc": circular_acc,
        "precision": "",
        "recall": "",
        "f1": "",
        "yes_ratio": "",
        "unknown_ratio": unknown / max(len(rows), 1),
        "tp": "",
        "fp": "",
        "tn": "",
        "fn": "",
        "pair_n": "",
        "acc_plus": "",
        "mme_score": "",
    }


def compute_ntp_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid_rows = [
        r for r in rows
        if r.get("ntp_loss", "") not in ["", None]
        and r.get("valid_answer_tokens", "") not in ["", None]
    ]

    if not valid_rows:
        return {
            "ntp_n": 0,
            "sample_mean_ntp": float("nan"),
            "token_mean_ntp": float("nan"),
            "answer_tokens": 0,
        }

    sample_losses = [float(r["ntp_loss"]) for r in valid_rows]
    token_counts = [int(r["valid_answer_tokens"]) for r in valid_rows]

    sample_mean = sum(sample_losses) / max(len(sample_losses), 1)
    token_weighted_sum = sum(l * c for l, c in zip(sample_losses, token_counts))
    token_count_sum = sum(token_counts)
    token_mean = token_weighted_sum / max(token_count_sum, 1)

    return {
        "ntp_n": len(valid_rows),
        "sample_mean_ntp": sample_mean,
        "token_mean_ntp": token_mean,
        "answer_tokens": token_count_sum,
    }


def _compute_mme_acc_plus(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    pair_groups = defaultdict(list)
    for r in rows:
        pair_id = r.get("pair_id") or r.get("image_id") or f"idxpair_{int(r.get('idx', 0)) // 2}"
        pair_groups[(r.get("group", "all"), pair_id)].append(r)

    pair_n = len(pair_groups)
    pair_correct = 0
    for pair_rows in pair_groups.values():
        # Official MME has exactly two questions per image, one yes and one no.
        # A malformed/incomplete pair should not receive Accuracy+ credit.
        if len(pair_rows) == 2 and all(int(x.get("correct", 0)) == 1 for x in pair_rows):
            pair_correct += 1

    acc_plus = pair_correct / max(pair_n, 1)
    return {
        "pair_n": pair_n,
        "acc_plus": acc_plus,
    }

def _compute_mme_score_for_rows(rows: List[Dict[str, Any]]) -> float:
    base = compute_pope_metrics(rows)
    plus = _compute_mme_acc_plus(rows)
    return 100.0 * (float(base["acc"]) + float(plus["acc_plus"]))


def compute_mme_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    m = compute_pope_metrics(rows)
    m.update(_compute_mme_acc_plus(rows))

    categories = sorted({str(r.get("group", "all")) for r in rows})
    if len(categories) <= 1:
        m["mme_score"] = 100.0 * (float(m["acc"]) + float(m["acc_plus"]))
    else:
        m["mme_score"] = sum(
            _compute_mme_score_for_rows([r for r in rows if str(r.get("group", "all")) == c])
            for c in categories
        )

    return m


def merge_metrics(rows: List[Dict[str, Any]], dataset_type: str) -> Dict[str, Any]:
    if dataset_type == "pope":
        m = compute_pope_metrics(rows)
        m.update({"pair_n": "", "acc_plus": "", "mme_score": "", "row_acc": "", "circular_n": "", "circular_acc": ""})
    elif dataset_type == "mme":
        m = compute_mme_metrics(rows)
        m.update({"row_acc": "", "circular_n": "", "circular_acc": ""})
    elif dataset_type == "mmb":
        m = compute_mmb_metrics(rows)
    else:
        m = compute_basic_acc_metrics(rows)
        m.update({
            "precision": "",
            "recall": "",
            "f1": "",
            "yes_ratio": "",
            "unknown_ratio": "",
            "tp": "",
            "fp": "",
            "tn": "",
            "fn": "",
            "pair_n": "",
            "acc_plus": "",
            "mme_score": "",
            "row_acc": "",
            "circular_n": "",
            "circular_acc": "",
        })

    m.update(compute_ntp_metrics(rows))
    return m


# =========================================================
# 5. CSV / summary
# =========================================================

DETAIL_FIELDNAMES = [
    "idx",
    "question_id",
    "dataset_type",
    "group",
    "image_id",
    "pair_id",
    "mmb_base_id",
    "question",
    "answer",
    "answer_norm",
    "pred",
    "pred_norm",
    "correct",
    "ntp_loss",
    "valid_answer_tokens",
]

SUMMARY_FIELDNAMES = [
    "dataset_type",
    "group",
    "n",
    "acc_n",
    "acc",
    "row_acc",
    "circular_n",
    "circular_acc",
    "precision",
    "recall",
    "f1",
    "yes_ratio",
    "unknown_ratio",
    "tp",
    "fp",
    "tn",
    "fn",
    "pair_n",
    "acc_plus",
    "mme_score",
    "ntp_n",
    "sample_mean_ntp",
    "token_mean_ntp",
    "answer_tokens",
]


def save_rows(rows: List[Dict[str, Any]], output_csv: str) -> None:
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETAIL_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def save_summary(summary_rows: List[Dict[str, Any]], summary_csv: str) -> None:
    os.makedirs(os.path.dirname(summary_csv) or ".", exist_ok=True)

    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(summary_rows)


def build_summary(rows: List[Dict[str, Any]], dataset_type: str) -> List[Dict[str, Any]]:
    summary_rows = []

    overall = merge_metrics(rows, dataset_type=dataset_type)
    summary_rows.append({"dataset_type": dataset_type, "group": "overall", **overall})

    grouped = defaultdict(list)
    for r in rows:
        grouped[r["group"]].append(r)

    for group_name in sorted(grouped.keys()):
        if group_name == "all":
            continue
        metrics = merge_metrics(grouped[group_name], dataset_type=dataset_type)
        summary_rows.append({"dataset_type": dataset_type, "group": group_name, **metrics})

    return summary_rows


def _to_float_or_nan(v) -> float:
    try:
        return float(v)
    except Exception:
        return float("nan")


def _to_int_or_zero(v) -> int:
    try:
        return int(v)
    except Exception:
        return 0


def print_summary(summary_rows: List[Dict[str, Any]], dataset_type: str) -> None:
    print("\n" + "=" * 120)
    print(f"[Summary] dataset_type={dataset_type}")
    print("-" * 120)

    if dataset_type == "pope":
        print(
            f"{'group':>18} {'n':>7} {'acc':>8} {'prec':>8} {'recall':>8} {'f1':>8} "
            f"{'yes':>8} {'unk':>8} {'s_ntp':>10} {'t_ntp':>10} {'ans_tok':>8}"
        )
    elif dataset_type == "mme":
        print(
            f"{'group':>24} {'n':>7} {'pair_n':>7} {'acc':>8} {'acc+':>8} {'score':>9} "
            f"{'yes':>8} {'unk':>8} {'s_ntp':>10} {'t_ntp':>10} {'ans_tok':>8}"
        )
    elif dataset_type == "mmb":
        print(
            f"{'group':>24} {'rows':>7} {'circ_n':>7} {'circ_acc':>9} {'row_acc':>8} "
            f"{'unk':>8} {'s_ntp':>10} {'t_ntp':>10} {'ans_tok':>8}"
        )
    else:
        print(
            f"{'group':>18} {'n':>7} {'acc':>8} {'s_ntp':>10} {'t_ntp':>10} {'ans_tok':>8}"
        )

    print("-" * 120)

    for r in summary_rows:
        if dataset_type == "pope":
            print(
                f"{str(r['group']):>18} "
                f"{int(r['n']):7d} "
                f"{_to_float_or_nan(r['acc']):8.4f} "
                f"{_to_float_or_nan(r['precision']):8.4f} "
                f"{_to_float_or_nan(r['recall']):8.4f} "
                f"{_to_float_or_nan(r['f1']):8.4f} "
                f"{_to_float_or_nan(r['yes_ratio']):8.4f} "
                f"{_to_float_or_nan(r['unknown_ratio']):8.4f} "
                f"{_to_float_or_nan(r['sample_mean_ntp']):10.6f} "
                f"{_to_float_or_nan(r['token_mean_ntp']):10.6f} "
                f"{int(r['answer_tokens']):8d}"
            )
        elif dataset_type == "mme":
            print(
                f"{str(r['group']):>24} "
                f"{int(r['n']):7d} "
                f"{_to_int_or_zero(r.get('pair_n', 0)):7d} "
                f"{_to_float_or_nan(r['acc']):8.4f} "
                f"{_to_float_or_nan(r['acc_plus']):8.4f} "
                f"{_to_float_or_nan(r['mme_score']):9.2f} "
                f"{_to_float_or_nan(r['yes_ratio']):8.4f} "
                f"{_to_float_or_nan(r['unknown_ratio']):8.4f} "
                f"{_to_float_or_nan(r['sample_mean_ntp']):10.6f} "
                f"{_to_float_or_nan(r['token_mean_ntp']):10.6f} "
                f"{int(r['answer_tokens']):8d}"
            )
        elif dataset_type == "mmb":
            print(
                f"{str(r['group']):>24} "
                f"{int(r['n']):7d} "
                f"{_to_int_or_zero(r.get('circular_n', 0)):7d} "
                f"{_to_float_or_nan(r['circular_acc']):9.4f} "
                f"{_to_float_or_nan(r['row_acc']):8.4f} "
                f"{_to_float_or_nan(r['unknown_ratio']):8.4f} "
                f"{_to_float_or_nan(r['sample_mean_ntp']):10.6f} "
                f"{_to_float_or_nan(r['token_mean_ntp']):10.6f} "
                f"{int(r['answer_tokens']):8d}"
            )
        else:
            print(
                f"{str(r['group']):>18} "
                f"{int(r['n']):7d} "
                f"{_to_float_or_nan(r['acc']):8.4f} "
                f"{_to_float_or_nan(r['sample_mean_ntp']):10.6f} "
                f"{_to_float_or_nan(r['token_mean_ntp']):10.6f} "
                f"{int(r['answer_tokens']):8d}"
            )

    print("=" * 120)
