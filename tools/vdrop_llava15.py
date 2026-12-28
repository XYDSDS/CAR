#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Single-dataset V-Drop evaluation for LLaVA-v1.5/VisionZip.

import os
import re
import ast
import json
import glob
import argparse
from contextlib import nullcontext
from typing import Any, Dict, List

import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from datasets import load_from_disk, load_dataset, Dataset, concatenate_datasets

from visionzip.Llava.llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from visionzip.Llava.llava.mm_utils import (
    get_model_name_from_path,
    tokenizer_image_token,
    process_images,
)
from visionzip.Llava.llava.model.builder import load_pretrained_model
from visionzip.main import visionzip

from visionzip.dataset_utils import (
    build_prompt,
    filter_dataset,
    format_question_for_eval,
    infer_dataset_type,
    normalize_answer,
    str2bool,
)


DROP_LIST = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
SCIENCEQA_ALIASES = {"scienceqa", "sqa", "scienceqa_img", "scienceqa-image", "scienceqa_image"}
TEXTVQA_ALIASES = {"textvqa", "text_vqa", "text-vqa", "textvqa_val", "textvqa_validation"}
VQAV2_ALIASES = {"vqav2", "vqa_v2", "vqa-v2", "vqa2", "vqa_v2_val", "vqav2_val", "vqav2_validation"}
CHARTQA_ALIASES = {"chartqa", "chart_qa", "chart-vqa", "chartvqa", "chart_vqa", "chart-vqa", "chartqa_val", "chartqa_test", "chartvqa_val", "chartvqa_test"}
MMBENCH_ALIASES = {
    "mmb", "mmbench", "mmbench_en", "mmbench_cn", "mmbenchen", "mmbenchcn",
    "mmb_en", "mmb_cn", "mmbench-en", "mmbench-cn", "mmbench_en_test", "mmbench_cn_test",
}
KNOWN_DATASET_TYPES = {"pope", "gqa", "mme", "mmb"}


def parse_args():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=(
            "Measure a cumulative visual-access removal curve for one "
            "LLaVA-v1.5/VisionZip calibration dataset."
        ),
    )

    p.add_argument("--model_path", default="liuhaotian/llava-v1.5-7b")
    p.add_argument("--model_base", default=None)
    p.add_argument("--conv_mode", default="llava_v1")

    p.add_argument(
        "--dataset_type",
        default="auto",
        choices=[
            "auto", "pope", "gqa", "mme", "mmb",
            "mmbench", "mmbench_en", "mmbench_cn", "mmbenchen", "mmbenchcn", "mmb_en", "mmb_cn",
            "scienceqa", "sqa", "scienceqa_img",
            "textvqa", "text_vqa", "text-vqa", "textvqa_val", "textvqa_validation",
            "vqav2", "vqa_v2", "vqa-v2", "vqa2", "vqa_v2_val", "vqav2_val", "vqav2_validation",
            "chartqa", "chart_qa", "chart-vqa", "chartvqa", "chart_vqa", "chart-vqa",
            "chartqa_val", "chartqa_test", "chartvqa_val", "chartvqa_test",
        ],
    )
    p.add_argument(
        "--dataset_path", required=True,
        help="Dataset directory saved with Hugging Face Dataset.save_to_disk().",
    )
    p.add_argument("--dataset_split", default="test")
    p.add_argument("--category", default="all")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--device_map", default="cuda:0")

    # Disable this for original LLaVA profiling; enable it for post-pruning profiling.
    p.add_argument("--use_visionzip", type=str2bool, default=True)
    p.add_argument("--dominant", type=int, default=27)
    p.add_argument("--contextual", type=int, default=5)

    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument(
        "--output_dir", required=True,
        help="Directory for vdrop_summary.csv, predictions, and the curve plot.",
    )
    p.add_argument("--debug_first_n", type=int, default=2)

    return p.parse_args()


def load_dataset_flexible(dataset_path: str, dataset_split: str):
    """
    Support:
    1. a Hugging Face dataset saved with load_from_disk;
    2. directories containing Arrow files directly;
    3. parquet-style datasets.
    """
    try:
        return load_from_disk(dataset_path)
    except Exception as e:
        print(f"[Load] load_from_disk failed: {e}", flush=True)

    arrow_files = sorted(glob.glob(os.path.join(dataset_path, "*.arrow")))
    if arrow_files:
        print(f"[Load] fallback to arrow files: {len(arrow_files)}", flush=True)
        datasets = [Dataset.from_file(f) for f in arrow_files]
        return concatenate_datasets(datasets)

    try:
        return load_dataset(dataset_path, split=dataset_split)
    except Exception as e_load_dataset:
        data_dir = os.path.join(dataset_path, "data")
        if os.path.isdir(data_dir):
            pattern = os.path.join(data_dir, f"{dataset_split}-*.parquet")
        else:
            pattern = os.path.join(dataset_path, f"{dataset_split}-*.parquet")

        print(f"[Load] load_dataset failed: {e_load_dataset}", flush=True)
        print(f"[Load] fallback to parquet data_files={pattern!r}", flush=True)
        return load_dataset("parquet", data_files={dataset_split: pattern}, split=dataset_split)


def safe_str(x: Any) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()


def infer_dataset_type_vdrop(ds, requested_type: str, dataset_path: str) -> str:
    requested = str(requested_type).lower().strip()

    # Normalize aliases used by our local sampled datasets.
    if requested in SCIENCEQA_ALIASES:
        return "scienceqa"
    if requested in TEXTVQA_ALIASES:
        return "textvqa"
    if requested in VQAV2_ALIASES:
        return "vqav2"
    if requested in CHARTQA_ALIASES:
        return "chartqa"
    if requested in MMBENCH_ALIASES:
        return "mmb"
    if requested != "auto":
        return requested

    path_lower = str(dataset_path).lower()
    if "scienceqa" in path_lower or "science_qa" in path_lower or "sqa" in path_lower:
        return "scienceqa"
    if "chartqa" in path_lower or "chart_qa" in path_lower or "chart-vqa" in path_lower or "chartvqa" in path_lower:
        return "chartqa"
    if "vqav2" in path_lower or "vqa_v2" in path_lower or "vqa-v2" in path_lower:
        return "vqav2"
    if "textvqa" in path_lower or "text_vqa" in path_lower or "text-vqa" in path_lower:
        return "textvqa"
    if "mmbench" in path_lower or "mmb_" in path_lower or "mmb-" in path_lower:
        return "mmb"

    cols = set(getattr(ds, "column_names", []) or [])
    # ChartQA commonly contains question, answer, and image columns. Because
    # this resembles TextVQA, an explicit type or a chartqa path is preferred.
    chart_like_cols = {"chart_type", "chart", "source", "type"}
    if "question" in cols and "answer" in cols and ("image" in cols or "media" in cols) and len(cols.intersection(chart_like_cols)) > 0:
        return "chartqa"

    # VQAv2 commonly contains question, answers, question_id, and image.
    # TextVQA has a similar schema, so prefer a VQAv2 path or explicit type.
    # Distinctive VQAv2 fields still allow automatic detection.
    vqav2_like_cols = {"answer_type", "question_type", "multiple_choice_answer", "image_id"}
    if "question" in cols and "answers" in cols and ("image" in cols or "media" in cols) and len(cols.intersection(vqav2_like_cols)) > 0:
        return "vqav2"

    # TextVQA commonly contains question, answers/answer, image/media, and IDs.
    if "question" in cols and ("answers" in cols or "answer" in cols) and ("image" in cols or "media" in cols):
        # ScienceQA may share these fields but usually includes choices.
        if "choices" not in cols and len(cols.intersection({"A", "B", "C", "D", "a", "b", "c", "d"})) == 0:
            return "textvqa"

    # ScienceQA commonly contains question, choices, answer, image, and context.
    if "question" in cols and "choices" in cols and "answer" in cols:
        return "scienceqa"

    # MMBench sampled Arrow usually has question/answer plus A/B/C/D option columns.
    option_cols = {"A", "B", "C", "D", "a", "b", "c", "d"}
    if "question" in cols and "answer" in cols and len(cols.intersection(option_cols)) >= 2:
        return "mmb"

    return infer_dataset_type(ds, requested_type)


def filter_dataset_vdrop(ds, dataset_type: str, category: str):
    if not category or str(category).lower() == "all":
        return ds

    if dataset_type in KNOWN_DATASET_TYPES:
        try:
            return filter_dataset(ds, dataset_type, category)
        except Exception as e:
            print(f"[Warn] filter_dataset failed, fallback to generic filter: {e}", flush=True)

    # ScienceQA/fallback: filter on the first available category-like field.
    cols = set(getattr(ds, "column_names", []) or [])
    candidate_keys = ["category", "task", "subject", "topic", "split", "type", "source", "chart_type"]
    for key in candidate_keys:
        if key in cols:
            return ds.filter(lambda x: safe_str(x.get(key, "")).lower() == str(category).lower())

    print(f"[Warn] category={category!r} ignored because no category-like column exists.", flush=True)
    return ds




def parse_structured_field(raw: Any) -> Any:
    """
    Some converted datasets, especially ScienceQA, keep the original sample in
    a single data_json column. This helper parses JSON / python-literal strings
    into Python objects.
    """
    if raw is None:
        return None
    if isinstance(raw, (dict, list, tuple)):
        return raw

    s = safe_str(raw)
    if not s:
        return None

    try:
        return json.loads(s)
    except Exception:
        pass

    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def _message_role(msg: Dict[str, Any]) -> str:
    return safe_str(
        msg.get("role", msg.get("from", msg.get("speaker", msg.get("type", ""))))
    ).lower()


def _message_content(msg: Dict[str, Any]) -> str:
    content = msg.get("content", msg.get("value", msg.get("text", "")))
    if isinstance(content, list):
        parts = []
        for x in content:
            if isinstance(x, dict):
                parts.append(safe_str(x.get("text", x.get("content", x.get("value", "")))))
            else:
                parts.append(safe_str(x))
        content = "\n".join([p for p in parts if p])
    return safe_str(content).replace("<image>", "").strip()


def expand_data_json_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten item['data_json'] into the top-level item.

    ScienceQA converted samples may have top-level keys like:
      local_id, task, hf_path, ..., image, ..., data_json
    while question / choices / answer are inside data_json.
    """
    out = dict(item)
    payload = parse_structured_field(out.get("data_json"))

    if isinstance(payload, dict):
        # 1) Copy direct fields such as question, choices, answer, and hint.
        for k, v in payload.items():
            if k not in out or safe_str(out.get(k)) == "":
                out[k] = v
            else:
                # Preserve top-level fields while keeping a namespaced fallback.
                out.setdefault(f"data_json_{k}", v)

        # 2) Some converted formats add a data, metadata, or sample wrapper.
        for nested_key in ["data", "metadata", "sample", "example"]:
            nested = parse_structured_field(payload.get(nested_key))
            if isinstance(nested, dict):
                for k, v in nested.items():
                    if k not in out or safe_str(out.get(k)) == "":
                        out[k] = v

        # 3) LLaVA-style conversations or messages.
        msgs = None
        for mk in ["messages", "conversations", "conversation"]:
            if mk in payload:
                msgs = parse_structured_field(payload.get(mk))
                break

        if isinstance(msgs, list):
            user_text = ""
            assistant_text = ""
            for msg in msgs:
                if not isinstance(msg, dict):
                    continue
                role = _message_role(msg)
                content = _message_content(msg)
                if not content:
                    continue
                if not user_text and role in ["user", "human", "question"]:
                    user_text = content
                if not assistant_text and role in ["assistant", "gpt", "answer"]:
                    assistant_text = content
            if user_text and not safe_str(out.get("question")):
                out["question"] = user_text
            if assistant_text and not safe_str(out.get("answer")):
                out["answer"] = assistant_text

    return out


def resolve_image_path(path: str, dataset_path: str) -> str:
    path = safe_str(path)
    candidates = []
    if os.path.isabs(path):
        candidates.append(path)
    else:
        candidates.extend([
            path,
            os.path.join(dataset_path, path),
            os.path.join(os.path.dirname(dataset_path), path),
            os.path.join(os.path.dirname(dataset_path), "images", path),
            os.path.join(os.path.dirname(os.path.dirname(dataset_path)), "images", path),
            os.path.join(os.getcwd(), path),
        ])
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return path


def load_image_from_item(item: Dict[str, Any], dataset_path: str):
    """
    Support:
    1. PIL Image
    2. Hugging Face Image dictionaries: {"bytes": ..., "path": ...}
    3. local or relative image paths
    4. data:image/...;base64,... Data URI
    5. plain base64 image strings
    """
    import base64
    import io
    import binascii

    def decode_base64_image(text: str):
        text = safe_str(text)
        if not text:
            return None

        payload = text

        # Format emitted by the dataset download script:
        # data:image/jpeg;base64,/9j/4AAQ...
        if text.startswith("data:image"):
            if "," not in text:
                return None
            header, payload = text.split(",", 1)

            if ";base64" not in header.lower():
                return None

        # Ordinary paths are usually short; do not misclassify them as base64.
        elif len(text) < 128:
            return None

        try:
            raw = base64.b64decode(payload, validate=False)
            image = Image.open(io.BytesIO(raw))
            image.load()
            return image.convert("RGB")
        except (
            ValueError,
            TypeError,
            binascii.Error,
            OSError,
        ):
            return None

    def open_image_value(value):
        if value is None:
            return None

        # Already a PIL image.
        if hasattr(value, "convert"):
            return value.convert("RGB")

        # Some datasets wrap images in a list.
        if isinstance(value, (list, tuple)):
            for sub_value in value:
                image = open_image_value(sub_value)
                if image is not None:
                    return image
            return None

        # Hugging Face Image dictionary.
        if isinstance(value, dict):
            raw_bytes = value.get("bytes")
            if raw_bytes:
                try:
                    image = Image.open(io.BytesIO(bytes(raw_bytes)))
                    image.load()
                    return image.convert("RGB")
                except Exception:
                    pass

            for key in [
                "path",
                "image_path",
                "img_path",
                "file_name",
                "filename",
            ]:
                candidate = value.get(key)
                if candidate:
                    image = open_image_value(candidate)
                    if image is not None:
                        return image

            return None

        # Raw image bytes.
        if isinstance(value, (bytes, bytearray, memoryview)):
            try:
                image = Image.open(io.BytesIO(bytes(value)))
                image.load()
                return image.convert("RGB")
            except Exception:
                return None

        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None

            # Detect a data URI before attempting filesystem resolution.
            if text.startswith("data:image"):
                return decode_base64_image(text)

            # Try loading the value as an image path.
            try:
                resolved_path = resolve_image_path(text, dataset_path)
                if resolved_path and os.path.isfile(resolved_path):
                    with Image.open(resolved_path) as image:
                        return image.convert("RGB")
            except (OSError, ValueError):
                pass

            # Finally, try plain base64.
            return decode_base64_image(text)

        return None

    errors = []

    for key in [
        "media",
        "image",
        "image_path",
        "img_path",
        "path",
        "file_name",
        "filename",
    ]:
        if key not in item or item[key] is None:
            continue

        try:
            image = open_image_value(item[key])
            if image is not None:
                return image
            errors.append(f"{key}: unsupported or invalid image value")
        except Exception as exc:
            errors.append(
                f"{key}: {type(exc).__name__}: {exc}"
            )

    image_preview = ""
    if "image" in item and isinstance(item["image"], str):
        image_preview = item["image"][:50]

    raise RuntimeError(
        "Cannot load image from item. "
        f"keys={list(item.keys())}, "
        f"image_preview={image_preview!r}, "
        f"errors={errors}"
    )


def prepare_image_tensor(image, image_processor, model, device):
    image_tensor = process_images([image], image_processor, model.config)

    if isinstance(image_tensor, list):
        image_tensor = [x.to(device=device, dtype=torch.float16) for x in image_tensor]
    else:
        image_tensor = image_tensor.to(device=device, dtype=torch.float16)

    return image_tensor


def parse_choices(raw_choices: Any) -> List[str]:
    if raw_choices is None:
        return []

    if isinstance(raw_choices, (list, tuple)):
        return [safe_str(x) for x in raw_choices]

    s = safe_str(raw_choices)
    if not s:
        return []

    # Support serialized lists such as ["A", "B"] or "['A', 'B']".
    if s.startswith("[") and s.endswith("]"):
        try:
            v = json.loads(s)
            if isinstance(v, (list, tuple)):
                return [safe_str(x) for x in v]
        except Exception:
            pass
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (list, tuple)):
                return [safe_str(x) for x in v]
        except Exception:
            pass

    # Support options separated by ||| or newlines.
    if "|||" in s:
        return [x.strip() for x in s.split("|||") if x.strip()]

    return []


def get_choices_from_item(item: Dict[str, Any]) -> List[str]:
    for key in ["choices", "options", "candidate_answers", "candidates"]:
        if key in item:
            choices = parse_choices(item.get(key))
            if choices:
                return choices

    # Support expanded columns such as A/B/C/D or option_A.
    choices = []
    for letter in ["A", "B", "C", "D", "E", "F"]:
        for key in [letter, letter.lower(), f"option_{letter}", f"option_{letter.lower()}"]:
            if key in item and safe_str(item[key]):
                choices.append(safe_str(item[key]))
                break
    return choices


def format_mmbench_question(item: Dict[str, Any]) -> str:
    """
    Format MMBench-EN/CN samples as multiple-choice VQA.

    The sampled Arrow produced by download_mmbench_en_cn_500.py keeps original
    MMBench columns such as question, A, B, C, D, answer, category, etc.
    We build the prompt here instead of relying on an external TSV file.
    """
    question = ""
    for key in ["question", "query", "text", "prompt", "instruction", "problem", "stem"]:
        if key in item and safe_str(item[key]):
            question = safe_str(item[key])
            break
    if not question:
        raise RuntimeError(f"Cannot find MMBench question key. keys={list(item.keys())}")

    choices = get_choices_from_item(item)
    if choices:
        option_lines = []
        for i, choice in enumerate(choices):
            option_lines.append(f"{chr(ord('A') + i)}. {choice}")
        return "\n".join([f"Question: {question}", "Options:"] + option_lines) + "\nPlease answer with the option letter only."

    # Fallback if options were already included in question or absent.
    return question + "\nPlease answer with the option letter only."


def normalize_mmbench_answer(ans: Any, item: Dict[str, Any] = None) -> str:
    """
    Normalize MMBench predictions / labels to A-F whenever possible.
    Also maps option text back to its letter if the model outputs the full option.
    """
    choices = get_choices_from_item(item or {})

    if isinstance(ans, int):
        if 0 <= ans < 26:
            return chr(ord("A") + ans)

    s = safe_str(ans)
    if not s:
        return ""

    # Numeric labels are uncommon for MMBench, but support both 0-based and 1-based.
    if re.fullmatch(r"\d+", s):
        idx = int(s)
        if 0 <= idx < 26:
            return chr(ord("A") + idx)
        if 1 <= idx <= 26:
            return chr(ord("A") + idx - 1)

    # Direct answer formats: A, (A), Answer: A, The answer is A.
    m = re.search(r"(?:^|[^A-Za-z])([A-Fa-f])(?:[^A-Za-z]|$)", s)
    if m:
        return m.group(1).upper()

    # If output is option text, map back to the option letter.
    if choices:
        s_clean = clean_text_for_match(s)
        for i, c in enumerate(choices):
            c_clean = clean_text_for_match(c)
            if c_clean and (s_clean == c_clean or c_clean in s_clean or s_clean in c_clean):
                return chr(ord("A") + i)

    return clean_text_for_match(s)



def get_textvqa_answers(item: Dict[str, Any]) -> List[str]:
    """
    TextVQA annotation usually provides 10 human answers in `answers`.
    Some sampled Arrow files may store this list as JSON/list-string, or may only
    have a single `answer` field. This function returns a list for VQA scoring.
    """
    for key in ["answers", "all_answers", "gt_answers", "ground_truths", "answer"]:
        if key not in item or item[key] is None:
            continue
        raw = item[key]
        parsed = parse_structured_field(raw)
        if isinstance(parsed, (list, tuple)):
            answers = [safe_str(x) for x in parsed if safe_str(x)]
            if answers:
                return answers
        if isinstance(raw, (list, tuple)):
            answers = [safe_str(x) for x in raw if safe_str(x)]
            if answers:
                return answers
        s = safe_str(raw)
        if not s:
            continue
        # Some conversions join multiple answers with separators.
        for sep in ["|||", "###", "\t"]:
            if sep in s:
                answers = [x.strip() for x in s.split(sep) if x.strip()]
                if answers:
                    return answers
        return [s]
    return []


# Based on the standard VQA/TextVQA answer normalization used by VQAEval:
# lowercase, remove punctuation/articles, and normalize common number words.
_MANUAL_MAP = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}
_ARTICLES = {"a", "an", "the"}
_CONTRACTIONS = {
    "cant": "can't", "couldnt": "couldn't", "dont": "don't", "doesnt": "doesn't",
    "didnt": "didn't", "isnt": "isn't", "arent": "aren't", "wont": "won't",
    "wouldnt": "wouldn't", "shouldnt": "shouldn't", "hasnt": "hasn't", "havent": "haven't",
}


def normalize_textvqa_answer(ans: Any) -> str:
    s = safe_str(ans).lower().strip()
    if not s:
        return ""

    # Keep decimal points and commas inside numbers; replace other punctuation with space.
    s = s.replace("\n", " ").replace("\t", " ")
    s = re.sub(r"(?<!\d)[.,](?!\d)", " ", s)
    s = re.sub(r"[;:/\\!?\"\u201c\u201d\u2018\u2019()\[\]{}<>@#$%^&*_+=~`|]", " ", s)
    s = re.sub(r"-", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    words = []
    for w in s.split():
        w = _CONTRACTIONS.get(w, w)
        if w in _ARTICLES:
            continue
        w = _MANUAL_MAP.get(w, w)
        words.append(w)
    return " ".join(words).strip()


def textvqa_vqa_score(pred: Any, answers: List[str]) -> float:
    """
    Official VQA/TextVQA soft accuracy.

    For each of the 10 human answers, compare the prediction against the other
    9 answers and assign min(1, #matches / 3). The final score is the average
    over all human answers. This matches the standard VQA evaluation protocol
    used by TextVQA. If a converted subset only has one answer, fall back to the
    same soft formula on the available answers.
    """
    pred_norm = normalize_textvqa_answer(pred)
    ans_norm = [normalize_textvqa_answer(a) for a in answers if normalize_textvqa_answer(a)]
    if not pred_norm or not ans_norm:
        return 0.0

    if len(ans_norm) >= 2:
        scores = []
        for i, _ in enumerate(ans_norm):
            other_answers = ans_norm[:i] + ans_norm[i + 1:]
            match_count = sum(1 for a in other_answers if a == pred_norm)
            scores.append(min(1.0, match_count / 3.0))
        return float(sum(scores) / len(scores))

    # Fallback for non-standard one-answer subsets.
    return float(ans_norm[0] == pred_norm)


def format_textvqa_question(item: Dict[str, Any]) -> str:
    for key in ["question", "query", "text", "prompt", "instruction"]:
        if key in item and safe_str(item[key]):
            q = safe_str(item[key])
            break
    else:
        raise RuntimeError(f"Cannot find TextVQA question key. keys={list(item.keys())}")
    return q + "\nAnswer the question using the text in the image. Answer with a short phrase."


def get_vqav2_answers(item: Dict[str, Any]) -> List[str]:
    """
    VQAv2 validation annotations usually provide 10 answers. In lmms-lab/VQAv2,
    the `answers` field may be either:
      - list[str], e.g. ["yes", "yes", ...]
      - list[dict], e.g. [{"answer": "yes", ...}, ...]
    Some conversions may also provide `multiple_choice_answer` or `answer`.
    """
    for key in ["answers", "all_answers", "gt_answers", "ground_truths"]:
        if key not in item or item[key] is None:
            continue
        raw = item[key]
        parsed = parse_structured_field(raw)
        if isinstance(parsed, (list, tuple)):
            answers = []
            for x in parsed:
                if isinstance(x, dict):
                    ans = x.get("answer", x.get("raw_answer", x.get("text", "")))
                else:
                    ans = x
                if safe_str(ans):
                    answers.append(safe_str(ans))
            if answers:
                return answers
        if isinstance(raw, (list, tuple)):
            answers = []
            for x in raw:
                if isinstance(x, dict):
                    ans = x.get("answer", x.get("raw_answer", x.get("text", "")))
                else:
                    ans = x
                if safe_str(ans):
                    answers.append(safe_str(ans))
            if answers:
                return answers

    # Fallback: VQAv2 often has multiple_choice_answer as majority answer.
    for key in ["multiple_choice_answer", "answer", "label", "gt_answer", "ground_truth", "target", "gt"]:
        if key in item and item[key] is not None and safe_str(item[key]):
            return [safe_str(item[key])]

    return []


def format_vqav2_question(item: Dict[str, Any]) -> str:
    for key in ["question", "query", "text", "prompt", "instruction"]:
        if key in item and safe_str(item[key]):
            q = safe_str(item[key])
            break
    else:
        raise RuntimeError(f"Cannot find VQAv2 question key. keys={list(item.keys())}")
    return q + "\nAnswer the question with a short phrase."


def normalize_vqav2_answer(ans: Any) -> str:
    # VQAv2 uses the same VQA-style answer normalization as TextVQA.
    return normalize_textvqa_answer(ans)


def vqav2_vqa_score(pred: Any, answers: List[str]) -> float:
    # Standard VQA soft accuracy, identical to the TextVQA soft scoring protocol.
    return textvqa_vqa_score(pred, answers)


def format_chartqa_question(item: Dict[str, Any]) -> str:
    """
    Format ChartQA / ChartVQA question.

    lmms-eval's chartqa_doc_to_text is:
        pre_prompt + doc["question"] + post_prompt

    Here we return only the raw question and let build_prompt_vdrop wrap it in
    the normal LLaVA/GQA-style short-answer prompt, avoiding extra custom
    instructions that may change the generation distribution.
    """
    for key in ["question", "query", "text", "prompt", "instruction"]:
        if key in item and safe_str(item[key]):
            return safe_str(item[key])
    raise RuntimeError(f"Cannot find ChartQA question key. keys={list(item.keys())}")


def relaxed_correctness(prediction, target, max_relative_change: float = 0.05) -> bool:
    """
    ChartQA official relaxed correctness, aligned with lmms-eval's
    lmms_eval/tasks/chartqa/utils.py.

    The logic intentionally does NOT extract numbers from full sentences and
    does NOT strip units/commas, because lmms-eval simply tries float(text) or
    float(text.rstrip("%")) / 100.0. For non-numeric answers it uses exact
    lowercase string match.
    """
    prediction = safe_str(prediction)
    target = safe_str(target)

    def _to_float(text: str):
        try:
            if text.endswith("%"):
                # Convert percentages to floats.
                return float(text.rstrip("%")) / 100.0
            else:
                return float(text)
        except ValueError:
            return None

    prediction_float = _to_float(prediction)
    target_float = _to_float(target)

    # Keep the same truthiness behavior as lmms-eval:
    #   if prediction_float is not None and target_float:
    # so target == "0" falls back to exact string match.
    if prediction_float is not None and target_float:
        relative_change = abs(prediction_float - target_float) / abs(target_float)
        return relative_change <= max_relative_change
    else:
        return prediction.lower() == target.lower()


def chartqa_relaxed_score(pred: Any, answer: Any) -> float:
    """
    lmms-eval ChartQA score:
        score = relaxed_correctness(pred, doc["answer"])
        score = 1.0 if score else 0.0

    If a local converted dataset happens to store answer as a list, we evaluate
    each element with the same official function and accept any match. The
    standard lmms-lab/ChartQA field is a single string.
    """
    parsed = parse_structured_field(answer)
    if isinstance(parsed, (list, tuple)):
        return float(any(relaxed_correctness(pred, a) for a in parsed))
    if isinstance(answer, (list, tuple)):
        return float(any(relaxed_correctness(pred, a) for a in answer))
    return float(relaxed_correctness(pred, answer))


def normalize_chartqa_answer(ans: Any) -> str:
    """
    For logging only. The actual score uses chartqa_relaxed_score(), not this
    normalized representation.
    """
    return safe_str(ans).lower()

def get_raw_answer(item: Dict[str, Any]) -> Any:
    for key in ["answer", "label", "gt_answer", "ground_truth", "target", "gt", "correct_answer", "answer_idx", "answer_index"]:
        if key in item and item[key] is not None and safe_str(item[key]) != "":
            return item[key]
    return ""


def format_scienceqa_question(item: Dict[str, Any]) -> str:
    question = ""
    for key in ["question", "query", "text", "prompt", "instruction", "problem", "stem"]:
        if key in item and safe_str(item[key]):
            question = safe_str(item[key])
            break
    if not question:
        raise RuntimeError(f"Cannot find ScienceQA question key. keys={list(item.keys())}")

    prefix_parts = []
    # ScienceQA hint is question context; exclude lecture/solution to avoid leakage.
    for key in ["hint", "context", "caption"]:
        if key in item and safe_str(item[key]):
            prefix_parts.append(f"Context: {safe_str(item[key])}")

    choices = get_choices_from_item(item)
    if choices:
        option_lines = []
        for i, choice in enumerate(choices):
            option_lines.append(f"{chr(ord('A') + i)}. {choice}")
        body = "\n".join(prefix_parts + [f"Question: {question}", "Options:"] + option_lines)
        return body + "\nPlease answer with the option letter only."

    body = "\n".join(prefix_parts + [question])
    return body + "\nPlease answer concisely."


def format_question_vdrop(item: Dict[str, Any], dataset_type: str) -> str:
    if dataset_type == "scienceqa":
        return format_scienceqa_question(item)
    if dataset_type == "textvqa":
        return format_textvqa_question(item)
    if dataset_type == "vqav2":
        return format_vqav2_question(item)
    if dataset_type == "chartqa":
        return format_chartqa_question(item)
    if dataset_type == "mmb":
        return format_mmbench_question(item)

    try:
        return format_question_for_eval(item, dataset_type)
    except Exception as e:
        print(f"[Warn] format_question_for_eval failed, fallback to generic question: {e}", flush=True)
        for key in ["question", "query", "text", "prompt", "instruction", "problem", "stem"]:
            if key in item and safe_str(item[key]):
                return safe_str(item[key])
        raise RuntimeError(f"Cannot find question key. keys={list(item.keys())}")


def clean_text_for_match(x: Any) -> str:
    s = safe_str(x).lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_scienceqa_answer(ans: Any, item: Dict[str, Any] = None) -> str:
    choices = get_choices_from_item(item or {})

    # Hugging Face ScienceQA answers are commonly zero-based indices.
    if isinstance(ans, int):
        if 0 <= ans < 26:
            return chr(ord("A") + ans)

    s = safe_str(ans)
    if not s:
        return ""

    if re.fullmatch(r"\d+", s):
        idx = int(s)
        if 0 <= idx < 26:
            return chr(ord("A") + idx)
        if 1 <= idx <= 26:
            return chr(ord("A") + idx - 1)

    # Match forms such as "A", "(A)", "Answer: A", or "The answer is B".
    m = re.search(r"\b([A-Fa-f])\b", s)
    if m:
        return m.group(1).upper()

    # Map a generated option string back to its letter when possible.
    if choices:
        s_clean = clean_text_for_match(s)
        for i, c in enumerate(choices):
            c_clean = clean_text_for_match(c)
            if c_clean and (s_clean == c_clean or c_clean in s_clean or s_clean in c_clean):
                return chr(ord("A") + i)

    return s.lower().strip()


def normalize_answer_vdrop(ans: Any, dataset_type: str, item: Dict[str, Any] = None) -> str:
    if dataset_type == "scienceqa":
        return normalize_scienceqa_answer(ans, item=item)
    if dataset_type == "textvqa":
        return normalize_textvqa_answer(ans)
    if dataset_type == "vqav2":
        return normalize_vqav2_answer(ans)
    if dataset_type == "chartqa":
        return normalize_chartqa_answer(ans)
    if dataset_type == "mmb":
        return normalize_mmbench_answer(ans, item=item)

    try:
        return normalize_answer(ans, dataset_type=dataset_type)
    except Exception:
        return clean_text_for_match(ans)


def build_prompt_vdrop(question: str, model, dataset_type: str, conv_mode: str) -> str:
    # ScienceQA and MMBench are multiple choice, so avoid MME/POPE yes/no style.
    # Use the generic GQA prompt; option formatting is already in the question.
    prompt_dataset_type = "gqa" if dataset_type in {"scienceqa", "mmb", "textvqa", "vqav2", "chartqa"} else dataset_type
    try:
        return build_prompt(
            question=question,
            model=model,
            dataset_type=prompt_dataset_type,
            conv_mode=conv_mode,
        )
    except Exception as e:
        print(f"[Warn] build_prompt failed, fallback to simple LLaVA prompt: {e}", flush=True)
        return f"USER: {DEFAULT_IMAGE_TOKEN}\n{question}\nASSISTANT:"


def get_llm_layers(model):
    """
    Support VisionZip/LLaVA and common Hugging Face LLaVA layouts.
    liuhaotian/llava-v1.5-7b normally uses model.model.layers.
    """
    candidates = [
        lambda m: m.model.layers,
        lambda m: m.model.model.layers,
        lambda m: m.language_model.model.layers,
        lambda m: m.language_model.model.model.layers,
    ]

    for fn in candidates:
        try:
            layers = fn(model)
            if layers is not None:
                return layers
        except Exception:
            pass

    raise AttributeError("Cannot locate decoder layers. Please print(model) and adapt get_llm_layers().")


def infer_num_visual_tokens(args, model):
    """
    With VisionZip, the visual-token count is dominant + contextual.
    Without pruning, LLaVA-1.5 normally uses 576 visual tokens.
    """
    if args.use_visionzip:
        return int(args.dominant + args.contextual)

    try:
        vt = model.get_vision_tower()
        if hasattr(vt, "num_patches"):
            return int(vt.num_patches)
    except Exception:
        pass

    return 576


def get_image_span(input_ids, num_visual_tokens):
    """
    LLaVA replaces IMAGE_TOKEN_INDEX with a contiguous visual-token span.
    """
    pos = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
    if len(pos) == 0:
        raise RuntimeError("No IMAGE_TOKEN_INDEX found in input_ids. Check prompt construction.")

    start = int(pos[0].item())
    end = start + int(num_visual_tokens)
    return start, end


class VisionDropHook:
    """
    Zero image-token hidden states in the final ``drop_n_layers`` layers.
    For example, dropping eight layers removes explicit visual-token input
    from the final eight decoder layers.

    This zero/drop approximation is intended for layer-selection diagnostics.
    """
    def __init__(self, model, drop_n_layers):
        self.model = model
        self.layers = get_llm_layers(model)
        self.num_layers = len(self.layers)
        self.drop_n_layers = int(drop_n_layers)

        if self.drop_n_layers <= 0:
            raise ValueError("drop_n_layers must be positive.")

        if self.drop_n_layers >= self.num_layers:
            raise ValueError(
                f"drop_n_layers={self.drop_n_layers} >= num_layers={self.num_layers}"
            )

        self.start_layer = self.num_layers - self.drop_n_layers
        self.image_span = None
        self.handles = []

    def set_image_span(self, image_span):
        self.image_span = image_span

    def _zero_image_hidden(self, hidden_states):
        if self.image_span is None:
            return hidden_states

        if not torch.is_tensor(hidden_states):
            return hidden_states

        if hidden_states.dim() != 3:
            return hidden_states

        start, end = self.image_span

        # Decoding normally has seq_len=1 and no image-token positions.
        if hidden_states.shape[1] <= start:
            return hidden_states

        end = min(end, hidden_states.shape[1])
        hidden_states = hidden_states.clone()
        hidden_states[:, start:end, :] = 0
        return hidden_states

    def _pre_hook(self, module, inputs):
        if not inputs:
            return inputs
        hidden_states = self._zero_image_hidden(inputs[0])
        return (hidden_states,) + inputs[1:]

    def _post_hook(self, module, inputs, output):
        if isinstance(output, tuple):
            hidden_states = self._zero_image_hidden(output[0])
            return (hidden_states,) + output[1:]
        return self._zero_image_hidden(output)

    def __enter__(self):
        target_layers = self.layers[self.start_layer:]
        print(
            f"[VisionDrop] drop={self.drop_n_layers} | "
            f"num_layers={self.num_layers} | "
            f"start_layer={self.start_layer} | "
            f"target_layers={list(range(self.start_layer, self.num_layers))}",
            flush=True,
        )

        for layer in target_layers:
            self.handles.append(layer.register_forward_pre_hook(self._pre_hook))
            self.handles.append(layer.register_forward_hook(self._post_hook))

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for h in self.handles:
            h.remove()
        self.handles = []


def load_model(args):
    print("[Load] LLaVA model start", flush=True)

    if args.model_base is not None and str(args.model_base).lower() in ["none", "null", ""]:
        args.model_base = None

    model_name = get_model_name_from_path(args.model_path)

    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=args.model_path,
        model_base=args.model_base,
        model_name=model_name,
        device_map=args.device_map,
        device=args.device_map,
    )

    print("[Load] LLaVA model finished", flush=True)

    if args.use_visionzip:
        print(
            f"[VisionZip] enabled | dominant={args.dominant}, contextual={args.contextual}, "
            f"kept_tokens={args.dominant + args.contextual}",
            flush=True,
        )
        model = visionzip(model, dominant=args.dominant, contextual=args.contextual)
    else:
        print("[VisionZip] disabled", flush=True)

    model.eval()
    device = next(model.parameters()).device

    layers = get_llm_layers(model)
    print(f"[Model] num decoder layers = {len(layers)}", flush=True)
    print(f"[Model] num visual tokens = {infer_num_visual_tokens(args, model)}", flush=True)
    print(f"[Device] {device}", flush=True)

    return tokenizer, model, image_processor, context_len, device


@torch.no_grad()
def generate_answer(
    model,
    tokenizer,
    prompt,
    image_tensor,
    image_size,
    device,
    max_new_tokens,
    args,
    dropper=None,
):
    input_ids = tokenizer_image_token(
        prompt,
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(device)

    bad = input_ids[
        (input_ids != IMAGE_TOKEN_INDEX) &
        ((input_ids < 0) | (input_ids >= model.get_input_embeddings().weight.shape[0]))
    ]

    if bad.numel() > 0:
        raise RuntimeError(f"Bad token ids found: {bad[:50].tolist()}")

    if dropper is not None:
        num_visual_tokens = infer_num_visual_tokens(args, model)
        image_span = get_image_span(input_ids, num_visual_tokens)
        dropper.set_image_span(image_span)

    try:
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image_size],
            do_sample=False,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
    except TypeError:
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            do_sample=False,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    input_len = input_ids.shape[1]
    if output_ids.shape[1] > input_len:
        gen_ids = output_ids[0, input_len:]
    else:
        gen_ids = output_ids[0]

    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def evaluate_one_setting(
    ds,
    dataset_type,
    tokenizer,
    model,
    image_processor,
    device,
    args,
    drop_n_layers=None,
):
    rows = []
    correct = 0

    if drop_n_layers is None:
        ctx = nullcontext()
    else:
        ctx = VisionDropHook(model, drop_n_layers)

    with ctx as dropper:
        for idx, item in enumerate(tqdm(ds, desc=f"drop={drop_n_layers if drop_n_layers else 0}")):
            item_dict = expand_data_json_item(dict(item))

            question = format_question_vdrop(item_dict, dataset_type)

            if dataset_type == "textvqa":
                raw_answers = get_textvqa_answers(item_dict)
                raw_answer = raw_answers
                gt_norm = [normalize_textvqa_answer(a) for a in raw_answers]
            elif dataset_type == "vqav2":
                raw_answers = get_vqav2_answers(item_dict)
                raw_answer = raw_answers
                gt_norm = [normalize_vqav2_answer(a) for a in raw_answers]
            else:
                raw_answer = get_raw_answer(item_dict)
                gt_norm = normalize_answer_vdrop(raw_answer, dataset_type=dataset_type, item=item_dict)

            image = load_image_from_item(item_dict, args.dataset_path)
            image_tensor = prepare_image_tensor(
                image=image,
                image_processor=image_processor,
                model=model,
                device=device,
            )

            prompt = build_prompt_vdrop(
                question=question,
                model=model,
                dataset_type=dataset_type,
                conv_mode=args.conv_mode,
            )

            pred_text = generate_answer(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                image_tensor=image_tensor,
                image_size=image.size,
                device=device,
                max_new_tokens=args.max_new_tokens,
                args=args,
                dropper=dropper if drop_n_layers is not None else None,
            )

            pred_norm = normalize_answer_vdrop(pred_text, dataset_type=dataset_type, item=item_dict)
            if dataset_type == "textvqa":
                score = textvqa_vqa_score(pred_text, raw_answers)
                is_correct = int(score >= 1.0)
            elif dataset_type == "vqav2":
                score = vqav2_vqa_score(pred_text, raw_answers)
                is_correct = int(score >= 1.0)
            elif dataset_type == "chartqa":
                score = chartqa_relaxed_score(pred_text, raw_answer)
                is_correct = int(score)
            else:
                score = float(pred_norm == gt_norm)
                is_correct = int(score)
            correct += score

            row = {
                "idx": idx,
                "dataset_type": dataset_type,
                "question": str(question),
                "answer": str(raw_answer),
                "answer_norm": gt_norm,
                "pred": pred_text,
                "pred_norm": pred_norm,
                "score": float(score),
                "correct": is_correct,
                "drop_v_layers": 0 if drop_n_layers is None else int(drop_n_layers),
            }
            rows.append(row)

            if args.debug_first_n > 0 and idx < args.debug_first_n:
                print("\n" + "-" * 100)
                print(f"[Debug sample {idx}] dataset={dataset_type} drop={drop_n_layers if drop_n_layers else 0}")
                print("Q:", question)
                print("GT raw:", raw_answer, "| norm:", gt_norm)
                print("Pred raw:", repr(pred_text), "| norm:", pred_norm)
                print("Score:", score, "| Correct(full credit):", is_correct)
                print("-" * 100)

    acc = correct / max(len(ds), 1)
    return acc, rows


def plot_delta(summary_df, output_dir, dataset_type):
    plot_df = summary_df[summary_df["drop_v_layers"] > 0].copy()

    plt.figure(figsize=(8, 5))
    plt.plot(plot_df["drop_v_layers"], plot_df["delta_acc"], marker="o")
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("Dropped final vision layers")
    plt.ylabel("Delta Accuracy vs. Baseline")
    plt.title(f"{dataset_type.upper()} Vision Token Dropping: Delta Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fig_path = os.path.join(output_dir, f"{dataset_type}_vdrop_delta_curve.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()

    return fig_path


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("[Load] dataset:", args.dataset_path, flush=True)
    ds = load_dataset_flexible(args.dataset_path, args.dataset_split)

    dataset_type = infer_dataset_type_vdrop(ds, args.dataset_type, args.dataset_path)
    print(ds, flush=True)
    print("[Columns]", ds.column_names, flush=True)
    print("[Dataset type]", dataset_type, flush=True)

    ds = filter_dataset_vdrop(ds, dataset_type, args.category)

    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    print(f"[Data] samples = {len(ds)}", flush=True)

    tokenizer, model, image_processor, context_len, device = load_model(args)

    num_layers = len(get_llm_layers(model))
    valid_drops = [d for d in DROP_LIST if d < num_layers]

    print("[Run] baseline", flush=True)
    baseline_acc, baseline_rows = evaluate_one_setting(
        ds=ds,
        dataset_type=dataset_type,
        tokenizer=tokenizer,
        model=model,
        image_processor=image_processor,
        device=device,
        args=args,
        drop_n_layers=None,
    )

    pd.DataFrame(baseline_rows).to_csv(
        os.path.join(args.output_dir, "baseline_predictions.csv"),
        index=False,
    )

    summary = [{
        "setting": "baseline",
        "drop_v_layers": 0,
        "acc": baseline_acc,
        "delta_acc": 0.0,
        "performance_drop": 0.0,
    }]

    all_rows = []

    for drop_n in valid_drops:
        print(f"[Run] drop {drop_n} v-layers", flush=True)

        acc, rows = evaluate_one_setting(
            ds=ds,
            dataset_type=dataset_type,
            tokenizer=tokenizer,
            model=model,
            image_processor=image_processor,
            device=device,
            args=args,
            drop_n_layers=drop_n,
        )

        delta = acc - baseline_acc
        performance_drop = baseline_acc - acc

        summary.append({
            "setting": f"drop_{drop_n}_v_layers",
            "drop_v_layers": drop_n,
            "acc": acc,
            "delta_acc": delta,
            "performance_drop": performance_drop,
        })

        all_rows.extend(rows)

        pd.DataFrame(rows).to_csv(
            os.path.join(args.output_dir, f"drop_{drop_n}_predictions.csv"),
            index=False,
        )

        print(
            f"[Result] drop={drop_n} | acc={acc:.4f} | "
            f"delta_acc={delta:.4f} | performance_drop={performance_drop:.4f}",
            flush=True,
        )

    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(args.output_dir, "vdrop_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    pd.DataFrame(all_rows).to_csv(
        os.path.join(args.output_dir, "all_drop_predictions.csv"),
        index=False,
    )

    fig_path = plot_delta(summary_df, args.output_dir, dataset_type)

    print("\nDone.")
    print(f"Dataset type: {dataset_type}")
    print(f"Baseline Acc: {baseline_acc:.4f}")
    print(f"Summary saved to: {summary_path}")
    print(f"Figure saved to: {fig_path}")


if __name__ == "__main__":
    main()
