import argparse
import json
import os
import re
from collections import defaultdict

import pandas as pd


def normalize_answer(x):
    """
    Extract A/B/C/D from model output or file field.
    Supports:
    - "A"
    - "Answer: A"
    - "(A)"
    - ["A"]
    - {"answer": "A"}
    """
    if x is None:
        return None

    if isinstance(x, list):
        if len(x) == 0:
            return None
        return normalize_answer(x[0])

    if isinstance(x, dict):
        for k in ["answer", "prediction", "pred", "response", "text", "output"]:
            if k in x:
                return normalize_answer(x[k])
        return None

    s = str(x).strip()

    # Direct single-letter answer
    if s.upper() in ["A", "B", "C", "D"]:
        return s.upper()

    # Common patterns
    patterns = [
        r"\u7b54\u6848[:\uFF1A]?\s*([ABCD])",
        r"Answer[:\uFF1A]?\s*([ABCD])",
        r"answer[:\uFF1A]?\s*([ABCD])",
        r"\u9009\u9879[:\uFF1A]?\s*([ABCD])",
        r"option[:\uFF1A]?\s*([ABCD])",
        r"\(([ABCD])\)",
        r"\b([ABCD])\b",
    ]

    for p in patterns:
        m = re.search(p, s, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()

    return None


def read_official_tsv(path):
    df = pd.read_csv(path, sep="\t")

    if "index" not in df.columns:
        raise ValueError(f"Official TSV must contain 'index'. Columns: {list(df.columns)}")

    if "answer" not in df.columns:
        raise ValueError(f"Official TSV must contain 'answer'. Columns: {list(df.columns)}")

    df["index"] = df["index"].astype(int)
    df["answer_norm"] = df["answer"].apply(normalize_answer)

    return df


def read_prediction_file(path):
    ext = os.path.splitext(path)[1].lower()

    if ext == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return pd.DataFrame(rows)

    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)

        if isinstance(obj, list):
            return pd.DataFrame(obj)

        if isinstance(obj, dict):
            # lmms-eval / custom outputs may wrap samples in a field
            for k in ["samples", "results", "predictions", "data"]:
                if k in obj and isinstance(obj[k], list):
                    return pd.DataFrame(obj[k])

            # Or direct index -> answer dict
            rows = []
            for k, v in obj.items():
                rows.append({"index": k, "prediction": v})
            return pd.DataFrame(rows)

    if ext == ".csv":
        return pd.read_csv(path)

    if ext == ".tsv":
        return pd.read_csv(path, sep="\t")

    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    raise ValueError(f"Unsupported prediction file type: {ext}")


def find_index_column(df):
    candidates = [
        "index",
        "doc_id",
        "question_id",
        "sample_id",
        "id",
    ]

    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(f"Cannot find index column. Columns: {list(df.columns)}")


def find_prediction_column(df):
    candidates = [
        "prediction",
        "pred",
        "answer",
        "response",
        "output",
        "text",
        "filtered_resps",
        "resps",
        "model_response",
    ]

    for c in candidates:
        if c in df.columns:
            return c

    raise ValueError(f"Cannot find prediction column. Columns: {list(df.columns)}")


def prepare_predictions(pred_path):
    df = read_prediction_file(pred_path)

    index_col = find_index_column(df)
    pred_col = find_prediction_column(df)

    pred_df = pd.DataFrame()
    pred_df["index"] = df[index_col].astype(str).str.extract(r"(\d+)")[0].astype(int)
    pred_df["raw_prediction"] = df[pred_col]
    pred_df["pred_norm"] = pred_df["raw_prediction"].apply(normalize_answer)

    # If duplicated index appears, keep the last prediction
    pred_df = pred_df.drop_duplicates(subset=["index"], keep="last")

    return pred_df


def circular_group_id(index):
    """
    MMBench circular examples:
    2394, 1002394, 2002394, 3002394
    should belong to the same group 2394.

    Therefore use index % 1000000.
    """
    return int(index) % 1000000


def evaluate(official_tsv, pred_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    gt_all = read_official_tsv(official_tsv)
    pred = prepare_predictions(pred_file)

    # Keep only questions that are present in the prediction file.
    pred_indices = set(pred["index"].tolist())
    gt = gt_all[gt_all["index"].isin(pred_indices)].copy()

    # Check for predicted indices missing from the official answer file.
    gt_indices = set(gt["index"].tolist())
    pred_only_indices = sorted(list(pred_indices - gt_indices))

    if len(pred_only_indices) > 0:
        print(f"[Warning] {len(pred_only_indices)} predicted indices are not found in official TSV.")
        print(f"[Warning] First 20 missing indices: {pred_only_indices[:20]}")

    # Use an inner merge so only indices present in both files are evaluated.
    merged = gt.merge(pred, on="index", how="inner")

    merged["correct_single"] = merged["answer_norm"] == merged["pred_norm"]
    merged["missing_pred"] = merged["pred_norm"].isna()
    merged["circular_group"] = merged["index"].apply(circular_group_id)

    # The per-question denominator contains evaluated questions with official answers.
    total_questions = len(merged)
    correct_questions = int(merged["correct_single"].sum())
    question_acc = correct_questions / total_questions if total_questions else 0.0

    # Circular accuracy:
    # A circular group is correct only when every included variant is correct.
    # For example, if 2394, 1002394, 2002394, and 3002394 are all present,
    # all four predictions must be correct.
    group_rows = []
    for gid, g in merged.groupby("circular_group"):
        all_correct = bool(g["correct_single"].all())

        group_rows.append({
            "circular_group": gid,
            "num_questions": len(g),
            "all_correct": all_correct,
            "num_correct": int(g["correct_single"].sum()),
            "indices": ",".join(map(str, g["index"].tolist())),
            "answers": ",".join(map(str, g["answer_norm"].tolist())),
            "preds": ",".join(map(str, g["pred_norm"].tolist())),
        })

    group_df = pd.DataFrame(group_rows)
    total_groups = len(group_df)
    correct_groups = int(group_df["all_correct"].sum())
    circular_acc = correct_groups / total_groups if total_groups else 0.0

    # Save detailed files
    merged.to_csv(os.path.join(output_dir, "per_question_detail.csv"), index=False)
    group_df.to_csv(os.path.join(output_dir, "per_circular_group_detail.csv"), index=False)

    wrong_questions = merged[~merged["correct_single"]]
    wrong_questions.to_csv(os.path.join(output_dir, "wrong_questions.csv"), index=False)

    wrong_groups = group_df[~group_df["all_correct"]]
    wrong_groups.to_csv(os.path.join(output_dir, "wrong_circular_groups.csv"), index=False)

    summary = {
        "official_tsv": official_tsv,
        "prediction_file": pred_file,

        "official_total_rows": len(gt_all),
        "prediction_total_rows": len(pred),
        "evaluated_questions": total_questions,
        "pred_only_indices_not_in_official_tsv": len(pred_only_indices),

        "correct_questions": correct_questions,
        "question_acc": question_acc,

        "total_circular_groups": total_groups,
        "correct_circular_groups": correct_groups,
        "circular_acc": circular_acc,

        "missing_predictions": int(merged["missing_pred"].sum()),
    }

    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("========== MMBench Circular Evaluation ==========")
    print(f"Official TSV:              {official_tsv}")
    print(f"Prediction file:           {pred_file}")
    print("-----------------------------------------------")
    print(f"Official total rows:        {len(gt_all)}")
    print(f"Prediction total rows:      {len(pred)}")
    print(f"Evaluated questions:        {total_questions}")
    print(f"Pred-only missing in TSV:   {len(pred_only_indices)}")
    print("-----------------------------------------------")
    print(f"Correct questions:          {correct_questions}")
    print(f"Question accuracy:          {question_acc:.4f}")
    print("-----------------------------------------------")
    print(f"Total circular groups:      {total_groups}")
    print(f"Correct circular groups:    {correct_groups}")
    print(f"Circular accuracy:          {circular_acc:.4f}")
    print("-----------------------------------------------")
    print(f"Saved to:                   {output_dir}")
    print("================================================")


def main():
    parser = argparse.ArgumentParser(
        description="Compute per-question and circular MMBench accuracy."
    )
    parser.add_argument(
        "--official_tsv", required=True,
        help="Official MMBench TSV containing the answer column.",
    )
    parser.add_argument(
        "--pred_file", required=True,
        help="lmms-eval prediction file (JSON, JSONL, CSV, TSV, or XLSX).",
    )
    parser.add_argument(
        "--output_dir", required=True,
        help="Directory for the merged details and score summary.",
    )
    args = parser.parse_args()

    evaluate(args.official_tsv, args.pred_file, args.output_dir)


if __name__ == "__main__":
    main()
