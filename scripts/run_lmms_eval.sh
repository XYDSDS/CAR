#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
  echo "Usage: $0 <task> [visionzip|car] [physical_gpu_id]" >&2
  echo "Tasks: gqa pope mme mmbench_en mmbench_cn scienceqa_img chartqa" >&2
  exit 2
fi

TASK_KEY="$1"
MODE="${2:-car}"
GPU_ID="${3:-0}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LMMS_DIR="${ROOT_DIR}/third_party/lmms-eval"
PROFILE_JSON="${ROOT_DIR}/configs/llava15_visionzip32_profiles.json"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/lmms_eval}"

if [[ ! -d "${LMMS_DIR}/lmms_eval" ]]; then
  echo "lmms-eval is not installed. Run: bash ${ROOT_DIR}/setup.sh" >&2
  exit 2
fi

case "${MODE}" in
  visionzip) USE_CAR=false ;;
  car) USE_CAR=true ;;
  *) echo "Mode must be visionzip or car, got: ${MODE}" >&2; exit 2 ;;
esac

read -r LMMS_TASK LAYERS BETA MODEL DOMINANT CONTEXTUAL ORIGINAL RETAINED PROFILE KEY_SCOPE QUERY_SCOPE < <(
  python - "${PROFILE_JSON}" "${TASK_KEY}" <<'PY'
import json
import sys

path, task = sys.argv[1:]
with open(path, encoding="utf-8") as handle:
    config = json.load(handle)
if task not in config["tasks"]:
    choices = ", ".join(config["tasks"])
    raise SystemExit(f"Unknown task {task!r}; choose one of: {choices}")
item = config["tasks"][task]
print(
    item["lmms_task"], item["layers"], item["beta"], config["model"],
    config["dominant_tokens"], config["contextual_tokens"],
    config["original_visual_tokens"], config["retained_visual_tokens"],
    config["profile"], config["key_scope"], config["query_scope"],
)
PY
)

OUT_DIR="${OUTPUT_ROOT}/${TASK_KEY}/${MODE}"
mkdir -p "${OUT_DIR}"

export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/visionzip/Llava:${LMMS_DIR}:${PYTHONPATH:-}"
export ATTN_REWEIGHT_DATASET="${TASK_KEY}"

MODEL_ARGS="pretrained=${MODEL},dominant=${DOMINANT},contextual=${CONTEXTUAL},attn_text_reweight=${USE_CAR},attn_use_count_aware_bias=true,attn_beta=${BETA},attn_original_visual_tokens=${ORIGINAL},attn_num_visual_tokens=${RETAINED},attn_reweight_profile=${PROFILE},attn_reweight_layers=${LAYERS},attn_key_scope=${KEY_SCOPE},attn_query_scope=${QUERY_SCOPE},attn_implementation=eager,device=cuda:0,device_map=cuda:0,conv_template=vicuna_v1"

echo "Task:       ${TASK_KEY} (${LMMS_TASK})"
echo "Mode:       ${MODE}"
echo "GPU:        ${GPU_ID} (visible as cuda:0)"
echo "VisionZip:  ${DOMINANT}+${CONTEXTUAL}=${RETAINED}"
echo "CAR:        ${USE_CAR}; layers=${LAYERS}; beta=${BETA}"
echo "Output:     ${OUT_DIR}"

cd "${LMMS_DIR}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python -m lmms_eval \
  --model llava_visionzip_reweight \
  --model_args "${MODEL_ARGS}" \
  --tasks "${LMMS_TASK}" \
  --batch_size 1 \
  --log_samples \
  --output_path "${OUT_DIR}"
