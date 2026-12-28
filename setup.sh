#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAVA_DIR="${ROOT_DIR}/visionzip/Llava"
LMMS_DIR="${ROOT_DIR}/third_party/lmms-eval"

LLAVA_REPO="https://github.com/haotian-liu/LLaVA.git"
LLAVA_COMMIT="c121f0432da27facab705978f83c4ada465e46fd"
LMMS_REPO="https://github.com/EvolvingLMMs-Lab/lmms-eval.git"
LMMS_COMMIT="49de0a5fa0233a78618d8dfd074e8fc940256542"

clone_at_commit() {
  local repo="$1"
  local commit="$2"
  local destination="$3"

  if [[ ! -d "${destination}/.git" ]]; then
    if [[ -e "${destination}" ]]; then
      echo "Refusing to replace non-git path: ${destination}" >&2
      exit 2
    fi
    mkdir -p "$(dirname "${destination}")"
    git clone "${repo}" "${destination}"
    git -C "${destination}" checkout --detach "${commit}"
  else
    local current
    current="$(git -C "${destination}" rev-parse HEAD)"
    if [[ "${current}" != "${commit}" ]]; then
      echo "Unexpected commit in ${destination}" >&2
      echo "  expected: ${commit}" >&2
      echo "  actual:   ${current}" >&2
      echo "Move the directory aside and rerun setup.sh." >&2
      exit 2
    fi
  fi
}

apply_patch_once() {
  local repository="$1"
  local patch_file="$2"

  if git -C "${repository}" apply --reverse --check "${patch_file}" >/dev/null 2>&1; then
    echo "Patch already applied: $(basename "${patch_file}")"
  elif git -C "${repository}" apply --check "${patch_file}"; then
    git -C "${repository}" apply "${patch_file}"
    echo "Applied patch: $(basename "${patch_file}")"
  else
    echo "Patch cannot be applied cleanly: ${patch_file}" >&2
    exit 2
  fi
}

echo "[1/5] Fetching fixed upstream revisions"
clone_at_commit "${LLAVA_REPO}" "${LLAVA_COMMIT}" "${LLAVA_DIR}"
clone_at_commit "${LMMS_REPO}" "${LMMS_COMMIT}" "${LMMS_DIR}"

echo "[2/5] Applying the minimal LLaVA and lmms-eval integration patches"
apply_patch_once "${LLAVA_DIR}" "${ROOT_DIR}/patches/llava_visionzip.patch"
apply_patch_once "${LMMS_DIR}" "${ROOT_DIR}/patches/lmms_eval_registry.patch"

echo "[3/5] Installing the lmms-eval model adapter"
install -m 0644 \
  "${ROOT_DIR}/integrations/lmms_eval/llava_visionzip_reweight.py" \
  "${LMMS_DIR}/lmms_eval/models/simple/llava_visionzip_reweight.py"

echo "[4/5] Installing local packages without changing pinned dependencies"
python -m pip install -e "${ROOT_DIR}" --no-deps
python -m pip install -e "${LLAVA_DIR}" --no-deps
python -m pip install -e "${LMMS_DIR}" --no-deps

echo "[5/5] Running import and registry checks"
PYTHONPATH="${ROOT_DIR}:${LLAVA_DIR}:${LMMS_DIR}:${PYTHONPATH:-}" \
ROOT_DIR_FOR_CHECK="${ROOT_DIR}" \
python - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["ROOT_DIR_FOR_CHECK"])
from visionzip import visionzip
from visionzip.attention_reweight import parse_layer_selection
from lmms_eval.models import get_model_manifest

assert callable(visionzip)
assert parse_layer_selection("6-11", 32) == set(range(6, 12))
manifest = get_model_manifest("llava_visionzip_reweight")
assert manifest.simple_class_path is not None
assert (root / "visionzip" / "Llava" / "llava" / "model" / "builder.py").is_file()
print("Import/registry checks passed.")
PY

cat <<EOF

Setup completed.

For this shell, run:
  export PYTHONPATH="${ROOT_DIR}:${LLAVA_DIR}:${LMMS_DIR}:\${PYTHONPATH:-}"

Then try:
  bash "${ROOT_DIR}/scripts/run_lmms_eval.sh" gqa car 0
EOF
