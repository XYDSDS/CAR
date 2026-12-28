# CAR: Causal Attention Recalibration (ICLR 2027)

[![Venue](https://img.shields.io/badge/ICLR-2027%20Accepted-blue)](https://openreview.net/forum?id=8EzC9x2YmS)
[![OpenReview](https://img.shields.io/badge/OpenReview-Paper-red)](https://openreview.net/forum?id=8EzC9x2YmS)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

Official minimal reproduction code for:

> **Retained but Underused: Modality Attention Imbalance after Visual Token Pruning**  
> Junbao Xu, et al.  
> *The Fifteenth International Conference on Learning Representations (ICLR), 2027*

## Overview

Visual token pruning accelerates vision-language models (VLMs) by discarding redundant image tokens, yet shrinking the token budget induces a **modality attention imbalance**: aggregate visual attention drops relative to textual attention, leaving retained visual tokens underused.

**Causal Attention Recalibration (CAR)** is a training-free post-pruning framework that:
1. Uses **Causal Attention Profiling** to identify decoder layers where visual evidence is causally critical.
2. Applies **Plateau Attention Recalibration** to rebalance text-to-vision attention within those critical layers with negligible computational overhead.

This repository provides minimal reproduction code for evaluating **LLaVA-v1.5-7B** with **VisionZip-32** and optional **CAR**. The paper's task-specific layers and beta values are already provided; V-Drop profiling and layer selection are optional.

## Repository Structure

```text
.
├── configs/
│   └── llava15_visionzip32_profiles.json  # task-specific causal layers and beta values
├── integrations/
│   └── lmms_eval/                         # lmms-eval model integration
├── patches/                               # patches for LLaVA and lmms-eval
├── scripts/
│   └── run_lmms_eval.sh                   # LMMS evaluation entry point
├── tools/
│   ├── eval_mmbench_circular.py           # MMBench test scoring
│   ├── vdrop_llava15.py                   # optional V-Drop profiling
│   └── causal_layer_selector.py           # optional causal-layer selection
├── visionzip/                             # VisionZip & CAR attention recalibration core
├── setup.sh                               # dependency repository setup
├── requirements.txt
├── pyproject.toml
├── THIRD_PARTY_NOTICES.md
└── LICENSE
```

## 1. Install

Reference environment: Python 3.10, PyTorch 2.1.2, torchvision 0.16.2,
Transformers 4.37.2, and a CUDA GPU with about 24 GiB memory.

```bash
conda create -n car-vzip python=3.10 -y
conda activate car-vzip

# Example for CUDA 11.8; select the wheel matching your CUDA version.
pip install torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
bash setup.sh
```

Optional Hugging Face mirror:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

## 2. Run LMMS evaluation

```bash
# bash scripts/run_lmms_eval.sh <task> <visionzip|car> <gpu_id>
bash scripts/run_lmms_eval.sh gqa car 0
bash scripts/run_lmms_eval.sh gqa visionzip 0
```

Replace `gqa` with a task from the table below, choose `car` or `visionzip`,
and replace `0` with the physical CUDA GPU ID. No source-code edit is needed.

Available tasks and supplied CAR settings:

| Task | lmms-eval task | Layers | Beta |
|---|---|---:|---:|
| `gqa` | `gqa` | 6-21 | 0.5 |
| `pope` | `pope` | 8-19 | 2.0 |
| `mme` | `mme` | 6-15 | 0.5 |
| `mmbench_en` | `mmbench_en_test` | 6-13 | 1.0 |
| `mmbench_cn` | `mmbench_cn_test` | 6-13 | 0.5 |
| `scienceqa_img` | `scienceqa_img` | 6-11 | 1.0 |
| `chartqa` | `chartqa` | 24-29 | 1.0 |

Results and sample logs are saved to:

```text
outputs/lmms_eval/<task>/<visionzip|car>/
```

Set a different output root if needed:

```bash
OUTPUT_ROOT=/ABSOLUTE/PATH/TO/RESULTS \
  bash scripts/run_lmms_eval.sh pope car 1
```

The default model is `liuhaotian/llava-v1.5-7b`. VisionZip retains 27
dominant and 5 contextual tokens. Edit
`configs/llava15_visionzip32_profiles.json` to change layers or beta.

## 3. Score MMBench test results

LMMS produces an MMBench submission file but no test score. Use the matching
official answer TSV to compute question and circular accuracy:

```bash
find outputs/lmms_eval/mmbench_en/car -path '*/submissions/*.xlsx' -print

python tools/eval_mmbench_circular.py \
  --official_tsv /ABSOLUTE/PATH/TO/MMBench_TEST_EN_V11.tsv \
  --pred_file /ABSOLUTE/PATH/TO/mmbench_en_test_results.xlsx \
  --output_dir outputs/mmbench_en_score
```

Use the corresponding CN files for `mmbench_cn`. Official answer TSV files
are not included. Replace both `/ABSOLUTE/PATH/TO/...` values; do not enter
the placeholders literally.

## 4. Optional: obtain causal layers

This section is not required for the LMMS reproduction above.

The profiling dataset should be saved with Hugging Face
`Dataset.save_to_disk(...)`; its directory normally contains
`dataset_info.json`, `state.json`, and one or more Arrow files. Run V-Drop on
one 500-example calibration set:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/vdrop_llava15.py \
  --dataset_path /ABSOLUTE/PATH/TO/GQA/random_500/merged \
  --dataset_type gqa \
  --output_dir outputs/vdrop/gqa \
  --device_map cuda:0 \
  --max_samples 500 \
  --use_visionzip true \
  --dominant 27 \
  --contextual 5
```

Replace `--dataset_path` and use its matching `--dataset_type`. The physical
GPU is selected by `CUDA_VISIBLE_DEVICES`; keep `--device_map cuda:0`.

The main output is `outputs/vdrop/gqa/vdrop_summary.csv`. Select its causal
layer interval with:

```bash
python tools/causal_layer_selector.py outputs/vdrop \
  --minimum_layer_fraction 0.20 \
  --excluded_output_blocks 1 \
  --minimum_active_blocks 2 \
  --fallback strongest-block \
  --output_csv outputs/selected_layers.csv
```

The selected interval is stored in the `selected_layers` column. Copy it into
the task's `layers` field in the configuration file to evaluate it.

## Notes

- Run all commands from this directory.
- Keep LMMS batch size at 1 if GPU memory is limited.
- Run `bash setup.sh` if `visionzip` or `llava` cannot be imported.
- Model weights, datasets, outputs, and official MMBench answers are not
  included. See `THIRD_PARTY_NOTICES.md` and `LICENSE`.

## Acknowledgements

This codebase builds upon [VisionZip](https://github.com/JIA-Lab-research/VisionZip), [LLaVA](https://github.com/haotian-liu/LLaVA), and [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for license details.

## Citation

If you find this repository helpful, please consider citing our paper:

```bibtex
@inproceedings{xu2027retained,
  title={Retained but Underused: Modality Attention Imbalance after Visual Token Pruning},
  author={Xu, Junbao and others},
  booktitle={The Fifteenth International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://openreview.net/forum?id=8EzC9x2YmS}
}
```
