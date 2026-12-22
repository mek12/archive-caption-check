#!/usr/bin/env bash
# Full experiment: embeddings, claims, evidence, training, validation, test, degraded photos, filters.
# Usage: DGM4=/path/to/DGM4 bash run_all.sh [GPU_ID]      (default dataset folder: data/dgm4)
# Finished steps are skipped when the script runs again. Trained models are written to models/rerun, so the submitted ones stay untouched.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:-0}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
DGM4="${DGM4:-data/dgm4}"; F=data/full; X=data/examples; M="${MODELS:-models/rerun}"; R="${OUT:-results/rerun}"; mkdir -p "$R"
[ -f "$DGM4/metadata/test.json" ] || { echo "ERROR: $DGM4/metadata/test.json is missing (see README, Data access)"; exit 1; }
python -c 'import torch; assert torch.cuda.is_available(), "no GPU visible"'
python scripts/dgm4_prepare.py --dgm4 "$DGM4" --splits train val test --embed-only --out $F --workers 4
[ -f $X/ex_ent.npy ] || python scripts/build_examples.py --data $F --out $X --splits train val test
[ -f $X/evidence.npz ] || python scripts/build_evidence.py --data $F --ex $X
python scripts/train.py --data $F --ex $X --out "$M"
python scripts/evaluate.py --data $F --ex $X --models "$M" --split val --out "$R/val.json" --boot 300
python scripts/evaluate.py --data $F --ex $X --models "$M" --split test --out "$R/test.json" --boot 1000
python scripts/robustness.py --data $F --ex $X --models "$M" --dgm4 "$DGM4" --split test --out "$R/robustness_test.json"
python scripts/export_cases.py --data $F --ex $X --models "$M" --cases "$R/cases_test.json" --config "$R/frozen_threshold.json"
python scripts/filter_baseline.py --data $F --ex $X --models "$M" --split test --out "$R/filter_test.json"
echo "DONE $(date)"
