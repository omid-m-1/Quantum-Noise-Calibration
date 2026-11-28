#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
W=${WORKERS:-4}
python -m pytest -q test_noise_model.py
python generator.py train --train 600 --workers 2
python generator.py test --sizes 72 --workers "$W" --out results.json
python generator.py test --sizes 144 --workers "$W" --out results144.json
python patch.py train --train 600 --workers 2
python patch.py test --workers "$W" --out patch_results.json
python support.py train --train 800
python support.py test --cal 70 --episodes 8 --workers "$W" --out support_results.json
python transfer.py train --train 600
python transfer.py test --workers "$W" --out transfer_results.json
python raw_patch.py --train 600
python benchmark.py --cal 70 --workers "$W" --out matched_results.json
python exact_logical.py --train 360
python exact_logical.py --train 360 --control
python exact_test.py test --workers "$W" --out exact_results.json
python transfer288.py test --workers "$W" --episodes 5 --out transfer288_results.json
python summarize.py
python pooled.py
python audit_topologies.py
