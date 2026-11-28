# Likelihood-score-guided noise calibration for QEC

Experiments for bivariate bicycle codes BB72, BB144 and BB288. Python 3.10+; CPU execution is supported. No external datasets or pretrained models required.

## 1. Setup

Extract the ZIP, then run:

```bash
cd likelihood_score_qec
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q test_noise_model.py
```

## 2. Train the estimators

```bash
python generator.py train --train 600 --workers 2
python patch.py train --train 600 --workers 2
python raw_patch.py --train 600
```

These commands train the generator-based, likelihood-score and raw-syndrome-histogram estimators from scratch.

## 3. Run the main benchmark

```bash
python benchmark.py --sizes 72 144 --cal 70 350 --workers 4 --out matched_results.json
python summarize.py
```

For a smaller development run after training:

```bash
python benchmark.py --sizes 72 --seeds 2081 --cal 70 --episodes 2 --workers 1 --out matched_results.json
python summarize.py
```

`--cal` sets the number of unlabeled calibration syndromes; `--seeds` selects evaluation seeds; `--episodes` controls the number of test episodes; `--workers` controls parallel processes. The development command overwrites `matched_results.json`; use a separate extracted directory to preserve a full run.

## 4. Run all experiments

```bash
WORKERS=4 bash reproduce.sh
```

This trains the models, runs additional ablations and BB288 transfer, and aggregates the measurements. Adjust `WORKERS` to available CPU and memory.

## 5. Outputs

Results and checkpoints are generated in the working directory. `summarize.py` writes `per_seed.csv`, `summary.csv` and `paired.csv`, containing logical error rates (percent), parameter-estimation errors and paired comparisons. Calibration timing is recorded in the benchmark JSON.

The proposed method is `score_rate`. The experiments assume Z-only code-capacity noise, perfect measurements, known marginal error rates and a known library of correlated pairs. Use multiple seeds for statistical comparisons.
