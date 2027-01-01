# Code and results for "Smoothing bias and efficiency loss in adaptive one-step regression with nonsmooth estimating functions"

Author: Serhii Zabolotnii. All observations are simulated.

## Contents

- `scripts/`: estimators, simulations, interval certificate and tests. `cusp_fit.py` is the simplest entry point.
- `results/cusp_2026-12-30/`: development runs, first stream (`validation/`), second stream (`ablation/`) and individual losses.
- `results/ranking_2026-12-30/`: interval certificate (`intervals.csv`), constants and replays.
- `results/tie_2026-12-30/`: numerical check of the exact tie.
- `results/pilot-audit/`: comparison with the simple switch (`paired.csv.gz`, `holdout.csv`, `holdout.py`).
- `results/letter_2026-11-13/`: losses of the initial development runs, used to check the replays.
- `results/generating_2026-11-12/`: printed tables of the initial large-sample runs (law names in Ukrainian), used by one test.
- `paper/full/`: generator of every table and figure, the table files and `claims.yaml`, which links each printed number to a file and row.
- `SHA256SUMS`: digests of the files in this folder.

Stored names: `old` is Base, `GateOld` and `min_old` are Short, `GateCV` and `joint_cv` are Joint.
The tables carry English and Ukrainian labels through the macro `\loc{English}{Ukrainian}`.

Run all commands from this folder.

## Check the stored numbers (about one minute)

    python3 paper/full/verify_full.py

This checks file digests and recalculates the comparisons from individual losses.
It does not use the functions that made the tables.

## Rebuild tables and figures

    python3 paper/full/make_evidence.py

## Check the interval certificate

    python3 scripts/ranking_certificate.py new_intervals.csv
    cmp new_intervals.csv results/ranking_2026-12-30/intervals.csv
    python3 scripts/ranking_crosscheck.py new_intervals.csv

## Repeat the simulations (several hours)

Use a new output directory.

    export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python3 scripts/cusp_mc.py out/replay --workers 5
    python3 scripts/cusp_validate.py out/validation --workers 3
    python3 scripts/cusp_ablation.py out/ablation --workers 5
    python3 scripts/ranking_replay.py out/ranking --workers 5

`results/pilot-audit/holdout.py` repeats the switch comparison and overwrites its two
result files, so run it in a copy. Identical bytes are expected only with the same
numerical libraries.

## Versions

Python 3.13.12, NumPy 2.4.6, SciPy 1.17.1, mpmath 1.3.0, PyYAML and Matplotlib.
pandas is needed for `holdout.py` and pytest for the tests.
