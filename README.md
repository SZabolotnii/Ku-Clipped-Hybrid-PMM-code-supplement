# Code supplement — adaptive one-step regression with fractional power bases

[![Lean](https://github.com/SZabolotnii/Ku-Clipped-Hybrid-PMM-code-supplement/actions/workflows/lean.yml/badge.svg)](https://github.com/SZabolotnii/Ku-Clipped-Hybrid-PMM-code-supplement/actions/workflows/lean.yml)

This repository holds the code and the stored results of two papers by Serhii Zabolotnii.

| Paper | Folder |
|---|---|
| "Smoothing bias and efficiency loss in adaptive one-step regression with nonsmooth estimating functions" | [`smoothing-bias/`](smoothing-bias/README.md), self-contained, with its own README, checksums and tests |
| "Adaptive robust regression with a fixed-dimension fractional power basis" | the rest of the repository, described below |

Release v1.3.0 adds `smoothing-bias/`. Nothing else changes in the results, the scripts or the Lean project.

## Adaptive robust regression with a fixed-dimension fractional power basis

Scripts, stored Monte Carlo replications and the Lean project behind the article
"Adaptive robust regression with a fixed-dimension fractional power basis"
and its online supplement (Appendices A–G). Releases v1.0.0 and v1.1.0 carry the earlier title,
"Choosing the exponent of a fractional power basis in adaptive robust regression".

Archived on Zenodo. The concept DOI
[10.5281/zenodo.24241608](https://doi.org/10.5281/zenodo.24241608) always resolves to the
latest version. Release v1.0.0 is
[doi:10.5281/zenodo.24241609](https://doi.org/10.5281/zenodo.24241609); release v1.1.0 adds
E6, the experiment with real barometer noise (Appendix F of the supplement).

**Release v1.2.0 corrects E6.** The gain of the selected exponent reported with v1.1.0 was an artefact of
the data processing. Do not cite the E6 results of v1.1.0 without this correction; see
[below](#correction-of-e6-v120). The release also adds an exploratory run on oil-well cycles
(`results/wells3w_2026-12-28/`), which is not part of the article. The theorems, Table 1 and the other
experiments are unchanged.

Release v1.2.1 adds the uncertainty of the oil-well run over whole records (`scripts/wells3w_alpha.py`): a gain
from selecting the exponent is not established there. It also corrects the line numbers that
`paper/make_tables.py` writes to its ledger. No table of the article or of the supplement changes.

Every table of the article and of the supplement is produced from the result files stored
here; the two table scripts never rerun a simulation. Running them regenerates
`paper/tables/table1.tex` and `paper/supplement/tables/*.tex`, and the output matches the
files the manuscript was built from byte for byte.

## Layout

| Path | What it is | Where it is used |
|---|---|---|
| `paper/make_tables.py` | Table 1 and every number quoted in the article, from `results/letter_2026-11-13/e7_per_rep/` and `e5_per_rep/` | Table 1, Sections 4–5 |
| `paper/make_supplement.py` | the 16 tables of the supplement, from the stored result files | Appendices A–F |
| `scripts/table1_mc.py`, `scripts/baselines_asm.R` | E7, the consolidated run behind Table 1 (the R script runs the `asm` baseline on the saved data) | Table 1, Appendix B |
| `scripts/tau_patp_adaptive_mc.py`, `scripts/run_largeN.sh` | the data-driven exponent at large N for three generating elements (Huber, bisquare, Welsch) | Appendix C |
| `scripts/selector_bias_pop.py` | population calculation of the selector's lag and of the bias rate | Appendix C |
| `scripts/t9_check.py` | numerical check of Theorem 1 | Appendix A |
| `scripts/newey_identity_check.py` | the identity with Newey's (1988) estimator, for integer and fractional bases | Appendix D |
| `scripts/baselines_mc.py`, `scripts/newey_weighted_mc.py` | E4 and E4b, comparisons with prior adaptive estimators | Appendix D |
| `scripts/sensitivity_mc.py` | E5, sensitivity to the contamination model and to the bisquare constant | Appendix E |
| `scripts/e6_rflymad.py`, `scripts/baselines_asm.R` | E6, the arms of Table 1 with errors resampled from real barometer-minus-GPS residuals; results in `results/letter_2026-11-15/` | Appendix F |
| `scripts/e6_zero_atom.py` | control of E6: the same arms with the exact zeros of the pool removed; results in `results/letter_2026-12-28/` | Appendix F |
| `scripts/wells3w_cycles.py`, `scripts/wells3w_alpha.py` | exploratory run on oscillation cycles of oil wells (Petrobras 3W, CC BY 4.0); results, data source and limits in `results/wells3w_2026-12-28/README.md`; tables `paper/supplement/tables/wells_*.tex` | not in the article |
| `scripts/tau_patp_mc.py`, `scripts/tau_patp_pop.py`, `scripts/generating_elements_mc.py`, `scripts/generating_elements_pop.py`, `scripts/poplaws.py` | exploratory runs on robust generating elements that preceded the article; their outputs are in `results/generating_2026-11-12/` | background only |
| `results/` | stored outputs: printed tables (`*.txt`) and per-replication arrays (`*_per_rep/`) | all |
| `results/letter_2026-11-13/selector/` | gate record of the Lean project (`gate.json`, `snapshot.json`) and the selector runs | Appendix A, C |
| `Lean/`, `lakefile.lean`, `lake-manifest.json`, `lean-toolchain` | Lean 4 project (v4.26.0, Mathlib v4.26.0): eight lemmas behind Theorem 2 and Proposition 3, each with a witness | Appendix A, G |

Comments in some scripts refer to working notes (`theory/*.tex`) that are not part of this
archive; their content is Appendix A of the online supplement.

## Reproduce

Python 3.13 with the versions in `requirements.txt`; R 4.5.3 with the package `asm` 0.2.4
for the `asm` baseline only.

```bash
python -m pip install -r requirements.txt
python paper/make_tables.py        # Table 1 and the quoted numbers, from stored results
python paper/make_supplement.py    # the 16 supplement tables, from stored results
```

`make_tables.py` also writes `paper/claims.yaml`, a ledger tying every number to its source;
outside the manuscript tree it reports that the printed forms were not found, which is expected.

To rerun a simulation, call the script with the arguments in its docstring, for example
`python scripts/table1_mc.py run results/new 2000 500,2000,8000` followed by
`Rscript scripts/baselines_asm.R results/new 8`. Seeds are fixed in each script
(`numpy.random.default_rng` with a seed sequence per law and sample size).

To check the Lean project:

```bash
lake exe cache get
lake build TauPATP
```

The build has no `sorry`; `#print axioms` reports only `propext`, `Classical.choice` and
`Quot.sound` for all sixteen theorems.

## E6 and the RflyMAD licence

E6 draws regression errors from the barometric-minus-GPS altitude residuals (5 Hz) of 50 real
no-fault flights of the RflyMAD dataset (Le et al., 2025, *The International Journal of
Robotics Research*, [doi:10.1177/02783649241305153](https://doi.org/10.1177/02783649241305153)).
Each flight's residual is detrended by a 101-sample moving median and divided by
1.4826 · MAD; the 21,665 pooled values are resampled iid. RflyMAD is licensed for
non-commercial use only, so the pooled residuals (`e6_pool.npy`) and the saved regression data
are **not** redistributed here and are not covered by this repository's MIT licence. The
stored per-replication results (`t1_9_*.npy`, `asm_9_*.txt`) and the printed summary
(`e6_collect.txt`) are enough to regenerate the first two E6 tables. To rerun E6, obtain RflyMAD from
its authors, build the per-flight residuals (field `r` of an `.npz` holding a list `flights`)
and run

```bash
cd scripts
python e6_rflymad.py pool <resid_cache.npz> ../results/new
python e6_rflymad.py run ../results/new 2000 500,2000,8000 2000
Rscript baselines_asm.R ../results/new 8     # 8 = cores
python e6_rflymad.py collect ../results/new
```

### Correction of E6 (v1.2.0)

The moving median over an odd window is one of the samples, so a sample that is the median of its own
window leaves a residual of exactly zero, whatever the noise. The pool has 316 such zeros (1.46 %). They are
an atom that the assumptions of the article exclude, and small exponents profit from it. The table gives
the slope MSE of the selected exponent over that of the M-estimate (standard error in brackets, 2000
replications):

| N | pool as processed | zeros removed | removed and smoothed |
|---|---|---|---|
| 500 | 1.024 (0.005) | 1.037 (0.005) | 1.041 (0.005) |
| 2000 | 0.950 (0.004) | 1.008 (0.003) | 1.010 (0.003) |
| 8000 | 0.777 (0.004) | 0.999 (0.002) | 0.998 (0.002) |

Without the zeros the criterion registered for E6 (ratio + 2 SE < 1 at some N ≥ 2000) is not met, and the
selected exponent is 0.2–0.6 % worse than the integer exponents. The control was not registered in advance,
and `asm` was not run in it. It ran with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0:

```bash
cd scripts
python e6_zero_atom.py run <e6_pool.npy> ../results/new 2000 500,2000,8000
python e6_zero_atom.py collect ../results/new
```

## License

MIT, see `LICENSE`. The files `cycle_errors.npz` and `well14_cycles.csv` in `results/wells3w_2026-12-28/`
are derived from the Petrobras 3W dataset and stay under CC BY 4.0.
