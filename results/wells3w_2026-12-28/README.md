# Real oscillation cycles of oil wells as regression errors (2026-12-28)

Exploratory run, **not pre-registered** and not part of the article. It repeats the comparison of
Table 1 and of E6 on a second kind of real noise. Script: `scripts/wells3w_cycles.py`; the estimators
are those of `scripts/table1_mc.py` and `scripts/baselines_mc.py`.

## Result

1. **The data-driven basis beats its own pilot.** Against the bisquare M-estimate the slope MSE is lower
   in 21 of 24 cells of the block design (ratio 0.44-1.05); against Huber in 16 of 24, worse in 4.
2. **Choosing the exponent adds little.** Against fixed integer exponents (alpha = 1) the ratio is
   0.94-1.01 in 23 of 24 cells and 0.88 in one. With iid errors under the protocol of Table 1 (N = 500 and
   2000, 2000 replicates) three wells give 1.00-1.02. WELL-00005 gives 0.93 and 0.88, but this is not
   evidence of a gain: its pool has only 713 values. With the pool smoothed by a kernel the ratio is 1.00
   and 0.99, and pools of 713 values drawn from that smooth law, whose true ratio is 0.99, give 0.84-1.02
   (`pooltest.txt`). *Corrected on 2026-12-28; the first version reported a gain in this well.*
   The population criterion explains this (`alpha_population.txt`). For the kernel-smoothed errors of wells 02,
   04 and 10 the best exponent improves on alpha = 1 by at most 0.2 %, at every bandwidth tried. For WELL-00005 the bound is 2.4 % at Silverman's bandwidth and 11-13 % at a half and a
   third of it: 713 values do not settle this well. These are point estimates for the records at hand. A bootstrap of whole
   records (`alpha_records.txt`) allows a gain of up to 8 % in well 02, 3 % in 04 and 5 % in 05 at Silverman's
   bandwidth, and more at half of it; only well 10 excludes a gain. With the exponent chosen on one half of the
   records and evaluated on the other, the mean gain at Silverman's bandwidth is -1.9, -0.3, -0.3 and 0.0 %.
   So a gain from the choice is not shown in any well. A wrong fixed exponent is not free: alpha = 0 costs 14-28 %
   in wells 02 and 10.
3. **Newey's six-function bases are as good or better.** The transformed powers (NwT6) win in 17 of 24
   cells and lose in none; the weighted powers (NwW6) win in 12 and lose in 7. In WELL-00010 the
   four-function basis has 1.1-3.0 times their MSE. With iid errors and a smoothed pool the ratio is
   1.03-1.40 against NwT6 and 1.00-1.38 against NwW6. The raw pool of WELL-00005 gives less than 1
   (0.73-0.97). At N = 2000 the pool test gives 0.76-1.15 against NwT6 (observed 0.85) and 0.74-1.23
   against NwW6 (observed 0.73, at the edge), so this well does not decide the comparison.
4. **No gain on two real models.** AR(5) coefficients of the 15 s pressure series, disagreement between
   the two halves of a record, 333 records: adapt/OLS 1.06 [0.94, 1.16], Huber/OLS 0.94 [0.89, 1.00].
   Cycle period on gas-lift rate in WELL-00014 (99 cycles, 31 records): bootstrap sd of the slope 12.1
   for OLS, 12.8 for Huber, 16.0 for the adaptive basis.
5. **The denominator of the one-step update must be b'F^{-1}b.** Dividing by a symmetric difference of the
   fitted psi instead gives 5.88 times the MSE of Huber in WELL-00002 (N = 200, alpha = 0), with a largest
   slope of 50 RMS units; with b'F^{-1}b the same samples give 0.86 and 4.0.

## Data

Petrobras 3W dataset 2.0.0 (<https://github.com/petrobras/3W>), CC BY 4.0; Vargas et al. (2019),
*Journal of Petroleum Science and Engineering* 181, 106223,
[doi:10.1016/j.petrol.2019.106223](https://doi.org/10.1016/j.petrol.2019.106223).
`cycle_errors.npz` and `well14_cycles.csv` are derived from it and stay under CC BY 4.0.

Used: all real class 4 records (flow instability) of WELL-00002, 00004, 00005 and 00010 (276 files); all
real class 4 records for the AR control; all real class 3 records of WELL-00014 (31 files).
An error is the amplitude of one pressure cycle divided by the record mean, minus one.

## Design

- **block**: whole records in random order without replacement, serial dependence kept; one regressor with
  4 levels, constant over 6 cycles; N = 200 and 400; 1000 replicates.
- **iid**: errors drawn independently from the pool, `table1_mc.one_rep` unchanged; N = 400 (600 replicates)
  and 2000 (300 replicates).
- **letter**: as iid, under the protocol of Table 1: N = 500 and 2000, 2000 replicates; the raw pool and the
  same pool with normal noise added (kernel smoothing, Silverman's bandwidth). `asm` was not run.
- Peak threshold (prominence / 5-95 % range) 0.2, 0.4, 0.6 as a sensitivity axis. The true slope is zero.

## Limits

- The regressor is artificial. A real well may also change its error variance with the regime; not tested.
- The intervals cover Monte Carlo error only, conditional on these records. There are four wells, and the
  24 cells are not independent: they reuse the same records.
- The conclusions depend on the peak threshold. WELL-00004 at 0.2 has excess kurtosis -0.82 and lag-1
  correlation -0.44, which suggests a mixture of small and large peaks; this was not checked.
- Resampling from a small pool treats its values as atoms; ratios for WELL-00005 carry that error.
- The 3W series are interpolated to 1 Hz by the publisher.

## Files

`pool.txt` moments of the errors; `collect.txt` all tables; `denominator.txt` item 5; `ar_split_half.txt`
and `well14.txt` item 4; `block_*.npy`, `iid_*.npy` per-replicate squared errors;
`alpha_population.txt`, `alpha_records.txt`, `alpha_optimism.txt` the choice of the exponent, from `scripts/wells3w_alpha.py`;
`letter_*.npy` the same for the protocol of Table 1; `pooltest.txt` item 2. The LaTeX tables
`paper/supplement/tables/wells_*.tex` are built from these files.

Run with Python 3.12.16, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyarrow 27.0.0. All commands
below need only the files stored here:

```bash
cd scripts
OUT=../results/wells3w_2026-12-28
for w in 00002 00004 00005 00010; do python wells3w_cycles.py run $OUT WELL-$w & done; wait
python wells3w_cycles.py collect $OUT
python wells3w_cycles.py denom $OUT
for w in 00002 00004 00005 00010; do python wells3w_cycles.py letter $OUT WELL-$w & done; wait
python wells3w_cycles.py pooltest $OUT
python wells3w_alpha.py population $OUT
python wells3w_alpha.py records $OUT 05 1          # also 02, 04, 10 and bandwidth factor 0.5
python wells3w_alpha.py optimism $OUT 05 2000     # also Gauss, Laplace, 02, 04, 10 and N = 500
python wells3w_cycles.py tables $OUT ../paper/supplement/tables
```
