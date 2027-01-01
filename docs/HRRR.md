# Archived forecasts and sensitivity analyses (S11.8–S11.12)

Use a fresh, private copy prepared by `study.py stage` as described in the project README. Run commands at that copy's root, with assertions enabled. The Python interpreter in each command is the one in the environment named for that step. Files under `work` and `outputs` generated during a run are private, including the resulting resampling summaries. Do not commit, upload or redistribute them. [Request the monitoring records directly from CVC](https://cvc.ca/watershed-science/data-and-reports-request/). Researchers must obtain and follow the applicable access terms separately.

## S11.8 · Hourly weather forecasts (Table S11h)

The code in `work/s11/HRRR` implements the archived forecasts experiment. This is a secondary comparison with a shorter time span than the main experiment. The GFS inventory and ERA5-Land reanalysis do not supply the future weather here. The experimental design is in [protocol.md](../work/s11/HRRR/protocol.md).

1. **Offline check.** In an environment with NumPy and pandas, run the synthetic check. It creates an isolated temporary station matrix, randomly generated weather fields and an artificial archive clock. It checks all leads under both age rules and fits one direct ridge model with three arms on reduced synthetic samples. The three internal linear-solver comparisons are retained. This does not test downloads, GDAL, real station coverage or science results.

```sh
python -B hr_step.py smoke
```

2. **Acquire public forecasts.** Use Python 3.10.20 and the HRRR environment. Supply the authorized `inputs/coordinates.csv` as in the main instructions. The UTF-8 file has fields `station,latitude,longitude` and one row for each of the eight stations. Use WGS84 decimal degrees with negative western longitudes. Input rows are reordered to the article's feature order. The script checks coordinates locally and requests the same public grid chunks for the watershed. No station coordinates or measurements are sent to a service.

```sh
python -m pip install -r environments/hrrr.txt
python -B hr_step.py acquire
```

The network transfer can exceed 2 GB. This step runs `fetch.py` for fields, then for time axes, `sourceclock.py` for original GRIB object metadata, and `extract.py` for decoding. The sources are the [HRRR program](https://rapidrefresh.noaa.gov/hrrr/), the [NOAA archive on AWS](https://registry.opendata.aws/noaa-hrrr-pds/) and the [University of Utah Zarr archive](https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_HowToDownload.html). NOAA data processing by the researchers does not imply NOAA endorsement.

- The public grid index in `s3://hrrrzarr/grid/HRRR_chunk_index.zarr/` is used for great-circle nearest-cell matching in the study area. This implementation is specific to the watershed. One index chunk and one data tile cover all sites. The site-to-cell mapping is written to `cells.csv`.
- Initialization times are 00 and 12 UTC from 13 July 2018 through 1 April 2021 at 00 UTC, inclusive. Source prefixes have the form `s3://hrrrzarr/sfc/YYYYMMDD/YYYYMMDD_HHz_fcst.zarr/`. Fields are `2m_above_ground/TMP` and `surface/APCP_1hr_acc_fcst`. Time axes must represent consecutive hourly leads starting at F01 (36 or 48 leads). Each retained cycle contributes the first 35 leads. Temperature is converted from K to °C at hour end. One-hour total precipitation is in mm water equivalent, including snow.
- The run writes `cycle_qa.csv`, `weather_manifest.csv` and `weather.npz`. The NPZ contains UTC initialization times, station labels and a cycle × 35 × 8 × 2 array. The last axis is temperature then precipitation. HTTP 404 is treated as a missing archive object. Transport failures halt acquisition after retries. Cached fields have per-object digests. Review missing or misaligned axes and compare coverage with S11.8 before fitting. Retry acquisition in the same copy after transient errors, before sample locking. Changed inputs require a fresh stage.
- For the test period, `GRIB_clock.csv` uses the inventory of `s3://noaa-hrrr-bdp-pds/hrrr.YYYYMMDD/conus/hrrr.tHHz.wrfsfcfLL.grib2`. [Object modification times](https://docs.aws.amazon.com/AmazonS3/latest/API/API_Object.html) plus 15 minutes are an archive availability proxy. The study assumed availability in training and validation. An archive can be reprocessed and these objects have no immutable study snapshot in the repository. Check the new inventory and retain hashes and timestamps privately. Identical historical coverage is not guaranteed.

3. **Independent message check.** This separate check is required to substantiate the GRIB comparison reported in S11.8.3. The original implementation used Windows QGIS with GDAL GRIB support. Set `QGIS_HOME` in the shell to the installation root containing `bin/gdalinfo.exe` and `bin/gdallocationinfo.exe`. Verify those tools can read GRIB2. In the HRRR environment run

```sh
python -B hr_step.py audit
```

`rawcheck.py` fetches selected byte ranges for the 12 cycle–lead combinations defined in its source, checks valid times and units, and compares the two fields at the eight stations. Inspect `GRIB_crosscheck.csv`. The model commands can run without this Windows-only diagnostic, but they cannot then verify the independent decoding comparison.

4. **Run models.** First run the main hourly feature preparation and study initialization, then complete the CNN–GRU annual tests for the nine study seeds. The prerequisites are `work/rebuild/features.csv`, `work/day3/experiment.json` and `work/day3/runs/y{year}/{seed}/predictions/test/{station}/CNN_GRU.npz` for annual test starts 2018–2020. The input digest must match the current experiment. Use the HRRR environment. The study used CUDA. If necessary set the environment variable `XGB_DEVICE` to `cpu` before running, and report that device change.

```sh
python -B hr_step.py train
```

The driver runs the following steps inside `work/s11/HRRR`.

| Step | Inputs and calculation | Main outputs |
|---|---|---|
| `sample.py` | Align the local start of the first target hour to UTC by adding five hours. Require the latest cycles at least 6 and 12 hours old. A missing latest cycle excludes the pair. Train 14 July 2018–30 September 2019, validate 1 October 2019–31 March 2020 and test 1 April 2020–31 March 2021. All targets must remain within a single partition. | `locked.npz`, `support.csv`, `hour_audit_local.csv` |
| `fit_weather.py Trees Ridge Cal` | Training-only transforms. The 48 × 24 history feeds direct XGBoost at lead 12 and ridge on changes at leads 1–12. The calibration model uses the previously frozen out-of-year predictions and latest chloride. Future weather stops at the predicted lead. | `pred/` with all three arms for each station and model |
| `score.py`, `stress.py`, `extra_ridge.py` | Paired 2,000-draw block resampling (7 and 14 days), equal-site comparisons, matched boosting rounds, time-checked support and extended ridge penalties. | `paired_results.csv`, `station_results.csv`, `selection.csv`, `by_seed.csv`, `by_month.csv`, `XGB_control.csv`, `coverage_counts.csv`, `XGB_sensitivity.csv`, `ridge_extended.csv` |
| `block_archive.py`, `validate.py`, `verify.py` | Reconstruct block means and intervals, compare source timestamps with issues, validate station and time alignment. | `block_MAE.csv`, `clock_summary.csv`, `run_digests.csv` |

If a common test origin fails the original timestamp check, the driver stops before fitting. Examine `hour_audit_local.csv` and archive provenance. Do not substitute a different cycle to force agreement.


## S11.9–S11.11 · Fixed-model and physical checks

Use the analysis environment and the original clock layout. `features.csv` and `budget_Q.csv` come from the private rebuild. `hourly_budget.csv` comes from recession analysis. Run all main CNN–GRU annual fits (validation and test), as well as all ablations and their prediction export before using the corresponding prediction-dependent commands. Keep the private `outputs/Day4_Interpretation/Ablation_predictions.zip` generated by `work/day4/raw.py`. It is a required intermediate, and it must never be shared.

### High readings, conductance and event denominators (Table S11i)

```sh
python -B work/s11/extremes/check_extremes.py --workbook inputs/RTWQ.xlsx --features work/rebuild/features.csv --runs work/day3/runs --out outputs/S11/extremes
python -B work/s11/fluxqa/check_flux.py inputs/RTWQ.xlsx work/rebuild/hourly_budget.csv outputs/S11/flux
python -B work/s11/fluxqa/check_onsets.py work/rebuild/features.csv outputs/S11/onsets
```

The first command matches the raw Fletchers worksheet to hourly observations. It expects Excel serial dates and fractions of days in A/B, `Chloride (mg/L)` in D and `Specific Conductivity (uS/cm)` in G. It reports high-hour counts, missingness, coverage, exposure and scores with the fitted model held fixed. The calculation uses a strict diagnostic cutoff above 6,000 mg/L. `Annual_scores.csv` and `Rolling_scores.csv` give annual and equal-year scores. The other commands produce `C_SC_availability.csv` and `Onset_counts.csv`. The separate signed-error summaries of S11.9.2 come from the S11.1–S11.2 selection and imputation workflows.

To audit the legacy flux calculation only, append `--legacy inputs/legacy.csv` to the second command. The pre-revision matrix is a separate restricted input. It is not the current hourly matrix. The original CSV used `DateTime` in month/day/year hour:minute format, with columns `Chloride Concentration - {label}`, `Streamflow - {label}` and `Salt Flux - {label}` (mg/L, m³/s, g/s). Labels are the CVC sheet names, except `Fletcher` and `Credit Hwy10` as mapped in `check_flux.py`. The script checks the original smoothed Fletchers concentrations and the 86.4 conversion to kg/day. Without separately authorized legacy data, `Flux_reconciliation.csv` and the historical comparison cannot be regenerated. The current observation checks still run.

### Common hours and time offsets (Table S11j)

```sh
python -B work/s11/flowtime/check_flowtime.py --features work/rebuild/features.csv --discharge work/rebuild/budget_Q.csv --out outputs/S11/timing
```

This uses the fixed test calendar and seven discharge offsets. `Rates.csv`, `Contrasts.csv` and `Eight_sites.csv` use offsets restricted to that calendar. `Lag_means.csv` also reports a version that shifts the full record first. The earlier companion-table checks have been replaced by direct calculations on the private inputs.

### Matched windows, snow and component allocation (Table S11k)

```sh
python -B work/s11/paired/verify_paired.py --pred outputs/Day4_Interpretation/Ablation_predictions.zip --out outputs/S11/paired
python -B work/s11/paired/verify_paired.py --weather outputs/Day5_Supplementary/Weather --out outputs/S11/paired
python -B work/s11/paired/verify_paired.py --members work/baseflow_ext/concentration_examples.csv --out outputs/S11/paired
```

These commands are independent. `Matched_windows.csv` uses local and full predictions at the same origins. The weather command requires the output of `input_step.py weather` (`Snow_pairs_daily.csv` and `Snow_depth.csv`) and validates the Georgetown/Silver pair before writing `Silver_snow_contrast.csv`. The separate P12 comparison comes from the weather branch. Run `secondary.py hydrology` before the allocation command. Its `End_member_contrast.csv` compares allocation scenarios with conservation of total flux.

## S11.12 · Influence and refitting (Tables S11l–S11p)

The fixed variants are full and local chloride only. Run the following once in the CNN environment after the main and ablation experiments. The command fits 54 cells (two input sets, nine seeds, three annual test starts). The worker checks the authorization-dependent feature digest against your local experiment and freezes its code hashes, train and validation masks, and checkpoint receipts.

```sh
python -B work/s11/robustness/refit.py --jobs 1 --out work/s11/refit_run
```

The procedure omits train and validation windows with any Fletchers chloride above 6,000 mg/L in the 48 predictors or 12 targets and masks those high values when estimating the training transforms. Test origins and observations are unchanged. It assumes the same station and year design as the study. The script supplies replacements only for the Fletchers tests beginning in 2018–2020. The 2017 test and other stations retain the original forecasts. The outputs are `Fit_summary.csv`, `cells/` and `refits/`. The audit does not authorize generalization to another record or provider revision.

In the analysis environment run the following commands. The full support audit requires the original day3/day4 prediction directories and training receipts in addition to the prediction archive.

```sh
python -B work/s11/robustness/score_robustness.py --pred outputs/Day4_Interpretation/Ablation_predictions.zip --refits work/s11/refit_run/refits --expected-refits 54 --study-design --out outputs/S11/revised
python -B work/s11/robustness/support.py --features work/rebuild/features.csv --pred outputs/Day4_Interpretation/Ablation_predictions.zip --run work/s11/refit_run --out outputs/S11/support
python -B work/s11/robustness/direct.py --features work/rebuild/features.csv --pred outputs/Day4_Interpretation/Ablation_predictions.zip --refits work/s11/refit_run/refits --out outputs/S11/exposure
python -B work/s11/robustness/omission.py outputs/S11/revised --out outputs/S11/omissions
```

- `score_robustness.py` records the source of each prediction, single-station omissions, matched changes, Fletchers errors and private weekly block totals. For single-station omissions with original fits only, omit `--refits`, `--expected-refits` and `--study-design` and choose a separate output folder.
- `support.py` verifies checkpoint selection, eligibility and retained indices, and outputs `Exclusions.csv`, `Checkpoints.csv` and `Fletchers_seed_scores.csv`.
- `direct.py` computes `direct_exposure.csv` and `direct_rescore.csv` with and without direct exposure in the test histories.
- `omission.py` uses the newly created `Weekly_totals.csv` and checks `Station_omission.csv`, then writes `Station_and_year.csv` and `Pair_omission.csv` into a new folder. Predictions from both original and refitted experiments are required here. As in the source analysis, 7- and 14-day calendar blocks preserve pairing within years across stations and models.

A successful run validates internal consistency using your authorized inputs. The source-only version does not ship expected station scores or use an old results archive as a reference. Compare coverage, exclusion counts, fitted settings and estimates to the article separately.
