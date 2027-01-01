# Reconstructing the study

Use the PowerShell variables and private stage in the [README](../README.md). Each block assumes that the preceding stages relevant to that branch completed successfully. Inspect the exit status of each command. Avoid concurrent writers. None of the research commands belongs in a checkout intended for distribution.

## 1. Inputs, clock and folds

Follow [INPUTS](INPUTS.md) to acquire the permitted monitoring files, station metadata and matching WSC products. Place the records under `inputs/` in the private stage only. Use the fixed site order and units in `config/input_dictionary.json`. Do not infer missing observations from plots or copy examples into study inputs.

```powershell
Set-Location "$private/run"
& $py -B input_step.py stations
& $py -B input_step.py fetch-wsc
& $py -B input_step.py features
& $py -B verify_input.py
& $py -B run_study.py init --mode full --device cuda
& $py -B run_study.py baselines
& $py -B secondary.py history
```

The matrix `work/rebuild/features.csv` has 52,790 hour-start rows and eight ordered triplets of chloride (mg/L), air temperature (°C) and discharge (m³/s). Time is fixed UTC−05:00 without daylight saving. At an issue time t, the last observed interval ends at t. History covers [t−48 h, t), and the targets cover [t, t+12 h). The h-th target is the hourly mean for [t+h−1, t+h) in hours. Time-stamped prediction files record interval ends. Require a positive finite local chloride anchor and all twelve positive finite target values. Station support uses that station's eligible origins. Common support intersects the eight sets. All labels must lie in the designated split. Only the history may extend into the preceding split.

| Split | Training starts | Validation starts | Test starts | Test ends (exclusive) |
|---|---|---|---|---|
| fixed | 2015-03-31 10:00 | 2018-11-10 04:00 | 2019-06-18 03:00 | 2021-04-08 00:00 |
| y2017 | same | 2016-04-01 | 2017-04-01 | 2018-04-01 |
| y2018 | same | 2017-04-01 | 2018-04-01 | 2019-04-01 |
| y2019 | same | 2018-04-01 | 2019-04-01 | 2020-04-01 |
| y2020 | same | 2019-04-01 | 2020-04-01 | 2021-04-01 |

Date-only entries are midnight. The fixed and rolling periods overlap. Report them separately. `config/study.json` fixes the design. Initialization calculates the local matrix digest, prefix fingerprints, support counts and 45 job plans in `work/day3/experiment.json` and the run directories. These checks detect changes within a run. Schema conformance alone cannot establish equivalence to the historical CVC export.

**Missing values and scaling.** In `work/causal_model/causal_data.py`, fit transformations using training data only. Use medians for missing predictors and training means and standard deviations for the standardized branch. For the CNN branch use log1p on nonnegative columns with training skewness greater than one, compute medians in transformed space and apply training min–max scaling. Decode predicted changes using the last local value. Empty observations remain ineligible as labels. See the specific three baseline designs in `work/seed_baselines/baselines.py`. Persistence repeats the anchor, direct AR(48) fills missing historical values with the local training median, and Ridge uses six backward increments with absent differences set to zero and penalty 0.001 times the Gram trace divided by six. Each predicts the same 12 leads. Baselines write `work/seed_baselines/` and `outputs/Day3_Seeds_Rolling/Baseline_scores.csv`.

## 2. Training, evaluation and uncertainty

The four-model command needs the separately prepared modules from [EXTERNAL](EXTERNAL.md). Use all nine seeds **42, 43, 45, 46, 47, 48, 49, 50, 51** in each split. The launcher dispatches jobs serially. This is an expensive research run. A single resolved cell can be inspected before continuing. The all-cells command checks and reuses completed receipts in the same working tree.

```powershell
& $py -B run_study.py fit --fold y2017 --seed 42 --tf $tf
& $py -B run_study.py score-cell --fold y2017 --seed 42
& $py -B run_study.py fit --all --tf $tf
& $py -B run_study.py evaluate
& $py -B report.py core
& $py -B secondary.py support
```

The model settings are in `config/model.json`. `work/causal_model/benchmark.py` and `model_adapters.py` implement them. Settings in the source are authoritative. The JSON records the design and is not a free-form parameter tuning interface. Neural fits use an epoch limit of 45, patience eight, learning rate 0.0005 and supervised batch size 128. Use equal lead weighting. Checkpoints are frozen before scoring test predictions.

| Method | Study configuration |
|---|---|
| CNN–GRU | Historical feature gate, 96 causal filters of width three, 96 GRU units, temporal attention, dense layers of 160 and 96, dropout 0.20, twelve changes. The compatibility input for future weather is zero. Use `reference/references/Original_CNN_GRU_Graph.py` with the adapter's equal-loss compilation. |
| XGBoost | Twelve direct heads, depth six, learning rate 0.05, 300-tree cap. Select on validation data. Full row and column sampling can yield identical outputs across seeds. |
| iDiffTransformer | One encoder layer, two heads, width 64, feed-forward width 64, dropout 0.1. The adapter applies the study input and target convention. |
| WaterQualityDL | Four layers, eight heads, width 64. Masked reconstruction uses batch size 32 and masking probability 0.5. Reuse the split–seed encoder for the station-specific forecasts. |

The complete run fits 1,440 station models and 45 pretraining jobs. The original analysis reused a verified fixed/42 run. A clean execution rebuilds that cell under `work/rebuild/fit24` and stores the others under `work/day3/runs/FOLD/SEED`. As in the study, exclude fixed/42 from the 44-cell timing comparison only. Wall-clock values depend on hardware. Every cell has its plan, fit and test receipts, logs, checkpoints and predictions. Do not move a partially completed cell. Keep all local artifacts confidential.

`evaluate` reconstructs station, common, seasonal and high-concentration summaries, validation selection, duplicate checks, timing and exceedance statistics. `work/day3/blocks.py` and `annual_detail.py` draw 2,000 paired calendar-block samples of 168 hours and repeat with 336 hours. Average single-seed metrics within the study design. Keep the rolling years equally weighted. The intervals condition on the fitted models. The primary tables are `Performance.csv`, `Selection.csv`, `Station_rolling.csv`, `Rolling_paired.csv`, `Runtime.csv` and `Timing_12h.csv` under `outputs/Day3_Seeds_Rolling/`. Intermediate station, interval and event tables are under `work/day3/scores/`, `work/day3/intervals/` and `work/seed_dynamics/results/`. The event definitions and peak matching are implemented in `work/event_eval/assess.py`.

`report.py core` builds and re-reads a private predictions archive and independently reconstructs lead profiles, paired skill, validation rankings and site comparisons under `outputs/Checks/`. This archive includes observations. Do not share it. For isolated diagnostics in a **different** stage, use `init --mode cnn --device cpu` or `init --mode xgb --device cpu`, then `baselines`, `fit --fold y2017 --seed 42 --tf $tf` and `score-cell --fold y2017 --seed 42`. These reduced modes stop before full evaluation. They cannot supply the cross-model comparison.

## 3. Attribution, removal of predictors and event checks

```powershell
& $py -B run_study.py explain --tf $tf
& $py -B report.py shap
& $py -B run_study.py ablation-plans
& $py -B run_study.py ablate --all --tf $tf
& $py -B run_study.py ablation-score
& $py -B work/day4/verify_threshold.py outputs/Day4_Interpretation/Ablation_predictions.zip outputs/Day4_Interpretation/Threshold_check.csv
& $py -B secondary.py pooled
```

`work/day4/explain.py` samples 32 training backgrounds and 192 common test origins per split. It evaluates 16 coalitions of local chloride, other stations' chloride, air temperature and flow at all 12 leads. `shap_summary.py` checks all 24 orders. `report.py shap` verifies 360 model files in a newly created local archive. Retain the distinctions between concentration, change and history variation. These are descriptive model attributions.

`config/ablation.json` lists the six masks. Zero the specified scaled channels at training, validation and test, preserving the newest local chloride value. The four rolling years, nine seeds and six variants yield 216 cells or 1,728 station refits. To resume one cell use `& $py -B run_study.py ablate --fold y2017 --seed 42 --variant no_Q --tf $tf`. The driver verifies each fit, recalculates the paired contrasts, writes and checks the local prediction archive and builds timing and threshold tables. Look under `outputs/Day4_Interpretation/` for `SHAP.csv`, `SHAP_sensitivity.csv`, `Ablation_scores.csv`, `Ablation_paired.csv` and `Threshold_check.csv`. Keep all prediction and attribution archives private.

## 4. Secondary and physical analyses

Use the [secondary guide](SECONDARY.md) and the [input guide](INPUTS.md) before running these blocks. The selection, imputation and averaging-window branches use the specified three-seed subset 42, 43 and 45. The window experiment uses 96 single-hour controls and 192 refits. Most analyses assume full model output. The commands below are ordered by prerequisite within each branch.

```powershell
& $py -B secondary.py selection --tf $tf
& $py -B secondary.py imputation --tf $tf
& $py -B secondary.py windows --tf $tf
uv venv --python 3.12.14 "$private/era"
$era = "$private/era/Scripts/python.exe"
uv pip install --python $era numpy==1.26.4 pandas==2.2.3 typing-extensions==4.13.2
uv pip install --python $era --no-deps neve==0.7.2 neve-rs==0.5.0 pyzstd==0.20.1 backports.zstd==1.9.0 fsspec==2026.9.0
& $era -B input_step.py fetch-era
& $py -B input_step.py era
& $py -B input_step.py fetch-eccc
& $py -B input_step.py weather
& $py -B input_step.py recession
& $py -B secondary.py weather
& $py -B input_step.py rainfall
& $py -B input_step.py grid-effect
& $py -B work/day4/abweather.py
& $py -B secondary.py hydrology
& $py -B secondary.py topology
& $py -B secondary.py urban
& $py -B report.py associations
& $py -B input_step.py fetch-flow
& $py -B input_step.py flow
& $py -B input_step.py fetch-gfs
& $py -B input_step.py gfs
```

Do not run the spatial branch until you have the matching delineation, land cover and coordinate metadata. Follow the snapshot instructions for the flow maps, ECCC archives, WSC products, GFS and GDAL. Weather strata use retrospective information. Those strata do not supply future inputs to the four main models. The historical weather comparison below has its own sample and input availability rules.

## 5. Historical forecasts and influence checks

Set `QGIS_HOME` as described in [HRRR](HRRR.md) and supply the private coordinate file. Check storage, network and source terms before acquisition.

```powershell
& $hr -B hr_step.py acquire
& $hr -B hr_step.py audit
& $hr -B hr_step.py train
```

Continue with **all** the [S11.9–S11.12 commands](HRRR.md) in their listed order, including the separate TensorFlow refits, timing offsets, common-hour comparisons, influence and omission checks. Their prerequisites include the original workbook, hourly budgets, ablation archive, weather and allocation outputs. The 54 targeted refits are distinct from the six general ablations. A comparison to the pre-revision matrix requires a separately authorized historical matrix and is optional.

## 6. Interpreting checks

Read [the evidence map](EXPERIMENTS.md) against the completed runs. The historical aggregate archive and its checks of precomputed values are intentionally absent. The local alternatives are `report.py core`, `report.py associations`, `report.py shap`, the forecast archive read-back checks, the paired analysis and the S11 branch scripts. A pass establishes stated computational identities. It does not validate measurement accuracy, prove archive identity or automatically establish agreement with printed results. Missing historic data, unsupported exports, a failed digest or changed input coverage should be recorded as reproduction limitations.
