# Secondary analyses and hydrological checks

Use the analysis environment for these commands. Invoke them from the **private** working directory created by `python -B study.py stage DIRECTORY`. Keep that directory, including its local prediction archives, logs and graphics, private. A new set of inputs or code requires a fresh stage. There are no data downloads in `secondary.py`. Populate the authorized inputs as described in the main guide. The [CVC data request form](https://cvc.ca/watershed-science/data-and-reports-request/) is the route for requesting access to CVC records. Permissions for a researcher to obtain data do not grant permission to redistribute them.

To list the scripts and principal prerequisites for a branch, append `--plan`. The plan checks script presence only. The following numerical check runs without study records or model fitting.

```sh
python -B secondary.py smoke
```

The check compares the three CNN history widths with a direct implementation using generated inputs, including missing cells. It checks discharge filter bounds, missing intervals and invariance of past results to truncating the series. It does not test the manuscript estimates.

## Order of operations

Use `run_study.py init --mode full`, the full study fits and `run_study.py evaluate` as documented in the main guide. The main experiment uses the fixed split and four April–March rolling test years beginning in 2017 through 2020. Network scores use the designated common origins. Preserve the original station order, fixed UTC−05 hourly clock and positive-observation rules. The matrix fingerprint and support counts come from this local run in `work/day3/experiment.json`.

| Command | Complete first | Scripts and local evidence |
|---|---|---|
| `python -B secondary.py history` | Feature preparation and initialization suffice | `work/revision/history_width.py` writes `outputs/Secondary/History_width.csv` for Appendix A. This linear autoregression uses the last 44 comparable positions of each 48-hour history with trailing means of 1, 3 or 5 hours. The CNN variant below uses all 48 positions. |
| `python -B secondary.py support` | Full evaluation | `work/day3/export_pred.py` materializes `outputs/Day3_Seeds_Rolling/Predictions.zip` locally if absent. `work/revision/support_checks.py` compares station, common, matched-target and completeness subsets for persistence, AR48, CNN–GRU and iDiffTransformer. See `Support_counts.csv`, `Support_scores.csv` and `Initial_state.csv` under `outputs/Secondary/`. |
| `python -B secondary.py pooled` | Support check and full `run_study.py ablation-score` sequence | `work/revision/pool_checks.py` reads `work/seed_dynamics/results/{hourly_runs,warning640_runs}.csv`, `outputs/Day4_Interpretation/Threshold_check.csv` and `Initial_state.csv`. `outputs/Secondary/Pooled_counts.csv` distinguishes the 12-hour endpoint, new crossings within the window and endpoint strata defined by the initial 640 mg/L threshold. Confusion counts are averaged across seeds within site and year before pooling. See S6 and S11. |
| `python -B secondary.py weather` | Full evaluation and `input_step.py weather` with upstream ERA5-Land and ECCC source caches | Runs the S8 event analyses described below. Run `input_step.py rainfall` and `input_step.py grid-effect` **after** this command because both use its matched observations. |
| `python -B secondary.py hydrology` | Full predictions, ERA5-Land, WSC, `input_step.py recession` | Rechecks the S9 flow allocation and constructs S8 hydrological descriptors. See below. |
| `python -B secondary.py topology` | Authorized catchments and GIS dependencies below | `work/mechanisms/topology.py` computes `catchments.csv` and `nested.csv` in that folder. |
| `python -B secondary.py urban` | Topology, hydrology, full evaluation including `work/day3/intervals/rolling_decline.csv` and the authorized ELC layer | Recomputes land cover, model associations, lag, limb and sensitivity analyses for S8, S10 and S11. |

Paths in braces denote separate files. Generated checksums verify that inputs remain unchanged within the local run. They do not authenticate the historical dataset. A failure in a receipt, matching or geometry assertion requires checking the inputs and execution order before interpreting results.

## Weather and hydrology

In `work/event_mechanisms/`, `audit_weather.py` replays the precipitation and snow products from `work/reextract/`, including the original GDEX blocks, monthly snow subsets, source manifests, metadata and coordinate grid. The ECCC gauge comparison reads `work/metcheck/gt_6152695.json`. `classify.py` and `score.py` align the hourly end times in UTC to the study clock and label observations by precipitation, melt and position relative to a chloride peak. These retrospective labels are not forecast inputs. The rainfall sensitivity uses separate liquid-water calculations in the input workflow.

`summarize.py`, `bootstrap.py`, `event_contrasts.py` and `sensitivity.py` produce `network_matched.csv`, `paired_calendar_intervals.csv`, `paired_event_intervals.csv`, `paired_thresholds.csv`, `weather_leave_out.csv` and `weather_leave_year.csv` alongside the scripts. Calendar resampling uses 2,000 paired draws. Keep `computed/` in place for the subsequent rainfall and grid checks.

`work/baseflow_ext/verify.py` independently compares the fixed calculation against five freshly built tables in `work/rebuild/` (`alpha.csv`, `segments.csv`, `parameters.csv`, `assumed_alpha.csv` and `flux_CI.csv`). It also uses `budget_Q.csv`, `counts.csv`, `features.csv`, the hourly grid and WSC series in `work/flow_fix/`. This branch uses common maximum baseflow indices of 0.50, 0.65 and 0.80 and tests assumed daily recession factors of 0.93, 0.96, 0.98 and 0.995. Local outputs under `work/baseflow_ext/` include `alpha_by_fold.csv`, `selected_windows.csv`, `allocations.csv`, `dry_spell_transfer.csv`, `sampling_intervals.csv`, `concentration_examples.csv` and `summary.csv`. The concentration scenarios illustrate identifiability limits. They do not provide tracer observations.

`work/mechanisms/hydro.py` matches each test interval to its CNN–GRU seed 42 forecast origins and calculates serial memory, flashiness, event and hysteresis descriptors. Outputs under `work/mechanisms/` include `annual_features.csv`, `acf.csv`, `memory.csv`, `events.csv`, `hydrographs.csv` and `hysteresis.csv`.

## Catchments and land cover

In the analysis environment, install the additional geometry dependencies with `python -m pip install -r environments/gis.txt`. The two local files below must be closed, complete GeoPackages with the expected geometry encodings, table names, coordinate systems and units. Export a stable copy with all transactions committed before running the read-only SQLite queries. Keep the original source, version, transformations and access conditions in a private log.

1. Obtain the licensed station points and the upstream catchment geometries used in the study, or prepare comparable catchments using the source hydrography and outlet assignments described in the manuscript. Save `inputs/catchments.gpkg`. The table `Stations_Watershed_Affiliation(station, geom, watershed_name)` contains longitude/latitude points in EPSG:4326. `Station_Upstream_Watersheds(station, geom, DrainKm2, RoadDens, ImpervPct, ForestPct)` contains upstream polygons in EPSG:26917, source drainage area in km² and the source attributes. Use the eight experiment identifiers from `work/day3/design.py`. The reader normalizes `Fletcher` to `Fletchers`. Retain one row per station in each table. The regressions use polygon area computed in projected coordinates. The source archive does not include a complete GIS delineation pipeline. Exact recreation of the published spatial analysis requires matching polygons and outlets. An alternative delineation may change the network nesting and invalidate the study-specific subset checks.
2. Obtain the matching [CVC ELC 2026 item](https://www.arcgis.com/home/item.html?id=b77c0d93891d4e4c84f6cbe329407610) via the [layer service](https://services1.arcgis.com/d0ZCwU7eGKVeNiEE/arcgis/rest/services/ELC_2026/FeatureServer/0) subject to access conditions. Export the complete authorized layer as EPSG:4326 in `inputs/CVC_ELC_2026.gpkg` with table `elc_2026(fid, ELC_CODE, TYPE, Hectares, geom, LandU_Clas, Data_Year)`. Preserve unique feature IDs and the original integer mapping years. Verify feature counts against the source, including all pages if querying a service. A live service may have changed since the study. The analysis selects the exact class `Urban`, projects the geometries to EPSG:26917, repairs invalid projections and intersects them with each upstream polygon.
3. An optional independent area check reads `inputs/qgis_authoritative_station_areas.csv` with fields `station,urban_km2,drainage_area_km2`. When provided, the urban percentages must agree to less than 0.01 percentage points and round to the same integer. Without that file only the local overlay is evaluated.

`landyear.py` writes `urban_provenance.csv` and `urban_by_year.csv`. `urban.py` computes the fixed-test 96-hour concentration and flux comparisons with the revised `work/rebuild/hourly_budget.csv`. `precision.py` checks sensitivity to rounding. `compare_skill.py` produces `skills.csv`, `station_features.csv`, `associations.csv` and `robustness.csv`. `lags.py` and `limbs.py` calculate temporal offsets, event peak agreement and direction-conditioned differences. These files stay under `work/mechanisms/`. `work/revision/urban_contrast.py` writes `outputs/Secondary/urban_contrast.csv`. The spatial and lag associations are descriptive.

## Paired CNN–GRU analyses

Run after full evaluation. Replace `/absolute/path/to/tf-python` with the TensorFlow environment's Python executable. All three experiments use the same preselected rolling subset of seeds 42, 43 and 45, eight stations and four test years. The first two replay saved checkpoints. The last command performs additional expensive training. Keep the original run receipts, forecasts and checkpoints available.

```sh
python -B secondary.py selection --tf "/absolute/path/to/tf-python"
python -B secondary.py imputation --tf "/absolute/path/to/tf-python"
python -B secondary.py windows --tf "/absolute/path/to/tf-python"
```

Source folders below are relative to `work/day5/` and result folders to `outputs/Day5_Supplementary/`.

- **S11.1, selection.** `selection/selection.py` replays controls and extends prediction to eligible origins with an observed anchor and valid 12-hour label. `measure.py` and `figure.py` compare that support with all local labels, the common network and complete histories. Inspect `Selection/Counts.csv`, `Station_year.csv`, `Replay_control.csv` and `MAE_contrasts.csv` in the same result directory.
- **S11.2, imputation.** `imputation/run.py` uses `protocol.json` and `diagnostic_plan.json`. Three training-derived seasonal mask replicates are applied to fully observed histories with all final chloride anchors protected. Median, forward and seasonal fills are compared against complete input. The workflow calls `measure.py`, `diagnostics.py`, `summary.py`, `figure.py` and `verify.py`. Inspect `Imputation/Primary_12h.csv`, `Scores.csv`, `Paired.csv`, `Input_reconstruction.csv`, `Masks.csv` and `Annual.csv` in that result folder. The paired 7- and 14-day calendar resamples condition on the fitted models and simulated masks.
- **S11.3, window sensitivity.** `windows/prepare.py` checks the supplied `job.py` against the control CNN code. `spec5.py` and `dispatch.py` run 192 paired 3- and 5-hour refits, reusing 96 one-hour controls. `window_data.py` smooths only the eight historical chloride channels within each 48-hour sequence. The current raw local anchor and hourly labels stay unchanged. `paired_check.py`, `score.py` and `Window_contrast.py` produce `Windows/Lead_metrics.csv`, `NSE_rates.csv`, `Seed_year.csv`, `Origins.csv` and `Window_contrast.pdf` in the same result folder. The paired intervals use 2,000 draws. Graphics depict the calculations and may differ in layout from typeset figures.
