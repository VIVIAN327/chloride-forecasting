# Evidence map for the revised article and 44-page supplement

The identifiers below refer to the study design. The page numbers locate the named exhibits in the reference version. All paths are relative to a **private** run. Use the [ordered commands](WORKFLOW.md), including prerequisites. Values, rounding and typesetting are not embedded in the repository. Interpret differences in light of source versions, eligibility, software and hardware.

| Exhibit | Page | Calculation and source | Locally generated evidence or directory |
|---|---:|---|---|
| Table S1 | 1 | Input steps stations, fetch-wsc, features and flow. See [monitoring and gauge pairing](INPUTS.md). | `work/flow_fix/`, `work/rebuild/pairs.csv` and flow metadata |
| Table S2 | 2 | fetch-era and era. Check interval accumulation, melt and phase at supplied sites. | `work/reextract/data/` |
| Table S3a | 3 | init, evaluate and secondary support. Intersect eligible origins across sites. | `work/day3/experiment.json` and `outputs/Secondary/` |
| Table S3b | 4 | secondary support. Compare matched targets, common and site samples. | `work/revision/support_checks.py` outputs |
| Table S3c | 5 | features, support and selection. Count missing hours and changes in support. | `work/rebuild/missing.csv` and `pairs.csv` |
| Table S4 | 6 | Fit and test receipt times summarized by `work/day3/details.py`. Exclude the originally reused cell from time summaries. | `work/day3/run_receipts.csv` and `Runtime.csv` |
| Table S5a | 7 | evaluate and report core. Equal-year station scores, conditional intervals. | `Station_rolling.csv` and `work/day3/intervals/rolling_metrics.csv` |
| Table S5b | 8 | `paired_skill.py` via report core. Compare with persistence on paired calendar blocks. | `outputs/Checks/Paired_skill.csv` |
| Tables S5c, S5d, S5e, S5f | 9–12 | `profiles.py` via report core. Filter the full lead profiles by site and horizon. | `outputs/Checks/Lead_profiles.csv` and `Station_rolling.csv` |
| Table S5g | 13 | evaluate, `blocks.py`, `annual_detail.py` and `work/claims/recheck.py`. Compare network scores and early and late declines. | `Performance.csv` and `work/day3/intervals/` |
| Table S6a | 14 | `work/event_eval/assess.py` via evaluate. Recalculate peak matches by tolerance. | `work/seed_dynamics/results/peak_sensitivity_runs.csv` |
| Table S6b | 15 | secondary support and pooled, grouped by initial chloride. | `Initial_state.csv` and `Pooled_counts.csv` |
| Figure S1 | 16 | Evaluate exceedance frequency at the 12-hour lead. | `plot_supplement.py --figure S1` |
| Table S6c | 17 | `assess.py`, secondary pooled, S11 onset and extremes checks. Keep episodes, forecast windows and hourly counts distinct. | `work/seed_dynamics/results/`, `outputs/S11/onsets/` |
| Tables S7, S7b | 18–19 | explain, report shap and ablation-score. Normalize by the specified quantity, group and horizon. | `SHAP.csv`, `SHAP_sensitivity.csv` and `Ablation_paired.csv` |
| Table S8a | 20 | secondary weather and rainfall. Match target hours before conditioning on weather. | `work/event_mechanisms/` and `rainfall/network.csv` within it |
| Table S8b | 21 | secondary hydrology and urban, then report associations. | `work/mechanisms/station_features.csv` and `associations.csv` |
| Table S8c | 22 | Run `work/day4/abweather.py` after rainfall and ablation-score. | `Ablation_weather.csv` and `work/day4/abscore/weather_by_station.csv` |
| Table S9 | 23 | recession and secondary hydrology, then the S11 member checks. | `work/rebuild/hourly_budget.csv` and `work/baseflow_ext/` |
| Table S10 | 24 | secondary topology and urban. Check nested catchments and urban regressions. | `work/mechanisms/urban_fits.csv` and `urban_values.csv` |
| Table S11a and Figure S2 | 25 | secondary selection. Replay original support and assess successive restrictions. | `work/day5/selection/` and selection plot |
| Table S11b and Figure S3 | 26 | secondary imputation. Pair generated gaps on complete test histories. | `work/day5/imputation/` and imputation plot |
| Table S11c and Figure S4 | 27 | secondary windows. Compare one-, three- and five-hour histories. | `work/day5/windows/` and window plot |
| Table S11d | 28 | fetch-eccc and weather. Compare daily rain and changes in snow depth, regenerate the earlier Georgetown check. | `outputs/Day5_Supplementary/Weather/` |
| Table S11e | 29 | secondary weather, rainfall and grid-effect. Contrast the alternate cell. | `work/day5/grid_effect/` |
| Table S11f | 30 | fetch-gfs and gfs. Inventory and availability pilot only. | `work/day5/nwp_pilot/` |
| Table S11g | 31 | fetch-flow and flow. Compare candidate gauges and area-based scenarios. | `work/day5/availability/` |
| Table S11h | 33 | hr_step acquire, audit and train. Respect cycle availability and lead rounding. | [HRRR guide](HRRR.md) and `work/s11/HRRR/` |
| Table S11i | 34 | `check_extremes.py`, `check_flux.py` and `check_onsets.py`. Use the original workbook and local forecasts. | `outputs/S11/` |
| Table S11j | 35 | `check_flowtime.py`. Pair valid times and test offsets. | `outputs/S11/timing/` |
| Table S11k | 36 | `verify_paired.py`. Match ablation origins, weather and end-member checks. | `outputs/S11/paired/` |
| Table S11l | 37 | `score_robustness.py` and `omission.py`. Recalculate contrasts with stations omitted. | `outputs/S11/revised/` and `omissions/` |
| Table S11m | 38 | `refit.py` and `support.py`. Count windows excluded before fitting and checkpoint selection. | `outputs/S11/support/Exclusions.csv` |
| Table S11n | 38 | `support.py`. Score Fletchers by seed under both inputs. | `outputs/S11/support/Fletchers_seed_scores.csv` |
| Table S11o | 39 | `score_robustness.py`. Replace only the specified forecasts and rescore. | `outputs/S11/revised/` |
| Table S11p | 40 | `omission.py`. Extract station rows for the original fits. See also `direct.py` for the separate exposure check in S11.12.5. | `outputs/S11/omissions/Station_and_year.csv` |
| Figure S5 | 41 | secondary urban. Use revised 96-hour urban summaries. | `plot_supplement.py --figure S5` |
| Figure S6 | 42 | evaluate. Plot station NSE by lead and rolling interval estimates. | `plot_supplement.py --figure S6` |
| Figure S7 | 43 | explain and ablation-score. Plot attribution and matched refits. | `plot_supplement.py --figure S7` |
| Figure S8 | 44 | evaluate. Derive threshold detection and peak matching by lead. | `plot_supplement.py --figure S8` |

The core scores are under `outputs/Day3_Seeds_Rolling/` and the interpretation tables under `outputs/Day4_Interpretation/`. The secondary launcher's `--plan` option lists its scripts and prerequisites. [SECONDARY](SECONDARY.md) identifies the working and output folders. [HRRR](HRRR.md) supplies the full S11.8–S11.12 commands. The supplemental plots for selection, imputation and window averaging are generated by their respective branches. Run the remaining plots from the private stage, after all relevant calculations.

```powershell
& $py -B plot_supplement.py --preview
& $py -B plot_supplement.py
```

The five plots and their intermediate tables stay in `outputs/Supplement_plots/`. Check axis limits if the reconstructed range differs. Publication layout and the main article's cartography are separate from numerical reproduction.

## Additional article calculations

- The station ranking and Silver exceedance diagnostics use `rankings.py` via `report.py core`. The local checks directory contains `Validation_ranking.csv`, `Station_ranks.csv` and `Silver_threshold_by_seed.csv`.
- The Silver–MGCC comparisons use `work/claims/recheck.py` via evaluate. Site and network estimands remain separate.
- Appendix A uses `secondary.py history` and `work/revision/history_width.py`. This historical regression control differs from the CNN averaging-window retraining experiment.
- The agreement prohibits publication of the underlying CVC records. All private artifacts in this map are generated locally or independently obtained by each authorized researcher.
