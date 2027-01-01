# Monitoring, reanalysis and weather inputs

Run the study launcher's `stage` command first and change into the private copy containing `PRIVATE_RUN`. Use Python with assertions enabled. Keep all inputs, logs, intermediate products, caches and outputs in the private tree. Never commit this tree, including the derived tables.

## Authorization and provenance

Credit Valley Conservation (CVC) owns the monitoring datasets. The agreement prohibits public redistribution. Apply through the [CVC request form](https://cvc.ca/watershed-science/data-and-reports-request/). CVC decides whether and under what terms to grant access. Specify the eight sites below, the period 31 March 2015 to 7 April 2021 inclusive, and these subhourly records with their original timestamp labels and quality flags.

- Chloride (mg/L), air temperature (°C) and discharge (m³/s) where available.
- For the separate conductance check, specific conductance with corresponding timestamps.
- For spatial checks, the confirmed water-quality locations and authorized flow locations and station metadata.

Obtain and preserve the original authoritative versions and notices locally. Record version, acquisition date and checksums. Current CVC deliveries and public archives can differ from the original versions. The readers check layout, dates, units, grades and consistency. They cannot independently establish that a new delivery matches the authors' exact snapshot. Investigate failures before training. Stage a fresh copy for each new data version.

## Offline check

Use the analysis environment (Python 3.12.14, NumPy 1.26.4 and pandas 2.2.3) unless stated otherwise. Run `python -B input_step.py smoke` for an offline exercise of the actual `stations` and `features` commands. It creates temporary mock XML workbook parts, both gauge products and coordinates at runtime, checks the complete 52,790 × 24 feature clock and discards the files. Station labels are schema keys. The test uses no observations or downloads. See the main README for separate training tests.

## S1. Inputs and preprocessing

Supply UTF-8 `inputs/coordinates.csv` with a header and exactly one row per station key below. Required fields are `station,latitude,longitude` for the water-quality sites. Convert degrees, minutes and seconds to decimal degrees using degrees + minutes/60 + seconds/3600 with north positive and west negative. For S11.7 add `streamflow_latitude,streamflow_longitude` together, blank for MGCC and Old Derry, populated for the six others. Do not replace monitoring points with nearby gauges.

| Station key | Sheet in inputs/RTWQ.xlsx | Discharge source | Sheet and date, time, floor hour, flow columns |
|---|---|---|---|
| MGCC | Credit MGCC | MGCC.xlsx | Sheet1, M N P Q |
| Old Derry | Credit Old Derry | Old Derry.xlsx | Credit Old Derry, J K W X |
| Levi | Levi | Levi.xlsx | Sheet1, K L M N |
| Fletchers | Fletchers | Fletchers.xlsx | Sheet1, K L M N |
| Belfountain | Belfountain | Belfountain.xlsx | Sheet1, K L M N |
| Silver | Silver | WSC 02HB008 | public unit values |
| Cataract | Credit Cataract | WSC 02HB001 | public unit values |
| Hwy10 | Credit Hwy 10 | Hwy10.xlsx | Sheet1, K L M N |

Place the six discharge workbooks under `inputs/discharge/`. The XML readers expect the original shared-string layout, Excel's 1900 date system, row 1 as header, ordered timestamps and cached numeric values. Inline strings, regional date text, uncached formulas and revised columns require local harmonization. RTWQ fields must be named `date`, `time`, `Chloride (mg/L)`, `Air Temp (deg C)`. Use Excel serial days with fractional days in a separate time field. Use numeric cells without formulas for these fields. Empty cells and source markers `---`, `.` or empty strings indicate missing values. Preserve any additional fields for related audits. Never substitute synthetic samples for missing observations.

```sh
python -B input_step.py stations
python -B input_step.py fetch-wsc
python -B input_step.py features
```

1. `stations` checks the keys and coordinates, then stages `work/reextract/confirmed_coordinates.csv`.
2. `fetch-wsc` uses [WSC unit values](https://collaboration.cmc.ec.gc.ca/cmc/hydrometrics/www/UnitValueData/) and [MSC GeoMet](https://api.weather.gc.ca/collections/hydrometric-stations). Both raw and corrected Discharge.Working series beginning in 2011 were used, along with station metadata and HYDAT daily means. The study used source files generated 6 May 2026. See `work/flow_fix/fetch_wsc.py` for exact queries. This writes `work/flow_fix/source/` and a checksum manifest. Preserve the supplied disclaimer. A legally obtained matching cache with its manifest can substitute for the network step.
3. `features` runs `time_fix/rebuild_rtwq.py`, `rebuild/rebuild_six_Q.py`, `flow_fix/build_hourly.py` and `rebuild/prepare.py` under `work/`. It reconciles UTC metadata for WSC and preserves CVC labels under the working assumption of fixed UTC−05:00. Each row at t covers [t, t + 1 h). The first possible use of that hour is at t + 1 h. The clock spans 2015-03-31 10:00 through 2021-04-07 23:00 inclusive, without daylight-saving shifts.
4. Timestamps are rounded to seconds. Equal repeats count once per field. Conflicting RTWQ repeats stop processing. Chloride ≤ 0 and negative local flows are excluded. Conflicting local discharge timestamps are dropped. The mean uses available distinct timestamps per hour. Empty hours stay missing. For WSC, forecast hours require all raw readings valid, approved and Grade −1. The budget uses nonnegative, approved, corrected readings excluding Grade −2. The scripts also enforce snapshot-specific approval and range checks.
5. `work/rebuild/features.csv` starts with `hour_start_est`, followed by `<station>_Cl`, `<station>_Ta` and `<station>_Q` for each station in the order above. Empty numeric cells indicate missing data. `budget_Q.csv`, `counts.csv`, `pairs.csv` and `missing.csv` support the hydrology and availability analyses. Forecast training can begin here. Forecast-period reanalysis is excluded from the forecast matrix.

## S2 and S11.4. Reanalysis and gauge checks

Use a separate Python 3.12.14 environment for `fetch-era`. The extraction used a limited Névé Rust decoder installation. The second install command pins the selected components, omitting dependencies for unrelated Névé functions. Use this environment only for the byte-range fetchers.

```sh
python -m pip install numpy==1.26.4 pandas==2.2.3 typing-extensions==4.13.2
python -m pip install --no-deps neve==0.7.2 neve-rs==0.5.0 pyzstd==0.20.1 backports.zstd==1.9.0 fsspec==2026.9.0
python -B -c "from neve.cloudpack import CloudPack; import neve_rs"
python -B input_step.py fetch-era
```

- Total precipitation uses [NSF NCAR GDEX d633008](https://doi.org/10.5065/SNVE-T250). `work/reextract/metadata.py` requests the 202601 invariant lake and land–sea mask subsets and precipitation metadata. `fetch_tp.py` retrieves GDEX THREDDS OPeNDAP accumulation subsets for the March 2015 through April 2021 window. The first step at 01 UTC is the first increment. Differences continue through 00 UTC the next day. Each 24-step sum is checked before clipping negative roundoff.
- Snowfall and snowmelt use [Névé ERA5-Land](https://doi.org/10.57967/hf/12526) at [revision 48cfa23d27d71a2e274785c7ffcd8feb9254e175](https://huggingface.co/datasets/pgodlews/neve-era5-land/tree/48cfa23d27d71a2e274785c7ffcd8feb9254e175). Use the fixed revision, standard profile and 74 monthly packs per variable, March 2015 through April 2021. `work/reextract/extract_smlt.py` and `work/event_mechanisms/rainfall/fetch_sf.py` request selected byte ranges in the original 7 × 8 regional window. Depths in the packs are hourly increments in metres, with packing bounds of 0.02 mm for melt and 0.10 mm for snowfall. HTTP range support and space for transient full-length sparse files are required. Different packing or missing Rust wheels may prevent reproduction.
- Retain all data providers’ notices. Contains modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for its use.

Return to the analysis environment for the following commands.

```sh
python -B input_step.py era
python -B input_step.py fetch-eccc
python -B input_step.py weather
python -B input_step.py recession
```

| Step | Scripts and inputs | Local outputs |
|---|---|---|
| era | `work/reextract/assemble.py`, `verify.py`, coordinates, GDEX TP and snowmelt | `work/reextract/data/` contains station–grid mapping, signed increments, hourly UTC series and summaries. Independent valid-time and cycle checks use the raw downloads. |
| fetch-eccc | `work/metcheck/get_gt.py` and `work/day5/weather/fetch.py` use the [ECCC daily observations](https://api.weather.gc.ca/collections/climate-daily) and [station inventory](https://api.weather.gc.ca/collections/climate-stations). | Georgetown WWTP climate ID 6152695 for April 2015–March 2021, the regional screen and selected gauges for April 2017–March 2021. Exact bounding box, 20 km rule, ordering and query dates appear in the scripts. |
| weather | `work/event_mechanisms/rainfall/water.py` uses the three weather series, air temperature and Georgetown data. `work/day5/weather/{stage,score,verify,earlier}.py` use hourly and daily data. | `work/event_mechanisms/rainfall/water_hourly_UTC.csv.gz`, QA checks and `outputs/Day5_Supplementary/Weather/` including precipitation, snow depth and uncertainty products. The four Georgetown checks in `reproduce/Earlier_Georgetown.csv` are regenerated from hourly increments and raw ECCC replies. No archived scores are required. |
| recession | `work/rebuild/recession.py` and `fixed_checks.py` use the matrix, discharge, counts and reanalysis. | `work/rebuild/hourly_budget.csv`, `alpha.csv`, `segments.csv`, `parameters.csv`, `assumed_alpha.csv`, `flux_CI.csv` and timing checks. Shared BFI maxima are 0.50, 0.65 and 0.80. The main budget uses 0.65. Earlier site-specific proxy parameters are excluded. |

The supplied locations determine the nearest 0.1° cells. The MGCC sensitivity moves one cell north. Multiply metre depths by 1,000 for millimetres. Liquid precipitation is max(0, total − snowfall) for nonnegative snowfall. A weather UTC label marks the end of an interval. The fixed local start is six hours earlier. The archived UTC window has the same nominal endpoints as the local clock and is not extended by extrapolation. Daily totals end at 05, 06 and 12 UTC on the following date. The first and third windows are independently checked for Georgetown. Actual gauge reporting windows remain uncertain. Daily snow depth provides indirect evidence of melt timing.

## S11.5. Event and grid sensitivity

Run this branch after the weather inputs, main training and scoring and the earlier secondary analyses specified in the README. The secondary weather analysis creates the event series `work/event_mechanisms/computed/<fold>_<station>.npz` and `network_matched.csv`.

```sh
python -B secondary.py weather
python -B input_step.py rainfall
python -B input_step.py grid-effect
```

`rainfall` runs `liquid_scores.py`, `blocks.py` and `crosswalk.py` in `work/event_mechanisms/rainfall/`. These produce `network.csv`, `paired_intervals.csv` and timing and classification checks. `work/day5/grid_effect/grid_effect.py` compares weather-cell choices on the stored forecast errors using the same origins and paired 7- and 14-day block resampling with 2,000 draws. The summaries go to `outputs/Day5_Supplementary/Grid_effect/`.

## S11.6. GFS archive pilot

Both steps below use the network. Run the main models first. This availability check requires the issue timestamps in all eight `work/day3/runs/y2020/42/predictions/test/<station>/CNN_GRU.npz` files. The GRIB pilot uses Windows QGIS 4.2.0 with GDAL 3.13.1 and GRIB support. Set `QGIS_HOME` to the installation directory and `GDAL_BIN` to its `bin` directory containing `gdalinfo.exe` and `gdallocationinfo.exe`.

```sh
python -B input_step.py fetch-gfs
python -B input_step.py gfs
```

- `work/day5/availability/{evidence,gfs}.py` compare selected 0.25° GFS archive samples from [NSF NCAR GDEX d084001](https://doi.org/10.5065/D65D8PWK) and [NOAA GFS on AWS](https://registry.opendata.aws/noaa-gfs-bdp-pds/).
- `work/day5/nwp_pilot/timestamps.py` checks the seven days from 25 through 31 March 2021, fixed UTC−05:00. The pilot only considers starts with 12 hours remaining. All 13 hourly objects and indexes for a cycle must be present. The latest [S3 LastModified](https://docs.aws.amazon.com/AmazonS3/latest/API/API_Object.html) plus 15 minutes must be no later than issue. Minimum ages of 4, 6 and 12 h and a maximum age of 24 h are checked. Object timestamps are a proxy for availability. They do not establish the original release time.
- `fields.py` and `check.py` retrieve and check selected temperature and precipitation fields. See `outputs/Day5_Supplementary/{Availability,NWP_pilot}/`. The separate forecast comparison uses [HRRR](HRRR.md).

## S11.7. Gauge and drainage-area checks

Run after `recession`. Supply the extra flow coordinates before `stations`. Obtain the CVC monitoring-map snapshot with permission. Place the HTML in `inputs/cvc_map/cvc_monitoring_map_page.html` and its authorized map-point array in `inputs/cvc_map/official_CVC_map_points.json`. The array contains objects with `type_display` equal to `Streamflow station`, `station_info` with the station ID as the last token before the first HTML tag, and the strings `name`, `link`, `lat` and `long`. The script checks that the ID, link and coordinate strings occur on the map page. Supply authorized catchments and run `python -B secondary.py topology` to create `work/mechanisms/catchments.csv`. Alternatively provide the same three fields in `inputs/flow_areas.csv` for each key. Use `station,polygon_area,drainage_km2`, where the areas are the polygon's area computed in EPSG:26917 and the original DrainKm2 attribute, both in km².

```sh
python -B input_step.py fetch-flow
python -B input_step.py flow
```

`work/day5/availability/evidence.py flow` requests WSC station and HYDAT information. `flow.py` joins the sources above to the reconstructed discharge, budget and 7-day intervals from `flux_CI.csv`. The outputs under `outputs/Day5_Supplementary/Availability/` include gauge pairing, HYDAT cross-checks on days with 24 valid hours, and the area sensitivity for the two confirmed WSC gauges. This scenario scales the paired rate and its interval by the polygon-to-gross-gauge area ratio. The nearest CVC gauges are candidates. The main analysis uses a multiplier of one and no lag. Without authorized map files, record this extension as unverified. Core forecasts do not depend on the map.

## Limits of the local verification

The offline smoke test exercises input handling and aggregation on artificial data only. Live services, archived byte ranges, historical flags, authorized input equivalence and results on real records require independent verification. Never disable an assertion to substitute a different data version. Do not add any downloaded files, monitoring data or derived material to the source repository.

