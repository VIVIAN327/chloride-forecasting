# Hourly chloride forecasting in the Credit River watershed

Research code for *Station-specific degradation of hourly chloride concentration forecasts in the Credit River watershed*. The experiments compare four learning methods and three reference forecasts at eight sites. Each forecast uses 48 historical hours and predicts 12 hourly concentrations. The package contains source code, method settings, input specifications and verification tools.

**Data access.** Credit Valley Conservation (CVC) owns the monitoring datasets. The study data sharing agreement prohibits public redistribution. [Request access directly from CVC](https://cvc.ca/watershed-science/data-and-reports-request/). Approval and the permitted uses are determined by CVC. Request the original measurement and clock metadata as well as the records. Do not publish any workbooks, station coordinates, derived series, raw forecasts, features, output tables, logs, model files or contents of a working directory. Obtain each external resource separately and comply with its terms.

| Goal | Starting point |
|---|---|
| Check the code without access to monitoring data | Steps 1–2 below. The offline tests generate their inputs at runtime. |
| Rebuild the study from authorized records | Step 3, then [ordered runbook](docs/WORKFLOW.md) and [input contract and access instructions](docs/INPUTS.md) |
| Identify the calculation behind an exhibit | [Supplement crosswalk](docs/EXPERIMENTS.md), including all 39 numbered tables and eight figures |
| Prepare external models, weather or GIS | [Model sources](docs/EXTERNAL.md), [meteorology](docs/INPUTS.md), [secondary analyses](docs/SECONDARY.md), [historical forecasts and refits](docs/HRRR.md) |

## 1. Clean installation

Use 64-bit Windows, a short local path and a shell with Python assertions enabled. Keep virtual environments and runs outside this source directory. Open PowerShell here. These examples use `uv` with CPython 3.12.14 and 3.10.20. The Windows lock lists pin the distributions used for the clean checks. The shorter files in `environments/` specify direct requirements. Never combine the two XGBoost versions or install TensorFlow into the analysis environment.

```powershell
$src = (Get-Location).Path
$private = Join-Path (Split-Path $src -Parent) "chloride-private"
New-Item -ItemType Directory -Path $private -ErrorAction Stop | Out-Null
uv python install 3.12.14 3.10.20
uv venv --python 3.12.14 "$private/analysis"
uv venv --python 3.10.20 "$private/cnn"
uv venv --python 3.10.20 "$private/hrrr"
$py = "$private/analysis/Scripts/python.exe"
$tf = "$private/cnn/Scripts/python.exe"
$hr = "$private/hrrr/Scripts/python.exe"
uv pip install --python $py -r environments/analysis-windows-lock.txt
uv pip install --python $tf -r environments/cnn-windows-lock.txt
uv pip install --python $hr -r environments/hrrr-windows-lock.txt
uv pip check --python $py
uv pip check --python $tf
uv pip check --python $hr
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
```

For the lightest test, the analysis interpreter with `environments/demo.txt` alone suffices for `study.py verify` and `study.py smoke DIRECTORY` without switches. The normal analysis lock includes the GIS packages. Additional tools are needed only for selected branches. The full study used a CUDA-capable GPU for XGBoost and PyTorch, CPU TensorFlow 2.10.0 for the CNN–GRU and the separate HRRR environment for the weather comparison. GPU, driver, library builds and parallel reductions may affect numerical agreement. Keep machine details and run logs privately. For the ERA5-Land byte-range reader use the additional isolated decoder in [INPUTS](docs/INPUTS.md). The GRIB checks use a local QGIS/GDAL installation.

## 2. Offline smoke test

Run the following from the untouched package. Each smoke destination must be new. Stop on a nonzero exit or failed assertion and resolve the cause before proceeding.

```powershell
& $py -B study.py verify
& $py -B study.py smoke "$private/smoke" --tree --tf $tf
& $py -B study.py stage "$private/checks"
Push-Location "$private/checks"
& $py -B input_step.py smoke
& $py -B secondary.py smoke
& $py -B report.py smoke
& $hr -B hr_step.py smoke
Pop-Location
```

`study.py verify` compiles the listed Python sources in memory and checks SHA-256 digests against `MANIFEST.txt`. It also rejects missing or extra files in the clean source tree, apart from Git metadata. Use `-B` to prevent Python bytecode caches. Keep inputs, outputs and virtual environments outside this directory. The smoke job reads procedural inputs, exercises the timeline and masks, fits persistence, direct AR(48) and increment Ridge, and checks all twelve leads. The switches add CPU XGBoost and CNN–GRU fits through the study job interface, checkpoint reload, timing alignment and independent scoring. The small runs limit training to two trees or one epoch. Output stays under the chosen scratch path. The other checks cover workbook parsing and hourly alignment, filter and window calculations, group attribution, paired intervals, rankings and the HRRR clock. A passing smoke test establishes software behavior on generated inputs only.

For an optional full-length synthetic check, use `& $py -B check_calendar.py "$private/calendar"`. This exercises the five-fold launcher, local plan fingerprints, all three baselines and deliberate rejection of a changed copy. To add a complete eight-station CPU XGBoost cell use `& $py -B check_calendar.py "$private/calendar-cell" --cell`. This longer option uses sparse artificial coverage for speed. Both options use the published column names solely as schema keys. Never compare artificial scores with paper estimates.

## 3. Prepare the full four-model workflow

Obtain the external sources under their applicable terms before fitting either Transformer. No third-party model implementation is bundled. The PyTorch lock below records the study environment. The compiled PyTorch distribution is obtained from its CUDA wheel index. Use a compatible driver and check CUDA availability on the intended workstation.

```powershell
uv pip install --python $py --no-deps --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124
uv pip install --python $py -r environments/torch-windows-lock.txt
uv pip check --python $py
& $py -B -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $py -B study.py stage "$private/run"
Set-Location "$private/run"
& $py -B obtain_sources.py --wq-mirror
& $py -B prepare_external.py --idiff upstream/idiff --wqdl upstream/wqdl
& $py -B check_adapters.py --external
Push-Location $src
& $py -B study.py smoke "$private/four-model-smoke" --tree --tf $tf --external-root "$private/run/reference"
Pop-Location
```

The mirror option reads the archived WaterQualityDL commit through a public fork. The original raw URLs were unavailable during the packaging check. Both paths enforce the same original source digests. [Manual preparation](docs/EXTERNAL.md) works without network access when the matching source trees are already available. The four-model check adds masked reconstruction, encoder transfer and two Transformer fits. For a CNN–GRU or XGBoost diagnostic alone, skip the optional installation and source preparation and just stage a fresh run.

## 4. Reconstruct the analysis

Continue in the **private** run directory. Follow the [runbook](docs/WORKFLOW.md) in order, beginning with [the input schema](docs/INPUTS.md). Commands in the branch guides use `python` to mean the interpreter indicated in each section. In an unactivated uv environment substitute `& $py`, `& $tf` or `& $hr`. Use `uv pip install --python INTERPRETER` for an unseeded environment. Do not use Python optimization flags. Run from a fixed directory since local plans bind absolute paths, code and input digests. Start another stage if inputs, code or mode change. Never merge scratch content back into the source tree.

Historical versions of public archives, gauge and GIS products and the original CVC export are required to compare empirical results. The software reconstructs calculations from those inputs. It does not distribute the original measurements, checksums of private data, trained parameters, publication tables or reference predictions. The report commands check internal consistency against freshly generated results. The study design is retrospective. Runtime, exact figure typography and source availability are outside those checks.

## Rights and scope

The research team has not assigned an open-source license to this copy. Confirm use and distribution terms with the authors. External code and data retain their respective terms. The links and checksums identify sources and versions. They grant no data or redistribution rights. The allowlist in `.gitignore` is an additional precaution. Inspect every proposed release independently and never force-add private files.
