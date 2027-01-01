"""Run the S11.8 archive and paired forecast experiment from a staged private copy."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
H = ROOT / "work/s11/HRRR"
STATIONS = ["MGCC", "Old Derry", "Levi", "Fletchers", "Belfountain", "Silver", "Cataract", "Hwy10"]


def run(name, *args, folder=H, env=None):
    print("HRRR:", name, *args, flush=True)
    subprocess.run([sys.executable, "-B", str(folder / name), *args], check=True,
                   cwd=folder, env=env)


def require(*paths):
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"{path} is required. See docs/HRRR.md")


def coordinates():
    path = ROOT / "inputs/coordinates.csv"
    require(path)
    rows = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
    if len(rows) != len(STATIONS) or {r["station"] for r in rows} != set(STATIONS):
        raise ValueError("Supply exactly one row per station")
    for r in rows:
        if not (-90 <= float(r["latitude"]) <= 90 and -180 <= float(r["longitude"]) <= 180):
            raise ValueError("Expected decimal latitude and longitude")
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    lock = H / "coordinates.sha256"
    if lock.exists():
        if lock.read_text().strip() != fingerprint:
            raise ValueError("Coordinates have changed. Use a new staged directory.")
    elif (H / "cells.csv").exists():
        raise FileExistsError("Unverified site mapping. Use a new staged directory.")
    else:
        lock.write_text(fingerprint + "\n", encoding="utf-8")


def acquire():
    import blosc  # noqa: F401
    import pandas as pd
    coordinates()
    if (H / "locked.npz").exists():
        raise FileExistsError("A cohort is locked. Refresh archives in a separate staged copy.")
    run("fetch.py")
    run("fetch.py", "time")
    run("sourceclock.py")
    run("extract.py")
    require(*[H / q for q in ("GRIB_clock.csv", "weather.npz", "cells.csv", "weather_manifest.csv")])
    clock = pd.read_csv(H / "GRIB_clock.csv")
    if clock.empty or clock.duplicated(["cycle_utc", "lead_h"]).any():
        raise ValueError("Check original NOAA inventory before fitting.")
    quality = pd.read_csv(H / "cycle_qa.csv")
    print("Review retained cycles and exclusions against S11.8 before fitting:")
    print(quality.reason.value_counts().to_string())


def audit():
    import blosc  # noqa: F401
    import pandas as pd
    require(H / "weather.npz", H / "cells.csv", H / "coordinates.sha256")
    coordinates()
    if os.name != "nt" or not os.environ.get("QGIS_HOME"):
        raise RuntimeError("This independent GRIB check uses a Windows QGIS installation. See docs/HRRR.md")
    base = Path(os.environ["QGIS_HOME"])
    require(*(base / "bin" / exe for exe in ["gdalinfo.exe", "gdallocationinfo.exe"]))
    run("rawcheck.py")
    d = pd.read_csv(H / "GRIB_crosscheck.csv")
    assert len(d) == 12 * len(STATIONS) * 2
    assert not d.duplicated(["station", "cycle", "lead", "field"]).any()
    print("Maximum absolute differences by field:")
    print(d.groupby("field").abs_error.max().to_string())


def train():
    for module in ("blosc", "scipy", "xgboost", "pandas"):
        __import__(module)
    work = ROOT / "work"
    require(work / "rebuild/features.csv", work / "day3/experiment.json",
            *[H / s for s in ("weather.npz", "GRIB_clock.csv", "cells.csv", "cycle_qa.csv", "coordinates.sha256")])
    coordinates()
    for y in range(2018, 2021):
        for seed in (42, 43, 45, 46, 47, 48, 49, 50, 51):
            require(*(work / f"day3/runs/y{y}/{seed}/predictions/test" / s / "CNN_GRU.npz"
                      for s in STATIONS))
    if any((H / "pred").glob("*.npz")) or any((H / "extra").glob("*.npz")):
        raise FileExistsError("Do not mix weather fits. Start in a fresh staged directory.")
    run("sample.py")
    import numpy as np
    with np.load(H / "locked.npz", allow_pickle=False) as state:
        common = state["test8"]
        if not all(state[k][common].all() for k in ("ok6", "ok12")):
            raise RuntimeError("Archive times differ from the validation conditions. Inspect hour_audit_local.csv.")
    run("fit_weather.py", "Trees", "Ridge", "Cal")
    for name in ("score", "stress", "extra_ridge", "block_archive", "validate", "verify"):
        run(name + ".py")


def smoke():
    """Use no files from the staged inputs, archives or model directories."""
    import numpy as np
    import pandas as pd
    single = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="weather-check-") as temp:
        work = Path(temp) / "work"
        dst = work / "s11/HRRR"
        for p in (work / "day3", work / "rebuild", dst):
            p.mkdir(parents=True, exist_ok=True)
        for k in ("sample.py", "fit_weather.py", "score.py"):
            shutil.copyfile(H / k, dst / k)
        rng = np.random.default_rng(42)
        hours = pd.date_range("2015-03-31 10:00", "2021-04-07 23:00", freq="h")
        names = [s+"_"+q for s in STATIONS for q in ("Cl", "Ta", "Q")]
        x = pd.DataFrame(rng.uniform(1, 100, (len(hours), 24)), index=hours, columns=names)
        x.iloc[::197, 0] = np.nan
        x.iloc[::71, 2] = np.nan
        path = work / "rebuild/features.csv"
        x.to_csv(path, float_format="%.7g")
        (work / "day3/experiment.json").write_text(json.dumps({
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
        }), encoding="utf-8")
        init = pd.date_range("2018-07-13", "2021-04-01", freq="12h")
        fields = rng.uniform(0, 5, (len(init), 35, 8, 2)).astype("float32")
        np.savez(dst / "weather.npz", sites=np.array(STATIONS), cycles=init.to_numpy(), values=fields)
        t = init[init >= "2020-03-30"].repeat(35)
        pd.DataFrame(dict(cycle_utc=t.strftime("%Y-%m-%dT%H:%M:%S"),
                          lead_h=np.tile(np.arange(1, 36), len(t) // 35),
                          object_modified_utc=(t + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
                          )).to_csv(dst / "GRIB_clock.csv", index=False)
        run("sample.py", folder=dst, env=single)
        with np.load(dst / "locked.npz") as state:
            for j in [6, 12]:
                s = state["test8"]
                assert len(s) and state[f"ok{j}"][s].all()
                issue = hours[s] + pd.Timedelta(hours=5)
                selected = (issue - pd.Timedelta(hours=j)).floor("12h")
                loc = init.get_indexer(selected)
                delta = ((issue-selected) / pd.Timedelta(hours=1)).to_numpy().astype(int)
                assert (loc >= 0).all()
                expected = fields[loc[:, None], delta[:, None]+np.arange(12)]
                np.testing.assert_array_equal(state[f"W{j}"][s], expected)
            small = {k: state[k] for k in state.files}
        for key in ("fit0", "val0", "test8"):
            small[key] = small[key][:96]
        np.savez(dst / "locked.npz", **small)
        subprocess.run([sys.executable, "-B", "-c", "import fit_weather as f; f.ridge(0)"],
                       cwd=dst, env=single, check=True)
        with np.load(dst / "pred/Ridge_0.npz") as out:
            assert out["pred"].shape == (3, 96, 12, 1)
            assert np.isfinite(out["pred"]).all()
        print("PASS: synthetic weather alignment, age-6 and age-12 rules, one direct Ridge fit."
              " No public downloads, observations or production scores were used.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("acquire", "audit", "train", "smoke"))
    args = parser.parse_args()
    {"acquire": acquire, "train": train, "smoke": smoke, "audit": audit}[args.stage]()
