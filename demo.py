"""Offline worked example using artificial hourly series and the study functions."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
for folder in ("causal_model", "seed_baselines"):
    sys.path.insert(0, str(ROOT / "work" / folder))
from causal_data import Timeline
from baselines import fit, ar_design, diffs, starts

SITES = [f"Sim{i:02}" for i in range(1, 9)]
TRAIN, TEST, STOP = 450, 650, 850

def artificial():
    rng = np.random.default_rng(42)
    h = np.arange(STOP)
    x = {}
    for j, station in enumerate(SITES):
        day = np.cos((h + j) * np.pi / 12)
        pulse = np.exp(-((h - j * 3) % 107) / 9)
        x[station + "_Cl"] = 60 + 4*j + 20*pulse + day + rng.normal(size=STOP)
        x[station + "_Ta"] = 6*day + rng.normal(size=STOP)
        x[station + "_Q"] = 2 + pulse + rng.random(STOP)
    df = pd.DataFrame(x, index=pd.date_range("2000-01-01", periods=STOP, freq="h",
                                             name="hour_start_est"))
    for j in range(8):
        df.iloc[[150 + 7*j, 495 + 7*j, 720 + 7*j], j*3] = np.nan
        df.iloc[j::37, j*3+1] = np.nan
        df.iloc[j::29, j*3+2] = np.nan
    return df

def scores(model, site, obs, pred):
    err = pred - obs
    assert pred.shape == obs.shape and np.isfinite(err).all()
    return [(site, model, h+1, len(err), np.abs(e).mean(), np.sqrt((e**2).mean()))
            for h, e in enumerate(err.T)]

def run(folder, cnn):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "artificial_hourly.csv"
    artificial().to_csv(path, float_format="%.10f")
    x = pd.read_csv(path, index_col=0, parse_dates=[0], float_precision="round_trip")
    opts = dict(targets={s: s+"_Cl" for s in SITES}, validation_start=x.index[TRAIN],
                test_start=x.index[TEST], label_to_end_h=1)
    prefix = Timeline(x.iloc[:TEST], **opts)
    fits = {s: fit(prefix.raw[:TRAIN, prefix.targets[s]]) for s in SITES}
    if cnn:
        import model_adapters
        net = model_adapters.cnn(ROOT/"reference", 24, seed=42, equal_loss=True)
        assert net.count_params() == 113478
        for i in (0, 16):
            train = prefix.batch(SITES[0], "train", np.arange(i, i+16))
            assert np.isfinite(net.train_on_batch(train["cnn_inputs"], train["cnn_y"])).all()
    full = Timeline(x, with_test=True, expected_training_hash=prefix.training_hash, **opts)
    np.testing.assert_array_equal(full.cnn[:TEST], prefix.cnn)
    u = full.common_starts("test")
    rows = []
    for site in SITES:
        j = full.targets[site]
        y = full.raw[:, j]
        params = fits[site]
        np.testing.assert_array_equal(params["train_starts"], prefix.starts[site]["train"])
        eligible = full.starts[site]["test"]
        np.testing.assert_array_equal(eligible, starts(y, TEST, STOP))
        a = full.batch(site, "test", np.searchsorted(eligible, u))
        np.testing.assert_array_equal(a["starts"], u)
        np.testing.assert_array_equal(a["actual"], y[u[:, None] + np.arange(12)])
        np.testing.assert_array_equal(a["issue_time"], x.index[u].to_numpy(dtype="datetime64[ns]"))
        assert not a["cnn_inputs"]["future_weather"].any()
        assert a["history"].shape == (len(u), 48, 24)
        assert np.isfinite(a["history"]).all()
        for name, pred in [
                ("Persistence", np.repeat(y[u-1, None], 12, axis=1)),
                ("AR48", ar_design(y, u, params["ar_training_median"]) @ params["ar_coefficients"]),
                ("Ridge", y[u-1, None] + diffs(y, u) @ params["ridge_coefficients"])]:
            rows.extend(scores(name, site, a["actual"], pred))
        if cnn and site == SITES[0]:
            z = net(a["cnn_inputs"], training=False).numpy()
            p = full.transforms.decode(z, j, last_scaled=a["cnn_inputs"]["last_scaled"])
            rows.extend(scores("CNN_GRU_two_batches", site, a["actual"], p))
    result = pd.DataFrame(rows, columns=["site", "model", "lead_h", "n", "MAE_mg_L", "RMSE_mg_L"])
    result.to_csv(folder/"artificial_scores.csv", index=False, float_format="%.10f")
    actual = result[result.model != "CNN_GRU_two_batches"].reset_index(drop=True)
    assert len(actual)==8*3*12 and len(u)==127
    assert np.isfinite(actual[["MAE_mg_L","RMSE_mg_L"]]).all().all()
    assert (actual.RMSE_mg_L+1e-10>=actual.MAE_mg_L).all()
    assert not actual.duplicated(["site","model","lead_h"]).any()
    for site in SITES:
        y=x[site+"_Cl"].to_numpy()
        err=y[u-1,None]-y[u[:,None]+np.arange(12)]
        check=actual[(actual.site==site)&(actual.model=="Persistence")]
        np.testing.assert_allclose(check.MAE_mg_L, np.mean(np.abs(err),axis=0))
    print(f"PASS {len(actual)} baseline scores at {len(u)} shared artificial test origins.")
    if cnn:
        print("PASS two CNN-GRU training batches and 12 decoded leads at Sim01.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output folder")
    parser.add_argument("--cnn", action="store_true", help="Run the optional TensorFlow CPU example")
    args = parser.parse_args()
    run(args.out, args.cnn)

