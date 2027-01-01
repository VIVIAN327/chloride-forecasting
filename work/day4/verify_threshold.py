"""Rebuild paired 12 h window counts directly from the locally generated forecast matrices."""
from pathlib import Path
import io, sys, json, zipfile
import numpy as np
import pandas as pd

archive, expected = sys.argv[1:]
table = pd.read_csv(expected).set_index("model")
with zipfile.ZipFile(archive) as z:
    cfg = json.loads(z.read("Protocol.json"))
    seeds = cfg["seeds"]
    for model, key in [("full","CNN_GRU"), ("local_Cl_only","local_Cl_only")]:
        counts = np.zeros((len(seeds),4), dtype=np.int64)
        for fold in cfg["years"]:
            for site in cfg["sites"]:
                with np.load(io.BytesIO(z.read(f"{fold}/test/{site}.npz")),allow_pickle=False) as d:
                    eligible = d["last_chloride"] <= 640
                    actual = (d["actual"][eligible] > 640).any(axis=1)
                    for i, seed in enumerate(seeds):
                        x = d[f"{model}_{seed}"][eligible]
                        assert np.isfinite(x).all()
                        pred = (x > 640).any(axis=1)
                        counts[i] += [np.count_nonzero(b) for b in
                                     (actual & pred, ~actual & pred, actual & ~pred, ~actual & ~pred)]
        assert np.ptp(counts.sum(axis=1))==0 and np.ptp(counts[:,0]+counts[:,2])==0
        tp, fp, fn, tn = counts.mean(axis=0)
        obs = [tp,fp,fn,tn,tp/(tp+fn),fp/(tp+fp),tp/(tp+fp+fn)]
        tgt = table.loc[key,["tp640","fp640","fn640","tn640","window_POD","window_FAR","window_CSI"]]
        np.testing.assert_allclose(obs,tgt.to_numpy(float),rtol=1.e-9,atol=1.e-11)
        print("PASS", key, "POD FAR CSI", *obs[-3:])
