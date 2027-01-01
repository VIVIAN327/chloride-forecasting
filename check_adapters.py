"""Small CPU checks for the XGBoost adapter and optional external architectures."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work" / "causal_model"))
import model_adapters as arch


def tree(x):
    # One fictitious response, one horizon, two boosting rounds at most.
    design = arch.xgb_inputs(x)
    assert design.shape == (len(x), 48*24)
    y = x[:, -1, 0] + 0.5*x[:, -2, 2]
    model = arch.xgb_head(device="cpu")
    model.set_params(n_estimators=2, early_stopping_rounds=1)
    model.fit(design[:32], y[:32], eval_set=[(design[32:40], y[32:40])], verbose=False)
    p = model.predict(design[40:])
    assert p.shape == (8,) and np.isfinite(p).all()
    print("PASS XGBoost CPU adapter on artificial inputs.")


def external(x):
    ref = args.external_root or ROOT/"reference"
    manifest = json.loads((ROOT/"config/external_modules.json").read_text(encoding="utf8"))
    for name, digest in manifest.items():
        file = ref/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            raise SystemExit("Supply the matching module under reference/" + name)
    import torch
    torch.manual_seed(42)
    batch = torch.as_tensor(x[:4])
    groups = np.arange(24).reshape(8, 3)
    model = arch.idiff(ref, 24, 0).eval()
    pre = arch.wq_reconstruction(ref, 24, groups).eval()
    wq = arch.wq_forecast(ref, 24, 0, groups, groups[:, 1]).eval()
    with torch.no_grad():
        assert wq.transfer(pre) > 0
        reconstruction = pre(batch)
        assert reconstruction.shape == pre.station_view(batch).shape
        assert torch.isfinite(reconstruction).all()
        for module in (model, wq):
            p = module(batch)
            assert tuple(p.shape) == (4, 12) and torch.isfinite(p).all()
    print("PASS external hashes, iDiffTransformer and WaterQualityDL CPU forward passes, reconstruction and transfer.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", action="store_true", help="Require PyTorch and matching external files")
    parser.add_argument("--external-root",type=Path)
    args = parser.parse_args()
    history = np.random.default_rng(42).normal(size=(48,48,24)).astype("float32")
    tree(history)
    if args.external:
        external(history)

