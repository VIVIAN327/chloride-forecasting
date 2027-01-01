"""Check an authorized study matrix in place. No values are printed or copied."""
from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

def verify(path):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cfg = json.loads((ROOT / "config/study.json").read_text(encoding="utf8"))
    fields = pd.DataFrame(json.loads((ROOT/"config/input_dictionary.json").read_text(encoding="utf8")))
    data = pd.read_csv(path, float_precision="round_trip")
    assert list(data) == fields.field.tolist(), "Unexpected field names or order"
    clock = pd.DatetimeIndex(pd.to_datetime(data.pop("hour_start_est")))
    design = cfg["design"]["fixed"]
    assert clock.equals(pd.date_range(design["start"], periods=design["rows"], freq="h")), "Unexpected time axis"
    arr = data.to_numpy(dtype=float)
    assert not np.isinf(arr).any(), "Infinite cells"
    assert not (arr[:, ::3] <= 0).any(), "Nonpositive chloride"
    assert not (arr[:, 2::3] < 0).any(), "Negative discharge"
    lock=ROOT/"work/day3/experiment.json"
    if lock.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads(lock.read_text(encoding="utf8"))["source_sha256"]:
            raise ValueError("The authorized input changed after local initialization")
        print("PASS locally frozen feature hash.")
    print("PASS hourly clock, 24 ordered channels and physical range screens. Data identity is independent of schema.")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=ROOT/"work/rebuild/features.csv")
    verify(parser.parse_args().path)

