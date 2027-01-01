"""Generate a full-length artificial clock outside the source tree and check the study driver."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,help="New scratch directory outside the repository")
    parser.add_argument("--cell",action="store_true",help="Also test one eight-site CPU XGBoost cell on sparse generated inputs")
    args=parser.parse_args()
    if not __debug__:
        parser.error("Run with Python assertions enabled")
    folder=args.directory.resolve()
    def call(*parts,cwd=folder):
        subprocess.run([sys.executable,"-B",*map(str,parts)],cwd=cwd,check=True)
    call("study.py","stage",folder,cwd=ROOT)
    (folder/"SYNTHETIC_ONLY").write_text("Artificial inputs. Do not use for research estimates.\n",encoding="utf8")
    cfg=json.loads((folder/"config/study.json").read_text(encoding="utf8"))
    fixed=cfg["design"]["fixed"]
    grid=pd.date_range(fixed["start"],periods=fixed["rows"],freq="h",name="hour_start_est")
    idx=np.arange(len(grid))
    data={}
    rng=np.random.default_rng(101)
    period,limit=(780,26) if args.cell else (540,110)
    for i,key in enumerate(cfg["stations"]):
        for var in ("Cl","Ta","Q"):
            v=10+np.sin(idx/48)+rng.standard_normal(len(grid))
            if var=="Cl":
                v[(idx+i)%period>limit]=np.nan
            data[key+"_"+var]=v
    matrix=folder/"work/rebuild/features.csv"
    pd.DataFrame(data,index=grid).to_csv(matrix,mode="x")
    call("verify_input.py")
    call("run_study.py","init","--mode","xgb","--device","cpu")
    assert len(list(folder.rglob("plan.json")))==45
    call("run_study.py","baselines")
    assert len(list((folder/"work/seed_baselines").glob("*/predictions/*/*/*.npz")))==240
    table=pd.read_csv(folder/"outputs/Day3_Seeds_Rolling/Baseline_scores.csv")
    assert set(table.fold)==set(cfg["design"]) and set(table.model)==set(cfg["baselines"])
    assert table.MAE.notna().all() and len(table)==780
    print("PASS five splits, 45 plans, 240 baseline matrices and 780 summary rows on generated data.")
    if args.cell:
        call("run_study.py","fit","--fold","y2017","--seed","42")
        call("run_study.py","score-cell","--fold","y2017","--seed","42")
        job=folder/"work/day3/runs/y2017/42"
        assert len(list((job/"receipts").rglob("*.json")))==16
        results=pd.read_csv(folder/"work/day3/scores/y2017_42.csv")
        test=results.query("part=='test' and cohort=='common' and subset=='all'")
        assert len(test)==96 and test.MAE.notna().all()
        print("PASS synthetic XGBoost cell. All eight sites and 12 leads scored.")
    changed=folder/"modified_synthetic_copy.csv"
    with changed.open("xb") as f:
        f.write(matrix.read_bytes()+b"\n")
    trial=subprocess.run([sys.executable,"-B","verify_input.py",str(changed)],cwd=folder,capture_output=True)
    assert trial.returncode and b"changed after" in trial.stderr
    print("PASS changed synthetic input rejected. All results in this scratch directory are artificial.")
if __name__=="__main__":
    main()
