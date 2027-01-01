"""One process per station/model. No execution at import."""
from __future__ import annotations
import sys
from pathlib import Path
import os, time, json, random, hashlib
import numpy as np
import pandas as pd
from spec import CODE
from causal_data import Timeline
import model_adapters as arch
from spec import mask


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda:f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + f".{os.getpid()}.tmp")
    part.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    part.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timeline(plan, station, with_test=False, expected=None):
    names = [station] if plan["channels"] == "local" else plan["station_names"]
    variables = ["Cl","Ta","Q"] if plan["channels"]=="full" else ["Cl"]
    cols = [name+"_"+v for name in names for v in variables]
    clock = "hour_start_est"
    frame = pd.read_csv(plan["features"], usecols=[clock]+cols, index_col=clock,
                 nrows=plan["rows"] if with_test else plan["prefix_rows"], float_precision="round_trip")
    frame.index = pd.to_datetime(frame.index, errors="raise")
    if frame.index.tz is not None:
        raise ValueError("Expected fixed EST wall clock without timezone")
    if not (frame.index == frame.index.floor("h")).all():
        raise ValueError("Input clock not aligned to whole hours")
    d = Timeline(frame[cols], {name:name+"_Cl" for name in names},
            validation_start=plan["validation_start"], test_start=plan["test_start"],
            label_to_end_h=1, with_test=with_test, expected_training_hash=expected)
    d.groups = np.arange(len(cols)).reshape(len(names), len(variables))
    d.weather = [i for i,c in enumerate(cols) if c.endswith("_Ta")]
    return d


def ridge_design(y, s):
    i = s[:,None] - 1 - np.arange(6)
    return np.nan_to_num(y[i] - y[i-1], nan=0.)


def fit_ridge(y, s):
    x = ridge_design(y, s)
    gram = x.T @ x
    alpha = float(.001*np.trace(gram)/6)
    if alpha <= 0:
        raise ValueError("No nonzero observed increments to fit trend reference")
    z = y[s[:,None] + np.arange(12)] - y[s-1,None]
    return np.linalg.solve(gram + alpha*np.eye(6), x.T@z), alpha


class Job:
    def __init__(self, folder, tag, station, phase):
        self.out = Path(folder)
        self.plan = p = read(self.out/"plan.json")
        self.name, self.station, self.train = tag, station, phase=="fit"
        self.root, self.device, self.seed = Path(p["reference"]), p["device"], p["seed"]
        self.id = f"{station}__{tag}"
        self.log = self.out/"logs"/(self.id+".jsonl")
        self.checkpoint = self.out/"models"/station/tag
        self.checkpoint.mkdir(parents=True, exist_ok=True)
        self.done = self.out/"receipts"/phase/(self.id+".json")
        self.training = self.out/"receipts"/"fit"/(self.id+".json")
        self.smoke = p["smoke"]
        self.epochs = 1 if self.smoke else 45
        self.phase = phase
        self.started = time.monotonic()
        self.history = []
        self.metadata = {}
        if not self.train:
            lock = read(self.out/"checkpoints_locked.json")
            if digest(self.training) != lock["receipts"][self.id]:
                raise RuntimeError("Checkpoint receipt changed")
            record = read(self.training)
            for rel, sha in record["weights"].items():
                if digest(self.out/rel) != sha:
                    raise RuntimeError("Stored weights changed: "+rel)
        self.d = d = timeline(p, station, not self.train,
                            None if self.train else record["prefix_hash"])
        self.part = "validation" if self.train else "test"
        self.j = d.targets[station]
        self.y = d.raw[:, self.j]
        self.s = d.starts[station]
        if tag != "Pretrain" and (not len(self.s["train"]) or not len(self.s[self.part])):
            raise ValueError("No valid cohorts for " + station + " " + self.part)
        self.act = self.actual(self.s[self.part])
        self.track(mode=phase, smoke=self.smoke, prefix_hash=d.training_hash,
                   cohorts=d.audit[station], device="cpu" if tag in ("Ridge","CNN_GRU") else p["device"])

    def actual(self, s):
        return self.y[s[:,None]+np.arange(12)]

    def track(self, **record):
        row = {"job":self.id, "elapsed_s":round(time.monotonic()-self.started, 3), **record}
        self.history.append(row)
        self.log.parent.mkdir(exist_ok=True, parents=True)
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)

    def order(self, n, epoch):
        return np.random.default_rng(np.random.SeedSequence([self.seed,epoch])).permutation(n)

    def ridge(self):
        path = self.checkpoint/"coefficients.npz"
        if self.train:
            beta, alpha = fit_ridge(self.y, self.s["train"])
            np.savez(path, coefficients=beta, ridge_penalty=alpha, intercept=0)
            self.metadata.update(ridge_penalty=alpha, direction="Newest to oldest six differences, no intercept")
        with np.load(path, allow_pickle=False) as model:
            s = self.s[self.part]
            return self.y[s-1,None] + ridge_design(self.y,s) @ model["coefficients"]

    def xgb(self):
        d = self.d
        def design(s):
            return arch.xgb_inputs(d.standard[s[:,None]+np.arange(-48,0)])
        v = design(self.s[self.part])
        mu, std = d.transforms.mean[self.j], d.transforms.std[self.j]
        if self.train:
            x = design(self.s["train"])
            y = ((self.actual(self.s["train"])-mu)/std).astype("float32")
            vy = ((self.act-mu)/std).astype("float32")
        predictions = []
        for h in range(12):
            model = arch.xgb_head(self.seed, n_jobs=2, device=self.device)
            if self.smoke:
                model.set_params(n_estimators=2, early_stopping_rounds=1)
            file = self.checkpoint/f"h{h+1:02d}.ubj"
            if self.train:
                model.fit(x, y[:,h], eval_set=[(v,vy[:,h])], verbose=False)
                if self.device=="cuda":
                    state=json.loads(model.get_booster().save_config())
                    if "cuda" not in state["learner"]["generic_param"]["device"]:
                        raise RuntimeError("GPU requested but XGBoost fell back to CPU")
                model.save_model(file)
                self.track(horizon=h+1, selected_tree=int(model.best_iteration+1),
                           trees=model.get_booster().num_boosted_rounds(),
                           validation_mae=float(model.best_score)*float(std))
            else:
                model.load_model(file)
            predictions.append(model.predict(v).astype("float64")*std+mu)
        return np.stack(predictions,axis=1)

    def cnn(self):
        import tensorflow as tf
        tf.config.set_visible_devices([],"GPU")
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(2)
        d = self.d
        model = arch.cnn(self.root, len(d.columns), seed=self.seed, equal_loss=self.plan["equal_loss"])
        self.metadata["parameters"] = model.count_params()
        self.metadata["ablation"] = self.plan["ablation"]
        path = self.checkpoint/"cnn.weights.h5"
        def inputs(s):
            return dict(sequence=mask(d.cnn[s[:,None]+np.arange(-48,0)],self.j,self.plan["ablation"]),last_scaled=d.cnn[s-1,self.j,None],
                        future_weather=np.zeros((len(s),12,24),dtype=np.float32))
        def predict():
            st = self.s[self.part]
            pred = []
            for begin in range(0,len(st),256):
                b = inputs(st[begin:begin+256])
                delta = infer(b)
                pred.append(d.transforms.decode(delta.numpy(), self.j, last_scaled=b["last_scaled"]))
            return np.concatenate(pred)
        @tf.function(reduce_retracing=True)
        def infer(x):
            return model(x,training=False)
        if self.train:
            y = self.actual(self.s["train"])
            z = np.log1p(y) if d.transforms.logged[self.j] else y
            z = z*d.transforms.scale[self.j]+d.transforms.offset[self.j]
            labels = (z-d.cnn[self.s["train"]-1,self.j,None]).astype("float32")
            best, bad, lr_bad = np.inf,0,0
            @tf.function(reduce_retracing=True)
            def train_batch(x,y):
                with tf.GradientTape() as tape:
                    pred = model(x,training=True)
                    loss = model.compiled_loss(y,pred,regularization_losses=model.losses)
                g = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(g,model.trainable_variables))
                return loss
            # Fixed batch order from the old callback, with no second sequence shuffle.
            for epoch in range(self.epochs):
                order = self.order(len(labels),epoch)
                running = 0.
                for begin in range(0,len(order),128):
                    ids=order[begin:begin+128]
                    loss = train_batch(inputs(self.s["train"][ids]),labels[ids])
                    running += float(loss)*len(ids)
                score = float(np.abs(predict()-self.act).mean())
                if not np.isfinite(running+score):
                    raise ValueError("Non-finite CNN result")
                if score < best-1e-6:
                    best, bad, lr_bad = score, 0, 0
                    self.metadata["selected_epoch"] = epoch+1
                    model.save_weights(str(path))
                else:
                    bad += 1
                    lr_bad += 1
                if lr_bad>=3:
                    model.optimizer.learning_rate.assign(max(
                        float(model.optimizer.learning_rate)*.5,1e-6))
                    lr_bad=0
                self.track(epoch=epoch+1, train_loss=running/len(order), validation_mae=score, best=best)
                if bad>=8:
                    break
        model.load_weights(str(path))
        return predict()

    def torch_job(self):
        import torch
        if self.device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA explicitly requested but unavailable")
        torch.manual_seed(self.seed)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True)
        d, f, device = self.d, len(self.d.columns), self.device
        pre = self.name=="Pretrain"
        if pre:
            model = arch.wq_reconstruction(self.root,f,d.groups)
        elif self.name=="iDiffTransformer":
            model = arch.idiff(self.root,f,self.j)
        elif self.name=="WaterQualityDL":
            model = arch.wq_forecast(self.root,f,self.j,d.groups,d.weather)
            if self.train:
                sid = self.plan["station_names"][0]
                rr = read(self.out/"receipts"/"fit"/(sid+"__Pretrain.json"))
                cp = self.out/"models"/sid/"Pretrain"/"best.pt"
                if (rr["prefix_hash"]!=d.training_hash or
                    rr["weights"][cp.relative_to(self.out).as_posix()]!=digest(cp)):
                    raise RuntimeError("Pretraining features or weights differ")
                source = arch.wq_reconstruction(self.root,f,d.groups)
                source.load_state_dict(torch.load(cp, map_location="cpu", weights_only=True))
                self.metadata["transferred_and_frozen"] = model.transfer(source)
                del source
        else:
            raise ValueError(self.name)
        model = model.to(device)
        path = self.checkpoint/"best.pt"
        a = torch.as_tensor(d.standard,device=device)
        offsets = torch.arange(-48,0,device=device)
        def indices(starts):
            return torch.as_tensor(starts,device=device)[:,None]+offsets
        def predict():
            model.eval()
            ys = []
            with torch.no_grad():
                st=self.s[self.part]
                for first in range(0,len(st),128):
                    ys.append(model(a[indices(st[first:first+128])]).cpu().numpy())
            return d.transforms.decode(np.concatenate(ys),self.j)
        if self.train:
            if pre:
                train, hold = d.pretrain
                if min(len(train),len(hold))==0:
                    raise ValueError("Not enough complete pretraining windows")
                obs = torch.as_tensor(d.obs,device=device)
                fixed = torch.rand((len(hold),48,f),generator=torch.Generator().manual_seed(self.seed)) < .5
                self.metadata.update(fit_windows=len(train),hold_windows=len(hold),mask_fraction=.5)
            else:
                train = self.s["train"]
                actual = torch.as_tensor(self.actual(train),device=device,dtype=torch.float32)
                y = (actual-float(d.transforms.mean[self.j]))/float(d.transforms.std[self.j])
            batch = 32 if pre else 128
            params=[pp for pp in model.parameters() if pp.requires_grad]
            self.metadata.update(parameters=sum(pp.numel() for pp in model.parameters()),
                                 trainable=sum(pp.numel() for pp in params))
            opt=torch.optim.Adam(params,lr=.0005)
            sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="min",factor=.5,patience=3,min_lr=1e-6)
            best, bad = np.inf, 0
            for epoch in range(self.epochs):
                order=self.order(len(train),epoch)
                model.train()
                running=0.
                for first in range(0,len(order),batch):
                    ids=order[first:first+batch]
                    ii=indices(train[ids])
                    x=a[ii]
                    if pre:
                        mask=obs[ii]
                        if not mask.any():
                            continue
                        loss=model.reconstruction_loss(x,mask,torch.rand_like(x)<.5)
                    else:
                        loss=(model(x)-y[torch.as_tensor(ids,device=device)]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    opt.step()
                    running+=float(loss.detach())*len(ids)
                if pre:
                    model.eval()
                    total,count=0.,0
                    with torch.no_grad():
                        for first in range(0,len(hold),batch):
                            ii=indices(hold[first:first+batch])
                            m=obs[ii]
                            num=int(m.sum())
                            if num:
                                error=model.reconstruction_loss(a[ii],m,fixed[first:first+batch].to(device))
                                total+=float(error)*num
                                count+=num
                    score=total/count
                else:
                    score=float(np.abs(predict()-self.act).mean())
                if not np.isfinite(score+running):
                    raise ValueError("Non-finite torch score")
                sched.step(score)
                if score < best - (1e-8 if pre else 1e-6):
                    best,bad=score,0
                    torch.save(model.state_dict(),path)
                    self.metadata["selected_epoch"]=epoch+1
                else:
                    bad+=1
                self.track(epoch=epoch+1,train_loss=running/len(order),
                           **{"inner_holdout_mse" if pre else "validation_mae":score},best=best)
                if bad>=8:
                    break
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        return None if pre else predict()

    def run(self):
        random.seed(self.seed)
        np.random.seed(self.seed)
        pred = {"Ridge":self.ridge,"CNN_GRU":self.cnn,"XGBoost":self.xgb}.get(self.name,self.torch_job)()
        if pred is not None:
            if pred.shape != self.act.shape or not np.isfinite(pred).all():
                raise ValueError("Wrong output length or non-finite predictions")
            rel = Path("predictions")/self.part/self.station/(self.name+".npz")
            dst = self.out/rel
            dst.parent.mkdir(exist_ok=True,parents=True)
            s=self.s[self.part]
            target=self.d.t[s[:,None]+np.arange(12)]
            temp=dst.with_suffix(".tmp.npz")
            np.savez_compressed(temp, prediction=pred.astype("float64"),actual=self.act,
                 starts=s,issue_time=self.d.t[s-1],target_times=target,
                 target_start=target-np.timedelta64(1,"h"),last_chloride=self.y[s-1])
            temp.replace(dst)
            self.metadata.update(predictions=rel.as_posix(),prediction_hash=digest(dst),
                                 n=len(s),mae=float(np.abs(self.act-pred).mean()))
        self.track(completed=self.phase)
        write(self.done,dict(name=self.name,station=self.station,phase=self.phase,
            smoke=self.smoke,seed=self.seed,seconds=time.monotonic()-self.started,
            prefix_hash=self.d.training_hash,weights={f.relative_to(self.out).as_posix():digest(f)
                for f in self.checkpoint.glob("*") if f.is_file()},**self.metadata))


if __name__ == "__main__":
    Job(*sys.argv[1:]).run()
