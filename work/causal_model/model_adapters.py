"""Model factories. No fitting, no implicit use of archived checkpoints.

Pass the November benchmark root. Only the archived architecture definitions
are imported. Call TF and torch factories in their respective environments.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

if os.getenv("CAUSAL_DEVICE", "cpu") == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True


def _load(path, name):
    path = Path(path).resolve()
    if name in sys.modules:
        module = sys.modules[name]
        if Path(module.__file__).resolve() != path:
            raise ValueError("Cannot mix architecture versions in one process")
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cnn(root, n_features, *, seed=42, equal_loss=False):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    graph = _load(Path(root)/"references/Original_CNN_GRU_Graph.py", "_chloride_tf")
    tf.keras.backend.clear_session()
    graph.set_seed(seed)
    # Neither the archived StationSequence nor its future-weather data are used.
    model = graph.build_model("CNN-GRU", 48, n_features, 24)
    if equal_loss:
        model.compile(optimizer=tf.keras.optimizers.Adam(5e-4, clipnorm=1.),
                      loss="mse", metrics=["mae"])
    return model


def xgb_inputs(history):
    if history.ndim != 3 or history.shape[1] != 48:
        raise ValueError("History must be [batch,48,n_features]")
    return np.ascontiguousarray(history, dtype=np.float32).reshape(len(history), -1)


def xgb_head(seed=42, n_jobs=2, device="cpu"):
    from xgboost import XGBRegressor
    return XGBRegressor(objective="reg:squarederror", eval_metric="mae",
                        n_estimators=300, max_depth=6, learning_rate=.05,
                        subsample=1., colsample_bytree=1., reg_lambda=1.,
                        tree_method="hist", device=device, n_jobs=n_jobs,
                        random_state=seed, early_stopping_rounds=30)


def _torch_vendor(root):
    import torch
    torch.set_num_threads(1)
    _load(Path(root)/"vendor/__init__.py", "_chloride_vendor")
    return torch


def idiff(root, n_features, target_index):
    torch = _torch_vendor(root)
    from _chloride_vendor.idiff.model import Model
    if not 0 <= target_index < n_features:
        raise ValueError("Target not in historical columns")
    conf = SimpleNamespace(seq_len=48, pred_len=12, output_attention=False,
        use_norm=True, d_model=64, n_heads=2, e_layers=1, d_ff=64, embed="timeF",
        freq="h", dropout=.1, class_strategy="projection", factor=5, activation="gelu")

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = Model(conf)

        def forward(self, x):
            if x.ndim != 3 or x.shape[1:] != (48, n_features):
                raise ValueError("Wrong iDiff input shape")
            return self.core(x, None, None, None)[:, :, target_index]

    return Adapter()


def _station_map(indices, n_features):
    # Each row is one station, in the same semantic order across stations.
    # Use -1 only for a truly absent channel. Padded cells never supervise
    # reconstruction and do not enter the downstream forecast feature matrix.
    m = np.asarray(indices, dtype=np.int64)
    if m.ndim != 2 or np.any(m < -1) or np.any(np.all(m < 0, axis=1)):
        raise ValueError("Need non-empty station rows of historical feature indices")
    if not np.array_equal(np.sort(m[m >= 0]), np.arange(n_features)):
        raise ValueError("Station groups must cover every input exactly once")
    return m


def wq_reconstruction(root, n_features, station_map):
    torch = _torch_vendor(root)
    from _chloride_vendor.wqdl.model import MultiTransformer
    mapping = _station_map(station_map, n_features)
    n_stations, width = mapping.shape

    class Reconstruction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mapping", torch.as_tensor(mapping), persistent=False)
            self.core = MultiTransformer(num_heads=8, e_layer=4, hidden_size=64,
                num_stations=n_stations, num_feat=width, seq_len=48, pred_len=48)

        def station_view(self, x):
            if x.ndim != 3 or x.shape[1:] != (48, n_features):
                raise ValueError("Wrong pretraining input")
            a = x[:, :, self.mapping.clamp_min(0)]
            return a.masked_fill(self.mapping < 0, 0).transpose(-1,-2).contiguous()

        def forward(self, x):
            return self.core(self.station_view(x))

        def reconstruction_loss(self, x, observed_mask, drop_mask):
            if observed_mask.dtype != torch.bool or drop_mask.dtype != torch.bool:
                raise TypeError("Boolean masks required")
            if x.shape != observed_mask.shape or x.shape != drop_mask.shape:
                raise ValueError("Masks must follow history shape")
            valid = self.station_view(observed_mask)
            if not valid.any():
                raise ValueError("No observed cells to reconstruct")
            error = self(x.masked_fill(drop_mask, 0.)) - self.station_view(x)
            return error[valid].square().mean()

    return Reconstruction()


def wq_forecast(root, n_features, target_index, station_map, weather=(), *, scalar_path=True):
    torch = _torch_vendor(root)
    from _chloride_vendor.wqdl.model import Prompt_MultiTransformer
    mapping = _station_map(station_map, n_features)
    weather = list(weather)
    if not 0 <= target_index < n_features:
        raise ValueError("Invalid target column")
    if len(set(weather)) != len(weather) or any(j<0 or j>=n_features for j in weather):
        raise ValueError("Need valid historical weather indices")
    nn = torch.nn

    class Forecast(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mapping", torch.as_tensor(mapping), persistent=False)
            self.core = Prompt_MultiTransformer(num_heads=8, e_layer=4, hidden_size=64,
                prompt_num=1, num_stations=len(mapping), num_feat=n_features, seq_len=48, pred_len=12)
            self.core.combined_attention.mlp = nn.Sequential(
                nn.Linear(n_features+len(weather), 64), nn.ReLU(), nn.Linear(64,n_features))

        def forward(self, x):
            if x.ndim != 3 or x.shape[1:] != (48, n_features):
                raise ValueError("Wrong forecasting input")
            return self.core(x, x[:, :, weather])[:, :, target_index, 0]

        def transfer(self, fresh_pretrain):
            if not torch.equal(self.mapping, fresh_pretrain.mapping):
                raise ValueError("Reconstruction station layout differs")
            src = fresh_pretrain.core.state_dict()
            dst = self.core.state_dict()
            keys = [k for k in dst if k.startswith("transformers.") and ".head." not in k]
            if not keys or not all(k in src and src[k].shape == dst[k].shape for k in keys):
                raise ValueError("Incompatible encoders")
            for k in keys:
                dst[k] = src[k]
            self.core.load_state_dict(dst)
            for name, param in self.core.named_parameters():
                if name in keys:
                    param.requires_grad_(False)
            return len(keys)

    model = Forecast()
    if scalar_path:
        fast = _load(Path(root)/"src/scalar_meteorology.py", "_chloride_scalar_path")
        fast.install_scalar_exact_path(model)
    return model
