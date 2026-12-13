from pathlib import Path
import random
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import yaml


class IoTSensorDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y_rul: np.ndarray,
        y_fail: np.ndarray,
        censored: np.ndarray,
    ):
        self.X = torch.tensor(X, dtype=torch.float32)               # [N, T, F]
        self.y_rul = torch.tensor(y_rul, dtype=torch.float32)       # [N, 1]
        self.y_fail = torch.tensor(y_fail, dtype=torch.float32)     # [N, 1]
        self.censored = torch.tensor(censored, dtype=torch.bool)      # [N, 1]

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.X[idx],
            "y_rul": self.y_rul[idx],
            "y_fail": self.y_fail[idx],
            "censored": self.censored[idx],
        }


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def _simulate_asset_series(num_sensors: int, max_cycles: int, rng: np.random.Generator) -> pd.DataFrame:
    t = np.arange(max_cycles, dtype=np.float32)
    env = np.clip(np.sin(t / 200.0) + 0.2 * np.cos(t / 50.0), -1.5, 1.5)
    data = {}
    for s in range(num_sensors):
        drift = 0.0005 * t + 0.02 * rng.standard_normal(max_cycles)
        vib = 0.4 * np.sin(t / (30.0 + s)) + 0.1 * rng.standard_normal(max_cycles)
        temp = 0.6 * (env + 0.3 * rng.standard_normal(max_cycles))
        data[f"sensor_{s}"] = (0.2 * drift + vib + 0.1 * temp).astype(np.float32)
    df = pd.DataFrame(data)
    df["env"] = env.astype(np.float32)
    return df


def _compute_rul_and_failure(
    df: pd.DataFrame,
    failure_threshold: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcule :
      - y_fail : 1 si le signal de défaillance dépasse le seuil à l'instant t, sinon 0.
      - y_rul  : cycles restants jusqu'au premier franchissement du seuil.
                 Si le seuil n'est pas franchi avant la fin de la série (censure à droite),
                 on retourne les cycles restants jusqu'à la fin de l'observation (max_cycles - 1 - t)
                 et on marque `censored = True`.
    """
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    health_idx = 1.0 - np.clip(df[sensor_cols].abs().mean(axis=1).values / 5.0, 0.0, 1.0)
    failure_signal = 1.0 - health_idx

    n_steps = len(failure_signal)
    y_fail = (failure_signal > failure_threshold).astype(np.float32)
    y_rul = np.zeros(n_steps, dtype=np.float32)
    censored = np.zeros(n_steps, dtype=bool)

    for i in range(n_steps):
        if failure_signal[i] > failure_threshold:
            y_rul[i] = 0.0
            censored[i] = False
            continue

        future_idx = np.flatnonzero(failure_signal[i:] > failure_threshold)
        if len(future_idx) > 0:
            y_rul[i] = float(future_idx[0])
            censored[i] = False
        else:
            # Censure à droite : défaillance non observée dans [i, n_steps - 1]
            y_rul[i] = float((n_steps - 1) - i)
            censored[i] = True

    return y_rul.reshape(-1, 1), y_fail.reshape(-1, 1), censored.reshape(-1, 1)


def make_windows(
    df: pd.DataFrame,
    window: int,
    step: int,
    num_sensors: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(df) <= window:
        return (
            np.empty((0, window, num_sensors + 1), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, 1), dtype=bool),
        )

    sensor_cols = [f"sensor_{i}" for i in range(num_sensors)]
    sensors = df[sensor_cols].values
    env = df["env"].values
    rul, fail, cens = _compute_rul_and_failure(df)

    X_list, y_rul_list, y_fail_list, cens_list = [], [], [], []
    for start in range(0, len(df) - window, step):
        end = start + window
        seg = np.concatenate([sensors[start:end], env[start:end, None]], axis=1)
        X_list.append(seg)
        y_rul_list.append(rul[end - 1])
        y_fail_list.append(fail[end - 1])
        cens_list.append(cens[end - 1])

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_rul_list, dtype=np.float32),
        np.asarray(y_fail_list, dtype=np.float32),
        np.asarray(cens_list, dtype=bool),
    )


def _build_split_arrays(
    asset_indices: List[int],
    cfg: Dict,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    max_cycles = cfg["data"]["synthetic"]["max_cycles"]
    num_sensors = cfg["data"]["num_sensors"]
    window = cfg["data"]["window_size"]
    step = cfg["data"]["step_size"]

    X_all, y_rul_all, y_fail_all, cens_all = [], [], [], []
    for _ in asset_indices:
        df = _simulate_asset_series(num_sensors, max_cycles, rng)
        X, y_rul, y_fail, cens = make_windows(df, window, step, num_sensors)
        if len(X) > 0:
            X_all.append(X)
            y_rul_all.append(y_rul)
            y_fail_all.append(y_fail)
            cens_all.append(cens)

    feat_dim = num_sensors + 1
    if not X_all:
        return (
            np.empty((0, window, feat_dim), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, 1), dtype=bool),
        )

    return (
        np.vstack(X_all),
        np.vstack(y_rul_all),
        np.vstack(y_fail_all),
        np.vstack(cens_all),
    )


def get_dataloaders(cfg_path: str):
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["seed"]
    set_seed(seed)
    rng = np.random.default_rng(seed)

    root = Path(cfg["data"]["root"])
    (root / "processed").mkdir(parents=True, exist_ok=True)

    num_assets = cfg["data"]["synthetic"]["num_assets"]
    asset_ids = rng.permutation(num_assets).tolist()

    n_train = int(num_assets * cfg["data"]["train_ratio"])
    n_val = int(num_assets * cfg["data"]["val_ratio"])

    train_ids = asset_ids[:n_train]
    val_ids = asset_ids[n_train : n_train + n_val]
    test_ids = asset_ids[n_train + n_val :]

    # Split strictement par actif avant fenêtrage pour éviter toute fuite temporelle
    X_tr, yr_tr, yf_tr, c_tr = _build_split_arrays(train_ids, cfg, rng)
    X_va, yr_va, yf_va, c_va = _build_split_arrays(val_ids, cfg, rng)
    X_te, yr_te, yf_te, c_te = _build_split_arrays(test_ids, cfg, rng)

    train_set = IoTSensorDataset(X_tr, yr_tr, yf_tr, c_tr)
    val_set = IoTSensorDataset(X_va, yr_va, yf_va, c_va)
    test_set = IoTSensorDataset(X_te, yr_te, yf_te, c_te)

    batch_size = cfg["training"]["batch_size"]
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True, drop_last=len(train_set) >= batch_size),
        DataLoader(val_set, batch_size=batch_size, shuffle=False),
        DataLoader(test_set, batch_size=batch_size, shuffle=False),
        cfg,
    )
