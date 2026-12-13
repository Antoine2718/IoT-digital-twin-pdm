# scripts/benchmark_cmapss.py
import io
import math
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# 1. Téléchargement et chargement du dataset réel NASA C-MAPSS (FD001)
# ---------------------------------------------------------------------------
CMAPSS_MIRRORS = [
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/",
    "https://raw.githubusercontent.com/jiaxiang-cheng/CMAPSSData/master/",
]

COLS = (
    ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Capteurs informatifs classiques sur FD001 (les autres sont quasi-constants)
INFORMATIVE_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]


def download_cmapss_fd001(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    data_dir.mkdir(parents=True, exist_ok=True)
    files = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]

    for fname in files:
        fpath = data_dir / fname
        if fpath.exists():
            continue
        downloaded = False
        for base_url in CMAPSS_MIRRORS:
            try:
                urllib.request.urlretrieve(base_url + fname, fpath)
                downloaded = True
                break
            except Exception:
                continue
        if not downloaded:
            raise RuntimeError(
                f"Impossible de télécharger {fname}. Placez les fichiers C-MAPSS FD001 dans {data_dir}."
            )

    train_df = pd.read_csv(data_dir / "train_FD001.txt", sep=r"\s+", header=None, names=COLS)
    test_df = pd.read_csv(data_dir / "test_FD001.txt", sep=r"\s+", header=None, names=COLS)
    rul_test_last = pd.read_csv(data_dir / "RUL_FD001.txt", sep=r"\s+", header=None).values.squeeze()
    return train_df, test_df, rul_test_last


def add_rul_targets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_test_last: np.ndarray,
    max_rul_cap: float = 125.0,
    horizon: float = 30.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Train: trajectoires run-to-failure complètes
    max_cycles = train_df.groupby("unit_id")["cycle"].transform("max")
    raw_rul_tr = (max_cycles - train_df["cycle"]).astype(np.float32)
    train_df = train_df.copy()
    train_df["rul"] = np.minimum(raw_rul_tr, max_rul_cap)
    train_df["fail_horizon"] = (raw_rul_tr <= horizon).astype(np.float32)

    # Test: trajectoires censurées à droite avec RUL final connu dans RUL_FD001.txt
    test_df = test_df.copy()
    last_cycles = test_df.groupby("unit_id")["cycle"].transform("max")
    unit_to_final_rul = {uid + 1: float(rul_test_last[uid]) for uid in range(len(rul_test_last))}
    final_rul_col = test_df["unit_id"].map(unit_to_final_rul).astype(np.float32)
    raw_rul_te = final_rul_col + (last_cycles - test_df["cycle"]).astype(np.float32)
    test_df["rul"] = np.minimum(raw_rul_te, max_rul_cap)
    test_df["fail_horizon"] = (raw_rul_te <= horizon).astype(np.float32)
    return train_df, test_df


# ---------------------------------------------------------------------------
# 2. Fenêtrage causal et statistiques glissantes
# ---------------------------------------------------------------------------
def build_windows(
    df: pd.DataFrame,
    unit_ids: List[int],
    window_size: int = 32,
    step: int = 1,
    last_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_list, yr_list, yf_list, uid_list = [], [], [], []
    feature_cols = INFORMATIVE_SENSORS + ["op_setting_1"]

    for uid in unit_ids:
        sub = df[df["unit_id"] == uid].sort_values("cycle")
        vals = sub[feature_cols].values.astype(np.float32)
        ruls = sub["rul"].values.astype(np.float32)
        fails = sub["fail_horizon"].values.astype(np.float32)

        if len(sub) < window_size:
            pad = np.repeat(vals[:1], window_size - len(sub), axis=0)
            vals = np.vstack([pad, vals])
            ruls = np.concatenate([np.repeat(ruls[:1], window_size - len(sub)), ruls])
            fails = np.concatenate([np.repeat(fails[:1], window_size - len(sub)), fails])

        starts = [len(vals) - window_size] if last_only else list(range(0, len(vals) - window_size + 1, step))
        for st in starts:
            en = st + window_size
            X_list.append(vals[st:en])
            yr_list.append(ruls[en - 1])
            yf_list.append(fails[en - 1])
            uid_list.append(uid)

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(yr_list, dtype=np.float32)[:, None],
        np.asarray(yf_list, dtype=np.float32)[:, None],
        np.asarray(uid_list),
    )


def augment_features(X: np.ndarray, mean: np.ndarray, std: np.ndarray, w: int = 6) -> np.ndarray:
    Xn = (X - mean) / std
    n_sens = len(INFORMATIVE_SENSORS)
    sens = Xn[:, :, :n_sens]
    env = Xn[:, :, n_sens : n_sens + 1]

    pad = np.repeat(sens[:, :1, :], w - 1, axis=1)
    sp = np.concatenate([pad, sens], axis=1)
    T = sens.shape[1]
    rm = np.stack([sp[:, i : i + w, :].mean(axis=1) for i in range(T)], axis=1)
    rs = np.stack([sp[:, i : i + w, :].std(axis=1) for i in range(T)], axis=1)
    d1 = np.zeros_like(sens)
    d1[:, 1:, :] = sens[:, 1:, :] - sens[:, :-1, :]
    return np.concatenate([sens, rm, rs, d1, env], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Modèles (Baseline purement data-driven vs Hybrid Digital Twin)
# ---------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1], :]


class DegradationPrior(nn.Module):
    def __init__(self, n_sensors: int, init_health: float = 1.0):
        super().__init__()
        self.n_sensors = n_sensors
        self.init_health = init_health
        self._alpha = nn.Parameter(torch.tensor(-5.0))
        self._beta = nn.Parameter(torch.tensor(-3.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sens = x[:, :, : self.n_sensors]
        env = F.relu(x[:, :, -1:])
        load = torch.linalg.vector_norm(sens, ord=2, dim=-1, keepdim=True)
        alpha = F.softplus(self._alpha)
        beta = F.softplus(self._beta)

        B, T, _ = load.shape
        h = torch.full((B, 1, 1), self.init_health, device=x.device, dtype=x.dtype)
        hist = []
        for t in range(T):
            dh = alpha * load[:, t : t + 1, :] + beta * env[:, t : t + 1, :]
            h = torch.clamp(h - dh, 0.0, 1.0)
            hist.append(h)
        return torch.cat(hist, dim=1)


class BenchmarkTwin(nn.Module):
    def __init__(self, input_dim: int, n_sensors: int, encoder_type: str = "lstm", use_physics: bool = True):
        super().__init__()
        self.use_physics = use_physics
        d_model = 64
        if encoder_type == "lstm":
            self.backbone = nn.LSTM(input_dim, d_model, num_layers=2, batch_first=True, dropout=0.1)
            self.proj = None
        else:
            self.proj = nn.Sequential(nn.Linear(input_dim, d_model), PositionalEncoding(d_model))
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True
            )
            self.backbone = nn.TransformerEncoder(layer, num_layers=2)

        self.physics = DegradationPrior(n_sensors=n_sensors) if use_physics else None
        fusion_in = d_model + (1 if use_physics else 0)
        self.head = nn.Sequential(
            nn.Linear(fusion_in, 64),
            nn.GELU(),
            nn.Linear(64, 2),  # [rul_norm, fail_logit]
        )

    def forward(self, x: torch.Tensor):
        if self.proj is None:
            seq, _ = self.backbone(x)
        else:
            seq = self.backbone(self.proj(x))
        last = seq[:, -1, :]
        if self.use_physics:
            h_seq = self.physics(x)
            feat = torch.cat([last, h_seq[:, -1, :]], dim=-1)
        else:
            h_seq = None
            feat = last
        out = self.head(feat)
        return out[:, :1], out[:, 1:], h_seq


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Score asymétrique officiel NASA C-MAPSS (pénalise davantage les prédictions optimistes)."""
    diff = y_pred - y_true
    s = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(s))


# ---------------------------------------------------------------------------
# 4. Entraînement, évaluation et génération des figures
# ---------------------------------------------------------------------------
def run_benchmark(epochs: int = 25, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_df, test_df, rul_test_last = download_cmapss_fd001(Path("data/raw/cmapss"))
    train_df, test_df = add_rul_targets(train_df, test_df, rul_test_last)

    rng = np.random.default_rng(seed)
    all_train_units = rng.permutation(train_df["unit_id"].unique()).tolist()
    tr_units, va_units = all_train_units[:80], all_train_units[80:]
    te_units = sorted(test_df["unit_id"].unique().tolist())

    X_tr, yr_tr, yf_tr, _ = build_windows(train_df, tr_units, window_size=32, step=2)
    X_va, yr_va, yf_va, _ = build_windows(train_df, va_units, window_size=32, step=2)
    X_te_last, yr_te_last, yf_te_last, _ = build_windows(test_df, te_units, window_size=32, last_only=True)
    X_te_traj, yr_te_traj, yf_te_traj, uid_te_traj = build_windows(test_df, te_units, window_size=32, step=1)

    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(X_tr.std(axis=(0, 1), keepdims=True), 1e-6)

    X_tr_a = augment_features(X_tr, mean, std)
    X_va_a = augment_features(X_va, mean, std)
    X_te_last_a = augment_features(X_te_last, mean, std)
    X_te_traj_a = augment_features(X_te_traj, mean, std)

    configs = [
        ("LSTM (Data-only)", "lstm", False),
        ("Transformer (Data-only)", "transformer", False),
        ("Hybrid Twin (LSTM + Phys)", "lstm", True),
        ("Hybrid Twin (Transf + Phys)", "transformer", True),
    ]

    results = {}
    trained_models = {}
    n_sens = len(INFORMATIVE_SENSORS)

    for label, enc_type, use_phys in configs:
        model = BenchmarkTwin(X_tr_a.shape[-1], n_sens, encoder_type=enc_type, use_physics=use_phys).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        ds_tr = TensorDataset(torch.tensor(X_tr_a), torch.tensor(yr_tr / 125.0), torch.tensor(yf_tr))
        loader_tr = DataLoader(ds_tr, batch_size=128, shuffle=True)

        best_val = float("inf")
        best_state = None
        for _ in range(epochs):
            model.train()
            for bx, byr, byf in loader_tr:
                bx, byr, byf = bx.to(device), byr.to(device), byf.to(device)
                pr, pf, _ = model(bx)
                loss = F.mse_loss(pr, byr) + 0.5 * F.binary_cross_entropy_with_logits(pf, byf)
                opt.zero_grad()
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                vx = torch.tensor(X_va_a, device=device)
                vpr, vpf, _ = model(vx)
                vloss = (
                    F.mse_loss(vpr, torch.tensor(yr_va / 125.0, device=device))
                    + 0.5 * F.binary_cross_entropy_with_logits(vpf, torch.tensor(yf_va, device=device))
                ).item()
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pr_last, pf_last, _ = model(torch.tensor(X_te_last_a, device=device))
            pr_traj, pf_traj, h_traj = model(torch.tensor(X_te_traj_a, device=device))

        pred_rul_last = np.clip(pr_last.cpu().numpy().squeeze() * 125.0, 0.0, 125.0)
        true_rul_last = yr_te_last.squeeze()
        prob_fail_traj = torch.sigmoid(pf_traj).cpu().numpy().squeeze()
        true_fail_traj = yf_te_traj.squeeze()

        rmse = float(np.sqrt(mean_squared_error(true_rul_last, pred_rul_last)))
        nasa_s = nasa_asymmetric_score(true_rul_last, pred_rul_last)
        auroc = float(roc_auc_score(true_fail_traj, prob_fail_traj))
        brier = float(brier_score_loss(true_fail_traj, prob_fail_traj))

        results[label] = {
            "rmse": rmse,
            "nasa_score": nasa_s,
            "auroc": auroc,
            "brier": brier,
            "pred_rul_traj": np.clip(pr_traj.cpu().numpy().squeeze() * 125.0, 0.0, 125.0),
            "prob_fail_traj": prob_fail_traj,
            "health_traj": h_traj[:, -1, 0].cpu().numpy() if h_traj is not None else None,
        }
        trained_models[label] = model
        print(f"{label:28s} | RMSE: {rmse:6.2f} | NASA Score: {nasa_s:7.1f} | AUROC: {auroc:.4f} | Brier: {brier:.4f}")

    # Sauvegarde des figures dans docs/figures/
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # Figure 1 : Comparaison des métriques
    labels = list(results.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colors = ["#7f8c8d", "#95a5a6", "#1f77b4", "#2ca02c"]

    axes[0].bar(range(4), [results[k]["rmse"] for k in labels], color=colors)
    axes[0].set_title("Test RUL RMSE (cycles) ↓")
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(["LSTM", "Transf.", "Hybrid\nLSTM", "Hybrid\nTransf."])

    axes[1].bar(range(4), [results[k]["auroc"] for k in labels], color=colors)
    axes[1].set_ylim(0.85, 1.0)
    axes[1].set_title("Failure Horizon AUROC ↑")
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels(["LSTM", "Transf.", "Hybrid\nLSTM", "Hybrid\nTransf."])

    axes[2].bar(range(4), [results[k]["brier"] for k in labels], color=colors)
    axes[2].set_title("Failure Brier Score (Calibration) ↓")
    axes[2].set_xticks(range(4))
    axes[2].set_xticklabels(["LSTM", "Transf.", "Hybrid\nLSTM", "Hybrid\nTransf."])

    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_ablation_metrics.png", dpi=200)
    plt.close()

    # Figure 2 : Trajectoire d'un moteur test (RUL + santé physique latente)
    sample_uid = int(uid_te_traj[np.argmax([np.sum(uid_te_traj == u) for u in np.unique(uid_te_traj)])])
    mask = uid_te_traj == sample_uid
    cycles = np.arange(np.sum(mask))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    ax1.plot(cycles, yr_te_traj[mask].squeeze(), "k--", lw=2, label="True RUL (capped @ 125)")
    ax1.plot(cycles, results["Transformer (Data-only)"]["pred_rul_traj"][mask], alpha=0.8, label="Transformer (Data-only)")
    ax1.plot(cycles, results["Hybrid Twin (Transf + Phys)"]["pred_rul_traj"][mask], lw=2, label="Hybrid Twin (Transf + Phys)")
    ax1.set_ylabel("RUL (cycles)")
    ax1.set_title(f"NASA C-MAPSS FD001 — Test Engine #{sample_uid} Trajectory")
    ax1.legend()

    h_lstm = results["Hybrid Twin (LSTM + Phys)"]["health_traj"][mask]
    h_trf = results["Hybrid Twin (Transf + Phys)"]["health_traj"][mask]
    ax2.plot(cycles, h_lstm, label="Physical Health Proxy $h_t$ (Hybrid LSTM)")
    ax2.plot(cycles, h_trf, label="Physical Health Proxy $h_t$ (Hybrid Transformer)")
    ax2.set_ylabel("Latent Health $h_t \\in [0, 1]$")
    ax2.set_xlabel("Operating Cycles")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_rul_and_health_trajectories.png", dpi=200)
    plt.close()

    # Figure 3 : Diagramme de calibration probabiliste
    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for label in labels:
        prob_true, prob_pred = calibration_curve(
            yf_te_traj.squeeze(), results[label]["prob_fail_traj"], n_bins=10, strategy="uniform"
        )
        ax.plot(prob_pred, prob_true, marker="o", label=f"{label} (Brier={results[label]['brier']:.3f})")
    ax.set_xlabel("Predicted Failure Probability $\\hat{p}$")
    ax.set_ylabel("Empirical Failure Frequency")
    ax.set_title("Reliability Diagram — 30-Cycle Failure Horizon")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_calibration_reliability.png", dpi=200)
    plt.close()



run_benchmark()