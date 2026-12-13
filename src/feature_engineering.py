from typing import Dict, Tuple
import torch


def normalize_batch(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Normalise chaque canal [B, T, F] sur les dimensions (batch, temps)
    avec un garde-fou numérique eps.
    """
    mean = x.mean(dim=(0, 1), keepdim=True)
    std = x.std(dim=(0, 1), keepdim=True).clamp_min(eps)
    return (x - mean) / std


def add_statistical_channels(
    x: torch.Tensor,
    num_sensors: int,
    rolling_window: int = 8,
) -> Tuple[torch.Tensor, Dict[str, slice]]:
    """
    Ajoute des canaux statistiques causaux (moyenne glissante, écart-type glissant
    et variation temporelle) sur les capteurs bruts, tout en conservant la trace
    exacte des indices de chaque groupe de canaux.

    Entrée attendue:
        x: [B, T, num_sensors + 1] où les `num_sensors` premiers canaux sont les capteurs
           et le dernier canal est `env`.
    Sortie:
        x_aug: [B, T, F_total]
        slices: dictionnaire des tranches de canaux pour un accès sans ambiguïté.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B, T, F], got shape {tuple(x.shape)}")

    expected_min_f = num_sensors + 1
    if x.shape[-1] < expected_min_f:
        raise ValueError(
            f"Expected at least {expected_min_f} channels ({num_sensors} sensors + 1 env), "
            f"got {x.shape[-1]}"
        )

    sensors = x[..., :num_sensors]
    env = x[..., num_sensors : num_sensors + 1]

    # Padding causal à gauche pour ne pas faire fuiter le futur vers le passé
    w = min(rolling_window, x.shape[1])
    pad_left = w - 1

    if pad_left > 0:
        padded_sensors = torch.nn.functional.pad(sensors.transpose(1, 2), (pad_left, 0), mode="replicate").transpose(1, 2)
    else:
        padded_sensors = sensors

    # Statistiques glissantes causales sur la fenêtre temporelle w
    windows = padded_sensors.unfold(dimension=1, size=w, step=1)  # [B, T, num_sensors, w]
    roll_mean = windows.mean(dim=-1)
    roll_std = windows.std(dim=-1, unbiased=False)

    # Différence première causale (tendance locale)
    diff1 = torch.zeros_like(sensors)
    if x.shape[1] > 1:
        diff1[:, 1:, :] = sensors[:, 1:, :] - sensors[:, :-1, :]

    x_aug = torch.cat([sensors, roll_mean, roll_std, diff1, env], dim=-1)

    idx = 0
    sensor_slice = slice(idx, idx + num_sensors)
    idx += num_sensors

    roll_mean_slice = slice(idx, idx + num_sensors)
    idx += num_sensors

    roll_std_slice = slice(idx, idx + num_sensors)
    idx += num_sensors

    diff1_slice = slice(idx, idx + num_sensors)
    idx += num_sensors

    env_slice = slice(idx, idx + 1)

    slices = {
        "sensors": sensor_slice,
        "roll_mean": roll_mean_slice,
        "roll_std": roll_std_slice,
        "diff1": diff1_slice,
        "env": env_slice,
    }
    return x_aug, slices
