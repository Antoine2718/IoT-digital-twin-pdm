import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(val: float) -> float:
    # Assure une valeur strictement positive pour l'inverse de softplus
    val = max(float(val), 1e-8)
    if val > 20.0:
        return val
    return math.log(math.expm1(val))


class DegradationModel(nn.Module):
    """
    Modèle discret de dégradation de santé h_t in [0, 1] :
        h_{t+1} = clamp(h_t - (alpha * load_t + beta * env_t) * dt, 0, 1)
    avec alpha > 0 et beta > 0 via softplus pour préserver l'interprétation physique.
    """

    def __init__(
        self,
        init_health: float = 1.0,
        degradation_rate: float = 1e-4,
        env_weight: float = 0.3,
        dt: float = 1.0,
    ):
        super().__init__()
        if not (0.0 <= init_health <= 1.0):
            raise ValueError(f"init_health must be in [0, 1], got {init_health}")
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt}")

        self.init_health = float(init_health)
        self.dt = float(dt)
        self._alpha_raw = nn.Parameter(torch.tensor(_inv_softplus(degradation_rate), dtype=torch.float32))
        self._beta_raw = nn.Parameter(torch.tensor(_inv_softplus(env_weight), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return F.softplus(self._alpha_raw)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self._beta_raw)

    def forward(self, sensor_feats: torch.Tensor, env: torch.Tensor) -> torch.Tensor:
        """
        sensor_feats: [B, T, F_s]
        env: [B, T, 1]
        Retourne health_seq: [B, T, 1]
        """
        if sensor_feats.ndim != 3 or env.ndim != 3:
            raise ValueError("sensor_feats and env must be 3D tensors [B, T, C]")
        if sensor_feats.shape[:2] != env.shape[:2]:
            raise ValueError("sensor_feats and env must share [B, T] dimensions")

        # Charge effective : norme euclidienne des capteurs (avec eps pour dérivabilité en 0)
        load = torch.linalg.vector_norm(sensor_feats, ord=2, dim=-1, keepdim=True)
        # On borne env à >= 0 si env représente un stress ; sinon garder env mais éviter un effet réparateur négatif non voulu
        stress_env = F.relu(env)

        batch_size, seq_len, _ = load.shape
        h = torch.full(
            (batch_size, 1, 1),
            self.init_health,
            device=load.device,
            dtype=load.dtype,
        )

        alpha = self.alpha
        beta = self.beta

        h_hist = []
        for t in range(seq_len):
            dh = (alpha * load[:, t : t + 1, :] + beta * stress_env[:, t : t + 1, :]) * self.dt
            h = torch.clamp(h - dh, min=0.0, max=1.0)
            h_hist.append(h)

        return torch.cat(h_hist, dim=1)
