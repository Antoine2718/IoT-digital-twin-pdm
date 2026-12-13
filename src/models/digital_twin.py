from typing import Dict, Optional
import torch
import torch.nn as nn

from .sensors_encoder import LSTMEncoder, TransformerEncoder
from .twin_core import FusionHead
from ..physics import DegradationModel


class DigitalTwin(nn.Module):
    def __init__(self, input_dim: int, cfg: Dict, channel_slices: Optional[Dict[str, slice]] = None):
        super().__init__()
        enc_cfg = cfg["model"]["encoder"]
        enc_type = enc_cfg["type"].lower()

        if enc_type == "lstm":
            self.encoder = LSTMEncoder(
                input_dim=input_dim,
                hidden_dim=enc_cfg["d_model"],
                num_layers=enc_cfg.get("n_layers", 2),
                dropout=enc_cfg["dropout"],
            )
        elif enc_type == "transformer":
            self.encoder = TransformerEncoder(
                input_dim=input_dim,
                d_model=enc_cfg["d_model"],
                n_heads=enc_cfg["n_heads"],
                n_layers=enc_cfg["n_layers"],
                dropout=enc_cfg["dropout"],
            )
        else:
            raise ValueError(f"Unsupported encoder type: {enc_type}")

        twin_cfg = cfg["model"]["twin_core"]
        self.physics = DegradationModel(
            init_health=twin_cfg["init_health"],
            degradation_rate=twin_cfg["degradation_rate"],
            env_weight=twin_cfg["env_factor_weight"],
        )

        self.fusion = FusionHead(
            enc_dim=self.encoder.out_dim,
            fusion_hidden=cfg["model"]["fusion"]["hidden_dim"],
        )

        # Fallback sûr si channel_slices n'est pas fourni : suppose [sensors..., env]
        num_sensors = cfg["data"]["num_sensors"]
        self.channel_slices = channel_slices or {
            "sensors": slice(0, num_sensors),
            "env": slice(num_sensors, num_sensors + 1),
        }

    def forward(self, x: torch.Tensor, channel_slices: Optional[Dict[str, slice]] = None) -> Dict[str, torch.Tensor]:
        slices = channel_slices or self.channel_slices
        sensors = x[:, :, slices["sensors"]].contiguous()
        env = x[:, :, slices["env"]].contiguous()

        enc_seq = self.encoder(x)
        health_seq = self.physics(sensors, env)
        rul, fail_logit = self.fusion(enc_seq, health_seq)

        return {
            "rul": rul,               # [B, 1]
            "fail_logit": fail_logit, # [B, 1]
            "health_seq": health_seq, # [B, T, 1]
        }
