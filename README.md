# Hybrid Digital Twin for IoT Predictive Maintenance

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A research prototype for **Remaining Useful Life (RUL)** regression and **failure-probability** prediction, combining a sequence encoder (**LSTM** or **Transformer**), a **parametric degradation module** and **multitask learning**. It is benchmarked on NASA C-MAPSS `FD001`, with a synthetic generator for controlled experiments.

**Contents:** [Results](#Results-on-real-physical-data-and-relevance-of-modeling) · [Analysis](#critical-analysis) · [Model](#model) · [Structure](#repository-structure) · [Usage](#installation-and-usage) · [Limitations and roadmap](#limitations-and-roadmap)

---

## Results on real physical data and relevance of modeling

### Are the failure probabilities reliable?

<p align="center">
  <img src="docs/figures/fig3_calibration_reliability.png" alt="Reliability diagram, 30-cycle failure horizon" width="650">
</p>

**How to read it:** among windows assigned a probability close to $p$, a calibrated model observes a failure within 30 cycles with frequency close to $p$ (dashed diagonal).

- **Above the diagonal, risk is underestimated.** This is mostly the case for both LSTM variants and the Hybrid Transformer (e.g. about 0.44 observed for 0.25 predicted). For maintenance, this is the costly direction.
- **Below the diagonal, risk is overestimated.** The data-only Transformer does this between roughly 0.2 and 0.8.
- **A low Brier score does not settle this.** Both Transformers score about 0.007 while erring in opposite directions. The score is likely dominated by the many easy windows with $\hat{p} \approx 0$.

### Ablation study

![Ablation metrics: RMSE, AUROC and Brier score](docs/figures/fig1_ablation_metrics.png)

| Model | Physics module | RUL RMSE ↓ | Failure AUROC ↑ | Brier ↓ |
| :--- | :---: | :---: | :---: | :---: |
| LSTM | No | ≈ 18.7 | ≈ 0.996 | ≈ 0.010 |
| Transformer | No | ≈ 15.8 | ≈ 0.997 | ≈ 0.007 |
| Hybrid LSTM | Yes | ≈ 17.2 | ≈ 0.995 | ≈ 0.010 |
| Hybrid Transformer | Yes | **≈ 13.9** | ≈ 0.998 | ≈ 0.007 |

The hybrid variants have a lower RMSE (about 8% for LSTM, 12% for Transformer). **This gain cannot yet be attributed to the physics module** (see below). AUROC and Brier differences are too small to rank the models without repeated runs.

### Trajectory tracking (Test Engine #3)

![Predicted RUL and health state on test engine 3](docs/figures/fig2_rul_and_health_trajectories.png)

The health proxy $h_t$ is **saturated at 0** on almost every window. On this engine, the Hybrid Transformer is closer to the target over part of the degradation phase, but worse on the early plateau and at the last observed cycle (about 50 predicted for 69 true).

### Protocol

- **Split by engine:** 80 training / 20 validation engines, separated *before* sliding-window extraction to prevent leakage.
- **Test:** 100 right-censored engines. RUL is evaluated at the last observed cycle and on full trajectory windows; failure classification and calibration use a horizon $H = 30$.
- **Target:** piecewise-linear RUL, capped at 125 cycles.

Reproduce metrics and figures with:

```bash
python scripts/benchmark_cmapss.py
```

---

## Critical analysis

### 1. The degradation module is saturated

Each window restarts from $h_{\text{init}}$, and the cumulated decrements almost always exceed it, so $h_t$ is clipped to 0. Consequences:

- the fusion head receives a nearly constant input, carrying almost no information;
- the derivative of `clip` vanishes in the saturated region, so $\alpha$ and $\beta$ receive little or no gradient;
- the RMSE gap may come from initialization or training variance.

**Tests needed:** (i) several seeds, reporting mean ± standard deviation; (ii) a control model where $h_t$ is replaced by 0; (iii) rescaling the load $\ell_t$ and constraining $\alpha, \beta > 0$.

### 2. Window reset versus lifecycle state

Restarting at each window discards the wear accumulated before it. A state-space twin would propagate $h_t$ over the whole asset life and update it with new measurements (Kalman or particle filtering).

### 3. Asymmetric risk

Overestimating RUL near failure is more dangerous than underestimating it, while MSE treats both equally. With $d_i = \widehat{\text{RUL}}_i - \text{RUL}_i$, the NASA score penalizes this asymmetry:

$$S = \sum_i s_i, \qquad s_i = \begin{cases} e^{-d_i/13} - 1 & \text{if } d_i < 0 ~~ \text{and} ~~ e^{d_i/10} - 1 & \text{if } d_i \ge 0 \end{cases}$$

It should be reported alongside RMSE.

### 4. Uncertainty

Point estimates do not quantify sensor noise (aleatoric) or unfamiliar operating regimes (epistemic). Quantile regression, deep ensembles and hazard modeling are natural next steps.

---

## Model

Inputs are sensor measurements $\mathbf{x}_t \in \mathbb{R}^{d_s}$ and an operating signal $u_t \in \mathbb{R}$.

**Features** (`src/feature_engineering.py`): normalization, then statistical channel augmentation.

$$\tilde{\mathbf{x}}_{1:T} = \Phi_{\text{stat}}\big(\mathcal{N}(\mathbf{x}_{1:T})\big) \in \mathbb{R}^{T \times F}$$

**Encoder** (`src/models/sensors_encoder.py`): an LSTM or Transformer maps $\tilde{\mathbf{x}}_{1:T}$ to representations $\mathbf{z}_{1:T} \in \mathbb{R}^{T \times H}$.

**Degradation module** (`src/physics.py`): with load $\ell_t = \lVert \mathbf{x}_t \rVert_2$, $\Delta t = 1$ and learnable $\alpha, \beta$,

$$h_{t+1} = \mathrm{clip}\big(h_t - (\alpha\,\ell_t + \beta\,u_t)\,\Delta t,\; 0,\; 1\big), \qquad h_0 = h_{\text{init}}$$

This is a heuristic prior, not a law derived from turbofan physics.

**Fusion head** (`src/models/twin_core.py`): an MLP on the concatenation of $\mathbf{z}_T$ and the health estimate outputs $\widehat{\text{RUL}}$ and a failure logit $\hat{z}$, with $\hat{p} = \sigma(\hat{z})$.

**Loss** (`src/losses.py`):

$$\mathcal{L} = w_{\text{rul}}\,\mathrm{MSE}(\widehat{\text{RUL}}, y_{\text{RUL}}) + w_{\text{fail}}\,\mathrm{BCE}(\hat{z}, y_{\text{fail}})$$

---

## Repository structure

```text
IoT-digital-twin-pdm/
├── config.yaml              # Data, model, physics, training settings
├── requirements.txt
├── data/{raw,processed}/
├── docs/figures/            # Benchmark figures
├── scripts/
│   └── benchmark_cmapss.py  # Ablation study on C-MAPSS
├── src/
│   ├── data_loader.py       # Synthetic generator, windows, DataLoaders
│   ├── feature_engineering.py
│   ├── physics.py           # Degradation module
│   ├── losses.py            # Multitask loss and metrics
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py         # TwinPredictor
│   └── models/              # Encoders, fusion head, DigitalTwin
└── tests/                   # Shape and training-step checks
```

## Installation and usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Edit `config.yaml` (encoder type, window and step sizes, physics parameters, optimizer, device), then:

```bash
python -m src.train      # saves runs/checkpoints/best.pt and runs/plots/health_example.png
python -m src.evaluate   # evaluates best.pt on the test split
```

Single-window inference (example with 12 sensors + 1 environmental channel, before feature expansion):

```python
import numpy as np
from src.inference import TwinPredictor

predictor = TwinPredictor("./config.yaml")
x = np.random.randn(256, 13).astype(np.float32)  # dummy input

result = predictor.predict(x)
print("Predicted RUL:", result["rul"])
print("Failure probability:", result["failure_probability"])
print("Health sequence shape:", result["health_sequence"].shape)
```

## Limitations and roadmap

**Current limitations**

- The synthetic generator assigns a fallback horizon to trajectories that never fail, instead of modeling right-censoring.
- $\alpha$ and $\beta$ are unconstrained, so their physical meaning is not guaranteed.
- MSE and BCE live on different scales, so loss weights need tuning.
- Only `FD001` (single operating condition, single fault mode) is evaluated.

**Next steps**

- Multi-seed ablation with the control model, NASA score, Brier Skill Score and ECE.
- Post-hoc recalibration (temperature or isotonic), fitted on validation engines only.
- Stochastic degradation (Wiener or Gamma process) with Bayesian filtering.
- Survival formulation linking RUL and failure probability consistently.
- Evaluation on `FD002`–`FD004`.
