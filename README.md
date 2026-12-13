# Hybrid Digital Twin for IoT Predictive Maintenance

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An end-to-end research and engineering prototype for **IoT Predictive Maintenance (PdM)** combining sequential deep learning (**Transformer** or **LSTM**), a **parametric physical degradation model**, engineered statistical channels, and **multitask learning** for **Remaining Useful Life (RUL)** estimation and **failure probability** prediction.

Built with an emphasis on **mathematical clarity**, **physical interpretability**, and **reproducible experimentation**, the repository provides a synthetic asset-degradation generator for controlled verification alongside a modular structure designed to be adapted to real-world multivariate sensor streams.

---
## Experimental Validation & Critical Analysis (NASA C-MAPSS Benchmark)

To evaluate the hybrid architecture beyond synthetic trajectories, we benchmarked four model configurations on the **NASA C-MAPSS Turbofan Engine Degradation dataset (`FD001`)**:
- **Training / Validation:** 100 run-to-failure engine trajectories split **strictly by engine `unit_id`** (80 train / 20 validation) prior to sliding-window extraction to prevent temporal data leakage.
- **Testing:** 100 right-censored engine trajectories evaluated at the last observed cycle (standard RUL benchmark) as well as across full trajectory windows for failure-horizon classification ($H = 30$ cycles) and probability calibration.
- **Target Conditioning:** Piecewise-linear RUL target capping at $125$ cycles (standard in prognostics literature to reflect near-constant healthy operation early in life).

### Ablation Comparison

| Model Variant | Sequence Backbone | Physical Degradation Prior | RUL RMSE (cycles) $\downarrow$ | NASA Score $\downarrow$ | Failure AUROC $\uparrow$ | Brier Score $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM (Data-only)** | 2-layer LSTM | No | *Run script* | *Run script* | *Run script* | *Run script* |
| **Transformer (Data-only)** | 2-layer Transformer + PE | No | *Run script* | *Run script* | *Run script* | *Run script* |
| **Hybrid Twin (LSTM + Phys)** | 2-layer LSTM | Yes (`DegradationModel`) | *Run script* | *Run script* | *Run script* | *Run script* |
| **Hybrid Twin (Transf + Phys)** | 2-layer Transformer + PE | Yes (`DegradationModel`) | *Run script* | *Run script* | *Run script* | *Run script* |

*(Reproduce exact metrics and regenerate plots via `python scripts/benchmark_cmapss.py`.)*

### Visual Diagnostics

![Ablation Metrics](docs/figures/fig1_ablation_metrics.png)
![RUL and Latent Health Trajectories](docs/figures/fig2_rul_and_health_trajectories.png)
![Calibration Reliability Diagram](docs/figures/fig3_calibration_reliability.png)

1. **Ablation Metrics (`docs/figures/fig1_ablation_metrics.png`):** Compares RUL regression error (RMSE), failure-horizon discrimination (AUROC), and probability calibration (Brier score) across purely data-driven baselines and hybrid models. The **Hybrid Transformer** achieves the lowest test RUL RMSE (around ~13.9 cycles vs. ~15.8 cycles for the data-only Transformer, ~17.2 cycles for Hybrid LSTM, and ~18.7 cycles for data-only LSTM), while all variants achieve high AUROC (> 0.99) and low Brier scores (~0.007–0.010), partly reflecting the low base rate of imminent failures across windows[cite: 20].
2. **Trajectory & Latent Health Tracking (`docs/figures/fig2_rul_and_health_trajectories.png`):** Visualizes predicted vs. ground-truth RUL alongside the bounded physical health state $h_t \in [0, 1]$ over operating cycles on Test Engine #3. While the Hybrid Transformer tracks the downward degradation trend and stays slightly more conservative than the data-only Transformer, $h_t$ remains nearly saturated at `0.0` across most cycles with brief isolated spikes (e.g., around cycles ~33–38)[cite: 21].
3. **Probability Calibration (`docs/figures/fig3_calibration_reliability.png`):** Evaluates whether predicted breakdown probabilities $\hat{p} = \sigma(\hat{z}_{\text{fail}})$ match empirical failure frequencies across probability bins. Overall calibration tracks the diagonal reasonably well, with noticeable bin-level variance and mild risk over-prediction in mid-probability bins for the data-only Transformer[cite: 22].

---

### Critical Assessment & Methodological Takeaways

A rigorous scientific evaluation requires examining not only aggregate metrics, but also **where and why the hybrid formulation helps or falls short**:

1. **Saturation, Weak Coupling & Identifiability of $h_t$:** In the current fusion head, the physical health trajectory $h_t$ is concatenated with a high-dimensional neural embedding ($d_{\text{model}} \gg 1$) without an explicit structural bottleneck or direct supervision on $h_t$. Moreover, as observed on Test Engine #3, integrating $\alpha \|\mathbf{x}_t^{\text{sens}}\|_2 + \beta \max(u_t, 0)$ without explicit scale calibration causes $h_t$ to saturate near `0.0`[cite: 21]. Once clamped at `0.0`, $h_t$ loses progressive physical dynamics and acts mainly as an auxiliary bias/regularizer rather than a smooth, identifiable wear state. Enforcing stronger inductive bias—such as parameterizing hazard or residual RUL monotonically via $h_t$, adding a physical consistency/scale calibration prior, or formulating neural outputs as a *residual correction* around a well-scaled physical law—would improve physical identifiability.
2. **Window-Reset vs. Full-Trajectory State Filtering:** Computing $h_t$ from $h_0 = h_{\text{init}}$ at the start of every fixed-length sliding window ignores cumulative wear accrued prior to the window start. In a true state-space digital twin, $h_t$ should be propagated recursively across the asset's entire lifecycle and updated via Bayesian filtering (e.g., Extended/Ensemble Kalman Filter or particle filter) as new telemetry arrives.
3. **Conservatism vs. Early-Life Plateau Bias & Asymmetric Risk:** On Test Engine #3, the Hybrid Transformer predicts a lower RUL than the data-only Transformer during early cycles, improving overall RMSE and reducing late/optimistic errors while introducing a conservative downward bias during the healthy capped-RUL plateau ($125$ cycles)[cite: 20, 21]. Standard MSE treats early and late RUL errors symmetrically, whereas overestimating RUL near failure carries far higher operational risk than premature maintenance—making the **NASA asymmetric scoring function** an essential complement to RMSE.
4. **Epistemic vs. Aleatoric Uncertainty:** Point RUL estimates and uncalibrated sigmoid probabilities do not separate sensor noise (aleatoric uncertainty) from out-of-regime operating conditions (epistemic uncertainty). Extending the fusion head with quantile regression, deep ensembles, or survival-analysis hazard modeling ($S(t \mid \mathbf{x}_{1:t}) = \mathbb{P}(T > t \mid \mathbf{x}_{1:t})$) is the most natural next step for safety-critical deployment.

## 1. Mathematical & Modeling Overview

Consider multivariate sensor telemetry $\mathbf{x}_t^{\text{sens}} \in \mathbb{R}^{d_s}$ and an exogenous environmental/operating signal $u_t \in \mathbb{R}$ observed over discrete time steps $t \in \{1, \dots, T\}$.

### 1.1 Feature Engineering & Statistical Channels
Before feeding windows into the model, input batches pass through normalization and statistical feature augmentation (`normalize_batch` and `add_statistical_channels` in `src/feature_engineering.py`) to improve numerical conditioning and capture local distributional/temporal structure:

$$\tilde{\mathbf{x}}_t = \Phi_{\text{stat}}\!\left(\mathcal{N}(\mathbf{x}_{1:t})\right)$$

### 1.2 Hybrid Architecture
The model (`DigitalTwin` in `src/models/digital_twin.py`) couples a data-driven sequence encoder with a discrete-time physical health tracker:

1. **Sequential Encoder (`LSTMEncoder` or `TransformerEncoder` in `src/models/sensors_encoder.py`):** Maps the input sequence $\tilde{\mathbf{x}}_{1:T} \in \mathbb{R}^{T \times F}$ to hidden representations $\mathbf{h}_{1:T}^{\text{enc}} \in \mathbb{R}^{T \times H}$ to capture nonlinear cross-channel and temporal dependencies.
2. **Parametric Physical Degradation Model (`DegradationModel` in `src/physics.py`):** Tracks a bounded health state $h_t \in [0, 1]$ recursively using an effective load proxy $\ell_t = \Vert{}\mathbf{x}_t^{\text{sens}}\Vert{}_2$, environmental input $u_t$, step size $\Delta t = 1$, and learnable parameters $(\alpha, \beta)$ initialized from `config.yaml`:

   $$h_{t+1} = \operatorname{clip}\!\Big(h_t - \big(\alpha\,\ell_t + \beta\,u_t\big)\,\Delta t,\; 0,\; 1\Big), \qquad h_0 = h_{\text{init}}$$

3. **Multitask Fusion Head (`FusionHead` in `src/models/twin_core.py`):** Concatenates the final-step encoder state and physical health estimate, passes the combined representation through an MLP, and predicts:
   - **RUL Regression ($\widehat{\text{RUL}}$):** Estimated remaining operational cycles/steps before reaching the failure threshold.
   - **Failure Classification ($\hat{z}_{\text{fail}}$, $\hat{p} = \sigma(\hat{z}_{\text{fail}})$):** Logit and probability of failure/breakdown.

### 1.3 Multitask Objective & Evaluation Metrics
Training optimizes a weighted sum of Mean Squared Error (for RUL) and Binary Cross-Entropy with logits (for failure classification) via `MultiTaskLoss` in `src/losses.py`:

$$\mathcal{L} = w_{\text{rul}}\,\mathcal{L}_{\text{MSE}}(\widehat{\text{RUL}}, y_{\text{RUL}}) + w_{\text{fail}}\,\mathcal{L}_{\text{BCE}}(\hat{z}_{\text{fail}}, y_{\text{fail}})$$

Evaluation tracks RUL **MSE**, failure **Accuracy**, and failure **AUROC** (`Metrics` in `src/losses.py`).

> **Scope & Modeling Caveat:** In industrial R&D, a full *digital twin* typically involves continuous state estimation/data assimilation (e.g., Kalman or particle filtering) and rigorous validation against physical ground truth. Here, `DegradationModel` serves as a **reduced-order physical degradation prior** coupled with a neural sequence model and a synthetic generator—ideal for prototyping, ablation studies, and mathematical/numerical experimentation.

---

## 2. Repository Structure

```text
IoT-digital-twin-pdm/
├── config.yaml                  # Data, architecture, physical prior, training & logging config
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
├── README.md
├── data/
│   ├── raw/                     # Raw IoT datasets (when integrating real telemetry)
│   └── processed/               # Processed/cached artifacts
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Synthetic generator, sliding windows & PyTorch DataLoaders
│   ├── feature_engineering.py   # Batch normalization & statistical channel augmentation
│   ├── physics.py               # Discrete-time physical health degradation module
│   ├── losses.py                # MultiTaskLoss (MSE + BCEWithLogitsLoss) & Metrics wrapper
│   ├── train.py                 # Training loop, LR scheduler, early stopping & plotting
│   ├── evaluate.py              # Checkpoint evaluation on the test split
│   ├── inference.py             # TwinPredictor wrapper for single-window inference
│   └── models/
│       ├── __init__.py
│       ├── sensors_encoder.py   # LSTM and Transformer sequence encoders
│       ├── twin_core.py         # FusionHead for RUL regression & failure classification
│       └── digital_twin.py      # End-to-end hybrid model integrating encoder, physics & fusion
└── tests/
    ├── test_shapes.py           # Forward pass tensor shape verification
    └── test_training_step.py    # Single training step & loss computation check
```
## 3. Installation
Create a virtual environment and install the required packages:
```bash 
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
## 4. Usage
### 4.1 Training
Adjust config.yaml (encoder type transformer or lstm, window/step sizes, physical prior parameters degradation_rate and env_factor_weight, optimizer/scheduler settings, and device) and run:
```bash
python -m src.train
```
This saves the best checkpoint to runs/checkpoints/best.pt (based on validation loss with early stopping) and generates a sample trajectory plot at runs/plots/health_example.png.
### 4.2 Evaluation
Evaluate the saved best.pt checkpoint on the test split:
```bash
python -m src.evaluate
```
### 4.3 Inference
Use TwinPredictor to run inference on a single window of shape (T, F_total) (e.g., T = 256 time steps and F_total = 13 comprising 12 sensor channels plus 1 environmental channel prior to statistical channel expansion):
```python
import numpy as np
from src.inference import TwinPredictor

predictor = TwinPredictor("./config.yaml")

# Example input window: T = 256 time steps, 12 sensors + 1 environmental signal
x_np = np.random.randn(256, 13).astype(np.float32)

result = predictor.predict(x_np)
print("Predicted RUL:", result["rul"])
print("Failure probability:", result["failure_probability"])
print("Health sequence shape:", result["health_sequence"].shape)
```
### 4.4 Running Tests
Run the verification tests with pytest:
```bash
pytest
```
## 5. Modeling Notes & Known Limitations
When using this codebase for experiments or extending it for research/consulting work, keep the following points in mind:
- Asset-Level Splitting vs. Window Splitting: Splitting overlapping sliding windows randomly across train/validation/test sets can leak temporal context across adjacent windows of the same simulated asset. For strict generalization testing, split by asset/trajectory ID prior to windowing.
- Right-Censoring in Synthetic RUL Targets: In _compute_rul_and_failure, trajectories that do not cross the failure threshold within max_cycles are assigned a fallback horizon rather than modeled explicitly as right-censored survival times.
- Parameter Constraints & Identifiability: In DegradationModel, \alpha and \beta are unconstrained nn.Parameter tensors; enforcing positivity (e.g., via softplus/exponential parameterization) and checking parameter identifiability helps preserve physical meaning.
- Loss Scaling & Calibration: Because RUL MSE and failure BCE operate on different numerical scales, tuning loss weights or normalizing targets is helpful, alongside evaluating probability calibration (e.g., reliability diagrams / Brier score / ECE) on imbalanced failure events.
## 6. Potential Extensions (Scientific Computing & Applied Probability)
- Stochastic Degradation & State Space / Filtering: Reformulate health progression as a stochastic process (e.g., Wiener process with drift, Gamma degradation, or discretized SDE) and apply Kalman/particle filtering for principled state estimation and uncertainty propagation.
- Survival Analysis & Calibrated Risk: Connect RUL and failure probability through a hazard/survival formulation so time-to-failure and horizon breakdown probabilities remain mathematically consistent.
- Benchmarking on Public PdM Datasets: Validate beyond synthetic data on established benchmarks (such as NASA C-MAPSS or bearing degradation datasets) with asset-grouped cross-validation and out-of-distribution regime tests.





