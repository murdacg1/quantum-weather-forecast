i# Quantum Weather Forecast

Hybrid quantum-classical weather forecasting experiments built with **Qiskit 2.x**, **PyTorch**, and **Finnish Meteorological Institute (FMI)** open observations.

This repository benchmarks a **4-qubit Residual Hybrid Quantum-Classical LSTM (`HybridWeatherForecaster`)** against both a **Persistence baseline** and an **exact parameter-matched Classical baseline (`ClassicalWeatherForecaster`, 1,489 params each)** on live hourly meteorological observations from Helsinki.

---

## Architecture & Modeling Design

Rather than predicting raw temperatures from scratch—which struggles when multi-day synoptic fronts shift validation temperatures outside the training range—both neural models use a **residual temperature-delta formulation** (\(\hat{T}_{t+1} = T_t + \Delta\hat{T}\)):

```text
Input Weather Window: (Batch, 8 hours, 4 variables: Temp, Pressure, Humidity, Wind)
       │
       ├───────────────────────────────────────────────────────────┐ (Residual Skip: T_t)
       ▼                                                           │
1. Classical LSTM Encoder: nn.LSTM(4 → 16)                         │
   Compresses the 8-hour sequence into a 16D latent summary        │
       │                                                           │
       ▼                                                           │
2. Angle Bottleneck: Linear(16 → 4) + Tanh() × π                   │
   Maps latent features into bounded rotation angles ∈ [-π, π]^4   │
       │                                                           │
       ▼                                                           │
3. 4-Qubit Quantum Layer (Qiskit EstimatorQNN + SPSA Gradient)     │
   • Feature Map: zz_feature_map(4 qubits, reps=1)                 │
   • Ansatz:      real_amplitudes(4 qubits, reps=1, 8 params)      │
   • Observables: Local Pauli-Z per qubit (<ZIII>, <IZII>, ...)    │
       │  (4D expectation vector ∈ [-1, 1]^4)                      │
       ▼                                                           │
4. Residual Readout Head: nn.Linear(4 → 1) (zero-initialized)      │
   Predicts hourly temperature shift ΔT                            │
       │                                                           │
       └───────────────────────────► (+) ◄─────────────────────────┘
                                      │
                                      ▼
                     Next-Hour Temperature Forecast (T_{t+1})
```

### Key Design Choices

* **Zero-Initialized Residual Head:** Initializing the final linear layer weights and biases to zero ensures both models start at **Persistence accuracy** (ΔT̂ = 0) at Epoch 0 and use gradient descent strictly to learn non-linear meteorological corrections.
* **4-Observable Pauli-Z Readout:** Measuring each qubit independently (`ZIII`, `IZII`, `IIZI`, `IIIZ`) extracts a full 4-dimensional quantum feature vector rather than compressing the entangled state into a single global parity scalar (\(\langle Z^{\otimes 4} \rangle\)).
* **SPSA Quantum Gradients (`SPSAEstimatorGradient`):** Approximates all 12 input + weight gradients using only **2 circuit evaluations per sample** instead of 24 under exact parameter-shift rules.

---

## Empirical Results: v1 vs. v2 Benchmark

All experiments were executed locally on a **2021 ThinkPad X1 (11th Gen Intel Core i7-1165G7, 4 physical cores, CPU-only PyTorch, Ubuntu WSL2)** using 14 days of live hourly observations from **Helsinki Kumpula (`FMISID 101004`)** (`--days 14 --epochs 15`, 80/20 chronological train/validation split).

| Model | Version & Formulation | Params | Val RMSE (°C) | CPU Wall Time |
| :--- | :--- | :---: | :---: | :---: |
| **Persistence (\(\hat{T}_{t+1} = T_t\))** | Trivial baseline (copy last hour) | 0 | **0.23 °C** | 0.00s |
| **Classical LSTM+MLP** | v1: Direct temperature prediction | 1,495 | 2.98 °C | 0.07s |
| **Hybrid QLSTM+VQC** | v1: Direct temp, 1 global observable, param-shift | 1,490 | 5.34 °C | 240.59s |
| **Classical LSTM+MLP** | v2: Residual Δ T, `Adam(lr=0.003, wd=1e-3)` | **1,489** | **0.23 °C** | **0.19s** |
| **Hybrid QLSTM+VQC** | v2: Residual Δ T, 4 Pauli-Z observables, SPSA | **1,489** | **0.24 °C** | **55.52s** |

### Summary of Key Learnings

1. **Formulation Matters More Than Circuit Depth:** Switching from direct temperature prediction to **zero-initialized residual delta learning** (\(\hat{T}_{t+1} = T_t + \Delta\hat{T}\)) cut Hybrid validation error by **95.5%** (`5.34 °C` → `0.24 °C`), immediately overcoming non-stationary multi-day weather fronts in Helsinki.
2. **Avoid Single-Observable Bottlenecks:** Measuring a single global parity observable (\(\langle Z^{\otimes 4} \rangle\)) starved the readout layer of spatial information. Extracting 4 local Pauli-Z expectations (`ZIII`, `IZII`, `IIZI`, `IIIZ`) restored full 4D expressivity while keeping the exact same **1,489-parameter budget** as the classical baseline.
3. **SPSA Gradients Cut Simulation Time by ~77%:** Replacing 24-evaluation parameter-shift differentiation with 2-evaluation `SPSAEstimatorGradient` reduced 15-epoch CPU training time from **4 minutes (`240.59s`) down to `55.52s`** (~3.7s/epoch) with clean convergence (`Train RMSE: 0.39 °C → 0.38 °C`).
4. **Classical vs. Quantum Parity on Short Horizons:** For 1-hour-ahead temperature forecasting on a 14-day window, persistence (`0.23 °C`) is already near the irreducible sensor/turbulence noise floor. Both the Classical (`0.23 °C`) and Hybrid Quantum (`0.24 °C`) models match this baseline accurately, though classical execution remains ~290× faster on CPU simulators for 4-qubit circuits.

---

## Project Structure

```text
quantum-weather-forecast/
├── .github/workflows/ci.yml        # GitHub Actions CI (Ruff lint/format + Pytest)
├── models/                         # Saved PyTorch checkpoints (.pt, git-ignored)
├── src/quantum_weather/
│   ├── __init__.py
│   ├── fmi_data.py                 # Live hourly FMI Helsinki Kumpula (FMISID 101004) loader
│   └── weather_hybrid.py           # Persistence vs. Classical vs. Hybrid QLSTM+VQC benchmark
├── tests/
│   └── test_circuits.py            # Offline unit tests for tensor shapes & quantum gradients
├── Makefile                        # Shortcuts pre-configured with OMP_NUM_THREADS=4
├── pyproject.toml                  # uv dependencies (CPU-only PyTorch), Ruff, and Pytest config
└── README.md
```

---

## Setup & Installation

This project uses **[uv](https://astral.sh)** and routes PyTorch to the lightweight **CPU-only index** so it installs cleanly on standard laptops without CUDA overhead.

```bash
# 1. Install dependencies and create .venv
make sync

# 2. (Optional) Enable Ruff pre-commit hooks
uv run pre-commit install
```

---

## Usage

All `Makefile` targets export `OMP_NUM_THREADS=4` to prevent hyperthreading contention on 4-core CPUs during small-qubit statevector simulations.

### 1. Run the Live Helsinki Kumpula Benchmark
Fetches the last 14 days of hourly observations from **Helsinki Kumpula (`FMISID 101004`)**, evaluates Persistence, Classical, and Hybrid Quantum models, and saves trained checkpoints to `models/*.pt`:

```bash
make benchmark
```

Run with custom time windows, epochs, or offline synthetic data:

```bash
uv run python -u -m quantum_weather.weather_hybrid --source fmi --days 21 --epochs 20
make weather
```

### 2. Linting, Formatting & Tests

```bash
make format   # Auto-format and fix lint issues with Ruff
make lint     # Check formatting and lint rules
make test     # Run offline unit tests with Pytest
```

---

## Data Source

* **Observations:** [Finnish Meteorological Institute (FMI) Open Data](https://ilmatieteenlaitos.fi) (`fmi::observations::weather::multipointcoverage`), Station: **Helsinki Kumpula (`FMISID 101004`)**, parameters: `t2m` (air temperature), `p_sea` (sea-level pressure), `rh` (relative humidity), `ws_10min` (wind speed).

---

## References & Further Reading

### Hybrid Quantum Neural Networks & Time Series
* **Chen, S. Y.-C., Yoo, S., & Fang, Y.-L. L. (2022).** *Quantum Long Short-Term Memory.* ICASSP 2022. [arXiv:2009.01783](https://arxiv.org/abs/2009.01783)
* **Mari, A., Bromley, T. R., Izaac, J., Schuld, M., & Killoran, N. (2020).** *Transfer learning in hybrid classical-quantum neural networks.* Quantum, 4, 340. [Quantum Journal](https://quantum-journal.org/papers/q-2020-10-09-340/) · [arXiv:1912.08278](https://arxiv.org/abs/1912.08278)
* **Schuld, M., Sweke, R., & Meyer, J. J. (2021).** *Effect of data encoding on the expressive power of variational quantum-machine-learning models.* Physical Review A, 103(3), 032430. [arXiv:2008.08605](https://arxiv.org/abs/2008.08605)

### Training Landscapes & Optimization
* **McClean, J. R., Boixo, S., Smelyanskiy, V. N., Babbush, R., & Neven, H. (2018).** *Barren plateaus in quantum neural network training landscapes.* Nature Communications, 9, 4812. [PubMed Central](https://pmc.ncbi.nlm.nih.gov/articles/PMC6240101/) · [arXiv:1803.11173](https://arxiv.org/abs/1803.11173)

### Quantum & Quantum-Inspired Weather and Fluid Modeling
* **Tennie, F., & Palmer, T. N. (2023).** *Quantum Computers for Weather and Climate Prediction: The Good, the Bad, and the Noisy.* Bulletin of the American Meteorological Society, 104(2), E488–E500. [AMS Journals](https://journals.ametsoc.org/view/journals/bams/104/2/BAMS-D-22-0031.1.xml) · [arXiv:2210.17460](https://arxiv.org/abs/2210.17460)
