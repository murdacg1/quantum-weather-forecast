# Quantum Weather Forecast

Hybrid quantum-classical weather forecasting experiments built with **Qiskit 2.x**, **PyTorch**, and **Finnish Meteorological Institute (FMI)** open observations.

This repository compares a **4-qubit Hybrid Quantum-Classical LSTM (`HybridWeatherForecaster`)** against a **parameter-matched classical baseline (`ClassicalWeatherForecaster`)** on hourly meteorological time series.

---

## Architecture Overview

1. **Sequential Encoder (`nn.LSTM`):** Compresses an 8-hour sliding window of 4 weather variables (*air temperature, sea-level pressure, relative humidity, and wind speed*) into a hidden state vector.
2. **Angle Bottleneck (`Linear` + `Tanh`):** Maps the classical latent representation into rotation angles \(\in [-\pi, \pi]^4\).
3. **Quantum Variational Layer (`EstimatorQNN` + `TorchConnector`):** Encodes the 4 features via a `zz_feature_map` (`reps=1`) and processes them through a parameterized `real_amplitudes` ansatz (`reps=2`) simulated with `StatevectorEstimator`.
4. **Forecast Head (`nn.Linear`):** Maps the quantum expectation value to a next-hour temperature prediction, trained end-to-end with PyTorch backpropagation (`Adam` + `MSELoss`).

---

## Project Structure

```text
quantum-weather-forecast/
├── .github/workflows/ci.yml        # GitHub Actions CI (Ruff lint/format + Pytest)
├── src/quantum_weather/
│   ├── __init__.py
│   ├── fmi_data.py                 # Live hourly FMI Helsinki Kumpula (FMISID 101004) loader
│   └── weather_hybrid.py           # Hybrid QLSTM+VQC vs. Classical LSTM+MLP benchmark
├── tests/
│   └── test_circuits.py            # Offline unit tests for tensor shapes & quantum gradients
├── Makefile                        # Shortcuts pre-configured with OMP_NUM_THREADS=4
├── pyproject.toml                  # uv dependencies (CPU-only PyTorch), Ruff, and Pytest config
└── README.md
```

---

## Setup & Installation

This project uses **[uv](https://astral.sh)** and routes PyTorch to the lightweight **CPU-only index** so it runs cleanly on standard laptops without CUDA overhead.

```bash
# 1. Install dependencies and create .venv
make sync

# 2. (Optional) Enable Ruff pre-commit hooks
uv run pre-commit install
```

---

## Usage

All `Makefile` targets set `OMP_NUM_THREADS=4` to avoid hyperthreading overhead on 4-core CPUs during small-qubit statevector simulations.

### 1. Run the Live Helsinki Kumpula Benchmark
Fetches the last 14 days of hourly observations from **Helsinki Kumpula (`FMISID 101004`)** via `fmiopendata` and compares validation RMSE (°C) and training time between the classical baseline and hybrid quantum model:

```bash
make benchmark
```

To run with custom parameters or offline synthetic data:

```bash
uv run python -m quantum_weather.weather_hybrid --source fmi --days 21 --epochs 20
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

* **Observations:** [Finnish Meteorological Institute (FMI) Open Data](https://ilmatieteenlaitos.fi) (`fmi::observations::weather::multipointcoverage`), Station: **Helsinki Kumpula (`FMISID 101004`)**, parameters: `t2m`, `p_sea`, `rh`, `ws_10min`.
