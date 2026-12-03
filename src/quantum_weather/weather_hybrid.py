import argparse
import time
from pathlib import Path

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.gradients import SPSAEstimatorGradient
from qiskit_machine_learning.neural_networks import EstimatorQNN
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from quantum_weather.fmi_data import fetch_helsinki_kumpula_hourly


def generate_synthetic_weather(n_steps: int = 320, seq_len: int = 8):
    """Create seasonal + diurnal synthetic weather sequences."""
    t = np.linspace(0, 16 * np.pi, n_steps)
    rng = np.random.default_rng(42)

    temp = 10.0 + 12.0 * np.sin(t) + rng.normal(0, 0.8, n_steps)
    pressure = 1013.0 - 8.0 * np.cos(t) + rng.normal(0, 1.2, n_steps)
    humidity = 70.0 - 15.0 * np.sin(t) + rng.normal(0, 2.0, n_steps)
    wind = 4.0 + 2.5 * np.abs(np.cos(0.5 * t)) + rng.normal(0, 0.5, n_steps)

    features = np.stack([temp, pressure, humidity, wind], axis=1).astype(np.float32)
    mean, std = features.mean(axis=0), features.std(axis=0)
    norm_features = (features - mean) / std

    xs, ys = [], []
    for i in range(len(norm_features) - seq_len):
        xs.append(norm_features[i : i + seq_len])
        ys.append(norm_features[i + seq_len, 0])

    stats = {"temp_mean": float(mean[0]), "temp_std": float(std[0])}
    return torch.tensor(np.array(xs)), torch.tensor(np.array(ys)).unsqueeze(1), stats


def build_quantum_layer(n_qubits: int = 4) -> TorchConnector:
    """Build a 4-qubit Qiskit EstimatorQNN using fast SPSA gradients (2 evals/step)."""
    feature_map = zz_feature_map(feature_dimension=n_qubits, reps=1)
    ansatz = real_amplitudes(num_qubits=n_qubits, reps=1)

    qc = QuantumCircuit(n_qubits)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)

    # Measure <Z_i> on each qubit independently -> 4D output
    observables = [
        SparsePauliOp("I" * i + "Z" + "I" * (n_qubits - 1 - i)) for i in range(n_qubits)
    ]

    estimator = StatevectorEstimator()
    # SPSA uses 2 circuit evaluations per sample instead of 2 * (4 + 8) = 24
    gradient = SPSAEstimatorGradient(estimator=estimator, epsilon=0.05)

    qnn = EstimatorQNN(
        circuit=qc,
        estimator=estimator,
        observables=observables,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        gradient=gradient,
        input_gradients=True,
    )
    return TorchConnector(qnn)


class HybridWeatherForecaster(nn.Module):
    """Residual LSTM + 4-qubit VQC predicting hourly temperature change (delta-T)."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 16, n_qubits: int = 4):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.to_angles = nn.Sequential(nn.Linear(hidden_dim, n_qubits), nn.Tanh())
        self.quantum = build_quantum_layer(n_qubits=n_qubits)
        self.head = nn.Linear(n_qubits, 1)
        # Initialize head near zero so training starts cleanly from persistence (delta=0)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_temp = x[:, -1, 0:1]
        lstm_out, _ = self.lstm(x)
        angles = self.to_angles(lstm_out[:, -1, :]) * torch.pi
        q_features = self.quantum(angles)
        delta_temp = self.head(q_features)
        return last_temp + delta_temp


class ClassicalWeatherForecaster(nn.Module):
    """Parameter-matched classical residual baseline predicting delta-T."""

    def __init__(
        self, input_dim: int = 4, hidden_dim: int = 16, bottleneck_dim: int = 4
    ):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim), nn.Tanh()
        )
        self.mlp = nn.Sequential(
            nn.Linear(bottleneck_dim, 2),
            nn.Tanh(),
            nn.Linear(2, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last_temp = x[:, -1, 0:1]
        lstm_out, _ = self.lstm(x)
        z = self.bottleneck(lstm_out[:, -1, :])
        return last_temp + self.mlp(z)


def run_benchmark(source: str = "fmi", days: int = 14, epochs: int = 15) -> None:
    torch.manual_seed(42)
    if source == "fmi":
        print(
            f"Fetching last {days} days of hourly data from Helsinki Kumpula...",
            flush=True,
        )
        x_data, y_data, stats = fetch_helsinki_kumpula_hourly(days=days, seq_len=8)
    else:
        x_data, y_data, stats = generate_synthetic_weather(n_steps=320, seq_len=8)

    split = int(0.8 * len(x_data))
    x_train, y_train = x_data[:split], y_data[:split]
    x_val, y_val = x_data[split:], y_data[split:]

    loss_fn = nn.MSELoss()

    # 1. Persistence Baseline: T_{t+1} = T_t
    with torch.no_grad():
        persist_mse = loss_fn(x_val[:, -1, 0:1], y_val).item()
        persist_rmse = (persist_mse**0.5) * stats["temp_std"]
    print(
        f"Persistence (T_t)  | Params:    0 | Val RMSE: {persist_rmse:.2f} °C "
        f"| Time: 0.00s",
        flush=True,
    )

    models = {
        "Classical LSTM+MLP": ClassicalWeatherForecaster(),
        "Hybrid QLSTM+VQC  ": HybridWeatherForecaster(),
    }

    Path("models").mkdir(exist_ok=True)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=32, shuffle=True
    )

    for name, model in models.items():
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003, weight_decay=1e-3)
        print(f"Training {name.strip()}...", flush=True)
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            for bx, by in train_loader:
                optimizer.zero_grad()
                loss = loss_fn(model(bx), by)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(bx)

            if epoch % 5 == 0 or epoch == 1:
                avg_train_rmse = ((epoch_loss / len(x_train)) ** 0.5) * stats[
                    "temp_std"
                ]
                print(
                    f"  [{name.strip()}] Epoch {epoch:02d}/{epochs} "
                    f"| Train RMSE: {avg_train_rmse:.2f} °C "
                    f"| Elapsed: {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        model.eval()
        with torch.no_grad():
            val_preds = model(x_val)
            val_mse = loss_fn(val_preds, y_val).item()
            rmse_celsius = (val_mse**0.5) * stats["temp_std"]

        elapsed = time.perf_counter() - t0
        print(
            f"{name} | Params: {n_params:4d} | Val RMSE: {rmse_celsius:.2f} °C "
            f"| Time: {elapsed:.2f}s",
            flush=True,
        )

        safe_name = name.strip().lower().replace(" ", "_").replace("+", "_")
        torch.save(
            {"model_state_dict": model.state_dict(), "stats": stats},
            f"models/{safe_name}.pt",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["fmi", "synthetic"], default="fmi")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    run_benchmark(source=args.source, days=args.days, epochs=args.epochs)
