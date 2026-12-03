import argparse
import time

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from torch import nn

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
    """Build a 4-qubit Qiskit EstimatorQNN wrapped as a PyTorch module."""
    feature_map = zz_feature_map(feature_dimension=n_qubits, reps=1)
    ansatz = real_amplitudes(num_qubits=n_qubits, reps=2)

    qc = QuantumCircuit(n_qubits)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)

    estimator = StatevectorEstimator()
    qnn = EstimatorQNN(
        circuit=qc,
        estimator=estimator,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,
    )
    return TorchConnector(qnn)


class HybridWeatherForecaster(nn.Module):
    """Classical LSTM encoder -> 4-qubit quantum variational layer -> scalar forecast."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 16, n_qubits: int = 4):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.to_angles = nn.Sequential(nn.Linear(hidden_dim, n_qubits), nn.Tanh())
        self.quantum = build_quantum_layer(n_qubits=n_qubits)
        self.head = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        angles = self.to_angles(lstm_out[:, -1, :]) * torch.pi
        q_out = self.quantum(angles)
        return self.head(q_out)


class ClassicalWeatherForecaster(nn.Module):
    """Parameter-matched classical baseline replacing the quantum circuit with an MLP."""

    def __init__(
        self, input_dim: int = 4, hidden_dim: int = 16, bottleneck_dim: int = 4
    ):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim), nn.Tanh()
        )
        self.mlp = nn.Sequential(
            nn.Linear(bottleneck_dim, 3), nn.Tanh(), nn.Linear(3, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        z = self.bottleneck(lstm_out[:, -1, :])
        return self.mlp(z)


def run_benchmark(source: str = "fmi", days: int = 14, epochs: int = 15) -> None:
    torch.manual_seed(42)
    if source == "fmi":
        print(f"Fetching last {days} days of hourly data from Helsinki Kumpula...")
        x_data, y_data, stats = fetch_helsinki_kumpula_hourly(days=days, seq_len=8)
    else:
        x_data, y_data, stats = generate_synthetic_weather(n_steps=320, seq_len=8)

    split = int(0.8 * len(x_data))
    x_train, y_train = x_data[:split], y_data[:split]
    x_val, y_val = x_data[split:], y_data[split:]

    models = {
        "Classical LSTM+MLP": ClassicalWeatherForecaster(),
        "Hybrid QLSTM+VQC  ": HybridWeatherForecaster(),
    }

    for name, model in models.items():
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        loss_fn = nn.MSELoss()
        t0 = time.perf_counter()

        for _ in range(epochs):
            model.train()
            optimizer.zero_grad()
            loss = loss_fn(model(x_train), y_train)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(x_val)
            val_mse = loss_fn(val_preds, y_val).item()
            # Convert normalized RMSE back to degrees Celsius
            rmse_celsius = (val_mse**0.5) * stats["temp_std"]

        elapsed = time.perf_counter() - t0
        print(
            f"{name} | Params: {n_params:4d} | Val RMSE: {rmse_celsius:.2f} °C "
            f"| Time: {elapsed:.2f}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["fmi", "synthetic"], default="fmi")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    run_benchmark(source=args.source, days=args.days, epochs=args.epochs)
