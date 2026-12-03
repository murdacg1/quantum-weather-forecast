import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.primitives import StatevectorEstimator
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from torch import nn


def generate_synthetic_weather(n_steps: int = 400, seq_len: int = 8):
    """Create realistic seasonal + diurnal weather sequences (Temp, Pressure, Humidity, Wind)."""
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
        ys.append(norm_features[i + seq_len, 0])  # Predict next-step normalized Temp

    return torch.tensor(np.array(xs)), torch.tensor(np.array(ys)).unsqueeze(1)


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
        # Map hidden state into [-pi, pi] rotation angles
        self.to_angles = nn.Sequential(nn.Linear(hidden_dim, n_qubits), nn.Tanh())
        self.quantum = build_quantum_layer(n_qubits=n_qubits)
        self.head = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        angles = self.to_angles(lstm_out[:, -1, :]) * torch.pi
        q_out = self.quantum(angles)
        return self.head(q_out)


def train() -> None:
    torch.manual_seed(42)
    x_data, y_data = generate_synthetic_weather(n_steps=320, seq_len=8)
    split = int(0.8 * len(x_data))
    x_train, y_train = x_data[:split], y_data[:split]
    x_val, y_val = x_data[split:], y_data[split:]

    model = HybridWeatherForecaster(input_dim=4, hidden_dim=16, n_qubits=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    loss_fn = nn.MSELoss()

    for epoch in range(1, 16):
        model.train()
        optimizer.zero_grad()
        preds = model(x_train)
        loss = loss_fn(preds, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(x_val), y_val).item()

        print(
            f"Epoch {epoch:02d} | Train MSE: {loss.item():.4f} | Val MSE: {val_loss:.4f}"
        )


if __name__ == "__main__":
    train()
