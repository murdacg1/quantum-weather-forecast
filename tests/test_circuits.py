import torch

from quantum_weather.weather_hybrid import HybridWeatherForecaster


def test_hybrid_forward_and_backward():
    model = HybridWeatherForecaster(input_dim=4, hidden_dim=8, n_qubits=4)
    sample_batch = torch.randn(3, 5, 4)  # (batch=3, seq_len=5, features=4)
    output = model(sample_batch)

    assert output.shape == (3, 1)

    loss = output.sum()
    loss.backward()

    # Verify gradients flow through the Qiskit TorchConnector back to the LSTM
    assert model.lstm.weight_ih_l0.grad is not None
