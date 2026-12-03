export OMP_NUM_THREADS := 4
export MKL_NUM_THREADS := 4

.PHONY: sync lint format test weather h2

sync:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest

weather:
	uv run python -u -m quantum_weather.weather_hybrid

benchmark:
	uv run python -u -m quantum_weather.weather_hybrid --source fmi --days 14 --epochs 15

