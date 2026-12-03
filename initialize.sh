i# 1. Resolve dependencies, generate uv.lock, and install CPU PyTorch + Qiskit
make sync

# 2. Install git pre-commit hooks for Ruff
uv run pre-commit install

# 3. Verify linting, tests, and run both benchmarks
make lint
make test
make weather

# 4. Commit and push to GitHub (if you have GitHub CLI `gh` installed)
git add .
git commit -m "Initial quantum weather forecasting repo with uv and ruff"
gh repo create quantum-weather-forecast --public --source=. --remote=origin --push
