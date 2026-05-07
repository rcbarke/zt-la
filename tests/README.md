# `tests/`

Pytest test suite. ~17 kLOC across unit and integration tests, plus an SRK harness suite gated on hardware. The full suite is the regression surface that `scripts/infra/validate_v1.sh` step 2 runs before any v1 wall-clock burns.

```
tests/
├── conftest.py          # Pytest root; testpaths wired in pyproject.toml
├── unit/                # 21 modules, ~9.4 kLOC (per-module behavior)
├── integration/         # 10 modules, ~6.4 kLOC (cross-module + offline runner end-to-end)
└── srk/                 # SRK-specific harness tests (gated on hardware)
```

Run everything:
```bash
pytest -q
```

Run just the integration suite (slower, but covers the offline runner + paired-experiment + check_dataset):
```bash
pytest -q tests/integration/
```

Run just the unit suite (fast, ~40 s on i9-14900K):
```bash
pytest -q tests/unit/
```

Run the SRK suite (requires `third_party/sionna-rk` populated and the SRK reference passthrough CIR available):
```bash
pytest -q tests/srk/
```
