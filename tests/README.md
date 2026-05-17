# `tests/`

Pytest test suite. ~41 kLOC across unit and integration tests, plus an SRK harness suite gated on hardware. The full suite is the regression surface that `scripts/infra/validate_v1.sh` runs before any v1 wall-clock burns; the Phase-4 close pass reports **1534 passed, 2 skipped, 3 xfailed**.

```
tests/
├── conftest.py          # Pytest root; testpaths wired in pyproject.toml
├── unit/                # 43 modules, ~19.5 kLOC (per-module behavior)
├── integration/         # 28 modules, ~20.8 kLOC (cross-module + offline runner end-to-end + acceptance gates)
└── srk/                 # SRK-specific harness tests (gated on hardware)
```

The unit suite covers determinism under fixed seed, bounds discipline, identity compositions, and field-split correctness. The integration suite covers the offline runner end-to-end, paired-experiment alignment, `check_dataset.py` acceptance-gate reproduction (byte-for-byte where applicable), CI pinning on deterministic fixtures, and SHA-256 round-trip checks. Phase 4 added the `src/attacks/impact/` emitter tests, the four-stage-scheduler tests, the flat-cell-attestation tests, and the Phase-4 acceptance-gate tests (the Sprint 9.2 G7 gate and the Phase-D paper-artifact gates).

A handful of nodes in `tests/unit/test_sprint_9_1_bug_surface.py` are intentionally `xfail`: they record the v1.1 bug surface that Sprint 9.2 closed (the `compute_per_layer_sinr_db` helper and the `link_adaptation.precoder` / `link_adaptation.codebook` modules now exist). The post-fix archive lives in `tests/integration/test_v11_byte_equality_under_ignore_report.py`.

Run everything:
```bash
pytest -q
```

Run just the integration suite (slower; covers the offline runner + paired-experiment + check_dataset + Phase-4 gates):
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
