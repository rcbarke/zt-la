# `tests/`

Pytest test suite, spanning unit and integration tests plus an SRK harness suite gated on hardware. The full suite is the regression surface that `scripts/infra/validate_v1.sh` runs before any v1 wall-clock burns, and the same lint + pytest step fronts every composite closing gate (`close-phase-4`, `close-phase-asr`, `close-defense`). The project ships zero hard failures at every phase close — PASS / XFAIL / SKIP only (the Phase-4 close pass recorded 1534 passed / 2 skipped / 3 xfailed; the Phase 5–8 sprints each shipped their tests alongside their modules and closed green).

```
tests/
├── conftest.py          # Pytest root; testpaths wired in pyproject.toml
├── unit/                # 71 modules (per-module behavior)
├── integration/         # 41 modules (cross-module + offline runner end-to-end + acceptance gates)
└── srk/                 # SRK-specific harness tests (gated on hardware)
```

The unit suite covers determinism under fixed seed, bounds discipline, identity compositions, and field-split correctness. The integration suite covers the offline runner end-to-end, paired-experiment alignment, `check_dataset.py` acceptance-gate reproduction (byte-for-byte where applicable), CI pinning on deterministic fixtures, and SHA-256 round-trip checks. Phase 4 added the `src/attacks/impact/` emitter tests, the four-stage-scheduler tests, the flat-cell-attestation tests, and the Phase-4 acceptance-gate tests. Phases 5–8 added the verifier stack (features / models / ablations / splits / loaders / train / calibrate), the detection metrics and RQ2 gates, the PPO-ZT-LA stack (reward incl. the goodput-non-fabrication proof, env replay, actor-critic, trainer smoke, policy-runtime DEF-G2 invariants, hard guard), the defended-eval and defended-RUE replays, the timing/compute smoke, and the defense artifacts + DEF gates.

Key defense-phase invariants under test: `δ_ZT=0 ⇒` bit-exact nominal host-controller passthrough (`test_policy_runtime.py`, `test_policy_runtime_replay.py`); a lying report can inflate `RUEsched` but never decoded goodput (`test_zt_reward.py`); mechanism vignettes carry detection-side artifacts only — `ScenarioReplay.from_columns` raises `EnvConfigError` naming the missing schema-1.4 replay columns (`test_policy_runtime_replay.py`); and double-write byte-stability on every Phase-8 JSON/SVG/tex emitter. Pure-function synthetic-input tests live in `tests/unit/`; runner / vignette-loader / driver tests live in `tests/integration/`, and the Phase-5/6 suites run on the vignette-preview features without the LFS archive.

A handful of nodes in `tests/unit/test_sprint_9_1_bug_surface.py` are intentionally `xfail`: they record the v1.1 bug surface that Sprint 9.2 closed. The post-fix archive lives in `tests/integration/test_v11_byte_equality_under_ignore_report.py`.

Run everything:
```bash
pytest -q
```

Run just the integration suite (slower; covers the offline runner + paired-experiment + check_dataset + phase gates):
```bash
pytest -q tests/integration/
```

Run just the unit suite (fast on i9-14900K):
```bash
pytest -q tests/unit/
```

Run the SRK suite (requires `third_party/sionna-rk` populated and the SRK reference passthrough CIR available):
```bash
pytest -q tests/srk/
```
