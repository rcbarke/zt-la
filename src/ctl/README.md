# `src/ctl/`

Top-level `ctl` package (the historical acronym is retained as the import name; the project is VIGIL). Carries the canonical project version, the pipeline stage registry, and the controlled import seam for vendored third-party source trees. Tiny by design (~170 lines total) — every other package under `src/` is independently importable through the src-layout, so `ctl` exists for project-wide metadata and the SALAD vendor-tree shim, not as a re-export hub.

| Module | Lines | Status | Purpose |
|---|---|---|---|
| `_version.py` | 13 | ✅ | Single-source-of-truth `__version__`. Read by `pyproject.toml` via `[tool.setuptools.dynamic]` so the wheel and the runtime always agree. |
| `__init__.py` | 52 | ✅ | Re-exports `__version__`. Defines `STAGES` — the canonical tuple of pipeline stage names matching the `scripts/0X_*` numbering and §V of the paper. |
| `_third_party.py` | 108 | ✅ | Controlled import shim for `third_party/salad/`. Exposes `import_salad()`, `salad_root()`, `REPO_ROOT`, `THIRD_PARTY_ROOT`. |

## Why `ctl._third_party`

SALAD is vendored at `third_party/salad/` rather than pip-installed because it is not distributed as a package, and its internal layout uses bare top-level imports (`from algos import SALAD`, `from utils import Sigmoid`). Adding `third_party/salad/` to `sys.path` naively would expose those bare names globally and could shadow unrelated packages on the path.

`ctl._third_party.import_salad()` is the single controlled entry point: it inserts the SALAD source tree onto `sys.path` lazily and idempotently, returns the resolved sub-modules, and surfaces a clear error if the vendor directory is missing (for example, on a fresh clone before `scripts/infra/sync_third_party.sh`). All SALAD use sites — `src/link_adaptation/salad.py`, `src/link_adaptation/bler_curves.py`, the SALAD-specific tests — go through this entry point.

Callers that only need the SALAD BLER CSV (`third_party/salad/data/bler_table_sigmoid_fit.csv`) can use `salad_root()` to get the path without triggering the `sys.path` insertion.

## What `ctl` is not

It is not a re-export hub. The `__init__.py` docstring sketches what convenience re-exports could look like (e.g. `ctl.attacks.OverReportAttack`) — even with every pipeline stage now implemented through the Phase-8 close, the convention remains to import directly from each sub-package: `from attacks import OverReportAttack`, `from link_adaptation import OLLALinkAdapter`, and so on. Notebooks and ad-hoc scripts follow the same convention.

`ctl.STAGES` is the authoritative tuple of pipeline sub-package names — `channel`, `feedback`, `attacks`, `link_adaptation`, `verifier`, `ppo_zt_la`, `metrics`, `harness`, `srk_integration` — matching the `scripts/0X_*` numbering and §V of the paper. `scripts/infra/verify_environment.py` iterates over it to confirm every sub-package imports cleanly. The Phase-4 `validation` package (the G11 claim-coverage gate) is a tooling package rather than a pipeline stage and is imported directly. New pipeline stages must be added to `STAGES` in the order they appear in §V of the paper.

Owners: all core contributors (joint).
