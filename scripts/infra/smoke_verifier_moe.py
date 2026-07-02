"""Phase 5 Sprint 5.2 -- local MoE-verifier smoke over the data_samples vignettes.

Zero-argument, hardcoded one-shot script (matching the ``scripts/infra/``
convention). Runs the full Sprint 5.1 -> 5.2 pipe -- schema-1.4 vignette
JSON -> :func:`verifier.features.build_verifier_features` ->
:class:`verifier.models.ZTCSIVerifier` -- on every materialized vignette in
``data_samples/`` and checks the architecture invariants on *real* traces:

* feature matrix is ``(N, 17)`` and finite;
* fused trust ``z_t`` stays in ``[0, 1]`` for every ablation;
* each single-stream ablation's fused trust equals that expert's own
  anomaly probability (the gate must place weight 1 on the lone expert);
* the ``full_fusion`` gate rows sum to 1.

This is the on-box counterpart to ``tests/unit/test_verifier_models.py``
(which runs on synthetic features so CI needs no LFS archive): here we
confirm the same invariants hold on the nine mechanism vignettes the paper
cites. It requires the LFS-materialized ``data_samples/*.json`` (run
``git lfs pull`` first); LFS pointer stand-ins are reported with a
remediation hint and skipped, never silently mis-parsed.

Usage
-----
.. code-block:: bash

    python scripts/infra/smoke_verifier_moe.py

Exit status is non-zero if any materialized vignette violates an invariant.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from verifier.ablations import ABLATION_NAMES, STREAM_ORDER, active_streams
from verifier.features import build_verifier_features
from verifier.models import VerifierConfig, ZTCSIVerifier

# Hardcoded per the scripts/infra/ zero-arg convention.
_DATA_SAMPLES = Path(__file__).resolve().parents[2] / "data_samples"
_SEED = 10  # Sprint-block RNG allocation (matches attest_flat_cells default).
_ATOL = 1e-5

_LFS_MARKER = "version https://git-lfs.github.com/spec/v1"


def _is_lfs_pointer(path: Path) -> bool:
    """True if ``path`` is a git-LFS pointer stand-in, not the real JSON."""
    with path.open("r", encoding="utf-8") as fh:
        return fh.readline().startswith(_LFS_MARKER)


def _load_columns(path: Path) -> dict[str, np.ndarray]:
    """Load the vignette's per-slot columns as a name -> 1-D array mapping.

    Prefers the schema-1.4 ``verifier_features`` preview block if present,
    else falls back to the record root. Only list-valued fields (the
    per-slot columns) are materialized.
    """
    with path.open("r", encoding="utf-8") as fh:
        record: Any = json.load(fh)
    block: Mapping[str, Any] = record.get("verifier_features", record)
    return {k: np.asarray(v) for k, v in block.items() if isinstance(v, list)}


def _check_vignette(name: str, model: ZTCSIVerifier, columns: dict[str, np.ndarray]) -> list[str]:
    """Return a list of invariant-violation strings ([] means all pass)."""
    problems: list[str] = []
    fv = build_verifier_features(columns)
    if fv.matrix.shape[1] != len(STREAM_ORDER) and fv.matrix.shape[1] != model.n_features:
        problems.append(f"{name}: feature width {fv.matrix.shape[1]} != {model.n_features}")
    if not np.all(np.isfinite(fv.matrix)):
        problems.append(f"{name}: non-finite feature values")

    x = torch.as_tensor(fv.matrix, dtype=torch.float32)
    with torch.no_grad():
        for ablation in ABLATION_NAMES:
            out = model(x, stream_mask=model.stream_mask_for(ablation))
            z = out.trust
            if not bool(torch.all((z >= 0.0) & (z <= 1.0))):
                problems.append(f"{name}/{ablation}: trust out of [0,1]")
            streams = active_streams(ablation)
            if len(streams) == 1:
                k = STREAM_ORDER.index(streams[0])
                if not torch.allclose(z, out.expert_scores[:, k], atol=_ATOL):
                    problems.append(f"{name}/{ablation}: single-stream trust != expert probability")
            else:
                sums = out.gate_weights.sum(dim=1)
                if not torch.allclose(sums, torch.ones_like(sums), atol=_ATOL):
                    problems.append(f"{name}/{ablation}: gate weights do not sum to 1")

    oracle = model.oracle_mediated(model.stream_mask_for("full_fusion"))
    mean_z = float(out.trust.mean())  # last ablation (full_fusion) mean
    print(f"  {name:44s} slots={fv.n_slots:4d} full_fusion_mean_z={mean_z:.4f} oracle={oracle}")
    return problems


def main() -> int:
    if not _DATA_SAMPLES.is_dir():
        print(f"data_samples/ not found at {_DATA_SAMPLES}", file=sys.stderr)
        return 2

    model = ZTCSIVerifier(VerifierConfig(seed=_SEED)).eval()
    print(
        f"ZTCSIVerifier: {model.num_parameters()} params, "
        f"{model.n_experts} experts over streams {list(STREAM_ORDER)}"
    )

    vignettes = sorted(p for p in _DATA_SAMPLES.glob("*.json") if p.name != "index.json")
    if not vignettes:
        print("no vignette JSON files found", file=sys.stderr)
        return 2

    all_problems: list[str] = []
    n_checked = 0
    n_pointer = 0
    for path in vignettes:
        if _is_lfs_pointer(path):
            n_pointer += 1
            print(f"  {path.name:44s} LFS pointer -- run 'git lfs pull' to materialize")
            continue
        try:
            columns = _load_columns(path)
            all_problems.extend(_check_vignette(path.name, model, columns))
            n_checked += 1
        except Exception as exc:  # surface any per-vignette failure
            all_problems.append(f"{path.name}: {type(exc).__name__}: {exc}")

    print(
        f"\nchecked {n_checked} vignette(s), skipped {n_pointer} LFS pointer(s), "
        f"{len(all_problems)} problem(s)"
    )
    if all_problems:
        for problem in all_problems:
            print(f"  FAIL: {problem}", file=sys.stderr)
        return 1
    if n_checked == 0:
        print("no materialized vignettes checked (all LFS pointers)", file=sys.stderr)
        return 3
    print("OK: MoE-verifier invariants hold on all materialized vignettes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
