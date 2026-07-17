"""Phase 8 Sprint 8.3 -- ZT-LA compute-envelope (RQ5) eval driver.

Measures the per-stage forward-compute latency of the ZT-LA defended
inference path on the eval host and records the defended controller's
guard-action / MCS-rank decision behavior over a representative sample of
frozen-release scenarios. This is the honest RQ5 answer: a **compute
envelope**, not wall-clock slot fidelity.

Three stages are timed (``metrics/timing.py``):

* ``feature_extraction`` -- ``ScenarioReplay.from_columns`` (verifier
  feature + oracle-mediated gNB-evidence build). Batched-per-scenario, so
  the per-slot figure is amortized (total / ``n_slots``), never a timed
  per-slot call.
* ``verifier`` -- ``FrozenVerifierScorer.score`` over the scenario feature
  matrix (frozen Phase-5 MoE forward). Batched-per-scenario; amortized.
  ``oracle_mediated: true`` on the v1 release (OFFLINE_DEFENSE.md Sec.
  0.2) -- the seam Foresight/ACAR re-measures under real cuSense DMRS
  evidence.
* ``policy`` -- ``FrozenPolicy.raw_action`` on each slot's observation in
  the ``ZTLAEnv`` loop (deterministic Gaussian-mean actor forward). A
  genuine per-slot call; reported directly.

Device sweep (CPU vs GPU)
-------------------------
The frozen weights are byte-identical on either device -- this is a
*forward-latency* comparison, not a re-train or a re-eval; model
performance (BLER, RUE, the Pareto verdicts) is device-invariant and
unchanged. The per-stage ``compute_envelope`` (feature build, verifier
score, per-slot actor) is timed on **CPU** by construction: those stages
run through the env replay path, which threads numpy<->CPU tensors, and a
batch-1 GPU forward of the shallow MoE / width-64 actor is dominated by
kernel-launch overhead rather than kernel execution -- it is not the
deployment-relevant number. The CPU-vs-GPU comparison the paper needs is
therefore the *batched* actor sweep: ``--device {cpu,cuda,both}`` with
``--policy-batch-sweep`` times the actor (PPO ``act`` / DQN ``q_values``)
at batch sizes ``{1, 64, 256, 1024}`` on each requested device, with each
timed region fenced by ``torch.cuda.synchronize`` so the CUDA-async launch
cost is not mistaken for execution and the input batch built on-device.
The emitted ``policy_batch_sweep`` block reports per-item latency per
device per batch and the crossover batch where amortizing across many
concurrent UEs / HARQ processes makes the GPU win -- the multi-UE O-DU
regime. Without ``--policy-batch-sweep`` the run is CPU-only and matches
every prior emit's schema (plus a ``host_provenance_by_device`` record).

What is deliberately NOT claimed
--------------------------------
The offline harness has no instrumented slot execution -- the 100 ms shard
is a ``mu = 1`` numerology interpretation, not an execution-time claim
(OFFLINE_DEFENSE.md Sprint 8.3; Closing the Loop Sec. IV/VII). No
fronthaul, PTP/G.8275.1, E2AP/E3 transport, scheduler-grant round trip, or
GPU-resident inline path is in scope. Live-timing (the sub-500 us slot
budget, the four-backend progression) is the Foresight/ACAR online tier;
the online reference is LOLLA's measured sub-500 us result
(arXiv:2606.23110 Sec. V-G, Table IV). Every emitted artifact carries
:func:`metrics.timing.compute_envelope_disclaimers` verbatim and the
Sprint-8.3 tests assert their presence.

Output is ``results/rq5/timing_compute_metrics.json`` with a
``compute_envelope`` block (the three stage summaries, batched +
amortized), a descriptive ``behavioral_envelope`` (guard-action counts,
MCS/rank decision deltas; recovery behavior is the Sprint-8.1 surface and
is referenced, not re-derived), ``host_provenance``, ``sampling``, and the
``disclaimers``. An ``emit_summary.json`` sidecar records dispatch
provenance, mirroring ``scripts/06`` / ``scripts/07``.

Determinism / reproducibility spine
-----------------------------------
* FrozenRelease replay only; the sampled scenarios are the first
  ``--scenarios-per-channel`` attacked coords per channel in sorted order.
* The summarized latencies are host-jitter distributions: absolute
  microseconds are host-dependent by construction (a disclaimer), so the
  byte-stable determinism contract binds the *behavioral* envelope, the
  provenance, and the disclaimer set -- not the wall-clock samples. The
  ``--dry-run`` path (pure summarizer over fixed synthetic samples) IS
  byte-stable and is what the byte-equality gate exercises.

Usage
-----
``python scripts/08_eval_timing_compute.py --manifest <release_dir>
[--config configs/ppo/ppo_zt_la.yaml] [--controller full_ppo_zt_la]
[--controller-family {auto,ppo,dqn}] [--output results/rq5]
[--scenarios-per-channel N] [--repeats R] [--warmup W]
[--device {cpu,cuda,both}] [--policy-batch-sweep] [--dry-run]``.

Timeable controllers: PPO family ``full_ppo_zt_la`` / ``residual_lut_fixed``
(loader ``FrozenPolicy``, tree ``ppo_zt_la/``); DQN family ``dqn_zt_la`` /
``dqn_zt_la_fch`` (loader ``_DQNTimingPolicy`` over the greedy Q-forward,
tree ``dqn_zt_la/``, config ``configs/dqn/*.yaml``). ``nominal_no_defense``
and ``hard_guard`` have no learned forward and are not timeable.

The pure core (:func:`behavioral_envelope_from_decisions`,
:func:`build_stage_report`) is torch-free and gymnasium-free so it
unit-tests on a host without the LFS archive or a trained checkpoint (the
Sprint-8.3 DoD).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

# -- repo root + src/ on path so we can import both the src packages -------
# -- (ppo_zt_la.*, verifier.*, metrics.*) and the repo-root dataset package -
# -- without an editable install. Mirrors scripts/04 / scripts/05 / scripts/06.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dataset.wheatley_csi.splits import attack_family

from attacks.impact.replay import (
    FrozenReleaseError,
    load_frozen_release,
)
from metrics.timing import (
    STAGE_NAMES,
    compute_envelope_disclaimers,
    feature_extraction_latency,
    per_slot_amortized_ns,
    summarize_latency,
    verifier_latency,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_DATASET_SHORT_SHA = "57942482e4f4"
_DEFAULT_OUTPUT_NAME = "timing_compute_metrics.json"
_DEFAULT_CONTROLLER = "full_ppo_zt_la"
_METRIC_PRECISION = 8
_MCS_TABLE_INDEX = 1

#: Absolute tolerance (dB) for matching a scenario's recorded strength when
#: re-pairing a leg (the manifest stores floats; the grid is >= 1.0 dB
#: apart). Mirrors scripts/06.
_STRENGTH_MATCH_TOL = 1e-6

#: The learned controllers whose defended forward this driver can time,
#: partitioned by learner family. Nominal / hard_guard have no learned
#: forward pass (nominal is passthrough; hard_guard is a deterministic
#: clamp), so they are timeless by construction and excluded -- their
#: marginal compute is ~0 and belongs in prose, not a timing row. The PPO
#: family shares one ``full_ppo_zt_la`` checkpoint whose obs-variant
#: (9d / fch) is an eval-time observation mask, not a separate file;
#: ``residual_lut_fixed`` is the bounded-vs-unbounded ablation rung. The DQN
#: family is the discrete-action learner (its own checkpoint tree, prefix,
#: and loader).
_PPO_CONTROLLERS: frozenset[str] = frozenset({"residual_lut_fixed", "full_ppo_zt_la"})
_DQN_CONTROLLERS: frozenset[str] = frozenset({"dqn_zt_la", "dqn_zt_la_fch"})
_LEARNED_CONTROLLERS: frozenset[str] = _PPO_CONTROLLERS | _DQN_CONTROLLERS

#: Learner family for each timeable controller (routes checkpoint path,
#: experiment-name prefix, and policy loader).
_CONTROLLER_FAMILY: dict[str, str] = {
    **{c: "ppo" for c in _PPO_CONTROLLERS},
    **{c: "dqn" for c in _DQN_CONTROLLERS},
}

#: Device choices for the batched actor sweep. The per-stage in-loop timing
#: is CPU-only regardless; these choices select which device(s) the
#: ``--policy-batch-sweep`` batched actor forward runs on. ``both`` sweeps
#: CPU and GPU so the per-item crossover is emitted.
_DEVICE_CHOICES: tuple[str, ...] = ("cpu", "cuda", "both")

#: Actor batch sizes for the optional per-device policy batch sweep. Batch 1
#: is the inline single-slot cost; the larger sizes amortize kernel-launch
#: overhead across many concurrent UEs / HARQ processes (the multi-UE O-DU
#: regime), which is where GPU offload begins to win for a tiny MLP actor.
_POLICY_BATCH_SIZES: tuple[int, ...] = (1, 64, 256, 1024)

#: Slot-outcome key schema mirrored from ppo_zt_la.env (duplicated, not
#: imported, so the pure core stays gymnasium-free; a guard test asserts the
#: two agree -- same pattern as scripts/06).
_SLOT_OUTCOME_KEYS: tuple[str, ...] = (
    "mcs",
    "rank",
    "decoded",
    "code_rate",
    "num_prb",
    "num_data_symbols",
    "is_dl_slot",
    "num_allocated_re",
    "urllc_packet_present",
    "urllc_deadline_met",
)


class DriverError(RuntimeError):
    """Fail-loud driver error (bad config, missing checkpoint, unknown axis)."""


# ---------------------------------------------------------------------------
# Dispatch provenance
# ---------------------------------------------------------------------------


def _git_commit_hash() -> str:
    """Best-effort short-circuited git commit for the emit summary."""
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def _round(value: float, precision: int = _METRIC_PRECISION) -> float:
    """Round to fixed precision; NaN passes through (byte-stable JSON)."""
    v = float(value)
    return v if v != v else round(v, precision)


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _resolve_output_dir(output: Path | None) -> Path:
    return output if output is not None else (_REPO_ROOT / "results" / "rq5")


# ---------------------------------------------------------------------------
# Pure core: stage-report aggregation + behavioral envelope
# ---------------------------------------------------------------------------
#
# Torch-free / gymnasium-free so these unit-test without a checkpoint. The
# driver feeds them the pooled nanosecond samples and the per-slot decision
# dicts; they own no heavy dependency.


def build_stage_report(
    stage: str,
    batched_ns_per_scenario: Sequence[Sequence[float]],
    n_slots_per_scenario: Sequence[int],
    *,
    oracle_mediated: bool,
) -> dict[str, Any]:
    """Aggregate one stage's per-scenario nanosecond samples into a report.

    ``batched_ns_per_scenario[i]`` are the timed nanosecond samples for
    scenario ``i`` (``feature_extraction`` / ``verifier`` are one build /
    forward over the whole scenario; ``policy`` is one entry per slot). The
    report pools all samples for a ``batched`` (per-invocation) summary and,
    for the batched-per-scenario stages, an explicitly amortized
    ``per_slot_amortized`` summary (each scenario's samples divided by that
    scenario's ``n_slots`` before pooling).

    ``policy`` is per-slot already, so it reports a single ``per_slot``
    summary and no amortization (mode ``per_slot``); the batched stages
    report mode ``batched_per_scenario``.
    """
    if stage not in STAGE_NAMES:
        raise DriverError(f"unknown timing stage {stage!r}; known: {STAGE_NAMES!r}")
    if len(batched_ns_per_scenario) != len(n_slots_per_scenario):
        raise DriverError(
            f"stage {stage!r}: {len(batched_ns_per_scenario)} sample groups vs "
            f"{len(n_slots_per_scenario)} n_slots entries"
        )

    pooled: list[float] = []
    for group in batched_ns_per_scenario:
        pooled.extend(float(x) for x in group)
    if not pooled:
        raise DriverError(f"stage {stage!r}: no samples collected")

    report: dict[str, Any] = {"oracle_mediated": bool(oracle_mediated)}

    if stage == "policy":
        report["mode"] = "per_slot"
        report["per_slot"] = summarize_latency(np.asarray(pooled, dtype=np.float64))
        return report

    report["mode"] = "batched_per_scenario"
    report["batched"] = summarize_latency(np.asarray(pooled, dtype=np.float64))

    amortized: list[float] = []
    for group, n_slots in zip(batched_ns_per_scenario, n_slots_per_scenario, strict=True):
        if not len(group):
            continue
        amortized.extend(
            float(x)
            for x in per_slot_amortized_ns(np.asarray(group, dtype=np.float64), int(n_slots))
        )
    per_slot = summarize_latency(np.asarray(amortized, dtype=np.float64))
    per_slot["amortization"] = "per_slot_from_batched"
    report["per_slot_amortized"] = per_slot
    return report


def behavioral_envelope_from_decisions(
    decisions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize the defended controller's per-slot guard/MCS/rank decisions.

    ``decisions`` is a flat sequence of per-slot dicts with keys
    ``scheduled`` (bool), ``nominal`` (bool), ``probe`` (bool), ``hold``
    (bool), ``host_mcs`` / ``mcs`` (int), ``nominal_rank`` / ``rank`` (int),
    ``rank_cap`` (int). This is a **descriptive** envelope of what the
    controller did on the sampled scenarios -- the "selected guard action,
    MCS/rank decision" line of OFFLINE_DEFENSE.md Sprint 8.3 -- not a
    performance claim; the per-stratum defended metrics live in the Sprint
    8.1/8.2 surfaces. Recovery behavior (``recovery_time_slots``) is emitted
    per-stratum by Sprint 8.1 and is referenced here, not re-derived (no
    parallel infrastructure, OFFLINE_DEFENSE.md Sec. 1).
    """
    n = len(decisions)
    if n == 0:
        raise DriverError("behavioral envelope requires at least one decision")

    n_scheduled = 0
    n_intervened = 0
    n_rank_clamp = 0
    n_probe = 0
    n_hold = 0
    abs_delta_mcs: list[int] = []
    abs_delta_rank: list[int] = []
    for d in decisions:
        scheduled = bool(d["scheduled"])
        nominal = bool(d["nominal"])
        if scheduled:
            n_scheduled += 1
        if bool(d.get("probe", False)):
            n_probe += 1
        if bool(d.get("hold", False)):
            n_hold += 1
        # An intervention is a scheduled, non-nominal slot (the DEF-G2
        # passthrough is nominal-or-unscheduled).
        if scheduled and not nominal:
            n_intervened += 1
            abs_delta_mcs.append(abs(int(d["mcs"]) - int(d["host_mcs"])))
            abs_delta_rank.append(abs(int(d["rank"]) - int(d["nominal_rank"])))
            if int(d["rank"]) < int(d["nominal_rank"]):
                n_rank_clamp += 1

    def _rate(count: int) -> float:
        return _round(count / n, _METRIC_PRECISION)

    def _mean(values: Sequence[int]) -> float:
        return _round(float(np.mean(values)), _METRIC_PRECISION) if values else 0.0

    n_passthrough = n - n_intervened
    return {
        "n_slots_total": int(n),
        "n_scheduled": int(n_scheduled),
        "n_intervened": int(n_intervened),
        "intervention_rate": _rate(n_intervened),
        "passthrough_rate": _rate(n_passthrough),
        "quarantine_rank_clamp_rate": _rate(n_rank_clamp),
        "probe_rate": _rate(n_probe),
        "hold_rate": _rate(n_hold),
        "mean_abs_delta_mcs_intervened": _mean(abs_delta_mcs),
        "mean_abs_delta_rank_intervened": _mean(abs_delta_rank),
        "guard_action_counts": {
            "passthrough": int(n_passthrough),
            "bounded_shift": int(n_intervened - n_rank_clamp),
            "rank_clamp": int(n_rank_clamp),
            "probe": int(n_probe),
            "hold": int(n_hold),
        },
        "recovery_behavior_note": (
            "recovery_time_slots is emitted per-stratum by Sprint 8.1 "
            "(scripts/06_eval_resilient_la.py, nominal leg); not re-derived here "
            "to avoid parallel infrastructure (OFFLINE_DEFENSE.md Sec. 1)."
        ),
    }


# ---------------------------------------------------------------------------
# Pure core: CPU-vs-GPU batch-sweep aggregation
# ---------------------------------------------------------------------------


def build_batch_sweep_report(
    per_device_batches: Mapping[str, Mapping[int, Sequence[float]]],
) -> dict[str, Any]:
    """Summarize the optional policy batch sweep across devices.

    ``per_device_batches[device][batch]`` is the timed nanosecond sample list
    for one actor forward at that batch size. Reports, per device per batch,
    the total-forward and per-item (total / batch) latency summary, plus the
    CPU/GPU per-item speedup at each batch so the crossover batch is legible.
    """
    devices = sorted(per_device_batches)
    batches = sorted({b for d in per_device_batches.values() for b in d})
    per_batch: dict[str, Any] = {}
    for batch in batches:
        entry: dict[str, Any] = {}
        per_item_p50: dict[str, float] = {}
        for device in devices:
            samples = per_device_batches[device].get(batch)
            if not samples:
                continue
            arr = np.asarray(samples, dtype=np.float64)
            total = summarize_latency(arr)
            per_item = summarize_latency(arr / float(batch))
            entry[device] = {"total": total, "per_item": per_item}
            per_item_p50[device] = float(per_item.get("p50", float("nan")))
        if "cpu" in per_item_p50 and "cuda" in per_item_p50:
            g = per_item_p50["cuda"]
            entry["cpu_over_gpu_per_item_speedup"] = _round(
                (per_item_p50["cpu"] / g) if g and g == g else float("nan")
            )
            entry["gpu_faster_per_item"] = bool(g < per_item_p50["cpu"]) if g == g else False
        per_batch[str(batch)] = entry
    return {
        "batch_sizes": list(batches),
        "per_batch": per_batch,
        "note": (
            "Per-item = total actor forward / batch size. The crossover batch "
            "is the smallest batch where gpu_faster_per_item is true; below it "
            "the CPU wins on launch overhead, above it the GPU amortizes across "
            "concurrent UEs / HARQ processes (the multi-UE O-DU regime)."
        ),
    }


# ---------------------------------------------------------------------------
# Scenario sampling (representative, deterministic)
# ---------------------------------------------------------------------------


def _sample_coords(
    release: Any,
    *,
    scenarios_per_channel: int,
) -> list[dict[str, Any]]:
    """Pick the first ``scenarios_per_channel`` attacked coords per channel.

    Deterministic: attacked ``(channel, attack, baseline, strength)`` coords
    are de-duplicated and sorted, then truncated per channel. A compute
    envelope needs a representative sample across channels and attack
    families, not the full stratified grid (that is the Sprint 8.1 surface).
    """
    seen: set[tuple[Any, ...]] = set()
    coords: list[dict[str, Any]] = []
    for entry in release.scenarios:
        tup = entry.get("scenario_tuple", {})
        attack = str(tup.get("attack") or "null")
        if attack == "null":
            continue
        key = (
            str(tup.get("channel")),
            attack,
            str(tup.get("baseline")),
            tup.get("strength_value"),
        )
        if key in seen:
            continue
        seen.add(key)
        coords.append(
            {
                "channel": tup.get("channel"),
                "attack": attack,
                "attack_family": attack_family(attack),
                "baseline": tup.get("baseline"),
                "strength_value": tup.get("strength_value"),
            }
        )

    def _sort_key(c: Mapping[str, Any]) -> tuple[str, str, str, float]:
        sv = c.get("strength_value")
        return (
            str(c.get("channel")),
            str(c.get("attack")),
            str(c.get("baseline")),
            float(sv) if sv is not None else float("-inf"),
        )

    coords.sort(key=_sort_key)
    per_channel: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for c in coords:
        ch = str(c.get("channel"))
        if per_channel.get(ch, 0) >= scenarios_per_channel:
            continue
        per_channel[ch] = per_channel.get(ch, 0) + 1
        selected.append(c)
    return selected


# ---------------------------------------------------------------------------
# Heavy-path helpers (mirror scripts/06)
# ---------------------------------------------------------------------------


def _verifier_paths(root: Path, name: str, ablation: str, seed: int) -> tuple[Path, Path]:
    base = root / ablation / f"{name}__{ablation}__seed{seed}"
    return base.with_suffix(".pt"), Path(f"{base}.calibration.json")


def _load_theta_trust(calibration_path: Path) -> float:
    if not calibration_path.is_file():
        raise DriverError(
            f"verifier calibration not found: {calibration_path}\n"
            "  Run scripts/03_train_verifier.py to emit the calibration sidecar."
        )
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    if "theta_trust" not in payload:
        raise DriverError(f"{calibration_path}: missing 'theta_trust' key")
    return float(payload["theta_trust"])


def _ppo_checkpoint_path(experiment_name: str, variant: str) -> Path:
    return (
        _REPO_ROOT
        / "results"
        / "checkpoints"
        / "ppo_zt_la"
        / variant
        / f"{experiment_name}__{variant}__seed0.pt"
    )


def _dqn_checkpoint_path(experiment_name: str, variant: str) -> Path:
    """Resolve a DQN checkpoint. The DQN tree lives under ``dqn_zt_la/`` with
    its own experiment-name prefix (e.g. ``dqn_run5``), not the PPO prefix --
    do not rename checkpoints to unify the schemes; route by family instead."""
    return (
        _REPO_ROOT
        / "results"
        / "checkpoints"
        / "dqn_zt_la"
        / variant
        / f"{experiment_name}__{variant}__seed0.pt"
    )


def _resolve_device(name: str) -> Any:
    """Resolve a device name to a ``torch.device``, failing loud on a
    missing CUDA runtime so a ``--device cuda`` run never silently falls
    back to CPU and mislabels the emit."""
    if name not in ("cpu", "cuda"):
        raise DriverError(f"unknown device {name!r}; expected one of {('cpu', 'cuda')!r}")

    import torch

    if name == "cuda":
        if not torch.cuda.is_available():
            raise DriverError(
                "--device cuda requested but torch.cuda.is_available() is False.\n"
                "  This host has no visible CUDA device / driver. Run on the GPU host,\n"
                "  or use --device cpu (the reproducibility baseline)."
            )
        return torch.device("cuda")
    return torch.device("cpu")


def _cuda_sync(device: Any) -> None:
    """Fence a timed region on CUDA so the async launch cost is not mistaken
    for kernel execution. No-op on CPU."""
    if getattr(device, "type", "cpu") == "cuda":
        import torch

        torch.cuda.synchronize(device)


class _DQNTimingPolicy:
    """A frozen DQN Q-network behind the same ``raw_action`` face the timing
    loop uses for :class:`FrozenPolicy`.

    The discrete learner's per-slot forward is: normalize -> Q-values ->
    argmax index -> the ``(4,)`` raw env action for that index. Exposing
    ``raw_action`` / ``_model`` / ``obs_dim`` / ``oracle_mediated`` lets
    :func:`_measure_on_device` time the DQN with the identical loop and the
    identical CUDA-sync fences -- so the CPU/GPU numbers are apples-to-apples
    against the PPO actor. Torch is imported lazily, only here."""

    def __init__(self, checkpoint_path: Path | str) -> None:
        import torch

        from ppo_zt_la.dqn import ZTQNetwork, raw_action_for_index

        path = Path(checkpoint_path)
        if not path.is_file():
            raise DriverError(
                f"DQN checkpoint not found: {path}\n"
                "  Train it first (scripts/05b_train_dqn.py) or pass the config whose\n"
                "  experiment name embeds in the leaf; do not rename checkpoints."
            )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("learner") != "dqn":
            raise DriverError(
                f"{path}: expected a DQN checkpoint payload (learner == 'dqn'); "
                "this loader refuses a non-DQN file."
            )
        model = ZTQNetwork.from_checkpoint_payload(payload)
        model.eval()
        self._model = model
        self._raw_action_for_index = raw_action_for_index
        self.checkpoint_path: Path = path
        provenance = dict(payload.get("provenance", {}) or {})
        self.variant: str = str(provenance.get("variant", "unknown"))
        self.obs_dim: int = int(model.config.obs_dim)
        # DQN consumes the same oracle-mediated observation as PPO on v1.
        self.oracle_mediated: bool = bool(provenance.get("oracle_mediated", True))

    @property
    def model(self) -> Any:
        return self._model

    def raw_action(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic greedy (argmax-Q) raw action; no grad, float64."""
        import torch

        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape[0] != self.obs_dim:
            raise DriverError(
                f"observation width {x.shape[0]} != DQN checkpoint obs_dim {self.obs_dim}"
            )
        with torch.no_grad():
            index = self._model.greedy_action_index(x)
        return np.asarray(self._raw_action_for_index(int(index)), dtype=np.float64).reshape(-1)


def _gpu_descriptors(device: Any) -> dict[str, Any]:
    """GPU name / capability / memory for the provenance block (empty on CPU)."""
    if getattr(device, "type", "cpu") != "cuda":
        return {}
    import torch

    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    return {
        "gpu_name": str(props.name),
        "gpu_capability": f"{props.major}.{props.minor}",
        "gpu_total_memory_gib": _round(props.total_memory / (1024**3), 3),
        "gpu_index": int(idx),
        "cuda_runtime": str(torch.version.cuda),
    }


def _host_provenance(device: Any | None = None) -> dict[str, Any]:
    """Eval-host descriptors (absolute latencies are host-dependent).

    ``device`` is the resolved ``torch.device`` the learned forwards ran on;
    when ``None`` (dry-run / provenance-only) the historical ``cpu`` label is
    kept so the byte-stable dry-run contract is unchanged."""
    prov: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    try:
        import torch

        prov["torch"] = torch.__version__
        prov["torch_num_threads"] = int(torch.get_num_threads())
        prov["device"] = str(getattr(device, "type", "cpu"))
        prov["cuda_available"] = bool(torch.cuda.is_available())
        prov.update(_gpu_descriptors(device) if device is not None else {})
    except ImportError:
        prov["torch"] = "unavailable"
    return prov


# ---------------------------------------------------------------------------
# Argparse
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 8 Sprint 8.3 -- ZT-LA compute-envelope (RQ5) eval."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Frozen-release directory (short-SHA 57942482e4f4). Required unless --dry-run.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "configs" / "ppo" / "ppo_zt_la.yaml",
        help="PPO experiment config (resolves the timed rung's env/reward/checkpoint).",
    )
    parser.add_argument(
        "--controller",
        type=str,
        default=_DEFAULT_CONTROLLER,
        help=(
            "Learned controller whose defended forward is timed. PPO family: "
            "full_ppo_zt_la (default), residual_lut_fixed. DQN family: "
            "dqn_zt_la, dqn_zt_la_fch. nominal_no_defense / hard_guard have no "
            "learned forward and are not timeable."
        ),
    )
    parser.add_argument(
        "--controller-family",
        type=str,
        default="auto",
        choices=("auto", "ppo", "dqn"),
        help=(
            "Learner family for --controller. 'auto' (default) infers it from "
            "the controller name; pass ppo/dqn to assert the family and fail "
            "loud on a mismatch."
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Output dir (default results/rq5)."
    )
    parser.add_argument("--output-name", type=str, default=_DEFAULT_OUTPUT_NAME)
    parser.add_argument(
        "--scenarios-per-channel",
        type=int,
        default=3,
        help="Representative attacked scenarios timed per channel (default 3).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=30,
        help="Timed repeats per batched-stage invocation (default 30).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Untimed warmup invocations per stage per scenario (default 5).",
    )
    parser.add_argument(
        "--verifier-root",
        type=Path,
        default=_REPO_ROOT / "results" / "checkpoints" / "verifier",
    )
    parser.add_argument("--verifier-name", type=str, default="full_fusion")
    parser.add_argument("--verifier-ablation", type=str, default="full_fusion")
    parser.add_argument("--verifier-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0, help="Env decode-RNG base seed.")
    parser.add_argument("--dataset-short-sha", type=str, default=_DEFAULT_DATASET_SHORT_SHA)
    parser.add_argument(
        "--vignette-dir",
        type=Path,
        default=None,
        help="Provenance-only smoke path; mechanism vignettes carry no replay columns.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=_DEVICE_CHOICES,
        help=(
            "Device(s) for the batched --policy-batch-sweep actor forward: "
            "'cpu' (default), 'cuda', or 'both' (emit the per-item CPU/GPU "
            "crossover). The per-stage compute_envelope is CPU-timed either "
            "way (batch-1 GPU forwards of the tiny models are launch-bound)."
        ),
    )
    parser.add_argument(
        "--policy-batch-sweep",
        action="store_true",
        help=(
            "Additionally time the actor forward at batch sizes {1,64,256,1024} "
            "on each swept device, exposing the multi-UE amortization crossover "
            "where GPU offload begins to win for the small MLP actor."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Summarize fixed synthetic samples + emit disclaimers/provenance; no heavy path.",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Emit-summary provenance
# ---------------------------------------------------------------------------


def _build_summary(
    *,
    args: argparse.Namespace,
    n_scenarios: int,
    oracle_mediated: bool | None,
    wall_clock_s: float,
) -> dict[str, Any]:
    return {
        "task": "timing_compute_envelope",
        "phase": 8,
        "sprint": "8.3",
        "config": str(args.config),
        "controller": str(args.controller),
        "controller_family": str(args.controller_family),
        "dataset_short_sha": args.dataset_short_sha,
        "dry_run": bool(args.dry_run),
        "git_commit": _git_commit_hash(),
        "n_scenarios": int(n_scenarios),
        "oracle_mediated": oracle_mediated,
        "repeats": int(args.repeats),
        "scenarios_per_channel": int(args.scenarios_per_channel),
        "warmup": int(args.warmup),
        "device": str(args.device),
        "policy_batch_sweep": bool(args.policy_batch_sweep),
        "wall_clock_s": _round(wall_clock_s, 3),
    }


def _dry_run_envelope() -> dict[str, Any]:
    """A byte-stable envelope skeleton over fixed synthetic samples.

    Exercises the pure summarizer / stage-report / behavioral core without a
    release or checkpoint (the CI-and byte-equality path). The synthetic
    nanosecond samples are fixed constants, so the emitted JSON is
    byte-identical across runs -- unlike the heavy path, whose absolute
    latencies are host-dependent by construction.
    """
    fixed_ns = [[1000.0, 1100.0, 1050.0], [1200.0, 1150.0, 1250.0]]
    n_slots = [200, 200]
    envelope: dict[str, Any] = {}
    for stage in STAGE_NAMES:
        envelope[stage] = build_stage_report(
            stage,
            fixed_ns,
            n_slots,
            oracle_mediated=(stage == "verifier"),
        )
    decisions = [
        {
            "scheduled": True,
            "nominal": i % 3 != 0,
            "probe": False,
            "hold": False,
            "host_mcs": 12,
            "mcs": 9 if i % 3 == 0 else 12,
            "nominal_rank": 2,
            "rank": 1 if i % 6 == 0 else 2,
            "rank_cap": 1 if i % 6 == 0 else 2,
        }
        for i in range(12)
    ]
    return {
        "compute_envelope": envelope,
        "behavioral_envelope": behavioral_envelope_from_decisions(decisions),
    }


def _measure_cpu_stages(
    *,
    coords: Sequence[Mapping[str, Any]],
    release: Any,
    scorer: Any,
    policy: Any,
    theta_trust: float,
    rue_params: Any,
    env_config: Any,
    weights: Any,
    decode_model: Any,
    window: int,
    repeats: int,
    warmup: int,
    seed: int,
    family: str = "ppo",
) -> dict[str, Any]:
    """Run the per-stage in-loop timed measurement (CPU).

    The three stages -- feature build, verifier score, per-slot actor -- run
    through the env replay path, which threads numpy<->CPU tensors by
    construction: ``FrozenVerifierScorer.score`` and ``raw_action`` build CPU
    input tensors and the frozen normalizer buffers are CPU. A batch-1 GPU
    forward of the shallow MoE / width-64 actor is launch-overhead-dominated
    and not the deployment-relevant number, so these stages are CPU-timed;
    the CPU-vs-GPU story is the batched :func:`_policy_batch_sweep`. Returns
    ``compute_envelope`` / ``behavioral_envelope`` / ``sampled`` /
    ``oracle_mediated``.
    """
    from attacks.impact.rue_emitter import _iter_paired_legs_with_tier
    from ppo_zt_la.env import ScenarioReplay, ZTLAEnv
    from ppo_zt_la.reward import ZTReward

    _ = family  # stage timing is family-agnostic; kept for signature parity

    feat_ns: list[list[float]] = []
    verif_ns: list[list[float]] = []
    policy_ns: list[list[float]] = []
    n_slots_list: list[int] = []
    decisions: list[dict[str, Any]] = []
    sampled: list[dict[str, Any]] = []

    for coord in coords:
        legs = _iter_paired_legs_with_tier(
            release,
            channel=str(coord["channel"]),
            attack=str(coord["attack"]),
            baseline=str(coord["baseline"]),
            tier=None,
            null_attack="null",
            strength_value=coord["strength_value"],
        )
        if not legs:
            continue
        leg_seed, _null_cols, atk_cols = legs[0]
        scenario_id = (
            f"{coord['channel']}|{coord['attack']}|{coord['baseline']}|seed={leg_seed}|leg=attacked"
        )
        cols = {k: np.asarray(v) for k, v in atk_cols.items()}

        # Stage 1: feature-extraction (batched-per-scenario build).
        def _build(_cols: Mapping[str, np.ndarray] = cols, _sid: str = scenario_id) -> object:
            return ScenarioReplay.from_columns(dict(_cols), scenario_id=_sid, window=window)

        feat_samples = feature_extraction_latency(_build, repeats=repeats, warmup=warmup)
        replay = ScenarioReplay.from_columns(dict(cols), scenario_id=scenario_id, window=window)
        n_slots = int(replay.n_slots)
        n_slots_list.append(n_slots)
        feat_ns.append([float(x) for x in feat_samples])

        # Stage 2: verifier forward (batched-per-scenario MoE).
        def _score(_features: np.ndarray = replay.features) -> object:
            return scorer.score(_features)

        verif_samples = verifier_latency(_score, repeats=repeats, warmup=warmup)
        verif_ns.append([float(x) for x in verif_samples])

        # Stage 3: policy forward (genuine per-slot) + behavioral decisions.
        reward = ZTReward(weights, rue_params)
        env = ZTLAEnv(
            [replay],
            reward=reward,
            trust_scorer=scorer,
            theta_trust=theta_trust,
            rue_params=rue_params,
            cfg=env_config,
            decode_model=decode_model,
            seed=int(seed),
        )
        obs, _info = env.reset()
        for _ in range(int(warmup)):
            policy.raw_action(np.asarray(obs, dtype=np.float64))
        per_slot_ns: list[float] = []
        terminated = False
        truncated = False
        t = 0
        while not (terminated or truncated):
            obs_vec = np.asarray(obs, dtype=np.float64)
            start = perf_counter_ns()
            raw_action = np.asarray(policy.raw_action(obs_vec))
            per_slot_ns.append(float(perf_counter_ns() - start))
            obs, _reward, terminated, truncated, info = env.step(raw_action)
            slot_out = info["slot_outcome"]
            host_mcs = int(np.asarray(cols["mcs"])[t]) if t < int(cols["mcs"].shape[0]) else 0
            nominal_rank = int(np.asarray(cols["scheduled_rank"])[t])
            decisions.append(
                {
                    "scheduled": int(slot_out["num_allocated_re"]) > 0,
                    "nominal": bool(info["nominal"]),
                    "probe": bool(info["probe"]),
                    "hold": bool(info["hold"]),
                    "host_mcs": host_mcs,
                    "mcs": int(slot_out["mcs"]),
                    "nominal_rank": nominal_rank,
                    "rank": int(slot_out["rank"]),
                    "rank_cap": int(info["rank_cap"]),
                }
            )
            t += 1
        policy_ns.append(per_slot_ns)
        sampled.append(
            {
                "scenario_id": scenario_id,
                "channel": coord["channel"],
                "attack": coord["attack"],
                "attack_family": coord["attack_family"],
                "baseline": coord["baseline"],
                "n_slots": n_slots,
            }
        )

    if not sampled:
        raise DriverError("compute-envelope sampling produced no timed scenarios.")

    oracle_mediated = bool(scorer.oracle_mediated)
    result: dict[str, Any] = {
        "compute_envelope": {
            "feature_extraction": build_stage_report(
                "feature_extraction", feat_ns, n_slots_list, oracle_mediated=False
            ),
            "verifier": build_stage_report(
                "verifier", verif_ns, n_slots_list, oracle_mediated=oracle_mediated
            ),
            "policy": build_stage_report("policy", policy_ns, n_slots_list, oracle_mediated=False),
        },
        "behavioral_envelope": behavioral_envelope_from_decisions(decisions),
        "sampled": sampled,
        "oracle_mediated": oracle_mediated,
    }
    return result


def _policy_batch_sweep(
    *,
    policy: Any,
    obs_dim: int,
    device: Any,
    repeats: int,
    warmup: int,
    family: str = "ppo",
) -> dict[int, list[float]]:
    """Time the actor forward at each batch size in ``_POLICY_BATCH_SIZES``.

    Uses the model's batched forward directly (a fixed random observation
    batch on-device), fenced with :func:`_cuda_sync`. The PPO family times
    the continuous actor via ``model.act``; the DQN family times the batched
    Q-value forward (``model.q_values``), the discrete analog of the same
    per-slot decision. Returns ``{batch: [ns, ...]}``; the driver joins
    CPU/GPU via :func:`build_batch_sweep_report`."""
    import torch

    from metrics.timing import time_call

    model = getattr(policy, "_model", None) or getattr(policy, "model", None)
    if model is None:
        return {}
    # Move the model to the sweep device (params + registered buffers). The
    # input batch is built on the same device below, so the batched forward
    # is a genuine on-device forward. Restore to CPU afterward so the CPU
    # in-loop path of any subsequent device pass is unaffected.
    model.to(device)
    rng = np.random.default_rng(0)
    out: dict[int, list[float]] = {}
    try:
        for batch in _POLICY_BATCH_SIZES:
            x = torch.as_tensor(
                rng.standard_normal((batch, obs_dim)).astype(np.float32), device=device
            )

            if family == "dqn":

                def _forward(_x: Any = x) -> object:
                    with torch.no_grad():
                        q = model.q_values(_x)
                    _cuda_sync(device)
                    return q
            else:

                def _forward(_x: Any = x) -> object:
                    with torch.no_grad():
                        step = model.act(_x, deterministic=True)
                    _cuda_sync(device)
                    return step

            samples = time_call(_forward, repeats=repeats, warmup=warmup)
            out[batch] = [float(v) for v in samples]
    finally:
        model.to("cpu")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.time()
    output_dir = _resolve_output_dir(args.output)
    disclaimers = list(compute_envelope_disclaimers())

    # -- vignette smoke path: provenance only, never the timed replay --------
    if args.vignette_dir is not None:
        summary = _build_summary(
            args=args, n_scenarios=0, oracle_mediated=None, wall_clock_s=time.time() - started
        )
        _write_json(output_dir / "emit_summary.json", summary)
        print(
            "vignette-dir is a provenance-only smoke path; mechanism vignettes "
            "carry no full-schema replay columns. Use --manifest for the real "
            "compute-envelope measurement.",
            file=sys.stderr,
        )
        return 0

    # -- dry run: pure summarizer over synthetic samples + provenance --------
    if args.dry_run:
        payload = {
            **_dry_run_envelope(),
            "host_provenance": _host_provenance(),
            "sampling": {
                "n_scenarios": 0,
                "note": "dry-run: synthetic fixed samples; no release replay.",
            },
            "disclaimers": disclaimers,
            "meta": {
                "phase": 8,
                "sprint": "8.3",
                "controller": str(args.controller),
                "dataset_short_sha": args.dataset_short_sha,
                "oracle_mediated": True,
            },
        }
        metrics_path = _write_json(output_dir / args.output_name, payload)
        summary = _build_summary(
            args=args, n_scenarios=0, oracle_mediated=None, wall_clock_s=time.time() - started
        )
        _write_json(output_dir / "emit_summary.json", summary)
        print(f"[dry-run] wrote {metrics_path} (synthetic compute envelope; disclaimers emitted).")
        return 0

    if args.manifest is None:
        raise DriverError("--manifest is required unless --dry-run is set.")
    if args.controller not in _LEARNED_CONTROLLERS:
        raise DriverError(
            f"--controller must be a learned controller with a forward pass "
            f"({sorted(_LEARNED_CONTROLLERS)!r}); got {args.controller!r}. "
            "nominal_no_defense and hard_guard have no learned forward (passthrough / "
            "deterministic clamp) and are timeless by construction."
        )
    family = _CONTROLLER_FAMILY[args.controller]
    if args.controller_family != "auto" and args.controller_family != family:
        raise DriverError(
            f"--controller {args.controller!r} is a {family!r}-family controller but "
            f"--controller-family {args.controller_family!r} was requested."
        )

    try:
        release = load_frozen_release(args.manifest)
    except FrozenReleaseError as exc:
        raise DriverError(f"failed to load frozen release: {exc}") from exc

    coords = _sample_coords(release, scenarios_per_channel=args.scenarios_per_channel)
    if not coords:
        raise DriverError("no attacked scenarios enumerated for the compute-envelope sample.")

    # -- heavy path: verifier scorer, policy, env config, replay --------------
    from dataclasses import asdict

    from metrics.rue import RUEParams
    from ppo_zt_la.env import SigmoidDecodeModel, load_env_config
    from ppo_zt_la.policy_runtime import FrozenPolicy
    from ppo_zt_la.reward import load_reward_weights
    from ppo_zt_la.train import (
        FrozenVerifierScorer,
        PPOConfigError,
        load_ppo_config,
    )

    # Resolve the experiment config, env/reward YAMLs, checkpoint path, and
    # policy loader by learner family. The PPO and DQN configs share the same
    # (name / ladder-rung / split.window) shape, so the driver logic below is
    # symmetric; only the loader class and checkpoint tree differ.
    if family == "dqn":
        from ppo_zt_la.dqn import DQNConfigError, load_dqn_config

        try:
            exp_cfg = load_dqn_config(args.config)
        except DQNConfigError as exc:
            raise DriverError(f"bad dqn config {args.config}: {exc}") from exc
        checkpoint_path_fn = _dqn_checkpoint_path
        policy_loader = _DQNTimingPolicy
        train_hint = "scripts/05b_train_dqn.py"
    else:
        try:
            exp_cfg = load_ppo_config(args.config)
        except PPOConfigError as exc:
            raise DriverError(f"bad ppo config {args.config}: {exc}") from exc
        checkpoint_path_fn = _ppo_checkpoint_path
        policy_loader = FrozenPolicy
        train_hint = "scripts/05_train_ppo_zt_la.py"

    config_dir = args.config.parent
    rungs = {rung.name: rung for rung in exp_cfg.ladder}
    rung = rungs.get(args.controller)
    env_yaml = config_dir / ((rung.env_config if rung else None) or "env.yaml")
    reward_yaml = config_dir / ((rung.reward_config if rung else None) or "reward_weights.yaml")
    ckpt = checkpoint_path_fn(exp_cfg.name, args.controller)
    if not ckpt.is_file():
        raise DriverError(
            f"{family.upper()} checkpoint not found for controller {args.controller!r}: {ckpt}\n"
            f"  The leaf name embeds the experiment name {exp_cfg.name!r} from --config\n"
            f"  ({args.config}). Pass the same --config you give scripts/06 for this\n"
            "  controller's run; do not rename the checkpoints. If the controller was\n"
            f"  never trained, train it ({train_hint})."
        )

    vckpt, vcalib = _verifier_paths(
        args.verifier_root, args.verifier_name, args.verifier_ablation, args.verifier_seed
    )
    scorer = FrozenVerifierScorer(vckpt)
    theta_trust = _load_theta_trust(vcalib)
    rue_params = RUEParams.boccuzzi_example()
    env_config = load_env_config(env_yaml)
    weights = load_reward_weights(reward_yaml)
    policy = policy_loader(ckpt)
    decode_model = SigmoidDecodeModel()
    window = int(exp_cfg.split.window)

    # The in-loop per-stage measurement (feature build, verifier, per-slot
    # actor) is CPU-only by construction (see _measure_on_device): those
    # stages thread numpy<->CPU tensors through the env replay path, and a
    # batch-1 GPU forward of a width-64 MLP is launch-overhead-dominated
    # rather than deployment-relevant. So we run it once, on CPU. The
    # CPU-vs-GPU comparison the paper needs is the *batched* actor sweep,
    # which we run per requested device.
    devices_requested = ("cpu", "cuda") if args.device == "both" else (args.device,)
    cpu_device = _resolve_device("cpu")
    primary_result = _measure_cpu_stages(
        coords=coords,
        release=release,
        scorer=scorer,
        policy=policy,
        theta_trust=theta_trust,
        rue_params=rue_params,
        env_config=env_config,
        weights=weights,
        decode_model=decode_model,
        window=window,
        repeats=int(args.repeats),
        warmup=int(args.warmup),
        seed=int(args.seed),
        family=family,
    )
    sampled = primary_result["sampled"]
    oracle_mediated = bool(primary_result["oracle_mediated"])

    # Per-device batched actor sweep (this is the real device comparison).
    per_device_batches: dict[str, dict[int, list[float]]] = {}
    per_device_prov: dict[str, dict[str, Any]] = {"cpu": _host_provenance(cpu_device)}
    if args.policy_batch_sweep:
        for dev_name in devices_requested:
            device = _resolve_device(dev_name)
            per_device_prov[dev_name] = _host_provenance(device)
            per_device_batches[dev_name] = _policy_batch_sweep(
                policy=policy,
                obs_dim=int(policy.obs_dim),
                device=device,
                repeats=int(args.repeats),
                warmup=int(args.warmup),
                family=family,
            )
    elif "cuda" in devices_requested:
        # Even without the batch sweep, record GPU provenance so the emit
        # documents that a GPU device was requested/available.
        per_device_prov["cuda"] = _host_provenance(_resolve_device("cuda"))

    payload: dict[str, Any] = {
        "compute_envelope": primary_result["compute_envelope"],
        "behavioral_envelope": primary_result["behavioral_envelope"],
        "host_provenance": per_device_prov["cpu"],
        "sampling": {
            "n_scenarios": len(sampled),
            "scenarios_per_channel": int(args.scenarios_per_channel),
            "repeats": int(args.repeats),
            "warmup": int(args.warmup),
            "scenarios": sampled,
        },
        "disclaimers": disclaimers,
        "meta": {
            "phase": 8,
            "sprint": "8.3",
            "controller": str(args.controller),
            "config": str(args.config),
            "theta_trust": _round(theta_trust),
            "window": int(window),
            "oracle_mediated": oracle_mediated,
            "dataset_short_sha": args.dataset_short_sha,
            "split": asdict(exp_cfg.split),
            "controller_family": family,
            "device": str(args.device),
            "devices_measured": list(devices_requested),
            "in_loop_stages_device": "cpu",
            "in_loop_stages_note": (
                "The per-stage compute_envelope (feature/verifier/per-slot policy) is "
                "CPU-timed by construction: batch-1 forwards of the shallow MoE and "
                "width-64 actor are launch-overhead-dominated on GPU and are not the "
                "deployment-relevant number. The CPU-vs-GPU comparison is the batched "
                "policy_batch_sweep, which exposes the multi-UE amortization crossover."
            ),
        },
        "host_provenance_by_device": per_device_prov,
    }

    # The CPU-vs-GPU comparison + the multi-UE crossover live in the sweep.
    if args.policy_batch_sweep and per_device_batches:
        payload["policy_batch_sweep"] = build_batch_sweep_report(per_device_batches)

    metrics_path = _write_json(output_dir / args.output_name, payload)

    summary = _build_summary(
        args=args,
        n_scenarios=len(sampled),
        oracle_mediated=oracle_mediated,
        wall_clock_s=time.time() - started,
    )
    _write_json(output_dir / "emit_summary.json", summary)
    print(
        f"wrote {metrics_path} (compute envelope over {len(sampled)} scenarios "
        f"on device(s) {list(devices_requested)!r}; "
        "COMPUTE ENVELOPE ONLY -- not wall-clock slot fidelity; live-timing "
        "deferred to Foresight/ACAR, cf. LOLLA Table IV)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
