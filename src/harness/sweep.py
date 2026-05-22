"""Phase 3 Sprint 5 -- Hydra sweep materializer.

This module turns a sweep YAML (``configs/sweep/v1.yaml`` or
``configs/sweep/smoke.yaml``) into a flat list of
:class:`ScenarioSpec` rows -- one per
``(tier, channel, attack, strength, baseline, traffic, mobility, seed)``
tuple -- that ``scripts/01_generate_wheatley_csi.py`` then dispatches
to ``run_offline`` via a ``joblib.Parallel`` pool.

The materializer is deliberately I/O-light (it only reads YAMLs) and
deterministic (the same sweep YAML always produces the same list in
the same order). Both properties matter for Sprint 7's acceptance
gates: the manifest's scenario ordering is hashed, and the
``test_provenance_roundtrip.py`` gate compares two consecutive smoke
runs byte-for-byte.

Resolution rules
----------------
1. ``tier_a`` / ``tier_b`` reference component YAMLs by **file name**
   under ``configs/<group>/<name>.yaml``. The single documented
   exception is ``"null"`` for the null attack -- PyYAML would
   otherwise collapse the bare keyword to Python ``None`` and the
   sweep YAMLs deliberately quote it so the materializer sees the
   string ``"null"`` and resolves ``configs/attacks/null.yaml`` (see
   the inline comments in ``configs/sweep/v1.yaml``).
2. Per-attack strength expansion uses each attack YAML's
   ``strength_grid`` and ``strength_field``; for ``pmi_randomize``
   the materializer expands ``codebook_sweep`` instead.
3. The smoke YAML may carry ``strength_grid`` overrides on per-attack
   dict entries (e.g. ``{name: over_report, strength_grid: [9.0]}``).
   When present, the override replaces the attack YAML's grid.
4. Mobility profiles are inline ``{name, min_speed, max_speed}``
   dicts and overlay onto the channel YAML's ``min_speed`` /
   ``max_speed`` fields. The overlay is skipped for AWGN because
   :class:`channel.sionna_models.AWGNConfig` has no speed knobs.
5. The tier flag ("A" or "B") round-trips into each scenario's
   provenance JSON so Sprint 6's online-replay script can filter
   the manifest without re-reading the sweep YAML.

References
----------
* ``DEVELOPMENT.md`` Phase 3 Sprint 5
* ``configs/sweep/v1.yaml`` and ``configs/sweep/smoke.yaml``
* ``docs/reproducing_results.md`` Sec. 3.1
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "ScenarioSpec",
    "SweepLoadError",
    "_format_strength_value",
    "load_component_yaml",
    "load_sweep_yaml",
    "materialize_sweep",
    "scenario_id",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SweepLoadError(RuntimeError):
    """Raised when a sweep / component YAML is malformed or missing."""


# ---------------------------------------------------------------------------
# Scenario spec dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioSpec:
    """One materialized sweep row.

    Carries everything the runner needs to construct a single offline
    run plus the metadata the manifest / provenance JSON consume.
    Frozen so two consecutive materializations of the same sweep YAML
    yield byte-equal specs (the ``test_provenance_roundtrip.py`` gate
    relies on this).

    Attributes
    ----------
    tier
        ``"A"`` or ``"B"``. Round-trips into ``provenance.json`` so
        the SRK-online replay script can filter without re-reading
        the sweep YAML.
    channel_name
        Stable name from ``CHANNEL_REGISTRY`` (``"awgn"``, ``"tdl_c"``,
        ``"tdl_d"``, ``"cdl_a"``).
    channel_cfg
        Resolved channel YAML as a dict. The runner consumes the
        ``channel_config`` block via ``hydra.utils.instantiate``.
    attack_name
        Stable attack name (``"null"`` for the identity leg, etc.).
        Note this is the **file name** of the attack YAML, not the
        attack YAML's internal ``name`` field which may differ
        (``configs/attacks/null.yaml`` has ``name: null_attack``).
    attack_cfg
        Resolved attack YAML as a dict, with ``operator`` already
        stamped with the per-scenario strength value (or codebook
        size, for PMI). Stamping happens here rather than in the
        runner so the provenance JSON records the concrete operator
        config that was used.
    strength_value
        The scalar value drawn from ``strength_grid`` for this
        scenario (``float`` for SINR-shift attacks, ``int`` for
        RI/HARQ attacks). For ``pmi_randomize`` this is the index
        into ``codebook_sweep`` so the scenario_id stays unique.
    strength_field
        Name of the operator field that ``strength_value`` was
        stamped into. Mirrors the attack YAML's ``strength_field``
        for symmetry.
    baseline_name
        Stable baseline name from ``BASELINE_REGISTRY``.
    baseline_cfg
        Resolved baseline YAML as a dict.
    traffic_name
        Stable traffic name (``"urllc_low_rate_udp"`` /
        ``"embb_high_rate"``).
    traffic_cfg
        Resolved traffic YAML as a dict.
    mobility_name
        Mobility profile name (``"stationary"`` /
        ``"pedestrian_3mps"`` / ...).
    mobility_overlay
        ``(min_speed, max_speed)`` tuple applied to the channel YAML.
        ``None`` for AWGN (no speed knobs) and for any future
        speed-knob-less channel.
    seed
        Run seed -- threaded into every per-scenario RNG.
    n_slots
        Per-scenario slot budget, copied from the sweep YAML.
    hdf5_compression
        ``"gzip"`` or ``None``. Forwarded verbatim to
        :func:`harness.schema.save_trace_hdf5`.
    output_root
        Sweep output directory (``dataset/wheatley_csi/manifests/v1/``
        for v1, ``.../smoke/`` for smoke). Each scenario's shard
        lands at ``<output_root>/<scenario_id>.h5`` and the
        provenance JSON next to it.
    num_ues
        Per-cell UE count (Phase 3 Sprint 8). ``1`` (the default)
        keeps the single-UE :func:`harness.run_offline` dispatch
        path bit-equivalent to Sprint 7 -- every Sprint 7 scenario
        materializes with ``num_ues=1`` and so produces byte-equal
        output to its pre-Sprint-8 form. ``> 1`` triggers the
        :func:`harness.run_offline_multiue` dispatch and stamps
        ``num_ues`` into the ``scenario_tuple`` for downstream
        manifest queries.
    allocator
        Optional name of the multi-UE PRB allocator (Phase 3
        Sprint 8). One of ``"pf"``, ``"round_robin"``, or ``None``
        for the single-UE legacy path. Resolves to a concrete
        :class:`harness.offline_runner.PRBAllocator` instance in
        the runner. ``None`` is the only legal value when
        ``num_ues == 1``; ``num_ues > 1`` requires a non-``None``
        allocator. Stamped as ``allocator`` in the
        ``scenario_tuple`` and contributes to ``scenario_id`` only
        when ``num_ues > 1`` so single-UE scenario IDs do not
        change.
    oscillatory_period_slots
        Phase 4 Sprint 9.4 axis. ``None`` for any attack that is
        not ``oscillatory`` (the default; preserves byte-equality
        with v1.1 for every non-oscillatory spec). Set to the
        ``period_grid`` value when the materializer expands an
        oscillatory attack along the period axis. ``4`` is the
        v1.1 default; the materializer elides the period segment
        from ``scenario_id`` when the value equals the YAML's
        ``period_default`` (4), so v1.1 oscillatory scenarios stay
        byte-equal under ``--resume``. Stamped into
        ``operator.period_slots`` on the per-scenario attack_cfg
        copy and into the manifest's ``scenario_tuple`` so
        downstream replay (Phase 4 figure rebuild, Phase 5/7
        training) can stratify by period without re-reading the
        operator config.
    targeted_tail_predicate_k
        Phase 4 Sprint 9.4 axis. ``None`` for any attack that is
        not ``targeted_tail`` (the default; preserves byte-equality
        with v1.1 for every non-targeted-tail spec). Set to the
        ``predicate_k_grid`` value when the materializer expands a
        targeted-tail attack along the predicate-k axis. ``3`` is
        the v1.1 default; the materializer elides the predicate-k
        segment from ``scenario_id`` when the value equals the
        YAML's ``predicate_k_default`` (3), so v1.1 targeted-tail
        scenarios stay byte-equal under ``--resume``. Stamped into
        ``predicate.k`` on the per-scenario attack_cfg copy and
        into the manifest's ``scenario_tuple`` so downstream
        replay can stratify by predicate-k without re-reading the
        operator config.
    """

    tier: str
    channel_name: str
    channel_cfg: dict[str, Any]
    attack_name: str
    attack_cfg: dict[str, Any]
    strength_value: float | int
    strength_field: str
    baseline_name: str
    baseline_cfg: dict[str, Any]
    traffic_name: str
    traffic_cfg: dict[str, Any]
    mobility_name: str
    mobility_overlay: tuple[float, float] | None
    seed: int
    n_slots: int
    hdf5_compression: str | None
    output_root: str
    num_ues: int = 1
    allocator: str | None = None
    # Phase 4 Sprint 9.4 axes. Default ``None`` is the byte-
    # equivalent sentinel for every non-oscillatory / non-
    # targeted-tail attack -- the materializer leaves these unset
    # for every other attack family, and the scenario_id formatter
    # elides their segments when ``None`` (matching v1.1 form).
    oscillatory_period_slots: int | None = None
    targeted_tail_predicate_k: int | None = None
    # Phase 4 Sprint 9.5 Phase B/C axis. ``None`` (the default) is
    # the v1.1 lockstep-tampering sentinel: every UE in the multi-
    # UE shard carries the same attack operator. An integer
    # ``selective_target_ue_id`` in ``[0, num_ues)`` flags the
    # selective-attacker convention: only the targeted UE carries
    # the attack operator; every other UE sees a ``NullAttack``.
    # Single-UE scenarios MUST have ``selective_target_ue_id ==
    # None`` (the materializer never sets it for ``num_ues == 1``),
    # so the byte-equality contract for the Sprint 9.4 / pre-Sprint-9.5
    # single-UE manifest holds verbatim. The scenario_id formatter
    # elides the segment when ``None`` so v1.1 lockstep multi-UE
    # scenario_ids are byte-equal to their pre-Sprint-9.5 form.
    selective_target_ue_id: int | None = None

    @property
    def scenario_id(self) -> str:
        """Filesystem-stable ID for the per-scenario shard.

        Encodes every axis of variation so two distinct scenarios
        never collide. Used as the basename for the HDF5 shard and
        the provenance JSON. Deterministic given the (frozen) spec.

        Sprint 8 contract: when ``num_ues == 1`` (and ``allocator
        is None``), the ID is byte-identical to the pre-Sprint-8
        form. The multi-UE branch appends ``nues_<N>`` and
        ``alloc_<name>`` segments so multi-UE scenarios cannot
        collide with each other or with their single-UE
        counterparts.

        Sprint 9.5 contract: when ``selective_target_ue_id is None``
        (the lockstep default for every v1.1 multi-UE scenario),
        the ID is byte-identical to the pre-Sprint-9.5 form. A
        non-None integer appends a ``sel_ue_<N>`` segment so the
        selective-attacker shards never collide with the lockstep
        v1.1 multi-UE shards on disk.
        """
        return scenario_id(
            tier=self.tier,
            channel=self.channel_name,
            attack=self.attack_name,
            strength_field=self.strength_field,
            strength_value=self.strength_value,
            baseline=self.baseline_name,
            traffic=self.traffic_name,
            mobility=self.mobility_name,
            seed=self.seed,
            num_ues=self.num_ues,
            allocator=self.allocator,
            oscillatory_period_slots=self.oscillatory_period_slots,
            targeted_tail_predicate_k=self.targeted_tail_predicate_k,
            selective_target_ue_id=self.selective_target_ue_id,
        )

    @property
    def online_eligible(self) -> bool:
        """Whether this scenario is in the SRK-online-eligible subset.

        Sourced from the channel/attack/baseline/traffic YAMLs'
        ``online_eligible`` flags. A scenario is online-eligible iff
        every component is online-eligible AND the tier is "B" (the
        tier flag is the cell-level cap; a Tier-A channel cannot
        produce a Tier-B scenario regardless of the per-component
        flags).
        """
        if self.tier != "B":
            return False
        return bool(
            self.channel_cfg.get("online_eligible", False)
            and self.traffic_cfg.get("online_eligible", False)
        )


# ---------------------------------------------------------------------------
# YAML loading helpers
# ---------------------------------------------------------------------------


def load_component_yaml(group: str, name: str, configs_root: Path) -> dict[str, Any]:
    """Load a component YAML by group + file name.

    Parameters
    ----------
    group
        One of ``"channels"`` / ``"attacks"`` / ``"baselines"`` /
        ``"traffic"``.
    name
        The file basename without extension. Special-cased: the
        string ``"null"`` resolves to ``configs/attacks/null.yaml``
        (PyYAML in the sweep YAML quotes ``"null"`` so the keyword
        does not collapse to ``None`` -- see ``configs/sweep/v1.yaml``
        for the inline rationale).
    configs_root
        Path to the ``configs/`` directory.

    Returns
    -------
    dict
        Parsed YAML contents.

    Raises
    ------
    SweepLoadError
        If the file is missing or YAML parsing fails.
    """
    path = configs_root / group / f"{name}.yaml"
    if not path.is_file():
        raise SweepLoadError(
            f"sweep materializer: missing component YAML {path} (group={group!r}, name={name!r})"
        )
    try:
        # Read text first then parse the string. Passing a file handle to
        # yaml.safe_load triggers an intermittent PyYAML stream-path corruption
        # under the full unit-test suite (same class of issue fixed in
        # flat_cell_diagnostic.py). The string path is unaffected.
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SweepLoadError(f"sweep materializer: failed to parse {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SweepLoadError(
            f"sweep materializer: {path} must parse to a dict, got {type(data).__name__}"
        )
    return data


def load_sweep_yaml(path: Path) -> dict[str, Any]:
    """Load a sweep YAML.

    Sweep YAMLs are top-level dicts with ``name`` / ``n_slots`` /
    ``output_root`` / ``hdf5_compression`` / ``seeds_tier_a`` /
    ``seeds_tier_b`` / ``mobility_profiles`` / ``tier_a`` / ``tier_b``
    keys. ``tier_a`` and ``tier_b`` may be empty (the smoke YAML
    leaves ``tier_a`` empty -- the materializer treats an empty
    tier as "skip"). Sprint 8 adds the optional ``tier_a_multiue``
    block. Sprint 9.3 Phase A adds the optional ``tier_b_mimo``
    block; sweep YAMLs without it materialize byte-equivalent to
    pre-Sprint-9.3.
    """
    if not path.is_file():
        raise SweepLoadError(f"sweep materializer: sweep YAML not found at {path}")
    try:
        # Read text first then parse the string. See note above re: PyYAML
        # stream-path corruption under the full unit-test suite. This was the
        # ERROR seen in test_sweep_axis_directives_stripped_from_attack_cfg.
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SweepLoadError(f"sweep materializer: failed to parse {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SweepLoadError(
            f"sweep materializer: sweep YAML at {path} must parse to a dict, "
            f"got {type(data).__name__}"
        )
    return data


# ---------------------------------------------------------------------------
# Scenario ID
# ---------------------------------------------------------------------------


def _format_strength_value(strength_value: float | int) -> str:
    """Format a strength value for inclusion in a scenario_id.

    Integers render as plain decimals (``1`` -> ``"1"``). Floats use
    the *minimum precision that round-trips* via float() comparison:
    a value formatted to ``.1f`` is preferred so canonical sweep
    grids like ``9.0`` continue to render as ``"9.0"`` (byte-identical
    to Phase-3 v1 IDs); values that cannot be expressed at ``.1f``
    without collision -- e.g., ``0.05``, ``0.10``, and ``0.15`` all
    map to ``"0.1"`` -- are escalated to ``.2f``, ``.3f``, ``.4f``,
    then a ``.6g`` fallback for pathological binary-fraction inputs.

    Sprint 7-RCA-B2 rationale
    -------------------------
    The Phase-3 formatter used ``f"{strength_value:.1f}"``
    unconditionally for floats. The v1 ``harq_tamper`` grid
    ``[0.0, 0.05, 0.10, 0.15, 0.25, 0.50]`` exposed the silent
    failure: three distinct strengths collapsed to the same
    ``p_flip_0p1`` segment, three manifest entries referenced one
    filesystem location, and two of three shards' data was
    overwritten and lost. The min-round-trip rule prevents this
    by construction; the manifest-write duplicate detector
    (``scripts/01_generate_wheatley_csi.py``) makes any future
    regression fail fast.

    Backward compatibility
    ----------------------
    For every Phase-3 v1 strength_grid except ``harq_tamper``, the
    new formatter produces byte-identical output to ``.1f``:

    * ``0.0`` -> ``"0.0"`` (same)
    * ``3.0``, ``6.0``, ..., ``15.0`` -> ``"3.0"`` etc. (same)
    * Integer grids ``[0, 1, 2, 3]`` (ri_inflate, ri_deflate) -> ``"0"`` etc. (same)

    The only IDs that change are ``harq_tamper`` at ``p_flip in
    {0.05, 0.10, 0.15}`` -- which had to change because those three
    were colliding under ``.1f`` and were the source of the data
    loss. v1 manifest bit-equality holds for everything else.
    """
    # bool is a subclass of int. The pre-RCA formatter sent bool
    # through the int branch (``isinstance(True, float)`` is False
    # so the original ``else: str(int(...))`` branch was hit). We
    # preserve that behavior here: ``True`` -> ``"1"``,
    # ``False`` -> ``"0"``. No v1 attack YAML uses bools as a
    # strength_grid element, but the test suite asserts this
    # contract so a future change cannot drift it without flagging.
    if isinstance(strength_value, int):
        return str(int(strength_value))
    v = float(strength_value)
    for precision in (1, 2, 3, 4):
        candidate = f"{v:.{precision}f}"
        if float(candidate) == v:
            return candidate
    # Pathological binary-fraction input (e.g., 0.1 + 0.2). ``.6g``
    # is filesystem-safe after _sanitize_id (the only non-alnum
    # characters it can emit are ``.`` -> ``_`` and ``-`` -> ``_``
    # for negative values).
    return f"{v:.6g}"


#: v1.1 defaults for the two Sprint 9.4 cross-product axes. When
#: ``oscillatory_period_slots`` equals ``_OSC_PERIOD_DEFAULT`` or
#: ``targeted_tail_predicate_k`` equals ``_TT_PREDICATE_K_DEFAULT``,
#: :func:`scenario_id` elides the corresponding segment so the
#: scenario ID is byte-identical to its pre-Sprint-9.4 form. These
#: defaults MUST match ``configs/attacks/oscillatory.yaml::period_default``
#: and ``configs/attacks/targeted_tail.yaml::predicate_k_default``;
#: the unit test ``test_sweep_materializer.py::TestSprint94Axes::
#: test_yaml_defaults_match_constants`` pins this.
_OSC_PERIOD_DEFAULT: int = 4
_TT_PREDICATE_K_DEFAULT: int = 3


def scenario_id(
    *,
    tier: str,
    channel: str,
    attack: str,
    strength_field: str,
    strength_value: float | int,
    baseline: str,
    traffic: str,
    mobility: str,
    seed: int,
    num_ues: int = 1,
    allocator: str | None = None,
    oscillatory_period_slots: int | None = None,
    targeted_tail_predicate_k: int | None = None,
    selective_target_ue_id: int | None = None,
) -> str:
    """Build the canonical scenario-ID string.

    Filesystem-safe: only ``[A-Za-z0-9_]`` characters appear in the
    output. Strength values are formatted via
    :func:`_format_strength_value`, which picks the minimum decimal
    precision that round-trips through ``float()`` so values like
    ``0.05`` cannot collide with ``0.10`` and ``0.15``. The
    ``strength_field`` prefix disambiguates the unit.

    Sprint 8 adds two optional axes for the multi-UE block. The
    ``num_ues`` and ``allocator`` segments are **only** appended
    when ``num_ues > 1`` so every Sprint 7 single-UE scenario_id
    stays byte-identical to its pre-Sprint-8 form (the bit-equality
    anchor in gate (g) is preserved).

    Sprint 9.4 adds two more optional axes for the
    oscillatory-period and targeted-tail-predicate-k cross
    products. The ``osc_period_<N>`` segment is appended only
    when ``oscillatory_period_slots is not None`` and not equal
    to ``_OSC_PERIOD_DEFAULT`` (4). The ``tt_k_<N>`` segment is
    appended only when ``targeted_tail_predicate_k is not None``
    and not equal to ``_TT_PREDICATE_K_DEFAULT`` (3). This
    preserves byte-equality for every v1.1 oscillatory and
    targeted-tail scenario (which always materialized at the
    default value), and the new non-default scenarios get
    disambiguator segments that cannot collide with any v1.1
    scenario_id.

    Sprint 9.5 Phase B/C adds the ``selective_target_ue_id`` axis
    for the selective-attacker multi-UE block. ``None`` (the
    lockstep-tampering sentinel) elides the segment, preserving
    byte-equality with every v1.1 lockstep multi-UE scenario_id.
    An integer appends a ``sel_ue_<N>`` segment so the selective
    shards never collide with the lockstep shards on disk.
    """
    sval = _format_strength_value(strength_value)
    parts = [
        f"tier{tier}",
        f"ch_{channel}",
        f"atk_{attack}",
        f"{strength_field}_{sval}",
        f"bl_{baseline}",
        f"tr_{traffic}",
        f"mob_{mobility}",
        f"seed_{int(seed)}",
    ]
    if int(num_ues) > 1:
        # Multi-UE branch: append the UE count and allocator name
        # so two scenarios that differ only in allocator do not
        # collide on the filesystem. Single-UE scenarios skip these
        # segments to preserve scenario_id byte-equivalence with
        # Sprint 7.
        parts.append(f"nues_{int(num_ues)}")
        if allocator is not None:
            parts.append(f"alloc_{allocator}")
    # Sprint 9.4: only append the new axis segments when the value
    # is set AND non-default. ``None`` and "default value" both
    # mean "v1.1 form" -- this is the byte-equality anchor for
    # gate (g) and for the --resume manifest enumeration.
    if (
        oscillatory_period_slots is not None
        and int(oscillatory_period_slots) != _OSC_PERIOD_DEFAULT
    ):
        parts.append(f"osc_period_{int(oscillatory_period_slots)}")
    if (
        targeted_tail_predicate_k is not None
        and int(targeted_tail_predicate_k) != _TT_PREDICATE_K_DEFAULT
    ):
        parts.append(f"tt_k_{int(targeted_tail_predicate_k)}")
    # Sprint 9.5: selective-attacker segment. ``None`` is the
    # lockstep-tampering sentinel; the segment is elided so v1.1
    # lockstep multi-UE scenario_ids are byte-equal to their pre-
    # Sprint-9.5 form. An integer appends the segment.
    if selective_target_ue_id is not None:
        parts.append(f"sel_ue_{int(selective_target_ue_id)}")
    raw = "__".join(parts)
    return _sanitize_id(raw)


def _sanitize_id(raw: str) -> str:
    """Replace any character that is not ``[A-Za-z0-9_]`` with ``_``.

    The dot in float strings (``"9.0"``) gets replaced with an
    underscore so the resulting ID is safe across all common
    filesystems and HDF5's group/dataset name rules.
    """
    out = []
    for ch in raw:
        if ch.isalnum() or ch == "_":
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


# ---------------------------------------------------------------------------
# Materialization
# ---------------------------------------------------------------------------


def _resolve_attack_entry(entry: Any) -> tuple[str, dict[str, Any] | None]:
    """Normalize a sweep YAML attack entry to ``(name, override_dict)``.

    Sweep YAMLs accept two forms for attack entries:

    * Plain string:        ``- "null"`` or ``- over_report``.
    * Dict with overrides: ``{name: over_report, strength_grid: [9.0]}``.

    The dict form lets the smoke YAML override per-attack
    ``strength_grid`` so the smoke can pick a single mid-range value
    without rewriting ``configs/attacks/over_report.yaml``.

    Returns
    -------
    name
        The attack-YAML file name (e.g. ``"over_report"``).
    overrides
        ``None`` for the plain-string form, or the dict (minus the
        ``name`` key) for the dict form.
    """
    if isinstance(entry, str):
        return entry, None
    if isinstance(entry, dict):
        if "name" not in entry:
            raise SweepLoadError(
                f"sweep materializer: attack dict entry must have a 'name' key, got {entry!r}"
            )
        name = str(entry["name"])
        overrides = {k: v for k, v in entry.items() if k != "name"}
        return name, overrides
    raise SweepLoadError(
        f"sweep materializer: attack entry must be str or dict, got {type(entry).__name__}: "
        f"{entry!r}"
    )


def _strength_grid(attack_cfg: dict[str, Any], override: dict[str, Any] | None) -> list[Any]:
    """Pick the strength grid for one attack, honoring smoke overrides.

    The smoke YAML's per-attack ``strength_grid`` override takes
    precedence over the attack YAML's grid when present.
    """
    if override is not None and "strength_grid" in override:
        return list(override["strength_grid"])
    if "strength_grid" in attack_cfg:
        return list(attack_cfg["strength_grid"])
    raise SweepLoadError(
        f"sweep materializer: attack YAML missing 'strength_grid' (name={attack_cfg.get('name')!r})"
    )


def _stamp_attack_operator(
    attack_cfg: dict[str, Any],
    strength_value: Any,
    strength_field: str,
    seed: int,
) -> dict[str, Any]:
    """Return a copy of ``attack_cfg`` with the operator stamped.

    The stamp does three things:

    1. Sets ``operator[<strength_field>]`` to ``strength_value`` so
       ``hydra.utils.instantiate(cfg.operator)`` builds an operator
       at the requested strength.
    2. For ``HARQTamperAttack`` and ``PMIRandomizeAttack`` (which
       both take a ``seed`` kwarg) it stamps ``operator.seed`` with
       the run seed so the same scenario tuple reproduces the same
       Bernoulli/PMI draw sequence.
    3. Preserves the rest of the attack YAML verbatim so the
       provenance JSON records exactly which YAML was resolved.

    The returned dict is a fresh shallow copy of ``attack_cfg`` with
    a fresh shallow copy of ``operator``; mutation does not leak back
    into the caller's dict.
    """
    new_cfg = dict(attack_cfg)
    operator = dict(attack_cfg.get("operator", {}))
    if strength_field and strength_field in operator:
        operator[strength_field] = strength_value
    if "seed" in operator:
        operator["seed"] = int(seed)
    new_cfg["operator"] = operator
    return new_cfg


def _stamp_pmi_codebook(
    attack_cfg: dict[str, Any],
    codebook_entry: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], int]:
    """Stamp a codebook_sweep entry into a PMI attack copy.

    Returns
    -------
    stamped_cfg
        Fresh dict with ``operator.codebook_sizes`` set and
        ``operator.seed`` set to the run seed.
    sweep_index
        The index of the codebook entry within
        ``attack_cfg['codebook_sweep']``. Used as the
        ``strength_value`` of the materialized scenario so the
        scenario_id stays unique across codebook entries.
    """
    new_cfg = dict(attack_cfg)
    operator = dict(attack_cfg.get("operator", {}))
    operator["codebook_sizes"] = list(codebook_entry["codebook_sizes"])
    operator["seed"] = int(seed)
    new_cfg["operator"] = operator
    new_cfg["codebook_sweep_active"] = dict(codebook_entry)
    sweep = list(attack_cfg.get("codebook_sweep", []))
    for idx, entry in enumerate(sweep):
        if entry.get("name") == codebook_entry.get("name"):
            return new_cfg, idx
    return new_cfg, 0


def _stamp_baseline(baseline_cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Stamp ``seed`` into a SALAD/SALAD-CQI baseline if applicable.

    The OLLA baseline has no ``seed`` field. The SALAD baselines do,
    and the unit-tested invariant is that a paired-leg pair using
    the same run seed must produce identical SALAD probing
    decisions. Stamping the seed here keeps the runner free of
    baseline-specific branching.
    """
    new_cfg = dict(baseline_cfg)
    if "seed" in baseline_cfg:
        new_cfg["seed"] = int(seed)
    return new_cfg


# ---------------------------------------------------------------------------
# Sprint 9.4 cross-product axes (oscillatory period, targeted-tail predicate)
# ---------------------------------------------------------------------------


def _oscillatory_period_axis(
    attack_name: str, attack_cfg: dict[str, Any]
) -> tuple[list[int | None], int | None]:
    """Resolve the ``period_grid`` axis for an attack.

    Returns ``(grid, default)`` where ``grid`` is the list of
    period values to iterate (one element ``[None]`` when the
    axis is inapplicable, so the outer caller's ``for``-loop runs
    once with the v1.1-equivalent ``None`` sentinel) and
    ``default`` is the v1.1-default period value (also ``None``
    when inapplicable).

    Sprint 9.4 contract
    -------------------
    Only ``attack_name == "oscillatory"`` activates the axis. For
    any other attack the function returns ``([None], None)`` so
    ``_expand_strength_axis``'s outer loop produces exactly one
    iteration with no period segment in the resulting
    ``scenario_id`` -- byte-equivalent to the pre-Sprint-9.4 path.

    A YAML that names ``oscillatory`` but lacks ``period_grid``
    (e.g. a smoke override or a partial v1.1 carry-forward) is
    treated as a single-grid-point axis at ``period_default`` (4)
    so a sweep YAML that does NOT enable the Sprint 9.4 extension
    still materializes byte-equivalent to v1.1.
    """
    if attack_name != "oscillatory":
        return [None], None
    grid_raw = attack_cfg.get("period_grid")
    default_raw = attack_cfg.get("period_default", _OSC_PERIOD_DEFAULT)
    try:
        default_val = int(default_raw)
    except (TypeError, ValueError) as exc:
        raise SweepLoadError(
            f"sweep materializer: oscillatory period_default must be int, "
            f"got {default_raw!r}: {exc}"
        ) from exc
    if grid_raw is None:
        # v1.1-equivalent fallback: single-grid-point at the
        # YAML's documented default. The materializer still emits
        # a stamped ``operator.period_slots`` so the runner gets a
        # concrete int; the scenario_id elides the segment because
        # the value equals the default.
        return [default_val], default_val
    try:
        grid = [int(v) for v in grid_raw]
    except (TypeError, ValueError) as exc:
        raise SweepLoadError(
            f"sweep materializer: oscillatory period_grid must be a list of ints, "
            f"got {grid_raw!r}: {exc}"
        ) from exc
    if not grid:
        raise SweepLoadError(
            f"sweep materializer: oscillatory period_grid is empty "
            f"(attack_cfg name={attack_cfg.get('name')!r})"
        )
    if default_val not in grid:
        raise SweepLoadError(
            f"sweep materializer: oscillatory period_default={default_val} "
            f"must appear in period_grid={grid!r} so the v1.1 byte-equality "
            f"contract holds (scenario_id elision requires the default to "
            f"be a materialized grid point)"
        )
    return grid, default_val


def _targeted_tail_predicate_k_axis(
    attack_name: str, attack_cfg: dict[str, Any]
) -> tuple[list[int | None], int | None]:
    """Resolve the ``predicate_k_grid`` axis for an attack.

    Mirrors :func:`_oscillatory_period_axis`. The single-element
    ``[None]`` fallback for non-targeted-tail attacks keeps the
    outer-loop iteration count at 1 and the scenario_id formatter
    elides the segment.
    """
    if attack_name != "targeted_tail":
        return [None], None
    grid_raw = attack_cfg.get("predicate_k_grid")
    default_raw = attack_cfg.get("predicate_k_default", _TT_PREDICATE_K_DEFAULT)
    try:
        default_val = int(default_raw)
    except (TypeError, ValueError) as exc:
        raise SweepLoadError(
            f"sweep materializer: targeted_tail predicate_k_default must be int, "
            f"got {default_raw!r}: {exc}"
        ) from exc
    if grid_raw is None:
        return [default_val], default_val
    try:
        grid = [int(v) for v in grid_raw]
    except (TypeError, ValueError) as exc:
        raise SweepLoadError(
            f"sweep materializer: targeted_tail predicate_k_grid must be a list of ints, "
            f"got {grid_raw!r}: {exc}"
        ) from exc
    if not grid:
        raise SweepLoadError(
            f"sweep materializer: targeted_tail predicate_k_grid is empty "
            f"(attack_cfg name={attack_cfg.get('name')!r})"
        )
    if default_val not in grid:
        raise SweepLoadError(
            f"sweep materializer: targeted_tail predicate_k_default={default_val} "
            f"must appear in predicate_k_grid={grid!r} so the v1.1 byte-equality "
            f"contract holds"
        )
    return grid, default_val


def _stamp_period_slots(attack_cfg: dict[str, Any], value: int) -> dict[str, Any]:
    """Return a shallow copy of ``attack_cfg`` with
    ``operator.period_slots`` stamped to ``value``.

    Only used by :func:`_expand_strength_axis` for the
    ``oscillatory`` attack. For every other attack the caller
    skips this helper, preserving byte-equivalence with the
    pre-Sprint-9.4 path.
    """
    new_cfg = dict(attack_cfg)
    operator = dict(attack_cfg.get("operator", {}))
    operator["period_slots"] = int(value)
    new_cfg["operator"] = operator
    return new_cfg


def _stamp_predicate_k(attack_cfg: dict[str, Any], value: int) -> dict[str, Any]:
    """Return a shallow copy of ``attack_cfg`` with ``predicate.k``
    stamped to ``value``.

    Only used by :func:`_expand_strength_axis` for the
    ``targeted_tail`` attack. The materializer cannot construct
    the predicate callable here (Hydra cannot instantiate
    callables); ``scripts/01_generate_wheatley_csi.py::_build_attack``
    reads the stamped ``predicate.k`` and calls
    ``attacks.fire_every_k_slots(k)`` at runtime.
    """
    new_cfg = dict(attack_cfg)
    # The ``predicate`` block sits at the top level of the attack
    # YAML (sibling to ``operator``), so we copy it explicitly.
    predicate = dict(attack_cfg.get("predicate", {}))
    predicate["k"] = int(value)
    new_cfg["predicate"] = predicate
    return new_cfg


#: Sweep-level axis directives that the Sprint 9.4 attack YAMLs
#: declare at the top level. The sweep materializer consumes these
#: to build the cross product but they MUST NOT propagate into the
#: per-scenario ``attack_cfg`` that ends up in ``provenance.json``,
#: because that dict is the gate (g) byte-equality anchor against
#: v1.1: v1.1 attack YAMLs did not carry these keys, so leaking
#: them post-Sprint-9.4 would break byte-equality on every
#: oscillatory and targeted_tail scenario.
#:
#: The strip happens once at the top of :func:`_expand_strength_axis`,
#: so every per-scenario stamp ladder downstream operates on a
#: dict whose serialized form is byte-equivalent to v1.1 for the
#: intersection scenarios (oscillatory at ``period_slots == 4``,
#: targeted_tail at ``predicate.k == 3``).
_SWEEP_AXIS_DIRECTIVES: tuple[str, ...] = (
    "period_grid",
    "period_default",
    "predicate_k_grid",
    "predicate_k_default",
)


def _strip_sweep_axis_directives(attack_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``attack_cfg`` with the Sprint 9.4
    sweep-axis directives removed.

    These keys are consumed by :func:`_oscillatory_period_axis` and
    :func:`_targeted_tail_predicate_k_axis` (which receive the
    *unstripped* ``attack_cfg`` so they can read them); the stripped
    copy is what flows into per-scenario ``attack_cfg`` stamps and
    therefore into ``provenance.json``. This split is what preserves
    gate (g) byte-equality on every v1.1-intersection scenario.

    If the input dict carries none of the directive keys (every
    non-oscillatory / non-targeted_tail YAML), the function returns
    a shallow copy whose serialized form is identical to the input
    -- the strip is a no-op on those attacks.
    """
    return {k: v for k, v in attack_cfg.items() if k not in _SWEEP_AXIS_DIRECTIVES}


def _maybe_overlay_mobility(
    channel_cfg: dict[str, Any],
    mobility: dict[str, Any],
) -> tuple[dict[str, Any], tuple[float, float] | None]:
    """Apply a mobility profile to a channel config copy.

    AWGN has no ``min_speed`` / ``max_speed`` fields under
    ``channel_config`` (per :class:`AWGNConfig`), so the overlay is
    skipped. TDL/CDL channel configs have both fields and accept the
    overlay.

    Returns
    -------
    new_cfg
        Fresh shallow copy of ``channel_cfg`` with overlay applied
        when applicable, otherwise an exact copy.
    overlay
        ``(min_speed, max_speed)`` if applied, ``None`` otherwise.
    """
    new_cfg = dict(channel_cfg)
    inner = dict(channel_cfg.get("channel_config", {}))
    has_speed = "min_speed" in inner or "max_speed" in inner
    if not has_speed:
        new_cfg["channel_config"] = inner
        return new_cfg, None
    min_speed = float(mobility["min_speed"])
    max_speed = float(mobility["max_speed"])
    inner["min_speed"] = min_speed
    inner["max_speed"] = max_speed
    new_cfg["channel_config"] = inner
    return new_cfg, (min_speed, max_speed)


def _validate_mobility_profiles(profiles: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Validate inline mobility-profile dicts and index them by name."""
    out: dict[str, dict[str, Any]] = {}
    for p in profiles:
        if not isinstance(p, dict):
            raise SweepLoadError(f"sweep materializer: mobility profile must be a dict, got {p!r}")
        for required in ("name", "min_speed", "max_speed"):
            if required not in p:
                raise SweepLoadError(
                    f"sweep materializer: mobility profile missing '{required}': {p!r}"
                )
        out[str(p["name"])] = p
    return out


@dataclass
class _TierBlock:
    """One tier's grid axes -- internal scratchpad for materialization.

    Sprint 8 adds two optional axes used only by the multi-UE block
    (``tier_a_multiue`` in the sweep YAML):

    * ``num_ues`` -- the per-cell UE count stamped onto every spec
      this block produces. ``1`` is the single-UE-tier sentinel and
      preserves Sprint 7 byte-equivalence for the existing
      ``tier_a`` / ``tier_b`` blocks (which never set this field
      and therefore inherit the default).
    * ``allocators`` -- list of allocator names (``["pf",
      "round_robin"]``) that the materializer expands as a Cartesian
      axis. Empty for single-UE blocks (no allocator axis).

    Sprint 9.5 Phase B/C adds one more optional axis used only by
    the selective-attacker multi-UE blocks
    (``tier_a_multiue_selective_csi`` and
    ``tier_a_multiue_selective_spatial`` in the sweep YAML):

    * ``selective_target_ue_ids`` -- list of per-block target-UE
      indices. Empty (the default) preserves Sprint 8 lockstep
      semantics: the materializer iterates the allocator and attack
      axes once with no selective axis and stamps
      ``selective_target_ue_id=None`` on every spec. A non-empty
      list adds a Cartesian axis: for every (allocator, attack,
      ..., seed) tuple the materializer emits one spec per
      ``target_ue_id`` in the list with that integer stamped onto
      the spec. The null leg is special-cased to skip the
      selective axis (a "null on target UE only" run is byte-
      equivalent to the all-UE null lockstep run, so the
      materializer collapses the null leg to a single
      ``selective_target_ue_id=None`` spec to avoid duplicate
      shards).
    """

    name: str  # "A", "B", "A_multiue", "A_multiue_selective_csi", or "A_multiue_selective_spatial"
    channels: list[str] = field(default_factory=list)
    attacks: list[Any] = field(default_factory=list)
    baselines: list[str] = field(default_factory=list)
    traffic: list[str] = field(default_factory=list)
    mobility: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    num_ues: int = 1
    allocators: list[str] = field(default_factory=list)
    # Phase 4 Sprint 9.5 Phase B/C. Empty list preserves the v1.1
    # lockstep convention; a non-empty list activates the
    # selective-attacker materialization axis.
    selective_target_ue_ids: list[int] = field(default_factory=list)


def _build_tier_block(
    name: str,
    raw_block: dict[str, Any] | None,
    seeds: list[int],
) -> _TierBlock:
    """Normalize a sweep YAML tier block into a :class:`_TierBlock`.

    Sprint 8 reads two new optional fields if present:
    ``num_ues`` (default ``1``) and ``allocators`` (default ``[]``).
    Single-UE blocks (``tier_a`` / ``tier_b``) never set these, so
    their materialization is byte-equivalent to Sprint 7. The
    multi-UE block (``tier_a_multiue``) sets both.

    Sprint 9.5 Phase B/C reads one more optional field:
    ``selective_target_ue_ids`` (default ``[]``). Empty preserves
    the v1.1 lockstep convention; a non-empty list of UE indices
    activates the selective-attacker materialization axis.
    """
    if raw_block is None:
        raw_block = {}
    return _TierBlock(
        name=name,
        channels=list(raw_block.get("channels") or []),
        attacks=list(raw_block.get("attacks") or []),
        baselines=list(raw_block.get("baselines") or []),
        traffic=list(raw_block.get("traffic") or []),
        mobility=list(raw_block.get("mobility") or []),
        seeds=[int(s) for s in seeds],
        num_ues=int(raw_block.get("num_ues", 1)),
        allocators=list(raw_block.get("allocators") or []),
        selective_target_ue_ids=[int(u) for u in (raw_block.get("selective_target_ue_ids") or [])],
    )


def _materialize_tier(
    tier: _TierBlock,
    *,
    configs_root: Path,
    mobility_index: dict[str, dict[str, Any]],
    n_slots: int,
    hdf5_compression: str | None,
    output_root: str,
) -> list[ScenarioSpec]:
    """Expand one tier block into a flat list of scenarios.

    Empty tiers (``smoke.yaml`` leaves ``tier_a`` empty) materialize
    to zero rows -- the caller concatenates Tier-A and Tier-B output
    to get the full sweep, and an empty tier simply contributes no
    rows.

    Sprint 8 adds a multi-UE branch: when ``tier.num_ues > 1``, the
    materializer additionally iterates over ``tier.allocators`` as
    an outermost-but-one axis (just inside ``channels``) and stamps
    ``num_ues`` and ``allocator`` onto every produced spec. Single-
    UE blocks (``num_ues == 1``, ``allocators == []``) materialize
    in exactly the Sprint 7 byte-equivalent shape: the allocator
    loop iterates once with ``allocator=None``.
    """
    if not tier.seeds or any(
        len(axis) == 0
        for axis in (
            tier.channels,
            tier.attacks,
            tier.baselines,
            tier.traffic,
            tier.mobility,
        )
    ):
        return []
    # Sprint 8: a multi-UE block with no allocators declared is a
    # degenerate empty grid -- skip it cleanly so the v1 build does
    # not crash on a half-filled YAML.
    if int(tier.num_ues) > 1 and not tier.allocators:
        return []

    scenarios: list[ScenarioSpec] = []

    # Pre-resolve per-tier component YAMLs once -- the inner loop
    # only does cheap dict copies / stamps.
    channel_cache: dict[str, dict[str, Any]] = {
        c: load_component_yaml("channels", c, configs_root) for c in tier.channels
    }
    baseline_cache: dict[str, dict[str, Any]] = {
        b: load_component_yaml("baselines", b, configs_root) for b in tier.baselines
    }
    traffic_cache: dict[str, dict[str, Any]] = {
        t: load_component_yaml("traffic", t, configs_root) for t in tier.traffic
    }

    # Attacks are a bit more involved because the sweep YAML may
    # carry per-attack overrides (the smoke YAML uses this).
    attack_cache: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = {}
    for entry in tier.attacks:
        name, override = _resolve_attack_entry(entry)
        attack_cache[name] = (load_component_yaml("attacks", name, configs_root), override)

    # Sprint 8: single-UE blocks have an empty allocators list and
    # iterate the allocator axis exactly once with allocator=None.
    # Multi-UE blocks iterate over their declared allocator names.
    # The materializer never reads allocator YAMLs from disk because
    # allocator selection is purely runtime construction (the runner
    # builds the PRBAllocator instance from the name); a sibling
    # configs/baselines/{pf,round_robin}.yaml exists for registry
    # bookkeeping only.
    allocator_axis: list[str | None] = [None] if int(tier.num_ues) == 1 else list(tier.allocators)

    # Sprint 9.5 Phase B/C: selective-attacker axis. An empty list
    # (the default for the v1.1 ``tier_a_multiue`` block) collapses
    # to ``[None]`` so the lockstep materialization is byte-equal
    # to the pre-Sprint-9.5 form. A non-empty list (the new
    # ``tier_a_multiue_selective_csi`` / ``..._spatial`` blocks)
    # iterates one integer per target UE as the outermost loop,
    # producing one spec per (target_ue_id, ...) tuple. Single-UE
    # tiers never set this; the materializer collapses the axis to
    # ``[None]`` and the field stays ``None`` on every spec.
    selective_axis: list[int | None]
    if int(tier.num_ues) > 1 and tier.selective_target_ue_ids:
        # Validate the indices fall inside [0, num_ues). A YAML
        # that declares ``selective_target_ue_ids: [4]`` on a
        # num_ues=4 block (valid indices 0..3) is a bug; fail fast
        # at materialization rather than producing shards whose
        # runner-side dispatch would silently skip the operator.
        for ue_idx in tier.selective_target_ue_ids:
            if int(ue_idx) < 0 or int(ue_idx) >= int(tier.num_ues):
                raise SweepLoadError(
                    f"sweep materializer: tier {tier.name} declares "
                    f"selective_target_ue_ids={tier.selective_target_ue_ids!r} but "
                    f"index {ue_idx} is out of range for num_ues={tier.num_ues} "
                    f"(valid indices are 0..{int(tier.num_ues) - 1})."
                )
        selective_axis = [int(u) for u in tier.selective_target_ue_ids]
    else:
        selective_axis = [None]

    # Strip the public-facing "_multiue" suffix from the tier name
    # so produced specs carry tier="A" (matching Sprint 7's tier
    # vocabulary). The multi-UE-ness is recoverable from the spec's
    # num_ues / allocator fields.
    tier_letter = tier.name.split("_", 1)[0]

    # Iterate axes in a stable order so two materializations of the
    # same sweep YAML produce byte-equal lists. Order matches the
    # axis declaration in v1.yaml: channels x attacks x baselines x
    # traffic x mobility x seeds, with strength expansion innermost.
    # Sprint 8: the allocator axis sits between channels and attacks
    # so multi-UE specs are grouped by (channel, allocator) for
    # downstream stratified analyses.
    # Sprint 9.5: the selective-target-UE axis sits OUTSIDE the
    # allocator axis so selective-attacker shards are grouped by
    # (channel, target_ue_id, allocator, attack, ...) which is the
    # natural stratification for the per-UE differentiated analysis
    # in jain_fairness.py.
    for ch_name in tier.channels:
        ch_cfg = channel_cache[ch_name]
        for selective_ue_id in selective_axis:
            for allocator_name in allocator_axis:
                for attack_entry in tier.attacks:
                    atk_name, override = _resolve_attack_entry(attack_entry)
                    atk_cfg, _ = attack_cache[atk_name]
                    # Sprint 9.5 Phase B/C: the "null on target UE
                    # only" leg is byte-equivalent to the all-UE
                    # null lockstep leg, so we elide the selective
                    # ID for null attacks. This avoids producing
                    # one-per-target duplicate null shards. Caller
                    # diagnostics (Jain spared-UE CIs) reference
                    # the matched lockstep null leg explicitly.
                    effective_sel = None if str(atk_name) == "null" else selective_ue_id
                    for bl_name in tier.baselines:
                        bl_cfg = baseline_cache[bl_name]
                        for tr_name in tier.traffic:
                            tr_cfg = traffic_cache[tr_name]
                            for mob_name in tier.mobility:
                                if mob_name not in mobility_index:
                                    raise SweepLoadError(
                                        f"sweep materializer: tier {tier.name} references "
                                        f"unknown mobility profile {mob_name!r}; declared "
                                        f"profiles are {sorted(mobility_index)!r}"
                                    )
                                mobility = mobility_index[mob_name]
                                ch_cfg_overlaid, overlay = _maybe_overlay_mobility(ch_cfg, mobility)
                                for seed in tier.seeds:
                                    scenarios.extend(
                                        _expand_strength_axis(
                                            tier=tier_letter,
                                            channel_name=ch_name,
                                            channel_cfg=ch_cfg_overlaid,
                                            attack_name=atk_name,
                                            attack_cfg=atk_cfg,
                                            attack_override=override,
                                            baseline_name=bl_name,
                                            baseline_cfg=bl_cfg,
                                            traffic_name=tr_name,
                                            traffic_cfg=tr_cfg,
                                            mobility_name=mob_name,
                                            mobility_overlay=overlay,
                                            seed=int(seed),
                                            n_slots=int(n_slots),
                                            hdf5_compression=hdf5_compression,
                                            output_root=output_root,
                                            num_ues=int(tier.num_ues),
                                            allocator=allocator_name,
                                            selective_target_ue_id=effective_sel,
                                        )
                                    )
    return scenarios


def _expand_strength_axis(
    *,
    tier: str,
    channel_name: str,
    channel_cfg: dict[str, Any],
    attack_name: str,
    attack_cfg: dict[str, Any],
    attack_override: dict[str, Any] | None,
    baseline_name: str,
    baseline_cfg: dict[str, Any],
    traffic_name: str,
    traffic_cfg: dict[str, Any],
    mobility_name: str,
    mobility_overlay: tuple[float, float] | None,
    seed: int,
    n_slots: int,
    hdf5_compression: str | None,
    output_root: str,
    num_ues: int = 1,
    allocator: str | None = None,
    selective_target_ue_id: int | None = None,
) -> list[ScenarioSpec]:
    """Inner-most axis: expand strength_grid (or codebook_sweep).

    Sprint 8 forwards the new ``num_ues`` and ``allocator`` fields
    onto every produced :class:`ScenarioSpec` without otherwise
    affecting the strength-grid expansion logic.

    Sprint 9.4 adds two attack-specific outer-loop axes:

    * ``oscillatory_period_slots`` (active when
      ``attack_name == "oscillatory"`` and the YAML carries a
      ``period_grid`` list). Iterates the period axis as the
      outer loop and the strength_grid as the inner loop. For
      every other attack the axis collapses to a single
      ``None`` iteration with no scenario_id segment.
    * ``targeted_tail_predicate_k`` (active when
      ``attack_name == "targeted_tail"`` and the YAML carries a
      ``predicate_k_grid`` list). Same pattern: outer loop on
      predicate-k, inner loop on strength_grid.

    Iteration order. For oscillatory, the loop is
    ``for period in period_grid: for strength in strength_grid:``;
    for targeted_tail it is
    ``for k in predicate_k_grid: for strength in strength_grid:``.
    The v1.1 oscillatory grid had a single implicit
    ``period_slots=4`` and the v1.1 targeted_tail grid had a
    single implicit ``predicate_k=3``, so the materializer's
    output enumeration enumerates each v1.1 scenario at the same
    relative position it occupied pre-Sprint-9.4 plus extra
    scenarios at non-default axis values. The
    ``--resume`` discipline + the scenario_id elision at
    default axis values together guarantee that v1.1 shards
    stay byte-equal.

    PMI branch (codebook_sweep) is untouched by the Sprint 9.4
    axes but IS forwarded the Sprint 9.5
    ``selective_target_ue_id`` because PMI tampering is one of the
    Phase C attacks.

    Sprint 9.5 Phase B/C forwards the ``selective_target_ue_id``
    field onto every produced spec. ``None`` (the default)
    preserves v1.1 byte-equality; an integer marks the spec as
    a selective-attacker scenario where only one UE in the multi-
    UE shard carries the attack operator.
    """
    strength_field = str(attack_cfg.get("strength_field", "strength_db"))

    # PMI uses codebook_sweep instead of strength_grid by convention.
    # The override pathway is still respected: a smoke override on a
    # PMI attack would still expand through this branch but only if
    # the override does not carry a strength_grid override. The
    # default smoke YAML does not exercise PMI, so this branch uses
    # the attack YAML's codebook_sweep when present.
    is_pmi = (
        attack_name == "pmi_randomize"
        and "codebook_sweep" in attack_cfg
        and (attack_override is None or "strength_grid" not in attack_override)
    )

    out: list[ScenarioSpec] = []
    if is_pmi:
        sweep = list(attack_cfg["codebook_sweep"])
        for entry in sweep:
            stamped, idx = _stamp_pmi_codebook(attack_cfg, entry, seed)
            out.append(
                ScenarioSpec(
                    tier=tier,
                    channel_name=channel_name,
                    channel_cfg=channel_cfg,
                    attack_name=attack_name,
                    attack_cfg=stamped,
                    strength_value=int(idx),
                    strength_field="codebook_index",
                    baseline_name=baseline_name,
                    baseline_cfg=_stamp_baseline(baseline_cfg, seed),
                    traffic_name=traffic_name,
                    traffic_cfg=traffic_cfg,
                    mobility_name=mobility_name,
                    mobility_overlay=mobility_overlay,
                    seed=int(seed),
                    n_slots=int(n_slots),
                    hdf5_compression=hdf5_compression,
                    output_root=output_root,
                    num_ues=int(num_ues),
                    allocator=allocator,
                    selective_target_ue_id=selective_target_ue_id,
                )
            )
        return out

    # Sprint 9.4 cross-product axes. For every non-oscillatory
    # / non-targeted-tail attack these collapse to ``[None]`` and
    # the loop body runs exactly once with the v1.1-equivalent
    # ``None`` sentinel stamped onto the spec. The axes are
    # resolved from the *unstripped* attack_cfg (so the helpers
    # can read ``period_grid`` / ``predicate_k_grid`` / their
    # defaults), but the per-scenario ``attack_cfg`` that flows
    # into the stamp ladder is the *stripped* copy -- this is what
    # preserves gate (g) byte-equality on the v1.1 intersection
    # scenarios (oscillatory at period_slots == 4 and targeted_tail
    # at predicate.k == 3), whose provenance.json must remain
    # byte-equivalent to v1.1.
    period_grid, period_default = _oscillatory_period_axis(attack_name, attack_cfg)
    predicate_k_grid, _predicate_k_default = _targeted_tail_predicate_k_axis(
        attack_name, attack_cfg
    )
    stripped_attack_cfg = _strip_sweep_axis_directives(attack_cfg)

    grid = _strength_grid(attack_cfg, attack_override)
    for period_val in period_grid:
        for k_val in predicate_k_grid:
            # Stamp the stripped attack_cfg copy with the period
            # / predicate-k for this outer-axis iteration. The
            # stamps are idempotent on non-oscillatory /
            # non-targeted-tail attacks because the helpers'
            # callers only activate them when ``period_val is
            # not None`` or ``k_val is not None``.
            cfg_with_axes = stripped_attack_cfg
            if period_val is not None:
                cfg_with_axes = _stamp_period_slots(cfg_with_axes, int(period_val))
            if k_val is not None:
                cfg_with_axes = _stamp_predicate_k(cfg_with_axes, int(k_val))
            for sval in grid:
                stamped = _stamp_attack_operator(cfg_with_axes, sval, strength_field, seed)
                if isinstance(sval, int | float):
                    stamped_val: int | float = sval
                else:
                    stamped_val = 0
                # The ScenarioSpec carries the axis values as
                # ``None`` whenever the attack does not participate
                # in that axis (i.e. ``period_default is None``),
                # AND whenever the YAML did not declare a grid
                # (in which case the helper returns
                # ``([default], default)`` and we still pass the
                # default value through so downstream consumers
                # like the manifest scenario_tuple have a concrete
                # int rather than ``None``). The scenario_id formatter
                # elides the segment when the value equals the
                # default, so the v1.1 byte-equality contract holds
                # either way.
                spec_period: int | None
                spec_k: int | None
                if period_default is None:
                    # Attack is not oscillatory -- keep the spec
                    # field None to mark "this axis is inapplicable
                    # to this attack". Manifest readers can then
                    # distinguish "oscillatory but at the default"
                    # (int) from "non-oscillatory attack" (None).
                    spec_period = None
                else:
                    spec_period = int(period_val) if period_val is not None else None
                if _predicate_k_default is None:
                    spec_k = None
                else:
                    spec_k = int(k_val) if k_val is not None else None
                out.append(
                    ScenarioSpec(
                        tier=tier,
                        channel_name=channel_name,
                        channel_cfg=channel_cfg,
                        attack_name=attack_name,
                        attack_cfg=stamped,
                        strength_value=stamped_val,
                        strength_field=strength_field,
                        baseline_name=baseline_name,
                        baseline_cfg=_stamp_baseline(baseline_cfg, seed),
                        traffic_name=traffic_name,
                        traffic_cfg=traffic_cfg,
                        mobility_name=mobility_name,
                        mobility_overlay=mobility_overlay,
                        seed=int(seed),
                        n_slots=int(n_slots),
                        hdf5_compression=hdf5_compression,
                        output_root=output_root,
                        num_ues=int(num_ues),
                        allocator=allocator,
                        oscillatory_period_slots=spec_period,
                        targeted_tail_predicate_k=spec_k,
                        selective_target_ue_id=selective_target_ue_id,
                    )
                )
    return out


def materialize_sweep(
    sweep_cfg: dict[str, Any],
    *,
    configs_root: Path,
) -> list[ScenarioSpec]:
    """Top-level materializer.

    Reads the resolved sweep YAML dict and returns a flat list of
    :class:`ScenarioSpec` rows -- Tier-A first, then Tier-B, in
    declaration order.

    Parameters
    ----------
    sweep_cfg
        Parsed sweep YAML (typically from :func:`load_sweep_yaml`).
    configs_root
        Path to the ``configs/`` directory. Component YAMLs are
        resolved relative to this path.

    Returns
    -------
    list[ScenarioSpec]
        Flat list of scenarios in stable, deterministic order. Two
        consecutive calls with the same inputs produce byte-equal
        outputs.

    Raises
    ------
    SweepLoadError
        If the sweep YAML or any referenced component YAML is
        malformed.
    """
    n_slots = int(sweep_cfg.get("n_slots", 200))
    output_root = str(sweep_cfg.get("output_root", "dataset/wheatley_csi/manifests/v1/"))
    hdf5_compression_raw = sweep_cfg.get("hdf5_compression", "gzip")
    hdf5_compression: str | None = (
        None if hdf5_compression_raw is None else str(hdf5_compression_raw)
    )

    seeds_a = list(sweep_cfg.get("seeds_tier_a") or [])
    seeds_b = list(sweep_cfg.get("seeds_tier_b") or [])
    # Sprint 8: distinct seed list for the multi-UE block. Defaults
    # to the single-UE Tier-A seeds if absent so a sweep YAML that
    # adds a tier_a_multiue block without spelling out the seeds
    # still materializes -- this keeps the smoke YAML's "no
    # tier_a_multiue at all" contract working without forcing a
    # placeholder seed list.
    seeds_a_multiue = list(sweep_cfg.get("seeds_tier_a_multiue") or seeds_a)
    # Sprint 9.5 Phase B/C: distinct seed list for the selective-
    # attacker multi-UE blocks. Defaults to the lockstep multi-UE
    # seeds if absent so a sweep YAML that adds the selective
    # blocks without spelling out the seeds still materializes.
    # The Phase B spec (DEVELOPMENT.md Sprint 9.5 Phase B) calls
    # for 5 seeds on the selective block; the v1.yaml block sets
    # this explicitly to ``[0, 1, 2, 3, 4]``.
    seeds_a_multiue_selective = list(
        sweep_cfg.get("seeds_tier_a_multiue_selective") or seeds_a_multiue
    )
    # Sprint 9.3 Phase A: distinct seed list for the Tier-B MIMO
    # block. Defaults to the single-UE Tier-B seeds if absent so a
    # sweep YAML that adds a tier_b_mimo block without spelling out
    # the seeds still materializes -- this preserves the smoke /
    # dryrun YAML's "no tier_b_mimo at all" contract without
    # forcing a placeholder seed list.
    seeds_b_mimo = list(sweep_cfg.get("seeds_tier_b_mimo") or seeds_b)

    mobility_index = _validate_mobility_profiles(list(sweep_cfg.get("mobility_profiles") or []))

    tier_a = _build_tier_block("A", sweep_cfg.get("tier_a"), seeds_a)
    tier_b = _build_tier_block("B", sweep_cfg.get("tier_b"), seeds_b)
    # Sprint 8: a third tier block. The internal name carries the
    # ``_multiue`` suffix so :func:`_materialize_tier` can tell the
    # blocks apart (in particular the diagnostic in the
    # SweepLoadError messages); the produced specs strip the suffix
    # and stamp ``tier="A"`` so downstream filters that expect
    # tier in {A, B} still match.
    tier_a_multiue = _build_tier_block(
        "A_multiue", sweep_cfg.get("tier_a_multiue"), seeds_a_multiue
    )
    # Sprint 9.3 Phase A: a fourth tier block. Follows the same
    # internal-suffix convention as ``A_multiue``: the internal name
    # ``B_mimo`` carries the suffix; :func:`_materialize_tier`
    # strips it via ``tier.name.split("_", 1)[0]`` so produced specs
    # stamp ``tier="B"`` and ``num_ues=1`` (single-UE). The block
    # exists to keep the new RI/PMI scenarios on TDL-C/TDL-D
    # separable from the standard tier_b CSI-only scenarios without
    # extending tier_b's attack list in place (which would silently
    # change the existing tier_b scenario set under any future
    # regen).
    tier_b_mimo = _build_tier_block("B_mimo", sweep_cfg.get("tier_b_mimo"), seeds_b_mimo)

    # Sprint 9.5 Phase B/C: two new tier blocks for the selective-
    # attacker multi-UE materialization. ``tier_a_multiue_selective_csi``
    # carries Phase B's CSI-only attacks (over_report, under_report,
    # oscillatory) on the rebuilt urban_canyon_multiue channel with
    # the selective-attacker convention; only the targeted UE
    # carries the operator, the other UEs see ``NullAttack``.
    # ``tier_a_multiue_selective_spatial`` carries Phase C's
    # RI/PMI attacks (ri_inflate, pmi_randomize) on the rank-2
    # urban_canyon_multiue (ue_rank=2 enabled in the channel YAML).
    # Phase C is conditional: if its preconditions (G7, Phase A,
    # Phase B null-leg non-flatness) do not all hold, the operator
    # leaves the selective_spatial block empty in v1.yaml and the
    # block materializes to zero rows (empty channels list ->
    # ``_materialize_tier`` returns []).
    tier_a_multiue_selective_csi = _build_tier_block(
        "A_multiue_selective_csi",
        sweep_cfg.get("tier_a_multiue_selective_csi"),
        seeds_a_multiue_selective,
    )
    tier_a_multiue_selective_spatial = _build_tier_block(
        "A_multiue_selective_spatial",
        sweep_cfg.get("tier_a_multiue_selective_spatial"),
        seeds_a_multiue_selective,
    )

    scenarios: list[ScenarioSpec] = []
    scenarios.extend(
        _materialize_tier(
            tier_a,
            configs_root=configs_root,
            mobility_index=mobility_index,
            n_slots=n_slots,
            hdf5_compression=hdf5_compression,
            output_root=output_root,
        )
    )
    scenarios.extend(
        _materialize_tier(
            tier_b,
            configs_root=configs_root,
            mobility_index=mobility_index,
            n_slots=n_slots,
            hdf5_compression=hdf5_compression,
            output_root=output_root,
        )
    )
    scenarios.extend(
        _materialize_tier(
            tier_a_multiue,
            configs_root=configs_root,
            mobility_index=mobility_index,
            n_slots=n_slots,
            hdf5_compression=hdf5_compression,
            output_root=output_root,
        )
    )
    scenarios.extend(
        _materialize_tier(
            tier_b_mimo,
            configs_root=configs_root,
            mobility_index=mobility_index,
            n_slots=n_slots,
            hdf5_compression=hdf5_compression,
            output_root=output_root,
        )
    )
    # Sprint 9.5 Phase B/C selective blocks. Order matches the
    # natural dependency: Phase B (CSI) before Phase C (spatial)
    # so a partial-regen reviewer reads the manifest in dependency
    # order.
    scenarios.extend(
        _materialize_tier(
            tier_a_multiue_selective_csi,
            configs_root=configs_root,
            mobility_index=mobility_index,
            n_slots=n_slots,
            hdf5_compression=hdf5_compression,
            output_root=output_root,
        )
    )
    scenarios.extend(
        _materialize_tier(
            tier_a_multiue_selective_spatial,
            configs_root=configs_root,
            mobility_index=mobility_index,
            n_slots=n_slots,
            hdf5_compression=hdf5_compression,
            output_root=output_root,
        )
    )
    return scenarios
