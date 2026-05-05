"""PMI-randomization attack (Phase 3 Sprint 1).

Implements a precoder-tampering attack class added to the threat
model in Phase 3 Sprint 0 (``docs/threat_model.md`` Sec. 5.1
variants block). The adversary draws a uniformly random PMI index
from the codebook conditioned on the current RI, leaving CQI / SINR
and the rank field untouched::

    PMI_hat_t ~ Uniform(codebook(RI_t))

Effect on the scheduler: the gNB applies a precoder mismatched
to the actual channel eigenstructure, producing per-layer SINR
deficits and BLER spikes even when the rank and SINR report appear
plausible. Like :mod:`attacks.ri_inflate` /
:mod:`attacks.ri_deflate`, this is a code path that vanilla
CQI-agnostic SALAD does *not* govern: PMI selection feeds the
precoder, not the scalar effective SINR estimate. The verifier in
Phase 5 must therefore detect this attack via spatial-channel
plausibility rather than scalar SINR residuals.

Codebook configuration
----------------------
The 5G NR type-1 single-panel codebook in TS 38.214 Sec. 5.2.2.2
indexes precoders by ``(RI, PMI)`` pairs. The number of valid PMI
indices per RI varies with the antenna-port count; the operator
accepts a ``codebook_sizes`` argument so the harness's per-cell
config can declare the exact codebook in use without this module
hard-coding the spec table. Two convenient defaults are shipped:

* ``"siso"`` -- ``{1: 1}``. The trivial codebook: only PMI ``0``
  is valid for rank 1, so the attack is a forced no-op. Useful as
  a regression check that the SISO Phase 2 harness (``ri = 1``,
  ``pmi = 0`` always) is correctly handled.
* ``"type1_4port"`` -- a representative subset of the 4-port
  type-1 single-panel codebook. The exact integer counts here are
  chosen for sweep-grid consistency rather than spec faithfulness;
  Phase 3 Sprint 4's MIMO scenes carry their own canonical
  codebook config.

If the operator picks the same PMI as the honest report (which can
happen on a non-trivial codebook when the uniform draw lands on
the honest index), the attacked report is field-equal to the honest
one. The injector still flags the slot as ``is_attacked=False`` in
that case because :class:`feedback.csi_report.CSIReport` equality
compares all fields. This is the correct behavior: a tampering
event that picked the honest index by chance produced no
observable perturbation, and the verifier's ground-truth label
should reflect that.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from attacks.base import AttackContext, AttackOperator, replace_pmi

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["PMIRandomizeAttack", "default_codebook_sizes"]


def default_codebook_sizes(name: str) -> dict[int, int]:
    """Return a small canonical codebook-size map keyed on RI.

    Parameters
    ----------
    name
        ``"siso"`` -- ``{1: 1}`` (forced no-op).
        ``"type1_4port"`` -- ``{1: 4, 2: 4, 3: 4, 4: 1}`` (a
        representative 4-port type-1 single-panel slice).

    Returns
    -------
    dict[int, int]
        Mapping ``ri -> number_of_valid_pmi_indices``. The PMI
        indices for each rank are then ``0..codebook_sizes[ri]-1``.
    """
    if name == "siso":
        return {1: 1}
    if name == "type1_4port":
        return {1: 4, 2: 4, 3: 4, 4: 1}
    raise ValueError(
        f"Unknown PMI codebook preset: {name!r}. Pass a custom codebook_sizes dict instead."
    )


@dataclass
class PMIRandomizeAttack(AttackOperator):
    """Randomize the reported PMI on every slot.

    Parameters
    ----------
    codebook_sizes
        Mapping ``ri -> codebook_size`` declaring the number of
        valid PMI indices for each rank. Indices are drawn
        uniformly from ``range(codebook_sizes[ri])``. An RI that is
        not present in the map produces a ``ValueError`` at apply
        time so the harness fails loudly rather than silently
        passing the honest report through.
    seed
        Optional integer seed for the per-operator NumPy
        ``Generator``. ``None`` means "fresh non-reproducible
        seed". The standard Phase 3 sweep always passes an integer
        seed so paired runs are reproducible.

    Notes
    -----
    Stateful: the operator owns a NumPy ``Generator``. Two paired
    runs that share the same ``seed`` produce identical PMI draw
    sequences. Constructing one operator instance per leg (which
    the paired-experiment runner does) is the correct discipline.
    """

    codebook_sizes: dict[int, int] = field(default_factory=lambda: {1: 1})
    seed: int | None = None
    name: str = "pmi_randomize"

    def __post_init__(self) -> None:
        if not isinstance(self.codebook_sizes, dict) or not self.codebook_sizes:
            raise ValueError(
                "PMIRandomizeAttack.codebook_sizes must be a non-empty "
                f"dict of {{ri: codebook_size}}; got {self.codebook_sizes!r}."
            )
        for ri, sz in self.codebook_sizes.items():
            if int(ri) < 1:
                raise ValueError(
                    f"PMIRandomizeAttack.codebook_sizes keys (RI) must be >= 1; got {ri}."
                )
            if int(sz) < 1:
                raise ValueError(
                    f"PMIRandomizeAttack.codebook_sizes values (codebook "
                    f"sizes) must be >= 1; got {sz} for RI={ri}."
                )
        # Coerce key/value types so a YAML-loaded config with
        # string keys behaves identically to a programmatic dict.
        coerced = {int(k): int(v) for k, v in self.codebook_sizes.items()}
        object.__setattr__(self, "codebook_sizes", coerced)
        # Allocate the per-operator RNG. Using np.random.default_rng
        # rather than np.random.RandomState because the former is
        # the modern API and shares no state with global numpy
        # randomness, which preserves paired-run isolation.
        rng = np.random.default_rng(self.seed)
        object.__setattr__(self, "_rng", rng)

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        del context
        ri_int = int(honest.ri)
        if ri_int not in self.codebook_sizes:
            raise ValueError(
                f"PMIRandomizeAttack: honest RI={ri_int} has no entry "
                f"in codebook_sizes={self.codebook_sizes}. The harness "
                "must declare a codebook size for every RI it produces."
            )
        cb_size = int(self.codebook_sizes[ri_int])
        if cb_size <= 1:
            # Trivial codebook: only one valid PMI (always 0). The
            # attack is a forced no-op for this rank. We still draw
            # to keep the per-operator RNG advance count predictable
            # across paired runs (so two legs that share a seed and
            # differ only in honest RI produce comparable RNG
            # trajectories).
            _ = int(self._rng.integers(low=0, high=1))
            return honest
        new_pmi = int(self._rng.integers(low=0, high=cb_size))
        if new_pmi == int(honest.pmi):
            # Uniform draw landed on the honest index: no
            # observable perturbation. Return ``honest`` directly so
            # the injector's ``is_attacked is not honest`` check is
            # accurate.
            return honest
        return replace_pmi(honest, pmi=new_pmi)

    @property
    def attack_label(self) -> str:
        """Codebook-suffixed label, e.g. ``"pmi_randomize.cb4"``.

        We surface the largest codebook size in the configuration
        because that is the parameter that bounds the PMI entropy
        the operator can inject; the per-RI breakdown is captured
        in the trace's ``run_metadata`` rather than in the label.
        """
        max_cb = max(self.codebook_sizes.values())
        return f"{self.name}.cb{max_cb}"
