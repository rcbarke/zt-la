"""Rank-inflation attack (Phase 3 Sprint 1).

Implements the RI-shift variant of threat model Sec. 5.1: the
adversary inflates the reported Rank Indicator while leaving CQI /
SINR untouched. Per the spec::

    RI_hat_t = min(RI_max, RI_t + Delta_r)

Effect on the scheduler: the gNB believes the channel supports more
spatial layers than it actually does and selects an aggressive rank
configuration. Under multi-rank transmission the per-layer SINR is
split between the (real) ranks the channel supports and the
(spurious) ranks the report claims, producing a per-layer SINR
deficit, BLER spikes on the spurious layers, and HARQ
retransmissions. Critically, this is a code path that vanilla
CQI-agnostic SALAD does *not* govern -- SALAD operates on the
scalar effective SINR, not the rank field -- so this operator is
the empirical anchor for Phase 3's RI-tampering evaluation against
SALAD.

Composability with CSI attacks
------------------------------
:class:`RIInflateAttack` is composable with
:class:`attacks.over_report.OverReportAttack` via
:class:`attacks.composite.CompositeAttack`. The joint operator
:class:`composite{over_report, ri_inflate}` realizes the full
formalization in ``docs/threat_model.md`` Sec. 5.1: both
``sinr_reconstructed_db`` and ``ri`` are shifted upward in the same
slot, modeling a malicious-UE policy that inflates every
favourable-direction field at once.

Bounds
------
The operator clips at ``min(ri_max, ri + strength)``. ``ri_max`` is
configurable per scenario; the Phase 3 multi-rank runner sets it
from the cell's antenna configuration (typically 4 for the type-1
single-panel codebook with 4 antenna ports, 8 for higher-end
deployments). The default is ``4`` so the operator is usable
unchanged in the SISO Phase 2 harness (where ``ri = 1`` always)
without producing a no-op every slot: a strength-3 inflation on a
``ri=1`` honest report yields ``ri=4`` on the attacked report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from attacks.base import AttackContext, AttackOperator, replace_ri

if TYPE_CHECKING:  # pragma: no cover - type-check-only imports
    from feedback.csi_report import CSIReport

__all__ = ["RIInflateAttack"]


@dataclass
class RIInflateAttack(AttackOperator):
    """Inflate the reported RI by ``+strength`` on every slot.

    Parameters
    ----------
    strength
        Non-negative integer rank delta. The post-attack RI is
        ``min(ri_max, honest.ri + strength)``. ``strength=0`` is
        permitted and produces an unconditional no-op (useful as a
        sanity check that the operator is correctly registered;
        :class:`attacks.null.NullAttack` is the canonical zero
        baseline because it is also RNG-free).
    ri_max
        Upper bound for the post-attack RI. Defaults to ``4`` to
        match the type-1 single-panel codebook with 4 antenna
        ports. The Phase 3 multi-rank runner overrides this from
        the cell config.

    Notes
    -----
    Stateless: like :class:`attacks.over_report.OverReportAttack`,
    this operator's behavior depends only on its construction
    arguments, so two paired runs sharing a config produce
    bit-identical results.
    """

    strength: int = 1
    ri_max: int = 4
    name: str = "ri_inflate"

    def __post_init__(self) -> None:
        if int(self.strength) < 0:
            raise ValueError(
                f"RIInflateAttack.strength must be >= 0; got "
                f"{self.strength}. For the symmetric attack use "
                "RIDeflateAttack."
            )
        if int(self.ri_max) < 1:
            raise ValueError(
                f"RIInflateAttack.ri_max must be >= 1; got "
                f"{self.ri_max}. A maximum rank of 0 is degenerate."
            )
        # Coerce to int explicitly so floats from YAML configs are
        # caught here rather than later in the clipping arithmetic.
        object.__setattr__(self, "strength", int(self.strength))
        object.__setattr__(self, "ri_max", int(self.ri_max))

    def apply(
        self,
        honest: CSIReport,
        *,
        context: AttackContext,
    ) -> CSIReport:
        # RI-inflation is stateless across slots; ``context`` is
        # accepted for protocol uniformity but unused.
        del context
        new_ri = min(int(self.ri_max), int(honest.ri) + int(self.strength))
        if new_ri == int(honest.ri):
            # No-op slot: the honest report is already at or above
            # the configured ceiling. Return ``honest`` directly so
            # the injector's ``is_attacked is not honest`` check
            # remains accurate (no spurious "attacked" label on a
            # field-equal report).
            return honest
        return replace_ri(honest, ri=new_ri)

    @property
    def attack_label(self) -> str:
        """Strength-suffixed label, e.g. ``"ri_inflate.dr2"``.

        The ``dr`` prefix mirrors the spec's ``Delta_r`` notation
        and disambiguates the integer rank delta from the dB shift
        in CSI-attack labels (e.g. ``"over_report.6dB"``).
        """
        return f"{self.name}.dr{self.strength}"
