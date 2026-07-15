"""Zero-Trust CSI Verifier -- Mixture-of-Experts detector (Phase 5 Sprint 5.2).

Implements the intrusion-detection stage ``z_t = V_phi(x_hat_t, x_t^gNB,
h_t, o_t)`` (manuscript Sec. III) as a **Mixture-of-Experts anomaly-detection
ensemble**. Each expert consumes one disjoint gNB-observable evidence
stream (the five :data:`verifier.features.FEATURE_STREAMS`), and a gating
network mixes their per-slot anomaly probabilities into a single trust
score ``z_t`` (higher = lower trust). The disjoint-stream construction is
the paper's graceful-degradation argument: when one evidence stream is
attacked, absent, or ablated, the fused detector renormalizes over the
surviving experts instead of collapsing.

Experts (one per stream, in :data:`verifier.ablations.STREAM_ORDER`)
--------------------------------------------------------------------
* :class:`ChannelRefExpert`         -- ``channel_ref`` (oracle SINR residual).
* :class:`SpatialPlausibilityExpert`-- ``four_stage_spatial`` (RI/PMI).
* :class:`ReportedExpert`           -- ``reported`` (CQI/PMI temporal jumps).
* :class:`HarqBlerExpert`           -- ``harq_bler`` (ACK/NACK surprise, RUE).
* :class:`ControllerStateExpert`    -- ``controller_state`` (OLLA/SALAD drift).

Design constraints
------------------
* **O-DU-resident latency (RQ5).** Shallow single-hidden-layer MLP experts
  and a shallow gate -- no recurrence. The causal window already lives in
  the features (Sprint 5.1), mirroring LOLLA's feedforward-with-history
  choice, so the detector stays small enough to measure a per-slot compute
  envelope in Phase 8. The Sprint R1.4 item-5b sibling
  (``VerifierConfig.harq_history`` in {5, 10, 20}) keeps this constraint:
  it only widens the ``HarqBlerExpert`` input to the explicit causal
  history vector -- still no RNN (a GRU is considered only at R3.3, and
  only with the RQ5 latency cost quantified).
* **Ablation-native.** The forward pass accepts a per-expert
  ``stream_mask`` (from :func:`verifier.ablations.stream_active_mask`).
  Masked experts have their evidence zeroed *and* their gate weight forced
  to zero before the softmax renormalizes, so one architecture realizes
  every cell of the manuscript Sec. VI ablation grid with identical weights
  elsewhere.
* **Interpretable.** The forward pass returns the fused trust plus the
  per-expert anomaly probabilities and gate weights, so Phase-6 stratified
  eval can attribute a detection to a stream (which is the whole point of
  the ablation grid).

Import discipline
-----------------
This module imports torch at load time. That is allowed because
``verifier/__init__.py`` does **not** import it: ``import verifier`` stays
torch-free (``OFFLINE_DEFENSE.md`` Sec. 0.5) and only the training/eval
drivers -- which need torch anyway -- do ``from verifier.models import
ZTCSIVerifier``. The evidence-stream partition and the ablation masks are
imported from the torch-free :mod:`verifier.features` /
:mod:`verifier.ablations` so the architecture derives its dims from the
single feature contract rather than hard-coding them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from verifier.ablations import STREAM_ORDER, stream_active_mask
from verifier.features import (
    HARQ_HISTORY_WINDOWS,
    ORACLE_MEDIATED_STREAMS,
    feature_names_for,
    feature_streams_for,
)

__all__ = [
    "EXPERT_STREAMS",
    "ChannelRefExpert",
    "ControllerStateExpert",
    "GatingNetwork",
    "HarqBlerExpert",
    "ReportedExpert",
    "SpatialPlausibilityExpert",
    "VerifierConfig",
    "VerifierOutput",
    "ZTCSIVerifier",
]


#: Manuscript expert display-name -> evidence stream, ordered by
#: :data:`verifier.ablations.STREAM_ORDER` (the gate/index order). The
#: :class:`ZTCSIVerifier` builds one expert per entry and keys its
#: ``ModuleDict`` by stream so state-dict keys are stable and readable.
EXPERT_STREAMS: dict[str, str] = {
    "ChannelRefExpert": "channel_ref",
    "SpatialPlausibilityExpert": "four_stage_spatial",
    "ReportedExpert": "reported",
    "HarqBlerExpert": "harq_bler",
    "ControllerStateExpert": "controller_state",
}


_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


@dataclass(frozen=True)
class VerifierConfig:
    """Hyperparameters for the MoE detector.

    Kept deliberately small (RQ5 latency envelope). ``seed`` makes weight
    initialization reproducible so the Sprint 5.3 trainer and its
    byte-equality re-run gate get deterministic checkpoints.

    Attributes
    ----------
    expert_hidden
        Hidden width of each single-hidden-layer expert MLP.
    gate_hidden
        Hidden width of the gating MLP.
    activation
        One of ``{"relu", "gelu", "tanh"}``.
    dropout
        Dropout probability inside experts/gate. Default ``0.0`` keeps
        inference deterministic without an explicit ``eval()`` call.
    seed
        If set, initialize all module weights under this seed (via a
        forked RNG so the global stream is untouched).
    harq_history
        Sprint R1.4 item-5b flag. ``None`` (default) builds the frozen
        v1 17-feature detector, byte-identical to pre-R1.4 checkpoints.
        An entry of :data:`verifier.features.HARQ_HISTORY_WINDOWS`
        (5/10/20) builds the sibling detector whose ``HarqBlerExpert``
        consumes the causal history vector instead of the three scalar
        summaries (same shallow MLP expert, wider input; no recurrence).
        Must match the ``harq_history`` the feature bundle was built
        with -- the forward pass fail-louds on a width mismatch.
    """

    expert_hidden: int = 16
    gate_hidden: int = 16
    activation: str = "relu"
    dropout: float = 0.0
    seed: int | None = None
    harq_history: int | None = None

    def __post_init__(self) -> None:
        if self.activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {sorted(_ACTIVATIONS)!r}, got {self.activation!r}"
            )
        if self.expert_hidden < 1 or self.gate_hidden < 1:
            raise ValueError("expert_hidden and gate_hidden must be >= 1")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.harq_history is not None and self.harq_history not in HARQ_HISTORY_WINDOWS:
            raise ValueError(
                f"harq_history must be None or one of {HARQ_HISTORY_WINDOWS!r}, "
                f"got {self.harq_history!r}"
            )

    def feature_names(self) -> tuple[str, ...]:
        """Ordered feature contract this config binds to (R1.4-aware)."""
        return feature_names_for(self.harq_history)

    def feature_streams(self) -> dict[str, tuple[str, ...]]:
        """Feature -> stream partition this config binds to (R1.4-aware)."""
        return feature_streams_for(self.harq_history)

    def expert_dims(self) -> dict[str, int]:
        """Input dim per expert (== stream feature count), in stream order."""
        streams = self.feature_streams()
        return {stream: len(streams[stream]) for stream in STREAM_ORDER}


@dataclass(frozen=True)
class VerifierOutput:
    """Forward-pass result of :class:`ZTCSIVerifier`.

    Attributes
    ----------
    trust
        ``(B,)`` fused trust score ``z_t`` in ``[0, 1]`` (higher = lower
        trust; a false accept is ``z_t < theta`` on a tampered slot).
    expert_scores
        ``(B, n_experts)`` per-expert anomaly probability ``sigmoid(s_k)``,
        columns in :data:`verifier.ablations.STREAM_ORDER`.
    gate_weights
        ``(B, n_experts)`` mixing weights (rows sum to 1 over *active*
        experts; masked experts are exactly 0).
    expert_logits
        ``(B, n_experts)`` raw expert logits (pre-sigmoid), for training
        losses that prefer logits.
    """

    trust: torch.Tensor
    expert_scores: torch.Tensor
    gate_weights: torch.Tensor
    expert_logits: torch.Tensor


class _ExpertMLP(nn.Module):
    """Shallow single-hidden-layer anomaly-scoring head for one stream.

    Maps a stream's ``(B, d_in)`` feature block to a ``(B, 1)`` anomaly
    logit. Subclassed (not parameterized) per stream only so the manuscript
    expert names appear in the module tree / state-dict for interpretability.
    """

    def __init__(self, in_dim: int, hidden: int, activation: str, dropout: float) -> None:
        super().__init__()
        act = _ACTIVATIONS[activation]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            act(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChannelRefExpert(_ExpertMLP):
    """Expert over ``channel_ref`` (oracle SINR residual) evidence."""


class SpatialPlausibilityExpert(_ExpertMLP):
    """Expert over ``four_stage_spatial`` (RI/PMI) evidence."""


class ReportedExpert(_ExpertMLP):
    """Expert over ``reported`` (CQI/PMI temporal-jump) evidence."""


class HarqBlerExpert(_ExpertMLP):
    """Expert over ``harq_bler`` (ACK/NACK surprise, RUE growth) evidence."""


class ControllerStateExpert(_ExpertMLP):
    """Expert over ``controller_state`` (OLLA/SALAD drift) evidence."""


#: Stream -> concrete expert class (construction table).
_EXPERT_CLASSES: dict[str, type[_ExpertMLP]] = {
    "channel_ref": ChannelRefExpert,
    "four_stage_spatial": SpatialPlausibilityExpert,
    "reported": ReportedExpert,
    "harq_bler": HarqBlerExpert,
    "controller_state": ControllerStateExpert,
}


class GatingNetwork(nn.Module):
    """Shallow gate mapping the full feature row to per-expert logits.

    The main module applies the ablation stream mask (masked columns get a
    very negative fill) and the softmax, so this head only produces the raw
    mixing logits.
    """

    def __init__(
        self, in_dim: int, hidden: int, n_experts: int, activation: str, dropout: float
    ) -> None:
        super().__init__()
        act = _ACTIVATIONS[activation]
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            act(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden, n_experts),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ZTCSIVerifier(nn.Module):
    """Mixture-of-Experts Zero-Trust CSI verifier (manuscript Sec. III).

    Parameters
    ----------
    config
        :class:`VerifierConfig`; defaults to the small O-DU-resident preset.

    Forward
    -------
    ``forward(x, stream_mask=None) -> VerifierOutput`` where ``x`` is a
    ``(B, n_features)`` feature batch in the config-resolved contract
    order (:meth:`VerifierConfig.feature_names`; the frozen v1
    :data:`verifier.features.FEATURE_NAMES` when ``harq_history`` is
    ``None``) and ``stream_mask`` is an optional ``(n_experts,)`` boolean
    (or 0/1) mask from :func:`verifier.ablations.stream_active_mask`. When
    omitted, every expert is active (the ``full_fusion`` cell).
    """

    def __init__(self, config: VerifierConfig | None = None) -> None:
        super().__init__()
        self.config = config or VerifierConfig()
        self.stream_order: tuple[str, ...] = STREAM_ORDER
        self.n_experts: int = len(STREAM_ORDER)
        # R1.4: the feature contract is config-resolved. harq_history=None
        # returns the frozen v1 module constants (identity), so a default
        # construction is bit-for-bit the pre-R1.4 architecture and every
        # existing checkpoint stays loadable.
        feature_names = self.config.feature_names()
        feature_streams = self.config.feature_streams()
        self.feature_names: tuple[str, ...] = feature_names
        self.n_features: int = len(feature_names)

        # Column indices of each stream within a contract-ordered row,
        # and the owning-stream index of each feature (streams are disjoint,
        # so every feature has exactly one owner). Used to zero masked
        # streams and to slice per-expert inputs.
        stream_cols: dict[str, tuple[int, ...]] = {}
        feature_owner = torch.empty(self.n_features, dtype=torch.long)
        for k, stream in enumerate(STREAM_ORDER):
            cols = tuple(feature_names.index(name) for name in feature_streams[stream])
            stream_cols[stream] = cols
            for c in cols:
                feature_owner[c] = k
        self._stream_cols = stream_cols
        self.register_buffer("_feature_owner", feature_owner, persistent=False)
        self.register_buffer(
            "_default_stream_mask",
            torch.ones(self.n_experts, dtype=torch.float32),
            persistent=False,
        )

        cfg = self.config
        with torch.random.fork_rng(enabled=cfg.seed is not None):
            if cfg.seed is not None:
                torch.manual_seed(cfg.seed)
            self.experts = nn.ModuleDict(
                {
                    stream: _EXPERT_CLASSES[stream](
                        in_dim=len(feature_streams[stream]),
                        hidden=cfg.expert_hidden,
                        activation=cfg.activation,
                        dropout=cfg.dropout,
                    )
                    for stream in STREAM_ORDER
                }
            )
            self.gate = GatingNetwork(
                in_dim=self.n_features,
                hidden=cfg.gate_hidden,
                n_experts=self.n_experts,
                activation=cfg.activation,
                dropout=cfg.dropout,
            )

    # -- construction helpers ------------------------------------------------

    @classmethod
    def default(cls) -> ZTCSIVerifier:
        """Construct with the default :class:`VerifierConfig`."""
        return cls(VerifierConfig())

    def stream_mask_for(self, ablation: str, *, device: torch.device | None = None) -> torch.Tensor:
        """Torch ``(n_experts,)`` float mask for an ablation name.

        Thin bridge to :func:`verifier.ablations.stream_active_mask` so the
        trainer/eval can request an ablation cell by name.
        """
        mask_np = stream_active_mask(ablation, stream_order=self.stream_order)
        return torch.as_tensor(mask_np, dtype=torch.float32, device=device)

    def num_parameters(self) -> int:
        """Total trainable parameter count (RQ5 latency/size sanity)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def oracle_mediated(self, stream_mask: torch.Tensor | None = None) -> bool:
        """Whether the active experts include an oracle-mediated stream.

        With the default (all-active) mask this is ``True`` in the v1
        offline MVP; a report-/HARQ-/controller-only ablation mask makes it
        ``False``. Propagated into downstream metric JSON as
        ``oracle_mediated`` (RQ2-G4).
        """
        active = self._coerce_mask(stream_mask, device=self._feature_owner.device)
        for k, stream in enumerate(self.stream_order):
            if float(active[k]) > 0.0 and stream in ORACLE_MEDIATED_STREAMS:
                return True
        return False

    # -- forward -------------------------------------------------------------

    def _coerce_mask(
        self, stream_mask: torch.Tensor | None, *, device: torch.device
    ) -> torch.Tensor:
        if stream_mask is None:
            return self._default_stream_mask.to(device=device)
        mask = torch.as_tensor(stream_mask, device=device).to(torch.float32).reshape(-1)
        if mask.numel() != self.n_experts:
            raise ValueError(f"stream_mask must have {self.n_experts} entries, got {mask.numel()}")
        if float(mask.sum()) <= 0.0:
            raise ValueError("stream_mask activates no experts; at least one is required")
        return mask

    def forward(self, x: torch.Tensor, stream_mask: torch.Tensor | None = None) -> VerifierOutput:
        if x.dim() != 2 or x.shape[1] != self.n_features:
            raise ValueError(
                f"x must be (B, {self.n_features}) in the model's feature-contract order "
                f"(harq_history={self.config.harq_history!r}), got {tuple(x.shape)}"
            )
        x = x.to(torch.float32)
        device = x.device
        active = self._coerce_mask(stream_mask, device=device)  # (E,)

        # Zero the evidence of inactive streams (features -> owning expert).
        feature_gate = active[self._feature_owner]  # (F,)
        x_masked = x * feature_gate.unsqueeze(0)

        # Per-expert anomaly logits on the masked evidence.
        logits_cols: list[torch.Tensor] = []
        for stream in self.stream_order:
            cols = list(self._stream_cols[stream])
            logits_cols.append(self.experts[stream](x_masked[:, cols]))  # (B, 1)
        expert_logits = torch.cat(logits_cols, dim=1)  # (B, E)
        expert_scores = torch.sigmoid(expert_logits)

        # Gate over the same masked row; force inactive experts to ~0 weight.
        gate_logits = self.gate(x_masked)  # (B, E)
        neg_fill = torch.finfo(gate_logits.dtype).min
        masked_gate_logits = torch.where(
            active.unsqueeze(0) > 0.0, gate_logits, torch.full_like(gate_logits, neg_fill)
        )
        gate_weights = torch.softmax(masked_gate_logits, dim=1)  # (B, E)

        trust = (gate_weights * expert_scores).sum(dim=1)  # (B,)
        return VerifierOutput(
            trust=trust,
            expert_scores=expert_scores,
            gate_weights=gate_weights,
            expert_logits=expert_logits,
        )

    def trust_score(self, x: torch.Tensor, stream_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Convenience: return only the ``(B,)`` fused trust score."""
        return self.forward(x, stream_mask=stream_mask).trust
