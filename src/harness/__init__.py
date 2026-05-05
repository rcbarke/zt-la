"""Experiment orchestration (Sec. V, VI).

Offline Sionna/Sionna RT runner, online SRK/OAI runner, the
honest-vs-attacked paired-trace harness, and tampering-strength /
channel / attack sweeps.

Phase 2 Sprint 5 lands:

* :mod:`harness.schema`           -- :class:`WheatleyCSIRecord`,
  HDF5 read/write, integer-ID registries.
* :mod:`harness.mcs_tables`       -- TS 38.214 MCS Table 5.1.3.1-2
  embedded for code-rate lookup.
* :mod:`harness.offline_runner`   -- ``run_offline``, ``step``, the
  :class:`SinrSource` protocol with constant + stochastic
  implementations.
* :mod:`harness.paired_experiment` -- ``run_paired`` for the RQ1
  honest-vs-attacked methodology.

Phase 7 will populate :mod:`harness.srk_runner` and Phase 3 will
populate :mod:`harness.sweep`.
"""

from __future__ import annotations

from harness.offline_runner import (
    Channel,
    ConstantSinrSource,
    OfflineRunResult,
    PeriodicUrllcSchedule,
    PRBAllocator,
    ProportionalFairPRBAllocator,
    RoundRobinPRBAllocator,
    SchedulingConfig,
    SharedCIRChannel,
    SinrSource,
    StochasticSinrSource,
    UEContext,
    UrllcPacketSchedule,
    run_offline,
    run_offline_multiue,
    step,
)
from harness.paired_experiment import (
    PairedRunResult,
    run_paired,
)
from harness.schema import (
    ATTACK_LABEL_REGISTRY,
    BASELINE_REGISTRY,
    CHANNEL_REGISTRY,
    SCHEMA_VERSION,
    WheatleyCSIRecord,
    default_attack_label_registry,
    default_baseline_registry,
    default_channel_registry,
    load_trace_hdf5,
    record_to_dict,
    records_from_columns,
    records_to_columns,
    save_trace_hdf5,
)

__all__ = [
    "ATTACK_LABEL_REGISTRY",
    "BASELINE_REGISTRY",
    "CHANNEL_REGISTRY",
    "SCHEMA_VERSION",
    "Channel",
    "ConstantSinrSource",
    "OfflineRunResult",
    "PRBAllocator",
    "PairedRunResult",
    "PeriodicUrllcSchedule",
    "ProportionalFairPRBAllocator",
    "RoundRobinPRBAllocator",
    "SchedulingConfig",
    "SharedCIRChannel",
    "SinrSource",
    "StochasticSinrSource",
    "UEContext",
    "UrllcPacketSchedule",
    "WheatleyCSIRecord",
    "default_attack_label_registry",
    "default_baseline_registry",
    "default_channel_registry",
    "load_trace_hdf5",
    "record_to_dict",
    "records_from_columns",
    "records_to_columns",
    "run_offline",
    "run_offline_multiue",
    "run_paired",
    "save_trace_hdf5",
    "step",
]
