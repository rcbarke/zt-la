"""Percentile-bootstrap CI on the mean of paired samples (Phase 4 Sprint 1).

Promotion of the ``_paired_bootstrap_ci`` helper that has lived inside
``scripts/infra/check_dataset.py`` since Phase 3 Sprint 7. The Sprint-7
form was a private helper returning a 3-tuple; Phase 4 needs to reuse
the same primitive across multiple modules (``attacks.impact.replay``,
``attacks.impact.rue_emitter``, ``attacks.impact.three_way_separation``,
``attacks.impact.jain_fairness``) and the paper figure pipeline, so the
helper is lifted into the ``metrics`` package with a stable public
contract.

Contract (Phase 4 Sprint 1)
---------------------------
* The function is *not* a paired-bootstrap algorithm. It is a percentile
  bootstrap on the mean of an already-paired sample vector. The "paired"
  word in the function name describes the input semantics (each entry is
  a per-seed paired difference computed by the caller), not the
  resampling scheme.
* The resampling is a flat ``np.random.default_rng(rng_seed).integers(...,
  size=(n_resamples, arr.size))`` index-with-replacement, matching the
  Sprint-7 implementation byte-for-byte. The caller is responsible for
  any upstream RNG state (including the per-seed pairing that produces
  the input vector); this function only seeds the resampling RNG.
* The default ``n_resamples=4096`` is the Sprint-7 constant
  ``check_dataset._BOOTSTRAP_N``. Phase 4 result tables call with the
  CLI-exposed default ``5000``; the smoke-equivalent gate reproduction
  in ``scripts/02_run_attack_impact.py --smoke`` calls with ``4096`` so
  the Phase-3 gate (a) / gate (b) numerical anchors are bit-equal.
* The CI level defaults to ``0.95`` and is reported as a side-channel
  field on :class:`BootstrapCI` so downstream consumers do not have to
  redundantly carry it.
* Empty input returns ``BootstrapCI(nan, nan, nan, n_resamples,
  ci_level)``. Callers that want a hard failure on empty input must
  check ``ci.is_well_defined()`` themselves; the helper deliberately
  does not raise so that the Sprint-7 gate-skip semantics
  (``len(samples) == 0`` returns nan-tuple, gate self-skips) are
  preserved.
* Numpy is imported lazily so this module is importable on hosts
  without numpy (e.g. when only the ``BootstrapCI`` dataclass is needed
  for type annotations on a CLI surface).

Bit-equality with the Sprint-7 helper
-------------------------------------
``check_dataset._paired_bootstrap_ci`` is now a thin shim over
:func:`paired_bootstrap_ci` that adapts the new return type back to
the Sprint-7 ``(mean, lower, upper)`` 3-tuple. The shim preserves the
default ``n_resamples=_BOOTSTRAP_N=4096``, ``ci_level=_CI_LEVEL=0.95``,
and ``rng_seed=0`` defaults; gate-running call sites pass explicit
``rng_seed=0/1/2/3`` values to keep the bootstrap streams independent
across gates. As long as the new helper preserves the Sprint-7
algorithm (which it does -- it is a literal lift), every existing gate
fires byte-equal to its Sprint-7 form.

References
----------
* Phase 3 Sprint 7 retro in ``DEVELOPMENT.md``: gate (a) lower bound
  ``0.4056`` / upper bound ``0.4130`` is the bit-stable anchor that
  Phase 4 Sprint 1 reproduces.
* Phase 4 Sprint 1 in ``DEVELOPMENT.md``: this module is the
  ``paired_bootstrap`` deliverable.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isnan

__all__ = [
    "DEFAULT_BOOTSTRAP_N",
    "DEFAULT_CI_LEVEL",
    "BootstrapCI",
    "paired_bootstrap_ci",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_BOOTSTRAP_N: int = 4096
"""Sprint-7 ``check_dataset._BOOTSTRAP_N``. The Phase-3 gate-(a) and
gate-(b) numerical anchors (``rue_sched=0.4091``, CI95 lower
``0.4056``, upper ``0.4130``) are bit-stable at this resample count
under the Phase-3 RNG seeds. Phase-4 metric tables call with the
CLI-exposed default ``5000``; gate-reproduction call sites in the
Phase-4 smoke path call with this constant explicitly.
"""

DEFAULT_CI_LEVEL: float = 0.95
"""95% percentile CI. Sprint-7 ``check_dataset._CI_LEVEL``."""


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile bootstrap CI on the mean of a paired-difference sample.

    Attributes
    ----------
    mean
        The empirical mean of the input vector. Computed once in float64
        before the resampling loop; not a bootstrap estimate.
    lower
        Lower bound of the percentile CI at level :attr:`ci_level`.
    upper
        Upper bound of the percentile CI at level :attr:`ci_level`.
    n_resamples
        Number of bootstrap resamples used to compute :attr:`lower` and
        :attr:`upper`. Carried on the result so a downstream consumer
        can verify it matches the Sprint-7 anchor (``4096``) when
        reproducing Phase-3 gate values.
    ci_level
        The CI level, e.g. ``0.95`` for a 95% percentile CI.
    """

    mean: float
    lower: float
    upper: float
    n_resamples: int
    ci_level: float

    def is_well_defined(self) -> bool:
        """``True`` iff the CI is finite (not produced from an empty
        input vector). The Sprint-7 helper returns nan-tuples on
        empty input so that the calling gate self-skips; consumers
        that want a hard failure on empty input should check this
        flag and raise.
        """
        return not (isnan(self.mean) or isnan(self.lower) or isnan(self.upper))

    def as_tuple(self) -> tuple[float, float, float]:
        """Compatibility view: the Sprint-7 ``(mean, lower, upper)``
        3-tuple. Used by :func:`check_dataset._paired_bootstrap_ci`'s
        thin shim so existing gate code paths do not need to be
        rewritten when the helper is promoted.
        """
        return (self.mean, self.lower, self.upper)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    samples: Iterable[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_N,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap CI on the mean of ``samples``.

    The "paired" word in the function name describes the input
    semantics: the caller is expected to have already paired the
    samples (typically per-seed differences such as
    ``rue_waste(over_report, OLLA, seed) - rue_waste(null, OLLA,
    seed)``) before calling this function. The resampling scheme
    itself is a flat percentile bootstrap, not a paired bootstrap.

    The implementation mirrors Sprint-7
    ``check_dataset._paired_bootstrap_ci`` byte-for-byte so existing
    gate values are preserved::

        rng = np.random.default_rng(rng_seed)
        idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
        means = arr[idx].mean(axis=1)

    Parameters
    ----------
    samples
        Iterable of finite real values. Materialized to a 1-D float64
        numpy array internally.
    n_resamples
        Number of bootstrap resamples. Defaults to
        :data:`DEFAULT_BOOTSTRAP_N` (the Sprint-7 anchor); Phase 4
        result tables override to ``5000``.
    ci_level
        Percentile CI level. Defaults to :data:`DEFAULT_CI_LEVEL`
        (``0.95``).
    rng_seed
        Seed for ``np.random.default_rng``. Each gate / metric
        traditionally uses a distinct seed (gate (a) = 0, gate (b)
        directional = 1, gate (b) SALAD-CQI informational = 2,
        gate (d) = 3) so the bootstrap streams are independent.

    Returns
    -------
    BootstrapCI
        With ``mean`` set to the *empirical* mean of the input (not a
        bootstrap estimate). On an empty input vector, every numeric
        field is ``nan`` and :meth:`BootstrapCI.is_well_defined`
        returns ``False``.

    Notes
    -----
    Numpy is imported lazily so this function is callable in
    contexts where numpy may not be installed (e.g. argparse-only
    paths). A real call always pulls numpy in.
    """
    import numpy as np

    arr = np.asarray(list(samples), dtype=np.float64)
    if arr.size == 0:
        return BootstrapCI(
            mean=float("nan"),
            lower=float("nan"),
            upper=float("nan"),
            n_resamples=n_resamples,
            ci_level=ci_level,
        )
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci_level) / 2.0
    lower = float(np.quantile(means, alpha))
    upper = float(np.quantile(means, 1.0 - alpha))
    return BootstrapCI(
        mean=float(arr.mean()),
        lower=lower,
        upper=upper,
        n_resamples=n_resamples,
        ci_level=ci_level,
    )
