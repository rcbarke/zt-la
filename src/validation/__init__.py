"""Phase 4 Sprint 10 Phase D.3 validation package.

Houses the G11 claim-coverage attestation
(:mod:`validation.claim_coverage`) and any future Phase-4-close
validators that operate on the emitted paper-artifact set.

The package keeps the namespace empty by default so
``python -m validation.claim_coverage`` does not trigger the
``RuntimeWarning: ... found in sys.modules`` diagnostic that
appears when the submodule is eagerly imported here. Consumers
should import from the submodule directly::

    from validation.claim_coverage import check_claim_coverage
"""

__all__: list[str] = []
