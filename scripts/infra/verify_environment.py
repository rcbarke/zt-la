#!/usr/bin/env python3
"""
Sionna environment sanity check
================================

Run this immediately after `bash scripts/00_build_environment.sh` and at the
start of every subsequent phase. It is the Agile gate that verifies the
wheatley-csi venv is functional end-to-end:

  1. All critical imports succeed (torch, sionna, sionna.rt, sionna.sys,
     mitsuba, drjit, stable_baselines3, gymnasium, hydra, numpy, scipy).
  2. PyTorch detects the expected device (CUDA if requested, else CPU).
  3. Sionna PHY runs a tiny 16-QAM AWGN link and recovers symbols above a
     trivial SNR floor.
  4. Sionna SYS instantiates PHYAbstraction (the EESM SINR→BLER mapper) and
     the link-adaptation classes (ILLA, OLLA) the paper depends on.
  5. Sionna RT loads the built-in `simple_street_canyon` scene and resolves
     at least one specular path between a Tx and Rx.
  6. The closing-the-loop package itself (`ctl`) imports and reports its
     version.

A clean run prints a green PASS line for each stage and exits 0. Any
failure prints the failing stage and the underlying exception, then exits
non-zero so the script can be wired into CI.

Usage
-----
    source wheatley-csi/bin/activate
    python scripts/infra/verify_environment.py
    # or, with the venv's python directly:
    ./wheatley-csi/bin/python scripts/infra/verify_environment.py
"""

from __future__ import annotations

import importlib
import platform
import sys
import time
import traceback
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Output helpers (color when stderr is a tty)
# ---------------------------------------------------------------------------
_TTY = sys.stderr.isatty()
_C = {
    "reset": "\033[0m" if _TTY else "",
    "bold": "\033[1m" if _TTY else "",
    "red": "\033[31m" if _TTY else "",
    "green": "\033[32m" if _TTY else "",
    "yellow": "\033[33m" if _TTY else "",
    "blue": "\033[34m" if _TTY else "",
    "cyan": "\033[36m" if _TTY else "",
}


def _hdr(msg: str) -> None:
    print(f"\n{_C['bold']}{_C['blue']}== {msg} =={_C['reset']}", file=sys.stderr)


def _ok(stage: str, detail: str = "") -> None:
    suffix = f"  {_C['cyan']}{detail}{_C['reset']}" if detail else ""
    print(f"  {_C['green']}{_C['bold']}PASS{_C['reset']}  {stage}{suffix}", file=sys.stderr)


def _fail(stage: str, exc: BaseException) -> None:
    print(f"  {_C['red']}{_C['bold']}FAIL{_C['reset']}  {stage}", file=sys.stderr)
    print(f"        {type(exc).__name__}: {exc}", file=sys.stderr)
    print(_C["yellow"] + "        " + "-" * 60 + _C["reset"], file=sys.stderr)
    for line in traceback.format_exception(type(exc), exc, exc.__traceback__):
        for sub in line.rstrip().splitlines():
            print("        " + sub, file=sys.stderr)
    print(_C["yellow"] + "        " + "-" * 60 + _C["reset"], file=sys.stderr)


# ---------------------------------------------------------------------------
# Stage runner
# ---------------------------------------------------------------------------
@dataclass
class StageResult:
    name: str
    ok: bool
    duration_s: float
    detail: str = ""


_results: list[StageResult] = []


def _run(name: str, fn) -> bool:
    t0 = time.perf_counter()
    try:
        detail = fn() or ""
    except Exception as exc:
        _results.append(StageResult(name, False, time.perf_counter() - t0))
        _fail(name, exc)
        return False
    dt = time.perf_counter() - t0
    _results.append(StageResult(name, True, dt, detail))
    _ok(name, f"{detail} [{dt * 1e3:.0f} ms]" if detail else f"[{dt * 1e3:.0f} ms]")
    return True


# ---------------------------------------------------------------------------
# Stage 1 — imports
# ---------------------------------------------------------------------------
_REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("sionna", "sionna"),
    ("sionna.phy", "sionna.phy"),
    ("sionna.sys", "sionna.sys"),
    ("sionna.rt", "sionna.rt"),
    ("mitsuba", "mitsuba"),
    ("drjit", "drjit"),
    ("gymnasium", "gymnasium"),
    ("stable_baselines3", "stable_baselines3"),
    ("hydra", "hydra"),
    ("h5py", "h5py"),
    ("pyarrow", "pyarrow"),
)


def _stage_imports() -> str:
    versions: list[str] = []
    for label, mod_name in _REQUIRED_MODULES:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "n/a")
        versions.append(f"{label}={ver}")
    # Keep the printed line short — surface the four headline pkgs only.
    return ", ".join(versions[:4]) + ", ..."


# ---------------------------------------------------------------------------
# Stage 2 — PyTorch device check
# ---------------------------------------------------------------------------
def _stage_torch_device() -> str:
    import torch

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    if has_cuda:
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        # Round-trip a small tensor to confirm CUDA works, not just is_available
        x = torch.randn(64, 64, device=device)
        y = (x @ x.T).sum().item()
        return f"cuda:0 ({name}, sm_{cap[0]}{cap[1]}); matmul OK ({y:.2e})"
    x = torch.randn(64, 64)
    y = (x @ x.T).sum().item()
    return f"cpu ({platform.machine()}); matmul OK ({y:.2e})"


# ---------------------------------------------------------------------------
# Stage 3 — Sionna PHY: 16-QAM through AWGN
# ---------------------------------------------------------------------------
def _stage_sionna_phy() -> str:
    """
    Map random bits to 16-QAM symbols, push them through an AWGN channel at
    a benign SNR, demap to bits, and confirm the bit-error rate is well
    below 1e-2 — a sanity floor that any working install should clear.

    Sionna 2.0 module layout:
        sionna.phy.mapping.{BinarySource, Mapper, Demapper}
        sionna.phy.channel.AWGN
        sionna.phy.utils.ebnodb2no   (Eb/N0 dB to noise variance)

    Sionna 2.x call-signature note (changed from 1.x):
        Sionna 2.0 is a PyTorch-native rewrite. Layers like AWGN and Demapper
        now follow a standard ``nn.Module`` signature that takes positional
        arguments — e.g. ``awgn(x, no)``, ``demapper(y, no)`` — rather than
        the Keras-style list-of-inputs form ``awgn([x, no])`` used in
        Sionna 1.x. The official 2.0 tutorial confirms the new pattern:
            y = awgn_channel(x, no)
            llr = demapper(y, no)
        Passing ``[x, no]`` as a single positional list raises
        ``TypeError: AWGN.call() missing 1 required positional argument: 'no'``.

    Demapper sign convention:
        Sionna's APP demapper returns log-likelihood ratios with the standard
        ``LLR(b) = log P(b=1|y) / P(b=0|y)`` convention, so a *positive* LLR
        indicates ``b=1`` is more likely. A common mistake is to threshold
        with ``(llr < 0)``, which inverts every confident decision and
        produces BER ≈ 1 - ε at high SNR (we hit exactly that bug — BER
        = 9.999e-01 at Eb/N0 = 12 dB).

        Rather than relying on the convention being right at the call site,
        we ask the Demapper for hard bits directly via ``hard_out=True``.
        That makes this sanity check a pure correctness gate on the AWGN
        channel + constellation, not a test of whether we remembered the
        sign rule.
    """
    import torch

    try:
        from sionna.phy.channel import AWGN
        from sionna.phy.mapping import BinarySource, Demapper, Mapper
        from sionna.phy.utils import ebnodb2no
    except ImportError as e:
        # Surface a friendly hint — the most common cause is a stale Sionna
        # 1.x install lingering on PYTHONPATH.
        raise RuntimeError(
            "Sionna 2.x PHY API not found. If you previously had Sionna 1.x "
            "installed, run `pip uninstall sionna` and re-run the build "
            f"script. Underlying ImportError: {e}"
        ) from e

    num_bits_per_symbol = 4  # 16-QAM
    batch_size = 1024
    num_symbols = 64
    ebno_db = 12.0  # benign SNR — BER should be ~0

    src = BinarySource()
    mapper = Mapper("qam", num_bits_per_symbol)
    # hard_out=True → demapper returns 0/1 bits directly, no LLR thresholding.
    demap = Demapper("app", "qam", num_bits_per_symbol, hard_out=True)
    awgn = AWGN()

    bits = src([batch_size, num_symbols * num_bits_per_symbol])
    syms = mapper(bits)
    no = ebnodb2no(ebno_db, num_bits_per_symbol, coderate=1.0)
    rx = awgn(syms, no)  # Sionna 2.x: two positional args, NOT awgn([syms, no])
    bits_hat = demap(rx, no)  # hard 0/1 bits, same shape as `bits`
    ber = (bits != bits_hat).to(torch.float32).mean().item()

    if ber > 1e-2:
        raise RuntimeError(f"BER too high at Eb/N0=12 dB: {ber:.3e} (expected <1e-2)")
    return f"16-QAM AWGN, batch={batch_size}, BER={ber:.2e}"


# ---------------------------------------------------------------------------
# Stage 4 — Sionna SYS: PHY abstraction + link-adaptation classes
# ---------------------------------------------------------------------------
def _stage_sionna_sys() -> str:
    """
    Sionna SYS is the system-level simulation module — it sits on top of
    Sionna PHY and provides:

      * ``PHYAbstraction``: an EESM-based mapper from post-equalization SINR
        to block-error-rate (BLER), per 3GPP MCS table. This is what makes
        large-scale simulations tractable: instead of running the full PHY
        chain per slot, you look up BLER for a given (SINR, MCS) pair.
      * ``InnerLoopLinkAdaptation`` (ILLA): pick the highest MCS index whose
        EESM-mapped BLER stays under a target — Eq. (1) of the paper.
      * ``OuterLoopLinkAdaptation`` (OLLA): ILLA + a HARQ-feedback offset
        that nudges the SINR estimate so the *empirical* BLER converges to
        the target — Eq. (2) of the paper.

    These three classes are the substrate the rest of the project sits on
    (Stage 2 of Phase 2 wires ILLA/OLLA into the closed-loop scheduler;
    the AI verifier in Phase 4 protects ILLA's input estimates from
    adversarial CSI). Failing to instantiate any of them here means Phase 2
    will not build, so we fail fast.

    This stage is intentionally a smoke test, not a numerical check —
    instantiating ``PHYAbstraction`` already loads and validates the 3GPP
    BLER tables shipped inside Sionna SYS, which is the part most likely
    to break across versions. Constructor signatures verified against the
    official Sionna SYS Link Adaptation tutorial.
    """
    try:
        from sionna.sys import (
            InnerLoopLinkAdaptation,
            OuterLoopLinkAdaptation,
            PHYAbstraction,
        )
    except ImportError as e:
        raise RuntimeError(
            "Sionna SYS not importable. SYS ships inside the `sionna` wheel "
            "in 2.0+, so this should never fail unless `sionna` itself is "
            f"broken. Underlying ImportError: {e}"
        ) from e

    bler_target = 0.1  # standard 10% BLER target (LTE/NR baseline)

    # Loads and validates the bundled 3GPP BLER lookup tables.
    phy_abs = PHYAbstraction()

    # ILLA: open-loop MCS selection from SINR estimates.
    illa = InnerLoopLinkAdaptation(phy_abs, bler_target=bler_target)

    # OLLA: ILLA + HARQ-driven offset; num_ut=1 is the minimal single-user
    # configuration we need for a smoke test.
    olla = OuterLoopLinkAdaptation(phy_abs, num_ut=1, bler_target=bler_target)

    # Cheap structural sanity-check — confirm the objects are non-trivial
    # rather than empty placeholders. We don't run a BLER lookup here
    # because the call-site argument shapes vary across SYS minor versions
    # (post-eq SINR tensor vs. scalar) and Phase 2 will exercise that
    # explicitly. Instantiation already ran the heaviest validation
    # (loading the BLER tables) inside PHYAbstraction's constructor.
    for name, obj in (("PHYAbstraction", phy_abs), ("ILLA", illa), ("OLLA", olla)):
        if obj is None:
            raise RuntimeError(f"Sionna SYS {name} constructor returned None")

    return (
        f"PHYAbstraction + ILLA(target={bler_target}) "
        f"+ OLLA(num_ut=1, target={bler_target}) instantiated"
    )


# ---------------------------------------------------------------------------
# Stage 5 — Sionna RT: built-in scene + path solver
# ---------------------------------------------------------------------------
def _stage_sionna_rt() -> str:
    """
    Load the integrated `simple_street_canyon` scene, place a Tx and Rx,
    and run a PathSolver. This validates that Mitsuba 3 + Dr.Jit + Sionna RT
    are all wired up and that the LLVM/CUDA backend Dr.Jit chose at import
    time can actually execute a tiny ray-tracing job.
    """
    import sionna.rt as srt
    from sionna.rt import (
        PathSolver,
        PlanarArray,
        Receiver,
        Transmitter,
        load_scene,
    )

    scene = load_scene(srt.scene.simple_street_canyon)

    # Minimal antenna config — single isotropic at each end.
    scene.tx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )
    scene.rx_array = PlanarArray(
        num_rows=1,
        num_cols=1,
        vertical_spacing=0.5,
        horizontal_spacing=0.5,
        pattern="iso",
        polarization="V",
    )

    scene.add(Transmitter(name="tx", position=[50.0, 0.0, 10.0]))
    scene.add(Receiver(name="rx", position=[-50.0, 0.0, 1.5]))

    solver = PathSolver()
    paths = solver(scene, max_depth=2)

    # `paths` exposes (a, tau) — complex amplitudes and propagation delays.
    # We just confirm the RT pipeline produced a non-trivial CIR.
    a, tau = paths.cir(out_type="numpy")
    import numpy as np

    n_nonzero = int(np.count_nonzero(a))
    if n_nonzero == 0:
        raise RuntimeError("PathSolver returned all-zero amplitudes — RT backend not functional")
    return (
        f"simple_street_canyon, |a|>0 entries: {n_nonzero}, "
        f"max delay {float(tau.max()) * 1e9:.1f} ns"
    )


# ---------------------------------------------------------------------------
# Stage 6 — closing-the-loop package itself
# ---------------------------------------------------------------------------
def _stage_ctl_import() -> str:
    import ctl

    # Each top-level subpackage should at least be importable
    sub_packages = [
        "channel",
        "feedback",
        "attacks",
        "link_adaptation",
        "verifier",
        "ppo_zt_la",
        "metrics",
        "harness",
        "srk_integration",
    ]
    missing = []
    for pkg in sub_packages:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        raise RuntimeError(f"Sub-packages failed to import: {missing}")

    return f"ctl v{ctl.__version__}, {len(sub_packages)} sub-packages OK"


# ---------------------------------------------------------------------------
# Stage 7 — third-party vendoring (SALAD)
# ---------------------------------------------------------------------------
def _stage_third_party_salad() -> str:
    """Confirm SALAD is vendored and our adapters can read its artifacts.

    Three checks:

    1. ``third_party/salad/`` exists on disk and our path-injection
       helper is happy with it.
    2. SALAD's own ``algos.{ILLA, OLLA, SALAD}`` and ``utils.Sigmoid``
       import cleanly (catches missing numpy/pandas in the venv, or
       a partial vendor copy).
    3. The Closing-the-Loop ``link_adaptation.bler_curves`` module
       loads SALAD's sigmoid table, evaluates the pinned reference
       waypoint, and matches the analytic ``BLER==0.5`` value bit-for-bit.

    Failure here blocks Phase 2 Sprint 2 (SALAD adapter), so we surface
    it loudly.
    """
    from ctl._third_party import import_salad, salad_root

    root = salad_root()
    if not root.is_dir():
        raise RuntimeError(
            f"third_party/salad/ submodule not initialized at {root}. "
            "Run `git submodule update --init --recursive` "
            "(or `bash scripts/infra/sync_third_party.sh`)."
        )

    # 1. Path injection + module imports.
    salad_algos, salad_utils = import_salad()
    for name in ("ILLA", "OLLA", "SALAD", "LinkAdaptation"):
        if not hasattr(salad_algos, name):
            raise RuntimeError(f"SALAD algos.{name} missing — partial vendor copy?")
    for name in ("Sigmoid", "OLLASINREstimator", "StudentSINREstimator"):
        if not hasattr(salad_utils, name):
            raise RuntimeError(f"SALAD utils.{name} missing — partial vendor copy?")

    # 2. Round-trip the pinned reference waypoint through our wrapper.
    from link_adaptation.bler_curves import (
        get_salad_sigmoid_params,
        salad_bler_db,
        salad_known_reference_point,
    )

    ref = salad_known_reference_point()
    params = get_salad_sigmoid_params(
        category=ref["category"],
        table_index=ref["table_index"],
        cbs=ref["cbs"],
    )
    bler_at_center = float(salad_bler_db(ref["sigmoid_center_db"], params, mcs=ref["mcs"]))
    if abs(bler_at_center - 0.5) > 1e-12:
        raise RuntimeError(
            f"SALAD sigmoid round-trip failed: BLER(center)={bler_at_center!r}, "
            "expected 0.5. Check sigmoid_center_db pinning in "
            "link_adaptation.bler_curves.salad_known_reference_point."
        )

    n_mcs = int(params.mcs_index.size)
    return (
        f"third_party/salad OK ({n_mcs} MCS rows for "
        f"{ref['category']}/table={ref['table_index']}/cbs={ref['cbs']}); "
        f"sigmoid round-trip exact"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    print(
        f"{_C['bold']}Closing the Loop — Sionna environment sanity check{_C['reset']}",
        file=sys.stderr,
    )
    print(f"  python  : {sys.version.split()[0]}  ({sys.executable})", file=sys.stderr)
    print(f"  platform: {platform.platform()}", file=sys.stderr)

    _hdr("1/7 imports")
    if not _run("imports", _stage_imports):
        return 1

    _hdr("2/7 torch device")
    if not _run("torch device", _stage_torch_device):
        return 1

    _hdr("3/7 Sionna PHY (16-QAM AWGN)")
    if not _run("Sionna PHY", _stage_sionna_phy):
        return 1

    _hdr("4/7 Sionna SYS (PHY abstraction + ILLA/OLLA)")
    if not _run("Sionna SYS", _stage_sionna_sys):
        return 1

    _hdr("5/7 Sionna RT (path solver)")
    if not _run("Sionna RT", _stage_sionna_rt):
        return 1

    _hdr("6/7 closing-the-loop package")
    if not _run("ctl import", _stage_ctl_import):
        return 1

    _hdr("7/7 third-party SALAD")
    if not _run("third-party SALAD", _stage_third_party_salad):
        return 1

    # Summary table
    print(f"\n{_C['bold']}Summary{_C['reset']}", file=sys.stderr)
    total = sum(r.duration_s for r in _results)
    for r in _results:
        status = f"{_C['green']}PASS{_C['reset']}" if r.ok else f"{_C['red']}FAIL{_C['reset']}"
        print(
            f"  {status}  {r.name:<22} {r.duration_s * 1e3:>7.0f} ms  {r.detail}", file=sys.stderr
        )
    print(f"  {'total':>27} {total * 1e3:>7.0f} ms", file=sys.stderr)
    print(
        f"\n{_C['green']}{_C['bold']}All stages passed.{_C['reset']} "
        "Phase 1 environment is ready, and Phase 2 Sprint 0 "
        "(SALAD vendoring + BLER tables) is healthy.\n",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
