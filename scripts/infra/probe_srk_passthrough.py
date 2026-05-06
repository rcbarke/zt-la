#!/usr/bin/env python3
"""Sprint 6 SRK pass-through layout diagnostic.

The Sprint 6 acceptance test ``test_passthrough_matches_real_srk_reference_when_present``
failed against the live ``third_party/sionna-rk/.../pass_through_cir/cirs.bin``
reference, so the translator's binary layout assumption diverges from
SRK's real one. Pytest's assertion-truncation hides where the divergence
is; this script dumps the reference verbatim and probes several
plausible layouts so we can fix the translator on the next pass.

Run from the repo root::

    python scripts/infra/probe_srk_passthrough.py

It prints:

  1. The reference file length and full hex+ASCII byte dump.
  2. The translator's golden bytes (14 bytes, our current pin).
  3. Per-byte first-divergence index between the two.
  4. The reference ``config.json`` next to it.
  5. Trial decodings under several plausible layouts so the right
     one becomes obvious from the resulting field values.

No imports beyond the standard library; safe to run on any host that
has the SRK submodule checked out.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Re-derive the translator golden inline so this script does not need
# to import the channel package (it works even if the import broke).
_GOLDEN = (
    struct.pack("<f", 1.0)  # norm
    + struct.pack("<f", 1.0)  # tap[0].real
    + struct.pack("<f", 0.0)  # tap[0].imag
    + struct.pack("<H", 0)  # tap_index[0]
)


def _hex_dump(data: bytes, width: int = 8) -> str:
    """Hex + ASCII side-by-side dump, ``width`` bytes per row."""
    rows = []
    for offset in range(0, len(data), width):
        chunk = data[offset : offset + width]
        hex_part = " ".join(f"{b:02x}" for b in chunk)
        ascii_part = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
        rows.append(f"  {offset:04x}  {hex_part:<{width * 3}}  {ascii_part}")
    return "\n".join(rows)


def _first_divergence(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return -1 if len(a) == len(b) else n


def _try_layouts(data: bytes, num_taps_hint: int = 1) -> None:
    """Trial decodings under plausible layouts.

    The translator currently assumes:
        float32 norm | float32 taps[N*2] interleaved | uint16 idx[N]

    We probe alternatives to find which one yields sensible field
    values (norm in [0, 1+eps], unit-magnitude single tap at index 0,
    finite imag part).
    """
    print("Trial decodings (assuming num_taps=1, single CIR):")
    print()

    # Layout A: norm | real_array | imag_array | indices
    if len(data) >= 14:
        try:
            norm, re0, im0, idx = struct.unpack_from("<fffH", data, 0)
            print("  [A] norm | real | imag | idx (current translator)")
            print(f"      norm={norm} re0={re0} im0={im0} idx={idx}")
        except struct.error as exc:
            print(f"  [A] failed: {exc}")
    print()

    # Layout B: norm | grouped (all reals then all imags) | indices.
    # At num_taps=1, B is identical to A; only matters for num_taps>=2.
    print("  [B] grouped real-then-imag layout: identical to [A] at num_taps=1")
    print()

    # Layout C: indices first, then norm, then taps
    if len(data) >= 14:
        try:
            idx, norm, re0, im0 = struct.unpack_from("<Hfff", data, 0)
            print("  [C] idx | norm | real | imag")
            print(f"      idx={idx} norm={norm} re0={re0} im0={im0}")
        except struct.error as exc:
            print(f"  [C] failed: {exc}")
    print()

    # Layout D: no per-CIR norm; raw taps + indices.
    if len(data) >= 10:
        try:
            re0, im0, idx = struct.unpack_from("<ffH", data, 0)
            print("  [D] real | imag | idx (no norm)")
            print(f"      re0={re0} im0={im0} idx={idx}")
        except struct.error as exc:
            print(f"  [D] failed: {exc}")
    print()

    # Layout E: norm at the END, after taps and indices.
    if len(data) >= 14:
        try:
            re0, im0, idx, norm = struct.unpack_from("<ffHf", data, 0)
            print("  [E] real | imag | idx | norm-at-end")
            print(f"      re0={re0} im0={im0} idx={idx} norm={norm}")
        except struct.error as exc:
            print(f"  [E] failed: {exc}")
    print()

    # Layout F: per-CIR header (num_taps as uint16 prefix), then layout A.
    if len(data) >= 16:
        try:
            n_taps_in, norm, re0, im0, idx = struct.unpack_from("<HfffH", data, 0)
            print("  [F] num_taps_prefix | norm | real | imag | idx")
            print(f"      num_taps_prefix={n_taps_in} norm={norm}")
            print(f"      re0={re0} im0={im0} idx={idx}")
        except struct.error as exc:
            print(f"  [F] failed: {exc}")
    print()

    # Layout G: indices first, then taps, then norm at end.
    if len(data) >= 14:
        try:
            idx, re0, im0, norm = struct.unpack_from("<Hfff", data, 0)
            print("  [G] idx | real | imag | norm-at-end")
            print(f"      idx={idx} re0={re0} im0={im0} norm={norm}")
        except struct.error as exc:
            print(f"  [G] failed: {exc}")


def main() -> int:
    candidates = [
        _REPO_ROOT
        / "third_party"
        / "sionna-rk"
        / "plugins"
        / "channel_emulation"
        / "data"
        / "pass_through_cir"
        / "cirs.bin",
        _REPO_ROOT / "third_party" / "sionna-rk" / "data" / "pass_through_cir" / "cirs.bin",
    ]
    ref_path: Path | None = None
    for p in candidates:
        if p.is_file():
            ref_path = p
            break
    if ref_path is None:
        print("ERROR: SRK reference cirs.bin not found at any candidate path:")
        for p in candidates:
            print(f"  {p}")
        return 2

    ref = ref_path.read_bytes()

    print("=" * 72)
    print(f"Reference file: {ref_path}")
    print(f"Length: {len(ref)} bytes  (translator golden: {len(_GOLDEN)} bytes)")
    print("=" * 72)
    print()

    print("Reference bytes:")
    print(_hex_dump(ref))
    print()

    print("Translator golden bytes:")
    print(_hex_dump(_GOLDEN))
    print()

    div = _first_divergence(ref, _GOLDEN)
    if div == -1:
        print("RESULT: bytes are EQUAL (test should pass)")
    else:
        print(f"First divergence at byte index {div} (0x{div:04x})")
        if div < len(ref) and div < len(_GOLDEN):
            print(f"  reference[{div}] = 0x{ref[div]:02x}")
            print(f"  golden[{div}]    = 0x{_GOLDEN[div]:02x}")
        elif div >= len(_GOLDEN):
            print(f"  reference is LONGER; golden ends at byte {len(_GOLDEN)}")
            print(f"  trailing reference bytes: {ref[len(_GOLDEN) :].hex()}")
        else:
            print(f"  golden is LONGER; reference ends at byte {len(ref)}")
    print()

    # Look for a sibling config.json so we can confirm num_taps / num_cirs.
    config_path = ref_path.parent / "config.json"
    if config_path.is_file():
        print(f"Reference config.json ({config_path}):")
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        print(json.dumps(cfg, indent=2))
        print()
    else:
        print(f"No config.json at {config_path} (cannot confirm num_taps/num_cirs)")
        print()

    # Look for any neighboring docs the layout might be derived from.
    plugin_root = ref_path.parent.parent.parent  # plugins/channel_emulation
    for docname in ("README.md", "FILE_FORMAT.md", "format.md"):
        cand = plugin_root / docname
        if cand.is_file():
            print(f"Found {cand} (first 40 lines):")
            for line in cand.read_text(encoding="utf-8").splitlines()[:40]:
                print(f"  {line}")
            print()
            break

    _try_layouts(ref)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
