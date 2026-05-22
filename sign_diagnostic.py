"""Definitive OLLA sign-convention diagnostic.

Runs a short OLLA-only loop against Sionna SYS directly, with no
attack, no SALAD, no harness layers. Forces a known ACK/NACK pattern
and prints the offset after each step. This isolates Sionna's sign
convention from every other moving part.

Run on the wheatley-csi env:
    python3 sign_diagnostic.py
"""

import torch
from sionna.phy.utils import db_to_lin
from sionna.sys import OuterLoopLinkAdaptation, PHYAbstraction

phy = PHYAbstraction()
olla = OuterLoopLinkAdaptation(phy, num_ut=1, bler_target=0.1, delta_up=1.0)

sinr_db = torch.tensor([10.0], dtype=torch.float32)
sinr_lin = db_to_lin(sinr_db)
num_re = torch.tensor([100], dtype=torch.int32)

print(f"delta_up   = {float(olla.delta_up):.4f} dB")
print(f"delta_down = {float(olla.delta_down):.4f} dB")
print(f"initial offset = {float(olla.offset.item()):.4f} dB")
print("")

print("Sequence 1: 10 consecutive NACKs (harq_feedback = 0)")
print(f"  before:                     offset = {float(olla.offset.item()):+.4f} dB")
for step in range(10):
    harq = torch.tensor([0], dtype=torch.int32)
    _ = olla(
        num_allocated_re=num_re,
        harq_feedback=harq,
        sinr_eff=sinr_lin,
        mcs_table_index=1,
        mcs_category=1,
    )
    print(
        f"  after NACK {step + 1:2d}:                offset = {float(olla.offset.item()):+.4f} dB"
    )

print("")
print("Sequence 2: 10 consecutive ACKs (harq_feedback = 1)")
print(f"  before:                     offset = {float(olla.offset.item()):+.4f} dB")
for step in range(10):
    harq = torch.tensor([1], dtype=torch.int32)
    _ = olla(
        num_allocated_re=num_re,
        harq_feedback=harq,
        sinr_eff=sinr_lin,
        mcs_table_index=1,
        mcs_category=1,
    )
    print(
        f"  after ACK {step + 1:2d}:                 offset = {float(olla.offset.item()):+.4f} dB"
    )

print("")
print("INTERPRETATION:")
print("  NACK drives offset DOWN (negative): paper Eq. 2 is CORRECT as written.")
print("  NACK drives offset UP   (positive): Sionna uses the opposite convention.")
