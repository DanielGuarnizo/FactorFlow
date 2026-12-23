"""What FactorFlow knows about a board: the fields every board's file fills in.

THE RESOURCE BUDGET is the WHOLE DEVICE times a utilisation target (``Board.budget()``; the
user's rule, 2026-11-13): a design is refused only when it needs more than the device can hold,
never because it is larger than the largest design built so far. Whether a design that large
routes, and at which clock, is EVIDENCE, recorded with the design (the targets in ``targets/``
tag it), not a limit. ``routed_lut_limit`` / ``routed_bram_limit`` stay as that evidence.

design_space.py reads ``device``, ``utilisation_target`` and ``fixed_limits`` (``budget_from_board``); ``budget()``
computes the same numbers for other code.

THE OBJECTIVE (design_space.py) is execution time x share of the board, the share being the largest over
``share_resources`` of (design - ``shell``) / ``device``: the shell is the fixed overhead every design on this platform
pays, so it is not charged to the accelerator.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Board:
    name: str
    part: str
    # Raw capacity of the FPGA.
    device: dict
    # Resources the vendor shell occupies before the accelerator gets anything.
    shell: dict
    # The largest design that has ROUTED with this design flow, whole device
    # (shell included): evidence about routability, never a limit of FactorFlow's.
    routed_lut_limit: int
    routed_bram_limit: int
    # HBM banks a Bambu-generated kernel can address (32-bit address registers).
    hbm_banks: int
    # Widest AXI beat any design has been built with on this platform.
    max_beat_bits: int
    # Kernel clock cycles one blocking AXI read takes on the card, end to end.
    txn_latency: float
    provenance: dict = field(default_factory=dict)
    # Fraction of the whole device a design may use (LUT, DSP, BRAM, ...): the
    # resource budget is device x utilisation_target.
    utilisation_target: float = 0.95
    # Limits that are not a fraction of the device: AXI bundles (one HBM
    # pseudo-channel each).
    fixed_limits: dict = field(default_factory=dict)
    # The resources the objective's share of the board is the largest over (design_space.py).
    share_resources: tuple = ("lut", "ff", "dsp", "bram")

    def budget(self) -> dict:
        """The resource budget: the whole device times the utilisation target, plus
        the fixed limits (the same rule as FactorFlow's ``budget_from_board``)."""
        out = {k: int(v * self.utilisation_target) for k, v in self.device.items()}
        out.update(self.fixed_limits)
        return out
