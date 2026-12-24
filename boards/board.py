"""What FactorFlow knows about a board: its physical description. Each board's file fills in these fields.

The resource budget is the whole device times ``utilisation_target``, plus the fixed limits. The objective
(design_space.py) is the execution time times the largest share, over ``share_resources``, of (design - ``shell``) /
``device``: every design pays for the shell, so it is not charged to the accelerator.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Board:
    name: str
    part: str
    device: dict                    # what the chip has
    shell: dict                     # what the vendor's shell takes of it, before the accelerator gets anything
    hbm_banks: int                  # memory banks a kernel with 32-bit addresses can reach
    utilisation_target: float = 0.95                    # the part of the device a design may use
    fixed_limits: dict = field(default_factory=dict)    # what is not a part of the device: memory channels
    share_resources: tuple = ("lut", "ff", "dsp", "bram", "bundles")

    def budget(self) -> dict:
        return {**{k: int(v * self.utilisation_target) for k, v in self.device.items()}, **self.fixed_limits}
