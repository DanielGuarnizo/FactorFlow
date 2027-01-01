"""What FactorFlow knows about a board: its physical description. Each board's file fills in these fields.

A chip is full before its last LUT is taken: above a part of each resource, ``usable``, a design risks to miss its clock or not
to route. The budget and the objective (design_space.py) both count against that part. The design is everything on the chip, the
vendor's ``shell`` included.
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
    usable: dict = field(default_factory=dict)          # {resource: the part of the device's a design can use}, all of it if not named
    fixed_limits: dict = field(default_factory=dict)    # what is not a part of the device: memory channels, the current of its core supply
    share_resources: tuple = ("lut", "ff", "dsp", "bram", "bundles", "milliamps")
    watts: object = None            # {resource: how much a design needs} -> the power of the whole card while it runs, if it was measured
