"""AMD Alveo U55C (XCU55C) with its shell xilinx_u55c_gen3x16_xdma_3_202210_1: the chip as a whole, and region by region."""
from __future__ import annotations

from boards.board import Board

# The part of each resource a design can use without risking its clock: AMD's guidelines, for the chip and for each of its regions
# (the defaults of Vivado's report_failfast; the guide of Vitis, UG1393, "Timing Closure Considerations"). They are not hard limits:
# above them "performance can be lower than initially estimated". By how much isn't known, so FactorFlow stays below them
USABLE = {"lut": 0.70, "ff": 0.50, "dsp": 0.80, "bram": 0.80, "uram": 0.80}

ALVEO_U55C = Board(
    name="alveo-u55c",
    part="xcu55c-fsvh2892-2L-e",
    device={"lut": 1_303_680, "ff": 2_607_360, "dsp": 9_024, "bram": 2_016, "uram": 960},
    shell={"lut": 107_889, "ff": 136_116, "dsp": 4, "bram": 198},
    hbm_banks=8,
    usable=USABLE,
    # the HBM's 32 pseudo-channels, one for each AXI bundle; the platform's budget for the current of the chip's core supply
    fixed_limits={"bundles": 32, "milliamps": 100_000},
    watts=lambda resources: card_watts(resources),
)
CLOCK_STEP, CLOCK_MAX = 5, 295          # MHz: the card sets a kernel's clock in these steps; its shell is timed for 300 and Vivado for less

# ---- the regions: three dies (SLRs) in a column, the HBM below the first. Their sites, and the wires across a boundary
N_SLR, HBM_SLR = 3, 0
SITES = ((439_680, 2_880, 672), (432_000, 3_072, 672), (432_000, 3_072, 672))      # (LUT, DSP, block RAM)
SLL_PER_BOUNDARY = 23_040
# What stands in each region besides the kernel: the shell, and in the HBM's region the logic of every memory port
PLATFORM = ((9_732, 0, 60), (37_972, 0, 90), (18_698, 4, 50))
PLATFORM_LUT_PER_BUNDLE = 4_842
PLATFORM_SLL = (5_322, 5_129)           # the shell's own wires over each boundary
# The vertical wires of a region, in lengths of one interconnect tile (the horizontal ones are never the scarce ones): each of
# its 148 x 240 tiles starts, in both directions, 16 wires of length 1, 2 and 4 and 8 of length 12
REGION_ROWS = 240
REGION_WIRE = 148 * REGION_ROWS * 2 * (16 * 1 + 16 * 2 + 16 * 4 + 8 * 12)
PLATFORM_WIRE = (1_440_000, 1_710_000, 590_000)     # what the shell takes of them
PLATFORM_WIRE_PER_BUNDLE = 209_000                  # what a memory port takes in the HBM's region, up to its master


def platform(bundles: int) -> tuple:
    """(LUT, DSP, block RAM) of each region that the kernel doesn't use but can't have either."""
    return tuple((lut + PLATFORM_LUT_PER_BUNDLE * bundles * (s == HBM_SLR), dsp, bram) for s, (lut, dsp, bram) in enumerate(PLATFORM))

# ---- the current of the core supply (VCCINT), in mA: what the card draws while its kernel waits
CORE_VOLTS, IDLE_MILLIAMPS = 0.85, 12_200


def core_milliamps(kernel: float) -> float:
    """What the whole chip draws, with a kernel that draws so much."""
    return IDLE_MILLIAMPS + kernel


# ---- the power of the whole card, in W: what it draws while its kernel waits, and what for each W more in the chip's core, the losses of the regulators and the memory included
IDLE_WATTS, WATTS_PER_CORE_WATT = 26.8, 1.15


def card_watts(resources: dict) -> float:
    """What the card draws while a design with these resources runs. FactorFlow reports the energy of a run, and doesn't choose by it (design_space.py)."""
    return IDLE_WATTS + WATTS_PER_CORE_WATT * CORE_VOLTS * (resources["milliamps"] - IDLE_MILLIAMPS) / 1e3
