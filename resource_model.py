"""
Resource and interconnect cost model for FactorFlow.

WHY THIS EXISTS
---------------
FactorFlow's objective is

    Wart = (FLOPs / (WMOPs * max_latency)) * spatialUtilization
    spatialUtilization = prod_over_spatial_levels(factors.fullProduct() / mesh)

Two consequences, both measured on a real Alveo U55C (docs/BOTTLENECK_LOG.md):

1. `spatialUtilization` REWARDS filling the mesh. Using 16 of 16 lanes scores 1.0;
   using 8 of 16 halves the score. FF is therefore actively incentivised to
   maximise spatial occupancy whether or not memory can feed it.

2. There is NO interconnect term at all (`model.py:64` even carries a
   `TODO: add NoC modeling`), and `FanoutLevel.area` is documented but never read
   by `model.py`.

The result, measured: FF proposed 4,096 PEs for our conv. That design sustained
**9 MACs/cycle -- 0.22% of its lanes** -- and Vivado refused to route it:

    ERROR: [VPL 35-5] Design is not routable as its vertical wire
                      utilization is 86.85 %.

Meanwhile 256 PEs cost only 4.8% more cycles than 4,096 (13,426,058 vs
12,817,370). FF was provisioning ~16x more compute than the design could use,
and the excess went into a crossbar that made the design unbuildable.

WHAT THIS MODEL ADDS
--------------------
A device budget and an interconnect cost whose SHAPE depends on how operands
reach the PEs -- the distinction FF currently cannot express:

  * broadcast fanout (`pe_to_pe = False`): every lane indexes shared storage, so
    a crossbar is required and cost grows super-linearly in the lane count.
  * systolic fanout (`pe_to_pe = True`): each PE talks only to neighbours, so
    cost is linear -- O(1) wiring per PE.

CALIBRATION -- measured by us, on xcu55c-fsvh2892-2L-e, same 256 PEs, same FP32:

  | design                     | CLB LUTs | LUT/PE | routable |
  |----------------------------|----------|--------|----------|
  | broadcast (HLS, current)   | 542,712  | 2,120  | NO (86.85% vert. wires) |
  | systolic mesh (structural) | 177,026  |   691  | YES (230 MHz, 0 congested windows) |

  DSPs: 2 per FP32 multiply (measured 2.00 exactly, 7/7 across two workloads).

These are OUR numbers from OUR flow, not vendor estimates. Re-measure if the
generator changes materially.
"""
from __future__ import annotations
from typing import Optional
import math

# --- Device budgets -------------------------------------------------------
# Alveo U55C, from the Vivado platform report for xcu55c-fsvh2892-2L-e.
# The usable fraction is NOT 100%: the Vitis shell (HBM controllers, XDMA, AXI
# interconnect) is already placed, and our own measurement showed the design
# total exceeds the kernel by ~90k LUTs.
U55C = {
    "LUT":   1_303_680,
    "FF":    2_607_360,
    "BRAM":      2_016,   # RAMB36 tiles
    "DSP":       9_024,
    "URAM":        960,
}

# Fraction of each resource a kernel may use before routing becomes unreliable.
# LUT is capped well below 1.0 on evidence: our broadcast design was refused at
# only 41.6% device LUT because the failure was WIRES, not cells. Wire demand
# tracks local density, so a global cell budget must be conservative.
DEFAULT_HEADROOM = {"LUT": 0.60, "FF": 0.60, "BRAM": 0.70, "DSP": 0.80, "URAM": 0.80}

# --- Per-PE costs, measured (see module docstring) ------------------------
LUT_PER_PE_SYSTOLIC  = 691     # structural mesh, neighbour-only wiring
LUT_PER_PE_BROADCAST = 2_120   # HLS flat unroll, global crossbar
DSP_PER_FP32_MUL     = 2
FF_PER_PE_SYSTOLIC   = 486     # 124,256 / 256, measured


class ResourceEstimate:
    """Resource cost of a mapping, plus whether it is believed buildable."""

    def __init__(self, lut: int, ff: int, bram: int, dsp: int,
                 n_pe: int, systolic: bool):
        self.lut, self.ff, self.bram, self.dsp = lut, ff, bram, dsp
        self.n_pe, self.systolic = n_pe, systolic

    def utilisation(self, device: dict = U55C) -> dict:
        return {"LUT": self.lut / device["LUT"], "FF": self.ff / device["FF"],
                "BRAM": self.bram / device["BRAM"], "DSP": self.dsp / device["DSP"]}

    def over_budget(self, device: dict = U55C,
                    headroom: dict = DEFAULT_HEADROOM) -> list:
        """Resources exceeding their headroom. Empty list == believed buildable."""
        u = self.utilisation(device)
        return [f"{k} {u[k]*100:.1f}% > {headroom[k]*100:.0f}%"
                for k in u if k in headroom and u[k] > headroom[k]]

    def __str__(self) -> str:
        u = self.utilisation()
        kind = "systolic" if self.systolic else "broadcast"
        return (f"{self.n_pe} PE ({kind}): LUT {self.lut:,} ({u['LUT']*100:.1f}%), "
                f"FF {self.ff:,} ({u['FF']*100:.1f}%), BRAM {self.bram} "
                f"({u['BRAM']*100:.1f}%), DSP {self.dsp} ({u['DSP']*100:.1f}%)")


def estimate(arch, on_chip_operands: int = 0) -> ResourceEstimate:
    """Estimate resources for an Arch's current mapping.

    `systolic` is taken from whether EVERY spatial level declares `pe_to_pe`.
    That flag currently only adds a pipeline-warmup term in `model.py`; here it
    selects the interconnect COST MODEL, which is what actually distinguishes a
    buildable design from an unbuildable one.
    """
    n_pe, all_pe_to_pe, any_spatial = 1, True, False
    for level in arch:
        if hasattr(level, "mesh") and hasattr(level, "factors") and hasattr(level, "dims"):
            f = level.factors.fullProduct()
            if f > 1 or getattr(level, "mesh", 1) > 1:
                any_spatial = True
                n_pe *= max(1, f)
                if not getattr(level, "pe_to_pe", False):
                    all_pe_to_pe = False
    systolic = any_spatial and all_pe_to_pe

    lut_per_pe = LUT_PER_PE_SYSTOLIC if systolic else LUT_PER_PE_BROADCAST
    lut = n_pe * lut_per_pe
    if not systolic:
        # Crossbar penalty: a broadcast fanout must select among all lanes, so
        # mux depth grows with the lane count. Measured shape: mux signals went
        # 233,670 -> 1,493,843 (6.4x) for 256 -> 4096 PE (16x), i.e. ~sqrt-ish
        # super-linear growth on top of the per-PE term.
        lut += int(n_pe * math.sqrt(max(1, n_pe)) * 0.5)
    ff  = n_pe * FF_PER_PE_SYSTOLIC
    dsp = n_pe * DSP_PER_FP32_MUL
    # On-chip operands -> RAMB36 tiles (36 Kb = 1024 float32 each).
    bram = math.ceil(on_chip_operands / 1024) if on_chip_operands else 0
    return ResourceEstimate(lut, ff, bram, dsp, n_pe, systolic)


def feasibility_penalty(arch, on_chip_operands: int = 0,
                        device: dict = U55C) -> float:
    """Multiplier for Wart: 1.0 if buildable, decaying toward 0 if not.

    A hard reject would make the search space discontinuous and strand the
    optimiser; a steep penalty keeps gradients while making infeasible mappings
    strictly worse than feasible ones. This is the term whose absence let FF
    choose 4,096 lanes that could not be wired.
    """
    est = estimate(arch, on_chip_operands)
    viol = est.over_budget(device)
    if not viol:
        return 1.0
    u = est.utilisation(device)
    worst = max(u[k] / DEFAULT_HEADROOM[k] for k in u if k in DEFAULT_HEADROOM)
    return 1.0 / (worst ** 4)      # quartic: 2x over budget -> 1/16 the score
