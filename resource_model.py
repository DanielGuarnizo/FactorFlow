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

# --- THE SINGLE SOURCE OF TRUTH ------------------------------------------
# This module used to carry its own copy of the device budgets and per-PE
# costs. Measured against the routed 192-PE design (BOTTLENECK_LOG #128) that
# copy was 0.50x on LUT, 0.46x on DSP, 0.29x on registers and 0 on BRAM, and
# its 60% LUT headroom against our measured 30% routability line meant it
# would authorise 1,131 PEs where measurement authorises 196. Two models of
# one device, disagreeing by 2-3x, and FF consulted the one with less evidence.
#
# So the numbers now come from `src/codegen/feasibility.py`, which is versioned
# with the routed designs that calibrate it and flags every constant's
# provenance. This module keeps only what feasibility.py does NOT have: the
# interconnect SHAPE (`pe_to_pe` broadcast vs systolic) and the mesh-fill model.
import os, sys
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
try:
    from codegen import feasibility as _F
except ImportError as e:        # deliberately NOT swallowed -- see note below
    raise ImportError(
        "FactorFlow's resource model requires src/codegen/feasibility.py "
        f"(looked in {_SRC}). A resource model that silently disappears is "
        "worse than none: the search still reports success. Fix the path."
    ) from e

U55C = {"LUT": _F.DEVICE["lut"], "FF": _F.DEVICE["ff"],
        "BRAM": _F.DEVICE["bram"], "DSP": _F.DEVICE["dsp"],
        "URAM": _F.DEVICE["uram"]}

# Headroom. LUT is the measured routability line (0.30), not a guess: designs
# at or above ~35% device LUT failed on WIRES, below ~17% succeeded. The others
# are raw capacity -- no design here has ever failed on them, and inventing a
# ceiling would be a guess dressed as a measurement.
DEFAULT_HEADROOM = {"LUT": _F.ROUTABLE_LUT_FRACTION, "FF": 1.0,
                    "BRAM": 1.0, "DSP": 1.0, "URAM": 1.0}

# Per-PE costs, from the refitted calibration (two routed designs, 96 and 192
# PEs, current generator generation).
LUT_PER_PE_SYSTOLIC = _F.CALIB["lut_per_pe"]       # 833.9
FF_PER_PE_SYSTOLIC  = _F.CALIB["ff_per_pe"]        # 1,672
DSP_PER_PE          = _F.CALIB["dsp_per_pe"]       # 4.24

# The broadcast figure stays local: it is the only measurement of the OTHER
# interconnect shape, and feasibility.py models the systolic generator only.
#   broadcast (HLS, 256 PE) : 542,712 LUT = 2,120 LUT/PE, NOT routable
#   systolic  (structural)  : 177,026 LUT =   691 LUT/PE, routable
# 691 is the OOC mesh-only figure; in-shell with feeder+drain it is 833.9.
LUT_PER_PE_BROADCAST = 2_120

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


def spatial_shape(arch):
    """(n_pe, rows, cols, all_pe_to_pe) for the arch's CURRENT mapping.

    `cols` is the spatial level carrying the output channel M -- that is the
    one the drain instantiates an accumulator per, so it is what the BRAM cost
    depends on. `rows` is everything else spatial (the reduction). This mirrors
    the hardware: rows must divide C*R*S and cols must divide M (#75).
    """
    n_pe, rows, cols, all_pe_to_pe, any_spatial = 1, 1, 1, True, False
    for level in arch:
        if hasattr(level, "mesh") and hasattr(level, "factors") and hasattr(level, "dims"):
            f = max(1, level.factors.fullProduct())
            if f > 1 or getattr(level, "mesh", 1) > 1:
                any_spatial = True
                n_pe *= f
                # Prefer the level's NAME: our generated archs name them
                # SACols (M) and SARows (reduction), which is unambiguous.
                # Fall back to dims for hand-written archs, where BOTH fanout
                # levels may list M and the split is then a guess -- so say so
                # via `cols_ambiguous` rather than silently pick.
                nm = (level.name or "").lower()
                if "col" in nm:
                    cols *= f
                elif "row" in nm:
                    rows *= f
                elif "M" in (level.dims or []):
                    cols *= f
                else:
                    rows *= f
                if not getattr(level, "pe_to_pe", False):
                    all_pe_to_pe = False
    return n_pe, rows, cols, (any_spatial and all_pe_to_pe)


def output_tile_positions(arch) -> int:
    """n_pos: output positions the drain accumulates on-chip, = prod(P)*prod(Q).

    The drain holds one accumulator of this depth per column, double-buffered
    (#120), so this is what sets the BRAM bill. Taken over ALL levels because
    the accelerator accumulates the whole output tile it is given.
    """
    n = 1
    for level in arch:
        f = getattr(level, "factors", None)
        if f is None:
            continue
        for d in ("P", "Q"):
            try:
                n *= max(1, f.dimProduct(d))
            except Exception:
                pass
    return max(1, n)


def estimate(arch, on_chip_operands: int = 0) -> ResourceEstimate:
    """Estimate resources for an Arch's current mapping.

    `systolic` is taken from whether EVERY spatial level declares `pe_to_pe`;
    it selects the interconnect COST MODEL, which is what actually separates a
    buildable design from an unbuildable one (the 4,096-lane broadcast design
    was refused on wires at only 41.6% device LUT).
    """
    n_pe, rows, cols, systolic = spatial_shape(arch)
    n_pos = output_tile_positions(arch)

    if systolic:
        # The calibrated in-shell model: fixed feeder/drain/glue plus per-PE.
        lut = _F.CALIB["lut_fixed"] + _F.CALIB["lut_per_pe"] * n_pe
    else:
        # Broadcast: per-PE cost is 3x and a crossbar grows super-linearly on
        # top. Measured shape: mux signals 233,670 -> 1,493,843 (6.4x) for
        # 256 -> 4,096 PE (16x).
        lut = _F.CALIB["lut_fixed"] + LUT_PER_PE_BROADCAST * n_pe
        lut += int(n_pe * math.sqrt(max(1, n_pe)) * 0.5)
    ff   = _F.CALIB["ff_fixed"] + _F.CALIB["ff_per_pe"] * n_pe
    dsp  = _F.CALIB["dsp_fixed"] + _F.CALIB["dsp_per_pe"] * n_pe
    # On-chip memory, from the arrays the generator actually emits. Any extra
    # operands a caller knows about (a weight mirror, say) are charged at the
    # same measured replication.
    bram = _F.drain_bram_tiles(cols, n_pos)
    if on_chip_operands:
        bram += math.ceil(on_chip_operands / _F.WORDS_PER_RAMB36_ROW) * _F.ACC_PORT_REPLICATION
    return ResourceEstimate(int(lut), int(ff), int(round(bram)), int(dsp), n_pe, systolic)


# A mapping that cannot be built must be UNSELECTABLE, not merely unattractive.
# The old quartic penalty still returned an infeasible mapping as "best" when
# nothing feasible scored higher, and nothing in the output said so. Set this
# True only to reproduce pre-2026-10-10 results.
SOFT_PENALTY = False


def feasibility_penalty(arch, on_chip_operands: int = 0,
                        device: dict = None) -> float:
    """Wart multiplier: 1.0 if buildable, 0.0 if not (or a steep decay if SOFT).

    The platform's share of the device is added here, not in the estimate, so
    the estimate stays a statement about OUR kernel.
    """
    device = device or U55C
    est = estimate(arch, on_chip_operands)
    u = {"LUT": (est.lut + _F.PLATFORM_LUT) / device["LUT"],
         "FF":  (est.ff + _F.PLATFORM_FF) / device["FF"],
         "BRAM": est.bram / device["BRAM"],
         "DSP":  est.dsp / device["DSP"]}
    worst = max(u[k] / DEFAULT_HEADROOM[k] for k in u)
    if worst <= 1.0:
        return 1.0
    return 1.0 / (worst ** 4) if SOFT_PENALTY else 0.0


def violations(arch, on_chip_operands: int = 0, device: dict = None) -> list:
    """Human-readable reasons an arch's current mapping cannot be built."""
    device = device or U55C
    est = estimate(arch, on_chip_operands)
    need = {"LUT": est.lut + _F.PLATFORM_LUT, "FF": est.ff + _F.PLATFORM_FF,
            "BRAM": est.bram, "DSP": est.dsp}
    out = []
    for k, v in need.items():
        cap = device[k] * DEFAULT_HEADROOM[k]
        if v > cap:
            out.append(f"{k} {v:,.0f} > {cap:,.0f} ({v/cap:.2f}x over"
                       + (f", {DEFAULT_HEADROOM[k]*100:.0f}% routability ceiling)" if k == "LUT" else ")"))
    return out


# --------------------------------------------------------------------------
# Systolic mesh fill
# --------------------------------------------------------------------------
# The II=1 PE issues one MAC per cycle with ZERO stalls (BOTTLENECK_LOG #40),
# so a mesh pass costs its steps plus the time for the wavefront to reach the
# far corner. Instrumentation, 16x16, LAT=19:
#
#     pe_0_0   fire=512 stall=0 starved=19
#     pe_15_0  fire=512 stall=0 starved=304     ~ 16 hops x 19
#
# Two measured passes pin the line exactly: 512 steps -> 1,160 cycles and
# 2,048 -> 2,696. The slope is 1.000 cycles/step (II=1 confirmed a second way)
# and the intercept is 648 cycles, against (16+16)*19 + 16 = 624 predicted
# here -- 4% low, the remainder being reset and drain.
#
# This matters for MAPPING, not just for reporting: at 512 steps the mesh runs
# at 44% of its ceiling and at 2,048 it runs at 76%. A mapper that ignores fill
# will happily choose a tiling with a short innermost stream and lose half the
# machine. Charging for it makes FactorFlow prefer long inner streams.
MESH_PE_LATENCY = 19   # floating_point FMA core, Full_Usage / Rate=1


def mesh_fill_cycles(rows: int, cols: int, lat: int = MESH_PE_LATENCY,
                     weight_load: int = 0) -> int:
    """Cycles before the far corner of a rows x cols mesh is issuing MACs.

    The wavefront crosses rows hops south and cols hops east, each costing the
    PE's pipeline latency, after the column's weights have loaded serially.
    """
    return (rows + cols) * lat + (weight_load or rows)


def mesh_pass_cycles(steps: int, rows: int, cols: int,
                     lat: int = MESH_PE_LATENCY) -> int:
    """Total cycles for one mesh pass of `steps` steps, fill included."""
    return steps + mesh_fill_cycles(rows, cols, lat)


def mesh_efficiency(steps: int, rows: int, cols: int,
                    lat: int = MESH_PE_LATENCY) -> float:
    """Fraction of the rows*cols MACs/cycle ceiling this pass actually reaches."""
    return steps / mesh_pass_cycles(steps, rows, cols, lat)
