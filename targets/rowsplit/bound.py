"""
WHAT NO MAPPING CAN BEAT with the PEs of this family, whether the generator can build it or not.

legal() leaves mappings out, because the hardware for them can't be generated yet. This bound leaves none out: as many iterations of every loop
as one likes run at the same time, the others follow in any order and any tiles, and what brings the PEs their numbers costs nothing. It counts
only what every mapping needs:

  time      the iterations that are left, one a cycle, at the clock that groups of so many columns reach; or every number of the layer once over the
            memory ports, if that takes longer; and the host's start, the way of the first number from the memory and that of the last one to it
  board     the shell, the memory ports with their wires in the region beside the memory, the PEs in groups of one state, which are the smallest
            (cost.py), and a drain for each sum that is made at the same time
  current   the chip's own and that of the PEs, at slower clocks too

So the smallest value of the objective over all numbers of PEs, sums and ports is one that no design goes below. How far above it a design lies is
what a better mapping could win at most. No design wins all of it: feeders, links and memories are never for nothing.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from boards.alveo_u55c import CLOCK_STEP, core_milliamps
from design_space import shares_of, time_per_free_board

from . import cost, floorplan
from .hardware import LANES, layer_dims

MOST_COLUMNS, LEAST_CLOCK = 128, 100     # the widest group and the slowest clock (MHz) looked at: wider and slower ones only lose more
# the smallest group and the smallest drain there are
FORM = {"precision": "fp32", "groups": 1, "cols": 1, "block_W": 2, "grp_ctrl": "flow", "linear": True, "pe": "vendor", "drain_body": "flow", "stream_last": True,
        "fused_sum": True, "weights_on_demand": True, "one_state": True, "one_state_ports": True, "port_loaders": True, "port_streams": True, "link_registers": True}


def no_mapping_beats(wl: dict, bd) -> dict:
    """{score, time_ms, share, clock_mhz, pes, sums, ports}: the smallest time / free board that any mapping of the layer could have."""
    M, C, P, Q, R, S = layer_dims(wl)
    clock = {k: cost.asked_mhz({**FORM, "cols": k}, wl, smaller=True) for k in range(1, MOST_COLUMNS + 1)}
    beats = sum(-(-n // LANES) for n in (C * (P + R - 1) * (Q + S - 1), M * C * R * S, M * P * Q))
    fixed_ms = cost.HOST_START_US * 1e-3 + (cost.ROUND_LATENCY_NS + cost.WRITE_LATENCY_NS) * 1e-6
    most = int(bd.device["lut"] / _of_a_column(clock, False)["lut"][1])
    (products, left), (sums, left_out) = _left((C, R, S), most), _left((M, P, Q), most)         # the PEs of a sum, and the sums made at the same time
    products, left, sums, left_out = products[:, None, None], left[:, None, None], sums[None, :, None], left_out[None, :, None]
    groups, ports = -(-products // LANES), np.arange(1, bd.fixed_limits["bundles"] + 1)
    drain = {r: size({**FORM, "groups": 1}, 1) + (size({**FORM, "groups": 2}, 1) - size({**FORM, "groups": 1}, 1)) * (groups - 1)
             for r, size in (("lut", cost._drain_lut), ("ff", cost._drain_ff))}
    fixed = {"lut": cost.platform_lut(ports) + cost.TOP_LUT + cost.TOP_LUT_PER_PORT * ports, "dsp": bd.shell["dsp"],
             "ff": cost.PLATFORM_FF + cost.PLATFORM_FF_PER_PORT * ports + cost.TOP_FF}
    wires, best = floorplan.least_wires(0.0, *floorplan.platform_wires(ports), larger=np.maximum), {"score": math.inf}
    for mhz in range(max(clock.values()), LEAST_CLOCK - 1, -CLOCK_STEP):
        shares = []
        for in_luts in (False, True):                       # the small parts of the products
            need = {r: sums * (groups * own + products * lane + drain.get(r, 0)) + fixed[r]
                    for r, (own, lane) in _of_a_column([k for k in clock if clock[k] >= mhz], in_luts).items()}
            shares.append(shares_of({**need, "lut": (1 - cost.PAIRED_LUT) * need["lut"], "bundles": ports,
                                     "milliamps": core_milliamps(cost.kernel_milliamps(FORM, mhz) * sums * products / LANES)}, bd))
        dsps, luts = shares
        part = np.clip((dsps["dsp"] - dsps["lut"]) / (dsps["dsp"] - luts["dsp"] + luts["lut"] - dsps["lut"]), 0, 1)       # of them in LUTs: where neither is the larger share
        share = np.maximum.reduce(np.broadcast_arrays(wires, *(dsps[r] + part * (luts[r] - dsps[r]) if r in ("lut", "dsp") else np.minimum(dsps[r], luts[r]) for r in dsps)))
        ms = np.broadcast_to(np.maximum(left * left_out / (mhz * 1e3), beats / (ports * min(mhz, cost.MEMORY_BEATS) * 1e3)) + fixed_ms, share.shape)
        score = time_per_free_board(ms, share)
        i = np.unravel_index(int(score.argmin()), score.shape)
        if score[i] < best["score"]:
            best = {"score": float(score[i]), "time_ms": float(ms[i]), "share": float(share[i]), "clock_mhz": mhz, "pes": int(products[i[0], 0, 0] * sums[0, i[1], 0]),
                    "sums": int(sums[0, i[1], 0]), "ports": int(ports[i[2]])}
    return best


def _of_a_column(widths, in_luts: bool) -> dict:
    """{resource: (a column's part of its group, what each of its lanes takes)}, each the least in groups of any of these numbers of columns."""
    size = lambda cols, lanes: cost.group_size({**FORM, "cols": cols, "lanes": lanes, "fused_lut_lanes": lanes * in_luts})
    many, few = LANES, LANES // 2
    out = {}
    for name, r in (("lut", 0), ("dsp", 1), ("ff", 3)):
        lane = {k: (size(k, many)[r] - size(k, few)[r]) / (many - few) for k in widths}
        out[name] = min((size(k, many)[r] - many * lane[k]) / k for k in widths), min(lane[k] / k for k in widths)
    return out


def _left(loops: tuple, most: int) -> tuple:
    """How few iterations of some loops are left where n of them run at the same time: (every n that leaves fewer than any smaller one, what it leaves)."""
    fewest = {}
    for way in itertools.product(*({-(-n // left) for left in range(1, n + 1)} for n in loops)):
        if (n := math.prod(way)) <= most:
            fewest[n] = min(fewest.get(n, math.inf), math.prod(-(-loop // v) for loop, v in zip(loops, way)))
    out, least = [], math.inf
    for n in sorted(fewest):
        if fewest[n] < least:
            least = fewest[n]
            out.append((n, least))
    return tuple(np.array(out).T)
