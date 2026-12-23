"""AMD Alveo U55C (XCU55C, platform xilinx_u55c_gen3x16_xdma_3_202210_1).

Every number with the measurement it comes from: the device and its shell as a whole
(``ALVEO_U55C``), and the same per SLR (super logic region) for the floorplan a target prices.
"""
from __future__ import annotations

from boards.board import Board

ALVEO_U55C = Board(
    name="alveo-u55c",
    part="xcu55c-fsvh2892-2L-e",
    device={"lut": 1_303_680, "ff": 2_607_360, "dsp": 9_024, "bram": 2_016,
            "uram": 960},
    shell={"lut": 107_889, "ff": 136_116, "dsp": 4, "bram": 198},
    routed_lut_limit=671_350,
    routed_bram_limit=1_382,
    hbm_banks=8,
    max_beat_bits=512,
    txn_latency=43.7,
    provenance={
        "device": "AMD XCU55C data sheet; same figures as Vivado's utilization reports",
        "shell.lut/ff": "'Fixed' column of every routed utilization report on the "
                        "xilinx_u55c_gen3x16_xdma_3_202210_1 shell",
        "shell.dsp": "design D: 2,052 DSP routed, 2,048 in the kernel",
        "shell.bram": "design D: 326 BRAM tiles routed, 128 in the kernel synthesis",
        "routed_lut_limit": "design A (fp32, 512 MACs, 16-beat feeder cache): 671,350 "
                            "CLB LUTs routed, 51.5% of the device, 0 overlaps "
                            "(/scratch/dguarnizo/dE6/a16, full_util_routed.rpt); the "
                            "largest design this flow has routed",
        "routed_bram_limit": "design A: 1,382 BRAM tiles routed, 68.6% of the device",
        "max_beat_bits": "every built design used 512-bit activation, weight and output "
                         "beats; nothing wider has been built",
        "hbm_banks": "the HACC generator gives Bambu kernels 32-bit address registers, "
                     "so only 8 HBM banks are reachable (engineering log, Rule 58)",
        "txn_latency": "design D on hacc-u55c-01: 28,224 single-beat reads per master "
                       "took 672 ns each at 65 MHz = 43.7 kernel cycles",
        "utilisation_target": "the whole-device rule (2026-11-13): the budget is the "
                              "whole device x 0.95 of LUT, DSP and BRAM (1,238,496 LUT, 8,572 "
                              "DSP, 1,915 BRAM); routability above the largest routed design "
                              "is evidence the targets tag, not a limit",
        "share_resources": "LUT, registers, DSP and BRAM (board.py): our objective, 2026-12-22, "
                           "counts all four",
        "fixed_limits.bundles": "32 AXI bundles: the U55C's HBM has 32 pseudo-channels, one "
                                "bundle each; the most any built design used is 10 (rso, s2n1)",
    },
    utilisation_target=0.95,
    fixed_limits={"bundles": 32},
)


# ============================================================================ per SLR
N_SLR, HBM_SLR = 3, 0
# SLLs per SLR boundary: report_utilization -slr of every U55C build ("Available" 23,040 for
# SLR2 <-> SLR1 and SLR1 <-> SLR0; g8c8m2l2 impl_1_slr_util_placed.rpt).
SLL_PER_BOUNDARY = 23_040
# Dynamic-region capacity per SLR, xilinx_u55c_gen3x16_xdma_3_202210_1: report_utilization
# -pblocks pblock_dynamic_SLR<k>, Available minus Used after place_design -unplace (Used = the
# platform's own fixed cells there, hmss_0 in SLR0), on g8c8m2l2's checkpoint, 2026-11-22
# (polar_fp/probe/place_probe2.tcl + pblock_usable.tcl; probe/p1/pblock_SLR<k>.rpt).
CAPACITY_U55C = {  # (CLB LUT, DSP, BRAM tile) per SLR
    0: (304_993, 2_664, 600), 1: (350_645, 2_784, 576), 2: (385_251, 2_928, 600)}
# WHOLE-DESIGN BASIS (2026-12-22, polar_fp2/calib/CALIBRATION.txt). CAPACITY_U55C above is where the
# kernel's cells may go; it is NOT what routes: p8g7c (dRP9, 512-ch 8g7c, 25 bundles) priced at kernel fill
# 0.60 / 0.65 / 0.16 against it and failed with SLR0 at 72.3% LUT, 85.1% BRAM, 99.2% CLB of the WHOLE SLR
# (shell + hmss_0 + kernel). Every pricing below adds the platform's own per-SLR footprint to the kernel and
# divides by the whole SLR's sites, the basis of report_utilization -slr, so the envelope and the price
# compare like with like.
# Sites per SLR (CLB LUT, DSP, BRAM tile): Used / % of every impl_1_slr_util_placed.rpt (sum 1,303,680 LUT).
SITES_U55C = {0: (439_680, 2_880, 672), 1: (432_000, 3_072, 672), 2: (432_000, 3_072, 672)}
# The platform's footprint per SLR (everything placed that is not the kernel), as FactorFlow must add it to
# its own priced kernel: the five FF-floorplanned builds (dRP7/g4c8w8free, dRP8/g4c8w16lean, dRP6/g8c4free,
# dRP6/g8c8n128, dRP9/p8g7c; 10/10/18/19/25 bundles), placed whole minus floorplan.json's priced kernel in
# that SLR, mean. LUT grows in SLR0 (hmss_0, beside the HBM) by PLATFORM_LUT_PER_BUNDLE: the synthesized HBM
# block design (bd_85ad_*) is 53,150 / 92,142 / 96,948 / 125,784 LUT at 10 / 18 / 19 / 25 bundles. BRAM: 60 /
# 90 / 50 = p8g7c, whose floorplan holds no kernel BRAM in SLR1/2 (SLR0: 572 placed - 512 kernel synthesis);
# residual <= 2 tiles on the other four; whole minus kernel synthesis is 198..200 on all 16 placed builds.
PLATFORM_U55C = {0: (9_732, 0, 60), 1: (37_972, 0, 90), 2: (18_698, 4, 50)}     # (LUT, DSP, BRAM) at 0 bundles
PLATFORM_LUT_PER_BUNDLE = 4_842                                                  # SLR0
# SLLs the platform adds on each boundary (SLR1|0, SLR2|1): placed minus FF's priced kernel SLLs, the same
# five builds, mean (5,188..5,391 and 5,119..5,144: FF's kernel SLL model is right, the offset is constant).
PLATFORM_SLL = (5_322, 5_129)


def platform(bundles: int) -> dict:
    """{SLR: (LUT, DSP, BRAM)} the platform places there, at this many AXI bundles."""
    return {s: (v[0] + (PLATFORM_LUT_PER_BUNDLE * bundles if s == HBM_SLR else 0), v[1], v[2])
            for s, v in PLATFORM_U55C.items()}
