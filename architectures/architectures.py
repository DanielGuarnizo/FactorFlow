from computations import gemm_coupling, conv_coupling, conv_coupling_with_stride, conv_coupling_with_stride_and_batches
from levels import *
from arch import *

# DATAFLOWS (outer to inner) (GEMMs only):
WS = ['M', 'K', 'N']
OS = ['M', 'N', 'K']
IS = ['K', 'N', 'M']


# >>> GEMMINI <<<
# > WS version  <

arch_gemmini = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [], #['N', 'K', 'M'],
        size = 2**64-1, # number of entries
        value_access_energy = 64.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = []
    ),
    MemLevel(
        name = "Scratchpad",
        dataflow_constraints = [], #WS,
        size = 512*(2**10), # number of entries
        value_access_energy = 3.47, # per operand (pJ)
        bandwidth = 32, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['out']
    ),
    FanoutLevel(
        name = "SARows",
        dim = WS[0],
        mesh = 16,
        # pe_to_pe should be used, since Gemmini uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True,
        factors_constraints = {'M': 16}
    ),
    MemLevel(
        name = "Accumulator",
        dataflow_constraints = [], #WS,
        size = (256//4)*(2**10)//16, # number of entries (PER ONE INSTANCE!!) (remember to account for operand size)
        value_access_energy = 4.01, # per operand (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {}, # the systolic array does a 16x16 matmul in this case
        bypasses = ['in', 'w']
    ),
    FanoutLevel(
        name = "SACols",
        dim = WS[1],
        mesh = 16,
        # pe_to_pe should be used, since Gemmini uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True,
        factors_constraints = {'K': 16}
    ),
    MemLevel(
        name = "Register",
        dataflow_constraints = WS,
        size = 1, # number of entries
        value_access_energy = 0.01, # per operand (pJ)
        bandwidth = 2, # operands per cycle (shared)
        factors_constraints = {'M': 1, 'K': 1, 'N': 16},
        bypasses = ['in', 'out']
    ),
    ComputeLevel(
        name = "Compute",
        dim = WS[2],
        mesh = 1,
        compute_energy = 0.28, # per compute (pJ)
        cycles = 1,
        factors_constraints = {'N': 1}
    )], coupling=gemm_coupling, name="Gemmini")

arch_gemmini_conv = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [],
        size = 2**64-1, # number of entries
        value_access_energy = 64.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = []
    ),
    MemLevel(
        name = "Scratchpad",
        dataflow_constraints = [],
        size = 512*(2**10), # number of entries
        value_access_energy = 3.47, # per operand (pJ)
        bandwidth = 32, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['out']
    ),
    FanoutLevel(
        name = "SARows",
        dim = 'M',
        mesh = 16,
        # pe_to_pe should be used, since Gemmini uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True,
        factors_constraints = {}
    ),
    MemLevel(
        name = "Accumulator",
        dataflow_constraints = [],
        size = (256//4)*(2**10)//16, # number of entries (PER ONE INSTANCE!!) (remember to account for operand size)
        value_access_energy = 4.01, # per operand (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {'M': 1, 'R': 1, 'S': 1}, # the systolic array does a 16x16 matmul in this case
        bypasses = ['in', 'w']
    ),
    FanoutLevel(
        name = "SACols",
        dim = 'C',
        mesh = 16,
        # pe_to_pe should be used, since Gemmini uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True,
        factors_constraints = {}
    ),
    MemLevel(
        name = "Register",
        dataflow_constraints = ['M', 'Q', 'C', 'R', 'S', 'P'],
        size = 1, # number of entries
        value_access_energy = 0.01, # per operand (pJ)
        bandwidth = 2, # operands per cycle (shared)
        factors_constraints = {'M': 1, 'Q': 1, 'C': 1, 'R': 1, 'S': 1},
        bypasses = ['in', 'out']
    ),
    ComputeLevel(
        name = "Compute",
        mesh = 1,
        compute_energy = 0.28, # per compute (pJ)
        cycles = 1,
    )], coupling=conv_coupling_with_stride_and_batches, name="Gemmini (conv)")


# >>> EYERISS <<<

# C -> K
# M -> M
# P -> N
arch_eyeriss = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [], # ['N', 'M', 'K'],
        size = 2**64-1, # number of entries
        value_access_energy = 64.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = []
    ),
    MemLevel(
        name = "GlobalBuffer",
        dataflow_constraints = [], #WS,
        size = 16384*8, # number of entries
        value_access_energy = 2.02, # per operand (pJ)
        bandwidth = 32, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w']
    ),
    FanoutLevel(
        name = "SACols",
        mesh = 14,
        dims = WS[:2],
        factors_constraints = {} #{'M': 8}
    ),
    FanoutLevel(
        name = "SARows",
        mesh = 12,
        # PATHOLOGICAL CASE: dims = WS[:2],
        dims = WS[:1],
        factors_constraints = {} #{'M': 12}
    ),
    MemLevel(
        name = "InRegister",
        dataflow_constraints = [], #WS,
        size = 12*2, # number of entries
        value_access_energy = 0.69, # per operand (pJ)
        bandwidth = 4, # operands per cycle (shared)
        factors_constraints = {'M': 1, 'K': 1, 'N': 1},
        bypasses = ['w', 'out']
    ),
    MemLevel(
        name = "WRegister",
        dataflow_constraints = [], #WS,
        size = 192*2, # number of entries
        value_access_energy = 1.97, # per operand (pJ)
        bandwidth = 4, # operands per cycle (shared)
        factors_constraints = {'M': 1, 'N': 1},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "OutRegister",
        dataflow_constraints = [], #WS,
        size = 16*2, # number of entries
        value_access_energy = 1.34, # per operand (pJ)
        bandwidth = 4, # operands per cycle (shared)
        factors_constraints = {'K': 1, 'N': 1},
        bypasses = ['in', 'w']
    ),
    ComputeLevel(
        name = "Compute",
        dim = WS[2],
        mesh = 1,
        compute_energy = 0.21, # per compute (pJ)
        cycles = 1,
        factors_constraints = {'N': 1}
    )], coupling=gemm_coupling, name="Eyeriss")

arch_eyeriss_conv = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [],
        size = 2**64-1, # number of entries
        value_access_energy = 64.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = []
    ),
    MemLevel(
        name = "GlobalBuffer",
        dataflow_constraints = [],
        size = 16384*8, # number of entries
        value_access_energy = 2.02, # per operand (pJ)
        bandwidth = 32, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w']
    ),
    FanoutLevel(
        name = "SACols",
        mesh = 14,
        dims = ['Q', 'M'],
        factors_constraints = {}
    ),
    FanoutLevel(
        name = "SARows",
        mesh = 12,
        dims = ['S', 'C', 'M'],
        factors_constraints = {}
    ),
    MemLevel(
        name = "InRegister",
        dataflow_constraints = ['S', 'R', 'Q', 'P', 'C', 'M'],
        size = 12*2, # number of entries
        value_access_energy = 0.69, # per operand (pJ)
        bandwidth = 4, # operands per cycle (shared)
        factors_constraints = {'M': 1, 'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1},
        bypasses = ['w', 'out']
    ),
    MemLevel(
        name = "WRegister",
        dataflow_constraints = ['R', 'C', 'S', 'Q', 'P', 'M'],
        size = 192*2, # number of entries
        value_access_energy = 1.97, # per operand (pJ)
        bandwidth = 4, # operands per cycle (shared)
        factors_constraints = {'M': 1, 'P': 1, 'Q': 1, 'S': 1},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "OutRegister",
        dataflow_constraints = ['M', 'S', 'R', 'Q', 'P', 'C'],
        size = 16*2, # number of entries
        value_access_energy = 1.34, # per operand (pJ)
        bandwidth = 4, # operands per cycle (shared)
        factors_constraints = {'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1},
        bypasses = ['in', 'w']
    ),
    ComputeLevel(
        name = "Compute",
        mesh = 1,
        compute_energy = 0.21, # per compute (pJ)
        cycles = 1,
    )], coupling=conv_coupling_with_stride_and_batches, name="Eyeriss (conv)")


# >>> ALVEO U55C <<<

arch_alveo_u55c_conv = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [],
        size = 2**64-1,
        value_access_energy = 128.0,      # HBM2e estimate (pJ)
        # UNITS: operands/clock-cycle (FactorFlow/levels.py:135-136), NOT ports.
        # The previous value of 32 was set as "32 HBM channels" -- a category
        # error: it conflated a port count with a throughput.
        #
        # Derived from the AXI interface this accelerator actually instantiates
        # (src/codegen/conv/port_spec.py: axi_bundles = 8, 512-bit cache line):
        #     read : 8 bundles x 16 floats/line / 8.5 cc per line = 15.06 op/cc
        #     write: 8 bundles x 16 floats/line /  28 cc per line =  4.57 op/cc
        # The per-line cycle costs are the real kernel's own hardware counters
        # (src/bambu_calibration.json:52-61), not the microbenchmark's 55.87 --
        # that one ran with no cache, a 32-bit master and ONE outstanding
        # transaction, so it measured a regime this kernel never enters.
        #
        # WHY THIS SLOT AND NOT rd_latency_per_float: model.py:118 computes
        # `accesses / bandwidth`, so 1/bandwidth IS cycles-per-operand -- exactly
        # what rd_busy/rd_txn measures. Putting the same measurement in
        # rd_latency_per_float as well (model.py:123-128 adds it ON TOP) would
        # charge it twice. Hence the latency terms stay 0.0 below.
        #
        # KEEP IN SYNC with port_spec.py's axi_bundles: this is a property of
        # the interface we build, so changing the bundle count changes this.
        # PROVISIONAL: the 8.5/28 figures predate the 512-bit cache; re-measure
        # with --hw-profile once a u55c kernel runs on the board.
        read_bandwidth = 15.06,
        write_bandwidth = 4.57,
        factors_constraints = {},
        bypasses = [],
        # DELIBERATELY 0.0 -- the memory cost is modelled in read/write_bandwidth
        # above, and putting it here as well would charge it TWICE.
        #
        # model.py:123-128 adds `getRead()/active_instances * rd_latency_per_float`
        # ON TOP of the already-computed bandwidth-bound latency, with no overlap
        # term. For DRAM active_instances is 1, so any nonzero value charges a
        # full round-trip serially for every single word. With the old 56.0 that
        # was 660,480 x 56 = 36,986,880 cc of the 37,024,512 cc FF reported for
        # ex12_u55c -- the latency term WAS the whole prediction.
        #
        # The measurement itself is real but belongs in bandwidth: rd_busy/rd_txn
        # counts cycles the channel is OCCUPIED, i.e. inverse throughput, which is
        # exactly 1/bandwidth. It is one quantity, not two costs.
        #
        # Corrections to what this comment used to claim: the kernel drives
        # 8 AXI bundles, not 16 (port_spec.py: axi_bundles = 8); and Bambu does
        # NOT pipeline them -- each bundle's cache read channel is a strictly
        # 1-outstanding FSM with arlen=0 (PandA-bambu NC_CACHE_IPs.xml:411-418).
        # The amortisation comes from 16 floats per cache line x 8 bundles.
        #
        # Restore a nonzero value ONLY if the access pattern becomes dependent
        # (pointer-chasing), where latency genuinely cannot overlap with itself.
        rd_latency_per_float = 0.0,
        wr_latency_per_float = 0.0
    ),
    # ---- On-chip buffer. Named BRAM after the actual U55C component. --------
    # This level was MISSING, and its absence was the root cause of the board
    # routing failures. The code generator staged whole tensors on-chip
    # (gb_weight 147 KB + gb_input 861 KB for ex12_u55c) because no level told
    # it a tile size. Post-place congestion analysis found RAMB at 100% inside
    # the kernel's own windows while the device sat 84% empty.
    #
    # Declaring it lets FactorFlow TILE into it, and therefore BOUND it.
    #
    # size (FF units: number-of-operands, levels.py:117) = 54,432 operands
    #     = 218 KB = ~18 BRAM tiles of the 2016 the device has (2%).
    #
    # NOT the device maximum, deliberately. Characterised by sweeping the
    # declared size and measuring what FF does with it (ex12_u55c, M64 P56 Q56
    # C64 R3 S3). "acc span" is the partial-sum storage FF's loop order forces,
    # i.e. the outputs live across the outermost reduction loop:
    #
    #   declared   %dev   acc span   on-chip   tiles   DRAM In_R   FF latency
    #   2,322,432  100%    200,704   214,528     186     215,296    4.392e+04
    #     435,456   19%    200,704   214,528     186     215,296    4.392e+04
    #     217,728    9%     50,176    62,848      55     215,296    4.392e+04
    #     108,864    5%     28,672    42,496      37     215,296    4.392e+04
    #      54,432    2%      7,168    20,992      18     237,568    4.392e+04  <- chosen
    #      27,216    1%      2,048     9,728       8     519,680    4.392e+04
    #      13,608    1%    200,704   213,184     185     623,616    1.318e+05  <- CLIFF
    #       3,402    0%    200,704   202,880     176   3,612,672    3.953e+05
    #
    # Two facts drive the choice. Storage falls 186 -> 8 tiles with ZERO change
    # in FF's predicted latency, so the whole upper range is capacity FF spends
    # without benefit. And below 27,216 there is a CLIFF: FF abandons buffering,
    # the accumulator blows back to 200,704, output traffic triples and latency
    # jumps 3x. 54,432 is the largest reduction that costs nothing in latency,
    # pays only 10% extra input traffic, and sits 4x above the cliff -- margin
    # matters because the mapping flips discontinuously there.
    #
    # Raise this only with evidence that the board can hold more: the design
    # that congested used 445 BRAM tiles (22%) with RAMB at 100% inside the
    # kernel's own windows.
    # bandwidth: BRAM is dual-ported; 1512 usable tiles x 2 ports = 3024 op/cc
    #     when fully banked. That is the DEVICE capability. Our Bambu flow
    #     currently gets far less (--channels-number ports, default 2) -- that
    #     gap is a toolchain limitation and is tracked outside this model.
    # bypasses: none. Unlike Eyeriss (which bypasses 'w' here), we have ~9 MB
    #     and stage all three operands.
    # value_access_energy: PLACEHOLDER, carried over from the Eyeriss 65nm SRAM
    #     figure. No Accelergy model exists for U55C BRAM, so ENERGY AND EDP
    #     FROM THIS ARCHITECTURE ARE NOT TRUSTWORTHY -- rank on latency only
    #     until this is characterised.
    MemLevel(
        name = "BRAM",
        dataflow_constraints = [],
        size = 54432,
        value_access_energy = 2.02,
        read_bandwidth = 1512,
        write_bandwidth = 1512,
        factors_constraints = {},
        bypasses = []
    ),
    # ---- PE mesh, bounded by the DSP budget --------------------------------
    # 64 x 64 = 4096 PEs. The previous 96 x 94 = 9024 took the raw DSP48E2
    # count as the PE count, but a float32 multiply consumes TWO DSP48E2 --
    # measured 2.00 exactly, 7/7 across two workloads and five channel settings
    # (kernel-scoped ulp_panda_*_utilization_synth.rpt vs RTL instance counts).
    # So the true ceiling is 9024/2 = 4512 multipliers, and the old value was
    # 2x optimistic on its own terms.
    #
    # 4096 is the largest power-of-two product under 4512. Chosen over an exact
    # 96 x 47 because FF enforces factors.fullProduct() <= mesh per level
    # (levels.py:940), and a prime mesh of 47 would reject perfectly good shapes
    # for purely arithmetic reasons (e.g. SARows S:3 x C:16 = 48 > 47).
    #
    # This is a DEVICE property. What our current Bambu + Vivado flow can
    # actually route is much smaller (96 PEs routed, 168 failed), but that is a
    # toolchain limitation and must NOT be encoded here -- FactorFlow's job is
    # to describe the hardware truthfully.
    FanoutLevel(
        name = "SACols",
        mesh = 64,
        dims = ['Q', 'M'],
        # pe_to_pe: operands are forwarded PE->PE (systolic), not multicast in
        # one shot. This is what a real systolic array does, and it is the model
        # that matches a structurally-generated mesh. FF charges a pipeline
        # warmup of (mesh - 1) cycles per tile for it (model.py:133-135).
        #
        # Left False previously (the FanoutLevel default, levels.py:832), which
        # models free broadcast to all 4096 lanes. That is what the current
        # flat-unrolled codegen actually builds -- and it is why every lane must
        # be fed from a central memory, costing 640 on-chip loads per temporal
        # iteration through Bambu's 2 default ports (measured: 313 cyc/iter
        # against a 320-cycle fetch floor).
        pe_to_pe = True,
        factors_constraints = {}
    ),
    FanoutLevel(
        name = "SARows",
        mesh = 64,
        dims = ['S', 'C', 'M'],
        # pe_to_pe: operands are forwarded PE->PE (systolic), not multicast in
        # one shot. This is what a real systolic array does, and it is the model
        # that matches a structurally-generated mesh. FF charges a pipeline
        # warmup of (mesh - 1) cycles per tile for it (model.py:133-135).
        #
        # Left False previously (the FanoutLevel default, levels.py:832), which
        # models free broadcast to all 4096 lanes. That is what the current
        # flat-unrolled codegen actually builds -- and it is why every lane must
        # be fed from a central memory, costing 640 on-chip loads per temporal
        # iteration through Bambu's 2 default ports (measured: 313 cyc/iter
        # against a 320-cycle fetch floor).
        pe_to_pe = True,
        factors_constraints = {}
    ),
    MemLevel(
        name = "InRegister",
        dataflow_constraints = ['S', 'R', 'Q', 'P', 'C', 'M'],
        size = 12*2,
        value_access_energy = 0.69,
        bandwidth = 4,
        factors_constraints = {'M': 1, 'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1},
        bypasses = ['w', 'out']
    ),
    MemLevel(
        name = "WRegister",
        dataflow_constraints = ['R', 'C', 'S', 'Q', 'P', 'M'],
        size = 192*2,
        value_access_energy = 1.97,
        bandwidth = 4,
        factors_constraints = {'M': 1, 'P': 1, 'Q': 1, 'S': 1},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "OutRegister",
        dataflow_constraints = ['M', 'S', 'R', 'Q', 'P', 'C'],
        size = 16*2,
        value_access_energy = 1.34,
        bandwidth = 4,
        factors_constraints = {'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1},
        bypasses = ['in', 'w']
    ),
    ComputeLevel(
        name = "Compute",
        mesh = 1,
        compute_energy = 0.21,
        cycles = 1,
    )], coupling=conv_coupling_with_stride_and_batches, name="Alveo U55C (conv)")


# >>> SIMBA <<<

# C -> K
# M -> M
# P -> N
# REMEMBER: number of entries, aka size, is (width*depth)/(cluster_size*datawidth)

# ---------------------------------------------------------------------------
# arch_alveo_u55c_conv_routable
#
# IDENTICAL to arch_alveo_u55c_conv except the two SA fanout meshes are 16x16
# (256 PEs) instead of 64x64 (4096).
#
# WHY THIS EXISTS AS A SEPARATE ARCHITECTURE, not an edit to the real one:
# `arch_alveo_u55c_conv`'s mesh = 64 is a statement of PHYSICAL fact -- 9,024
# DSP48E2 / 2 per float32 multiply = 4,512 multipliers the silicon can hold.
# That must not be corrupted with toolchain limits.
#
# But 4,096 PEs is not BUILDABLE, measured end to end:
#   - RTL: 3,255,058 lines / 184 MB / 1,493,843 mux signals
#   - Vivado synthesis: dies at 8 MB stack; with -stack 2000 it reaches 205 GB RSS
#   - projected LUTs: 4096 x 202..359 = 63%..113% of the 1,303,680 available
#   - largest design this project has EVER routed: 70,070 lines (96 PE)
#
# And it buys nothing: measured PE utilisation is 0.22-0.32%. The design sustains
# 9-13 MACs/cycle; ~14 PEs would match that. Going 3072 -> 4096 PEs bought +1.1%.
#
# So this architecture says: "the subset of the U55C we can actually route".
# It is the honest way to get a board result without lying about the hardware.
# See docs/BOTTLENECK_LOG.md.
# ---------------------------------------------------------------------------
arch_alveo_u55c_conv_routable = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [],
        size = 2**64-1,
        value_access_energy = 128.0,      # HBM2e estimate (pJ)
        # UNITS: operands/clock-cycle (FactorFlow/levels.py:135-136), NOT ports.
        # The previous value of 32 was set as "32 HBM channels" -- a category
        # error: it conflated a port count with a throughput.
        #
        # Derived from the AXI interface this accelerator actually instantiates
        # (src/codegen/conv/port_spec.py: axi_bundles = 8, 512-bit cache line):
        #     read : 8 bundles x 16 floats/line / 8.5 cc per line = 15.06 op/cc
        #     write: 8 bundles x 16 floats/line /  28 cc per line =  4.57 op/cc
        # The per-line cycle costs are the real kernel's own hardware counters
        # (src/bambu_calibration.json:52-61), not the microbenchmark's 55.87 --
        # that one ran with no cache, a 32-bit master and ONE outstanding
        # transaction, so it measured a regime this kernel never enters.
        #
        # WHY THIS SLOT AND NOT rd_latency_per_float: model.py:118 computes
        # `accesses / bandwidth`, so 1/bandwidth IS cycles-per-operand -- exactly
        # what rd_busy/rd_txn measures. Putting the same measurement in
        # rd_latency_per_float as well (model.py:123-128 adds it ON TOP) would
        # charge it twice. Hence the latency terms stay 0.0 below.
        #
        # KEEP IN SYNC with port_spec.py's axi_bundles: this is a property of
        # the interface we build, so changing the bundle count changes this.
        # PROVISIONAL: the 8.5/28 figures predate the 512-bit cache; re-measure
        # with --hw-profile once a u55c kernel runs on the board.
        read_bandwidth = 15.06,
        write_bandwidth = 4.57,
        factors_constraints = {},
        bypasses = [],
        # DELIBERATELY 0.0 -- the memory cost is modelled in read/write_bandwidth
        # above, and putting it here as well would charge it TWICE.
        #
        # model.py:123-128 adds `getRead()/active_instances * rd_latency_per_float`
        # ON TOP of the already-computed bandwidth-bound latency, with no overlap
        # term. For DRAM active_instances is 1, so any nonzero value charges a
        # full round-trip serially for every single word. With the old 56.0 that
        # was 660,480 x 56 = 36,986,880 cc of the 37,024,512 cc FF reported for
        # ex12_u55c -- the latency term WAS the whole prediction.
        #
        # The measurement itself is real but belongs in bandwidth: rd_busy/rd_txn
        # counts cycles the channel is OCCUPIED, i.e. inverse throughput, which is
        # exactly 1/bandwidth. It is one quantity, not two costs.
        #
        # Corrections to what this comment used to claim: the kernel drives
        # 8 AXI bundles, not 16 (port_spec.py: axi_bundles = 8); and Bambu does
        # NOT pipeline them -- each bundle's cache read channel is a strictly
        # 1-outstanding FSM with arlen=0 (PandA-bambu NC_CACHE_IPs.xml:411-418).
        # The amortisation comes from 16 floats per cache line x 8 bundles.
        #
        # Restore a nonzero value ONLY if the access pattern becomes dependent
        # (pointer-chasing), where latency genuinely cannot overlap with itself.
        rd_latency_per_float = 0.0,
        wr_latency_per_float = 0.0
    ),
    # ---- On-chip buffer. Named BRAM after the actual U55C component. --------
    # This level was MISSING, and its absence was the root cause of the board
    # routing failures. The code generator staged whole tensors on-chip
    # (gb_weight 147 KB + gb_input 861 KB for ex12_u55c) because no level told
    # it a tile size. Post-place congestion analysis found RAMB at 100% inside
    # the kernel's own windows while the device sat 84% empty.
    #
    # Declaring it lets FactorFlow TILE into it, and therefore BOUND it.
    #
    # size (FF units: number-of-operands, levels.py:117) = 54,432 operands
    #     = 218 KB = ~18 BRAM tiles of the 2016 the device has (2%).
    #
    # NOT the device maximum, deliberately. Characterised by sweeping the
    # declared size and measuring what FF does with it (ex12_u55c, M64 P56 Q56
    # C64 R3 S3). "acc span" is the partial-sum storage FF's loop order forces,
    # i.e. the outputs live across the outermost reduction loop:
    #
    #   declared   %dev   acc span   on-chip   tiles   DRAM In_R   FF latency
    #   2,322,432  100%    200,704   214,528     186     215,296    4.392e+04
    #     435,456   19%    200,704   214,528     186     215,296    4.392e+04
    #     217,728    9%     50,176    62,848      55     215,296    4.392e+04
    #     108,864    5%     28,672    42,496      37     215,296    4.392e+04
    #      54,432    2%      7,168    20,992      18     237,568    4.392e+04  <- chosen
    #      27,216    1%      2,048     9,728       8     519,680    4.392e+04
    #      13,608    1%    200,704   213,184     185     623,616    1.318e+05  <- CLIFF
    #       3,402    0%    200,704   202,880     176   3,612,672    3.953e+05
    #
    # Two facts drive the choice. Storage falls 186 -> 8 tiles with ZERO change
    # in FF's predicted latency, so the whole upper range is capacity FF spends
    # without benefit. And below 27,216 there is a CLIFF: FF abandons buffering,
    # the accumulator blows back to 200,704, output traffic triples and latency
    # jumps 3x. 54,432 is the largest reduction that costs nothing in latency,
    # pays only 10% extra input traffic, and sits 4x above the cliff -- margin
    # matters because the mapping flips discontinuously there.
    #
    # Raise this only with evidence that the board can hold more: the design
    # that congested used 445 BRAM tiles (22%) with RAMB at 100% inside the
    # kernel's own windows.
    # bandwidth: BRAM is dual-ported; 1512 usable tiles x 2 ports = 3024 op/cc
    #     when fully banked. That is the DEVICE capability. Our Bambu flow
    #     currently gets far less (--channels-number ports, default 2) -- that
    #     gap is a toolchain limitation and is tracked outside this model.
    # bypasses: none. Unlike Eyeriss (which bypasses 'w' here), we have ~9 MB
    #     and stage all three operands.
    # value_access_energy: PLACEHOLDER, carried over from the Eyeriss 65nm SRAM
    #     figure. No Accelergy model exists for U55C BRAM, so ENERGY AND EDP
    #     FROM THIS ARCHITECTURE ARE NOT TRUSTWORTHY -- rank on latency only
    #     until this is characterised.
    MemLevel(
        name = "BRAM",
        dataflow_constraints = [],
        size = 54432,
        value_access_energy = 2.02,
        read_bandwidth = 1512,
        write_bandwidth = 1512,
        factors_constraints = {},
        bypasses = []
    ),
    # ---- PE mesh, bounded by the DSP budget --------------------------------
    # 64 x 64 = 4096 PEs. The previous 96 x 94 = 9024 took the raw DSP48E2
    # count as the PE count, but a float32 multiply consumes TWO DSP48E2 --
    # measured 2.00 exactly, 7/7 across two workloads and five channel settings
    # (kernel-scoped ulp_panda_*_utilization_synth.rpt vs RTL instance counts).
    # So the true ceiling is 9024/2 = 4512 multipliers, and the old value was
    # 2x optimistic on its own terms.
    #
    # 4096 is the largest power-of-two product under 4512. Chosen over an exact
    # 96 x 47 because FF enforces factors.fullProduct() <= mesh per level
    # (levels.py:940), and a prime mesh of 47 would reject perfectly good shapes
    # for purely arithmetic reasons (e.g. SARows S:3 x C:16 = 48 > 47).
    #
    # This is a DEVICE property. What our current Bambu + Vivado flow can
    # actually route is much smaller (96 PEs routed, 168 failed), but that is a
    # toolchain limitation and must NOT be encoded here -- FactorFlow's job is
    # to describe the hardware truthfully.
    FanoutLevel(
        name = "SACols",
        mesh = 16,
        dims = ['Q', 'M'],
        # pe_to_pe: operands are forwarded PE->PE (systolic), not multicast in
        # one shot. This is what a real systolic array does, and it is the model
        # that matches a structurally-generated mesh. FF charges a pipeline
        # warmup of (mesh - 1) cycles per tile for it (model.py:133-135).
        #
        # Left False previously (the FanoutLevel default, levels.py:832), which
        # models free broadcast to all 4096 lanes. That is what the current
        # flat-unrolled codegen actually builds -- and it is why every lane must
        # be fed from a central memory, costing 640 on-chip loads per temporal
        # iteration through Bambu's 2 default ports (measured: 313 cyc/iter
        # against a 320-cycle fetch floor).
        pe_to_pe = True,
        factors_constraints = {}
    ),
    FanoutLevel(
        name = "SARows",
        mesh = 16,
        dims = ['S', 'C', 'M'],
        # pe_to_pe: operands are forwarded PE->PE (systolic), not multicast in
        # one shot. This is what a real systolic array does, and it is the model
        # that matches a structurally-generated mesh. FF charges a pipeline
        # warmup of (mesh - 1) cycles per tile for it (model.py:133-135).
        #
        # Left False previously (the FanoutLevel default, levels.py:832), which
        # models free broadcast to all 4096 lanes. That is what the current
        # flat-unrolled codegen actually builds -- and it is why every lane must
        # be fed from a central memory, costing 640 on-chip loads per temporal
        # iteration through Bambu's 2 default ports (measured: 313 cyc/iter
        # against a 320-cycle fetch floor).
        pe_to_pe = True,
        factors_constraints = {}
    ),
    MemLevel(
        name = "InRegister",
        dataflow_constraints = ['S', 'R', 'Q', 'P', 'C', 'M'],
        size = 12*2,
        value_access_energy = 0.69,
        bandwidth = 4,
        factors_constraints = {'M': 1, 'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1},
        bypasses = ['w', 'out']
    ),
    MemLevel(
        name = "WRegister",
        dataflow_constraints = ['R', 'C', 'S', 'Q', 'P', 'M'],
        size = 192*2,
        value_access_energy = 1.97,
        bandwidth = 4,
        factors_constraints = {'M': 1, 'P': 1, 'Q': 1, 'S': 1},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "OutRegister",
        dataflow_constraints = ['M', 'S', 'R', 'Q', 'P', 'C'],
        size = 16*2,
        value_access_energy = 1.34,
        bandwidth = 4,
        factors_constraints = {'C': 1, 'P': 1, 'Q': 1, 'R': 1, 'S': 1},
        bypasses = ['in', 'w']
    ),
    ComputeLevel(
        name = "Compute",
        mesh = 1,
        compute_energy = 0.21,
        cycles = 1,
    )], coupling=conv_coupling_with_stride_and_batches, name="Alveo U55C (conv)")


# >>> SIMBA <<<

# C -> K
# M -> M
# P -> N
# REMEMBER: number of entries, aka size, is (width*depth)/(cluster_size*datawidth)
arch_simba = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [],
        size = 2**64-1, # number of entries
        value_access_energy = 64.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = []
    ),
    MemLevel(
        name = "GlobalBuffer",
        dataflow_constraints = [], #WS,
        size = 65536, # number of entries
        value_access_energy = 1.85, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w']
    ),
    FanoutLevel(
        name = "PEs",
        mesh = 16,
        dims = ['K', 'M'],
        factors_constraints = {}
    ),
    MemLevel(
        name = "PEInputBuffer",
        dataflow_constraints = [],
        size = 8192, # number of entries # was 65536
        value_access_energy = 3.85, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w', 'out']
    ),
    FanoutLevel(
        name = "DistributionBuffers",
        mesh = 4,
        dims = ['M'],
        factors_constraints = {}
    ),
    MemLevel(
        name = "PEWeightBuffer",
        dataflow_constraints = [],
        size = 32768, # number of entries
        value_access_energy = 15.16, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "PEAccuBuffer",
        dataflow_constraints = [],
        size = 1024, # number of entries # was 128
        value_access_energy = 30.35, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'w']
    ),
    FanoutLevel(
        name = "RegMac",
        mesh = 4,
        dims = ['K'],
        factors_constraints = {}
    ),
    MemLevel(
        name = "PEWeightRegs",
        dataflow_constraints = [],
        size = 1, # number of entries (64 in TL)
        value_access_energy = 0.70, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    ComputeLevel(
        name = "Compute",
        dim = WS[2],
        mesh = 1,
        compute_energy = 0.32, # per compute (pJ)
        cycles = 1,
        factors_constraints = {'N': 1}
    )], coupling=gemm_coupling, name="Simba")

arch_simba_conv = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [],
        size = 2**64-1, # number of entries
        value_access_energy = 64.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = []
    ),
    MemLevel(
        name = "GlobalBuffer",
        dataflow_constraints = [], #WS,
        size = 65536, # number of entries
        value_access_energy = 1.85, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w']
    ),
    FanoutLevel(
        name = "PEs",
        mesh = 16,
        dims = ['M', 'C'],
        factors_constraints = {}
    ),
    MemLevel(
        name = "PEInputBuffer",
        dataflow_constraints = [],
        size = 8192, # number of entries # was 65536
        value_access_energy = 3.85, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w', 'out']
    ),
    FanoutLevel(
        name = "DistributionBuffers",
        mesh = 4,
        dims = ['M'],
        factors_constraints = {}
    ),
    MemLevel(
        name = "PEWeightBuffer",
        dataflow_constraints = [],
        size = 32768, # number of entries
        value_access_energy = 15.16, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "PEAccuBuffer",
        dataflow_constraints = [],
        size = 1024, # number of entries # was 128
        value_access_energy = 30.35, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'w']
    ),
    FanoutLevel(
        name = "RegMac",
        mesh = 4,
        dims = ['C'],
        factors_constraints = {}
    ),
    MemLevel(
        name = "PEWeightRegs",
        dataflow_constraints = [],
        size = 1, # number of entries (64 in TL)
        value_access_energy = 0.70, # per operand (pJ)
        bandwidth = 2**10, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    ComputeLevel(
        name = "Compute",
        mesh = 1,
        compute_energy = 0.32, # per compute (pJ)
        cycles = 1,
    )], coupling=conv_coupling_with_stride_and_batches, name="Simba (conv)")


# >>>  TPU  <<<
# > 8bit mode <

# NOTE: use STEPS_TO_EXPLORE = 2

arch_tpu = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = [],
        size = 8*2**30, # number of entries
        value_access_energy = 560.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w']
    ),
    MemLevel(
        name = "WeightsDRAM",
        dataflow_constraints = [],
        size = 8*2**30, # number of entries
        value_access_energy = 560.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "UnifiedBuffer",
        dataflow_constraints = [],
        size = 24*(2**20), # number of entries
        value_access_energy = 19.66, # per operand (pJ)
        bandwidth = 32, # operands per cycle (shared)
        factors_constraints = {},
        # The Unified Buffer also stores outputs after the activation is
        # performed. Not modeled as we are only interested in GEMMs.
        bypasses = ['w', 'out']
    ),
    MemLevel(
        name = "WeightsFIFO",
        dataflow_constraints = [],
        size = 4*2**16, # number of entries
        value_access_energy = 2.11, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    FanoutLevel(
        name = "SARows",
        dim = WS[0],
        mesh = 256,
        # pe_to_pe should be used, since the TPU uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True, 
        factors_constraints = {}
    ),
    MemLevel(
        name = "Accumulator",
        dataflow_constraints = [],
        size = 4096, # number of entries (PER ONE INSTANCE!!) (remember to account for operand size)
        value_access_energy = 3.03, # per operand (pJ)
        bandwidth = 8, # operands per cycle (shared)
        multiple_buffering = 2, # be wary of THIS!!!
        factors_constraints = {},
        bypasses = ['in', 'w']
    ),
    FanoutLevel(
        name = "SACols",
        dim = WS[1],
        mesh = 256,
        # pe_to_pe should be used, since the TPU uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True, 
        factors_constraints = {}
    ),
    MemLevel(
        name = "Register",
        dataflow_constraints = WS,
        size = 2, # number of entries
        value_access_energy = 0.01, # per operand (pJ)
        bandwidth = 2, # operands per cycle (shared)
        multiple_buffering = 2,
        factors_constraints = {'M': 1, 'K': 1}, # L is free
        bypasses = ['in', 'out']
    ),
    ComputeLevel(
        name = "Compute",
        dim = WS[2],
        mesh = 1,
        compute_energy = 0.15, # per compute (pJ)
        cycles = 1,
        factors_constraints = {'N': 1}
    )], coupling=gemm_coupling, name="TPUv1")

arch_tpu_conv = Arch([
    MemLevel(
        name = "DRAM",
        dataflow_constraints = ['M', 'Q', 'C', 'R', 'S', 'P'],
        size = 8*2**30, # number of entries
        value_access_energy = 560.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['w']
    ),
    MemLevel(
        name = "WeightsDRAM",
        dataflow_constraints = [],
        size = 8*2**30, # number of entries
        value_access_energy = 560.00, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    MemLevel(
        name = "UnifiedBuffer",
        dataflow_constraints = [],
        size = 24*(2**20), # number of entries
        value_access_energy = 19.66, # per operand (pJ)
        bandwidth = 32, # operands per cycle (shared)
        factors_constraints = {},
        # The Unified Buffer also stores outputs after the activation is
        # performed. Not modeled as we are only interested in the conv.
        bypasses = ['w', 'out']
    ),
    MemLevel(
        name = "WeightsFIFO",
        dataflow_constraints = [],
        size = 4*2**16, # number of entries
        value_access_energy = 2.11, # per operand/scalar access (pJ)
        bandwidth = 8, # operands per cycle (shared)
        factors_constraints = {},
        bypasses = ['in', 'out']
    ),
    FanoutLevel(
        name = "SARows",
        dim = 'M',
        mesh = 256,
        # pe_to_pe should be used, since the TPU uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True, 
        factors_constraints = {}
    ),
    MemLevel(
        name = "Accumulator",
        dataflow_constraints = [],
        size = 4096, # number of entries (PER ONE INSTANCE!!) (remember to account for operand size)
        value_access_energy = 3.03, # per operand (pJ)
        bandwidth = 8, # operands per cycle (shared)
        multiple_buffering = 2, # be wary of THIS!!!
        factors_constraints = {}, # output stationary
        bypasses = ['in', 'w']
    ),
    FanoutLevel(
        name = "SACols",
        dim = 'C',
        mesh = 256,
        # pe_to_pe should be used, since the TPU uses a systolic array, but Timeloop
        # does not have this feature, so for sake of comparison, it is turned off
        #pe_to_pe = True, 
        factors_constraints = {}
    ),
    MemLevel(
        name = "Register",
        dataflow_constraints = ['M', 'Q', 'C', 'R', 'S', 'P'],
        size = 2, # number of entries
        value_access_energy = 0.01, # per operand (pJ)
        bandwidth = 2, # operands per cycle (shared)
        multiple_buffering = 2,
        factors_constraints = {'M': 1, 'Q': 1, 'C': 1, 'R': 1, 'S': 1},
        bypasses = ['in', 'out']
    ),
    ComputeLevel(
        name = "Compute",
        mesh = 1,
        compute_energy = 0.15, # per compute (pJ)
        cycles = 1,
    )], coupling=conv_coupling_with_stride_and_batches, name="TPUv1 (conv)")


# >>>  NVDLA  <<<
# >  small ver. <

#arch_nvdla = [
#]

"""
ChatGPT gathering information on NVDLA:

--------------------------------------------------------------------------------

The exact configuration of the NVDLA (Nvidia Deep Learning Accelerator) used in the experiments is as
follows:

- **PE Array**: 64x8
- **NoC (Network-on-Chip)**: Bus + Tree
- **Dataflow**: Weight-stationary

This configuration is part of the specifications listed for the target spatial accelerator architectures
in the document. The weight-stationary dataflow implies that the weight matrix
(input matrix B in GEMM operation) remains stationary, and the input matrix A is streamed through the
PEs (Processing Elements)[^1^][1]. The NoC design facilitates the communication between the PEs and the
global shared scratchpad memory[^2^][2].

--------------------------------------------------------------------------------

The NVIDIA® Deep Learning Accelerator (NVDLA) is a hardware accelerator designed for deep learning
inference operations[^1^][1]. It is highly configurable and modular, allowing it to be tailored for
various applications. Here's a summary of the memory hierarchy for a "small" NVDLA accelerator based
on the requirements you provided:

- **PE Array Configuration**: The PE (Processing Element) array is configured as 64x8, which indicates
  the parallelism in the input feature channel dimension (Atomic-C) and output feature channel dimension
  (Atomic-K)[^2^][2]. This impacts the total number of MAC (Multiply-Accumulate) operations, convolution
  buffer read bandwidth, and accumulator instance number[^3^][3][^4^][4].

- **Memory Hierarchy Levels**:
  - **Convolution Buffer (CBUF)**: This is the primary memory level where both weight data and feature
    data for the convolution function are stored[^5^][5]. It is configurable to accommodate different
    ratios between feature and weight data[^6^][6]. The size of the CBUF depends on the CNN size, and it
    is preferable if the full size of either weight data or feature data of one hardware layer can be
    stored in the CBUF[^7^][7].
  - **Dedicated SRAM**: The NVDLA can connect to on-chip SRAM or other high-bandwidth low-latency
    buses through the SRAMIF interface[^8^][8]. This is used for lower latency and higher throughput.

- **Operand Size**:
  - The operand size at each level can vary based on the precision required by the application.
    NVDLA supports multiple data types, including INT8, INT16, and FP16[^9^][9]. For a "small" implementation,
    INT8 (8 bits) is likely sufficient.

- **Operand Storage**:
  - **Inputs**: Stored in the Convolution Buffer and fetched from the system memory or dedicated SRAM.
  - **Weights**: Also stored in the Convolution Buffer, with support for sparse weight compression to
    save memory bandwidth[^10^][10].
  - **Outputs**: Stored temporarily in the accumulator buffers and then written back to the system memory.

- **Operand Flow**:
  - Operands flow from one layer to the other through the command-execute-interrupt cycle.
    The management processor sends down the configuration of one hardware layer, along with an "activate"
    command. Once a hardware engine finishes its task, it issues an interrupt to report completion, and the
    process begins again for the next layer[^11^][11].

- **MAC Compute Units Location**:
  - The MAC compute units are part of the Convolution core pipeline stages[^12^][12]. They are involved
    in the direct convolution mode and are responsible for performing the multiply-accumulate operations.

Please note that the specific technology and exact sizes (depth, width) of the memory hierarchy levels are
not detailed in the document and would typically be defined in the NVDLA hardware design specification based
on the application's performance, area, and power requirements. The flow of operands and the location of MAC
compute units are conceptual and based on the logical organization of the NVDLA.
"""