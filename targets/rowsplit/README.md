# The row-split pipe family, described for FactorFlow

One of the hardware families FactorFlow can choose from. The search knows no hardware (`FactorFlow/design_space.py`,
`search.py`); what is specific to this family is in this folder, as data with its provenance, and what is specific to
the board is in `FactorFlow/boards/`.

| file | what |
|---|---|
| `builds.py` | every build: what was built, what was asked of it, what came out; the combinations that were simulated. The evidence is this table |
| `target.py` | the parameters, the legality rules, the cycle and resource models, the evidence, the check layer, the specification it writes |
| `floorplan.py` | the SLR floorplan model: module sizes, wires and wirelength per SLR, against the largest routed design's |
| `flow.py` | the word counts of the position flow (`grp_ctrl = flow`) |

`FactorFlow/README.md` says how to run it and what the objective is. Diagnostics that reproduce known designs:

```bash
# only what ran on the card: 128-ch, s2n1 (318,020 cycles at 100 MHz); 64-ch: g64ff (card 3.2778 ms, F266). The space offers
# the nd grp with its post-HLS passes only (cosim), so name the grp that ran:
python FactorFlow/diagnose.py config.json --out DIR --objective time --evidence measured --pin clock_mhz=100 \
    --pin grp_ctrl=nested --pin grp_coalesce=False --pin grp_zero_reset=False
```

## Legality: FactorFlow chooses only what can be built

`legal()` holds every limit of the generator, each with its reason, and nothing else does:

| rule |
|---|
| precision fp32; batch, stride, dilation 1 |
| C a multiple of 16 (one 512-bit word per pixel) |
| groups divide the (chunk, tap) pairs (C/16)xRxS; cols 1 to 16 (M is padded to whole output-channel groups) |
| (padding, not a refusal) the output grid is padded: Q to even (the afeed streams 2 positions per 1024-bit word), then whole rows until 16 divides P_hw x Q_hw (one output beat); the host zero-pads the input and drops the padded positions |
| block_W even, 8..64, a multiple of 8, dividing P_hw x Q_hw (no padded block); 2 is the position flow's |
| stream_last only at block_W = 16 (the lean drain: any W) |
| masters_per_afeed 1 or 2; `p_w` weight feeders divide G (feeder f feeds groups f*G/p_w + k) |
| pe vendor or bambu |
| a knob value only where it ran in a composed fixture (`LINK_RUN`, `CHAIN_DRAIN_RUN`, ...) |
| at most 32 AXI bundles: the board's `fixed_limits` (a budget) |

The 512-channel layer (7x7 outputs, P x Q = 49, Q odd) is computed on the padded 8x8 grid (64 positions: 49 kept, 15
streamed and dropped by the host) or on linear positions; the padding is bit-exact in the composed fixture on
32,64,7,7,3,3, 2048/2048 on three points (`/scratch/dguarnizo/polar_c/pad/p1`, `pad/p2`, `c4/pick`), so the `padding`
evidence tag is "cosim". Padded positions are priced as computed work.

## The row-split space

| parameter | values | evidence (the basis of every tag is in `evidence_basis`) |
|---|---|---|
| `groups` G | every divisor of (C/16)xRxS | 4, 8 measured; 3, 6 cosim (fixtures R3, R2 on both releases); else unproven |
| `cols` | 1 to 16 (M padded to whole groups of cols) | 4, 8 measured; 16 cosim (R3); else unproven |
| `block_W` | even, 8..64 (legal: see above) | 8, 16 measured; 32, 40, 48 cosim (2024.10 simulation); else model |
| `line` (input loader) | 1, 2, 4 | 1 measured; 2 measured with ONE chunk per afeed (rsl), **failed** with two or more (s2n2 hung in synthesis); **4 failed** (s2rs did not route) |
| `wline` (weight feeder) | 1, 4, 8, 16, 32 | 1, 4 measured; 8, 16, 32 cosim on 2024.10 (polar_512/wpath composed fixtures). Per beat `tm/wline + 3 + 2/NB + 2/wline` (wline >= 2; NB = (G/p_w) x cols beats a pass; wline 1: 2.00), MEASURED to the cycle in 46+ isolated and every composed run: one line in flight, 3 cycles a cached beat, 2 a pass |
| `wline_count` (the weight line cache's lines) | 4, 1 | 4 = every build (8 RAMB36 a word slot of the line); 1 = the line in registers, 0 RAMB36, the same cycles (measured, g4c8w8free); priced from OOC synthesis (`WFEED_OOC_LUT_LC1`); 1 only with wline > 1 |
| `masters_per_afeed` | 1, 2 | 2 measured; 1 cosim (R3) |
| `p_w` (weight feeders) | every divisor of G (the space lists every divisor of a group count up to 32; a feeder is one AXI bundle, so G x masters + p_w + 1 <= 32 is the board's bundle budget) | 1, 2 measured; 4, 8 cosim (`P_W_FIXTURES`, below); else unproven |
| `stream_last` | false, true | as built on rsp80/rsl (false) and rso/s2n1 (true); else model |
| `pe` | vendor, bambu | vendor measured on 2024.10 (latency-0 cores; 2026.11 splices latency-1 cores, on the card once: s2n1_b2611). bambu cosim (R2), and its clock **failed** above 87.2 MHz on 2024.10 (F250; 95.6 on 2026.11) |
| `clock_mhz` | 85 to 120 in steps of 5 (XRT's grid) | the highest the evidence supports for the kind of kernel and its floorplan (below); a higher one is **failed** |
| `link_bits` (grp -> drain words) | 0, 128, 160 | 0 = one 32 x W-bit beat a block, every build before 2026-12-15 (measured); 128 = W/4 words of 128 bits a block (user decision 2026-12-15) on the grid layout, 160 = W/5 words (5 floats) on the linear layout: each only with the layout it was generated and RUN with (`LINK_RUN`, cosim in `LINK_FIXTURES`); any other width is refused (review 2026-12-17: legal() used to accept every multiple of 32); Bambu 2024.10 only, and not with `stream_last` |
| `grp_ctrl` (the grp's block control) | nd, flow (nested by `diagnose.py --pin`) | nested = W+3 cycles a block, every build before 2026-12-17 (measured; the default of a point without the parameter); nd = W+1 (`gen_grp --ctrl nd`: one write site after pair 1 of the next block), cosim (`ND_FIXTURES`); the space offers nd only, the flow's default since it was bit-exact on R1, the shipped shapes and with the narrow link |
| `reduce` (how the G group partials meet) | drain, chain | drain = every grp -> every drain (G x cols all-to-all links), the drain's balanced tree, every build (measured); chain = group g adds the running sum of groups 0..g-1 it receives from group g-1 at its tree root (`gen_grp --chain`: two root registers, the write after pair 2, the next block's beat popped there: +2.0 cycles a block, module tests) and forwards it, only the last group reaches the drains, which take one input (`gen_drain --nin 1`), the golden the left fold in group order (`host_data --reduce chain`); G-1 neighbour hops, each crossing an SLR boundary only when its two groups sit on either side (floorplan.py `chain`); legal only as run: nd, vendor, dump, whole-beat hops (`link_bits` 0: a narrow hop's pops of one port reorder, module test c10l), W >= 8, the one-input drain at one accumulator word a beat or the linear W10/W5 forms (`CHAIN_DRAIN_RUN`: 2 or 4 words a beat FAILED), cosim (`CHAIN_FIXTURES`) |
| `linear` (position layout) | false, true (true only on a padded grid) | false = the padded grid (`hw_layer`); true = positions in row-major order two a word across output rows, a pass P*Q rounded to even then to whole W blocks (7x7: 50 slots at W 10 or 50, not 64), any even W (`gen_afeed --linear`, `gen_drain --partial`, `host_data --linear`; the grp is unchanged); `stream_last` only with one block a pass; cosim (`LINEAR_FIXTURES`) |
| `drain_body` (the drain's C) | shipped, lean, flow | shipped = every build (measured; the default of a point without the parameter); lean = the adder tree pipelined across iterations (`gen_drain --body lean`), cosim (`LEAN_FIXTURES`), refused with narrow links, the chain, linear `stream_last` and fewer than 3 accumulator words a pass. At equal cycles it has fewer LUT and BRAM (in a whole-kernel synthesis 3,722 -> 2,162..2,375 LUT and 16 -> 8 RAMB36 a drain at G4 W8, registers +514), sometimes more DSP, so both are searched. Built from ff_arch.json only |
| `grp_coalesce` (post-HLS, `coalesce_regs.py`) | true (false by `diagnose.py --pin`; the meaning of a point without it) | merges the grp's phi/register pairs in front of each fp unit, proven on the module's own controller; same cycles, fewer LUT and registers; cosim. nd grp of Bambu 2024.10 only, so `grp_ctrl=nested` needs it pinned false |
| `grp_zero_reset` (post-HLS, `zero_reset.py`) | true (false by `diagnose.py --pin`; the meaning of a point without it) | a register's 2:1 mux with zero becomes a synchronous reset, same cycles; cosim. -702 LUT a grp column in a whole-kernel synthesis at W8 (97.9% of the module synthesis' saving, `GRP_ZR_IN_KERNEL`). Same restriction as `grp_coalesce` |
| `grp_fuse_write` (post-HLS, `fuse_write.py`) | false (true by `diagnose.py --pin`) | a block costs W cycles, not W + 1; cosim, NOT offered: the model over-predicts its full-layer saving 1.64x |

**Chain reduction (`reduce`, CHAIN 2026-12-18, `/scratch/dguarnizo/polar_chain/chain`).** Priced from its
own measurements: the chained grp's cycles from module tests (+2.0 a block at W 8, 10, 16, +1 once; nothing a
pass: `CHAIN_BLOCK_CYCLES`; in situ the first chained group paces at exactly that: g8c 86.9 cycles a pass
against 87.0 priced, l7nc 75.85 against 76.0), the chain's skew from the composed fixtures' FIFO probes (paid
once, in the tail: group 1 starts `CHAIN_START_HOP_CYCLES` = 20 after group 0 at W16 and W10, every later group
ends one chained block + `CHAIN_HOP_CYCLES` = 12 after its predecessor: g8c 31 a hop, l7nc 25), the chained grp's LUT from OOC synthesis against the grp of the same point (+1,832 a column at W16,
+1,517 at W10, linear in W, its 17th adder unit priced as an operator: `CHAIN_GRP_OOC`), the one-input drain
from OOC (`DRAIN1_OOC`: 2,258 LUT / 32 block RAM tiles at W16 with its 512-bit accumulator word, 894 / 2 at the
linear W10), the hops' SLLs by floorplan.py's chain topology (a hop crosses a boundary only between two
groups on either side of it; the chain runs up or down the SLRs, whichever FactorFlow's search prices lower).
Composed fixtures, bit-exact (`CHAIN_FIXTURES`): R1 4g8c W16 57,920 cycles, 128,128,8,8 8g8c W16 14,490 (the
drain-mode g8 with 128-bit links: 18,192), 64,128,7,7 8g8c W10 linear lc1 8,092 (l7n, 160-bit links: 9,299), and
a 4g2c mini in Verilator and in the shipped form in xsim. The `reduce` evidence is `cosim` at the group
counts that ran (`CHAIN_FIXTURE_GROUPS`: 4, 8) and `model` at any other.

**Every "measured" tag is Bambu 2024.10 evidence, the flow's release** (user decision 2026-11-18).
The one Bambu 2026.11 design on the card (s2n1_b2611) was correct but 2.72x slower (F256).
"cosim" names the release of its fixture: on 2024.10, R1-R3, R1 at wline 4, the streaming drain
at 1 and 2 passes a group and the padded grid, all bit-exact from FactorFlow's own ff_arch.json
(`/scratch/dguarnizo/polar_e/fx`, `FIXTURES_2410`; model 0.89-0.97x of each, 2 columns included);
on 2026.11, `/scratch/dguarnizo/polar_a/s2` and `polar_c`.

**Weight feeders (`p_w`, 2026-11-21, `/scratch/dguarnizo/polar_pw`).** p_w feeders are p_w instances
of one wfeed module with G/p_w output FIFOs, each its own AXI master and host buffer; the PE array
does not change. Bit-exact on 2024.10 from FactorFlow's own ff_arch.json (`P_W_FIXTURES`): R1 at
p_w 1, 2, 4 = 57,934, 29,134, 15,239 cycles (model 0.927, 0.935, 0.945x), the padded 32,64,7,7,3,3
at p_w 2 14,809 (p_w 1: 29,209), and the 512-channel pick's shape at 2 columns (16,512,7,7,3,3,
16 groups, 8 feeders of 2 groups, wline 4, 1 master, stream, 25 bundles) 16,639 (model 0.969x). Each feeder's one-beat round costs the single feeder's (25.13 vs
25.06 cycles), concurrently: the weight path divides by p_w, as the model prices it. Resources: a
feeder is `WFEED_OOC_LUT` (OOC synthesis at Gf = 1, 2, 4, 8 outputs, wline 1 and 4: ~600 LUT an
output, ~100 / ~770 LUT and 0 / 32 RAMB36 a master), and every AXI bundle beyond 10 costs
`BUNDLE_INFRA_LUT` = 678.5 LUT outside the kernel (g8c8m2l2 placed against rsn). p_w > 1 is
'cosim' at the simulated counts, 'unproven' elsewhere; feeders sharing an HBM pseudo-channel on
the card (deploy_bundles: bundle i on HBM[i % 8]) are not modelled.

**The grp -> drain link (`link_bits`, 2026-12-15, `/scratch/dguarnizo/polar_narrow`).** We
narrowed the partial-sum links because the 1,024-MAC 128-ch design (8 groups x 8 cols, all-to-all
grp -> drain = 64 links x 512 bits) failed routing twice (F260, F265). At `link_bits` = L the grp
stores a block as 32W/L words (word q = positions qL/32 .. , q order: `gen_grp --link`, plain
sequential stores, one cycle a word) and the drain is the shipped drain C reading one word as
one beat of L/32 positions (`gen_drain --w L/32 --skip NWB`; no new C, so no `stream_last`, which
needs 16-position beats): the sums, their order, the host buffers and the golden are the 512-bit
design's. Priced from Bambu 2024.10 module tests (every run bit-exact, `LINK_*` constants): the
grp **+1 cycle a block per word beyond the first** (W 8/16/32, 2 and 8 columns), the drain
**-2.00 + 2.99 x words cycles a grp block** (W 8/16/32 at 4 inputs, W 16 at 8), which core()
takes out of the time its adders have (so a narrow drain gets more adders), **and a narrow drain's
word period** (2026-12-17, `DRAIN_WORD_*`): it pops one word from each of its G inputs an
iteration and that iteration has a floor no adder removes, so at 8 groups the DRAIN limits the pass
(composed fixtures, grp->drain links full 33-37% of the run: 7.04 cycles a word at 128 b, 9.10 at
160 b; 2.00 a tree level by the module tests) and the pass is max(grp, afeed, blocks x words x
period); the FIFOs by width,
the grp's word stores from OOC synthesis (`GRP_LINK_LUT_PER_COL`), the drain at its own
4-position beat (OOC: 8-input drain 13,893 -> 5,481 LUT; a first form that reassembled the
512-bit beat from local word arrays cost 24,728 and was dropped).

**The 512-ch prototypes, integrated 2026-12-17 (`/scratch/dguarnizo/polar_512`, F267).** wpath: the
weight feeder's per-beat law and OOC prices at wline 1..32, and `wline_count`; blk: `grp_ctrl` nd
(-160 LUT a column, OOC; W+1 a block, the probe); padw: `linear`, the measured pass head
(`cols + 1`), and the drain LUT fit `a + g G + b G W` over the five measured drains (G 4: the
template's two; G 8: W 16/32/50, padw OOC; every residual within 1.1%, `DRAIN_LUT_POINTS`). NOT
integrated, and why: weight double buffering ('wdb': no pop in the position loop hides the load on
Bambu 2024.10, padw P2/P24), the one-wide-word weight load ('wide': its 4096-bit FIFO was never
synthesised OOC), the padw `--wmode` study code. Every knob's default builds every older point byte
for byte (R1's C and host data = `/scratch/dguarnizo/polar_e/fx/r1/s2`, 57,934 cycles).

**Evidence.** Every tag follows from `builds.py` by a rule, never from a design's name. A parameter's value is `measured` when a
build with it ran on the card, `cosim` when it ran in a simulation. `combination` says whether the parameters that pick a branch
of a generator ever ran *together* (`SIMULATED`): two values can each be proven and their combination be wrong. The clock and the
routing are `measured` only for a design equal to a build in every parameter (`DESIGN_KEYS`). A new build is a new row, and the
limits below move with it (`test_a_new_build_is_a_new_row_and_the_rules_follow`).

**Routability.** Every point that nothing else fails gets its best floorplan priced (`floorplan.py`, `RowSplitPrice`): whole
modules per SLR, the platform's own share of each SLR, the wires of every FIFO link and AXI bundle across each boundary, and the
wire each SLR has to route. Module sizes are g8c8m2l2's synthesis per kind, scaled by the resource model's ratio between the
point and that build. The specification records the floorplan, instance by instance (`predicted.floorplan.assignment`), and the
packaging step applies it.

| share of a region | the largest that routed | the smallest that did not |
|---|---|---|
| LUT of an SLR | 71.2% (g8c8n128 as priced; 67.8% placed) | 80.3% (g8c8m2l2_fp) |
| DSP of an SLR | 51.7% (rso, s2n1, g64ff, g8c8n128) | 60.4% (g8c8m2l2_fp) |
| BRAM of an SLR | 61.0% (rsn) | 78.9% (s2rs) |
| SLLs of a boundary | 68.3% (g8c8n128) | 94.7% (g8c8m2l2, as priced) |
| wire of an SLR | 8.87 M CLB lengths (g8c8n128, as priced) | none |

A point that needs as much as the last column is **failed**; between the two columns it is **unproven**, and the basis says by how
much it is beyond what has routed. The last column counts only builds that were asked for a clock the family meets. Three did
not route when they were asked for 150 MHz (p8g7c, p8g6c, p8g7c_fp2: their deploys named two clock periods instead of three), so
they limit nothing. dRP11/p8g7c_mc3, the same kernel asked for 100 MHz, was running on 2026-12-22: it needs 105% of the wire and
106% of the SLLs of any routed design, so it decides whether 25 AXI bundles are too many. The model is whole-module: Vivado can
straddle a module across a boundary, so near a limit the verdict is a model's, not a measurement.

**The clock.** Two things decide what FactorFlow may ask for (`CLOCK_OFFERED` in `target.py`, with every number's source):

1. *The kind of kernel.* The critical path of every build is a state register, an operand multiplexer and a latency-0 adder. A
   kind may ask for what whole builds of it met, or for what a quarter of its kernel reached when placed and routed alone,
   slowed by 1.162, the most a whole kernel was slower than its quarter (8.76 ns against 7.541, the position flow). That gives
   nested and nd kernels 100 MHz and the position flow 110 MHz.
2. *The bits that reach one drain from other regions.* They stretch the drain and the groups that feed it. The six one-hot
   builds with at most 2,048 such bits met 100 MHz; both with 3,072 missed it (g8c4free routed at 86.7 MHz, g8c8m2l2 was at 70
   after placement). FactorFlow counts them in the floorplan it chose and interpolates the period between those points.

What is missing: no whole kernel was ever routed when asked for more than 100 MHz, so every clock above it is `model`; and no build
lies between 2,048 and 3,072 bits.

**Resources.** LUT = the kernel (each module at its size in the synthesis of whole kernels) + the platform, a line in the AXI
bundles fitted on every build asked for 100 MHz (126.6 K LUT at 10 bundles, 2,910 more a bundle). Against the twelve one-hot
Bambu 2024.10 builds with a report: LUT -1.9% to +2.5%, registers -0.8% to +1.3%, BRAM within 2 tiles, DSP exact (g8c8n128 was
built with more adders a drain than FactorFlow asks for today). `test_rowsplit_evidence.py` checks every build.

**The groups' pairs ARE the mapping.** The G groups split the reduction per dimension,
(cg, rg, sg) with cg x rg x sg = G (`rows_split`: as many chunks as G allows, then R, then
S, which gives each group the fewest chunks). FactorFlow's `SARows` (C: 16cg, R: rg, S: sg)
is the inner digit of each reduction dimension, `ABuf` (C: nchunk/cg, R: R/rg, S: S/sg)
the outer one, and ABuf's loop order C, R, S (outermost first) the pass order:

    group g = (c_g*rg + r_g)*sg + s_g runs, in pass j = (ct, rt, st),
    chunk = ct*cg + c_g,  r = rt*rg + r_g,  s = st*sg + s_g

For s2n1 (128-ch, G = 4) that is group g holding chunks g and g + 4: the pairs it was
built with. A contiguous split that cuts a chunk's taps across groups is not a
per-dimension tiling, so FactorFlow cannot express it and does not choose it.

The cycle model is `/scratch/dguarnizo/polar_scope/feas/feas.py` restricted to what
the generator builds in this phase, expressed as FactorFlow levels:
`time = (max(passes x pass + load, weights) + tail + XRT) / clock`, where a pass is
`max(ceil(PQ/W)(W+3) + cols + 1, afeed streaming)` (nd: `(W+1)` and `cols + 3`; the pass head was
`2 cols` until the module cosims of 2026-12-16 measured one cycle a column plus one), the afeed's
rate is piecewise linear in 1/K through K = 8 (the blk fixtures, 2026-12-17: +4.3% over the old
fit), 14 and 28, the load is the busiest afeed's
rounds, and the weights can run at most G x 32 beats ahead of the load. The output
tail is the fitted fraction on rso/s2n1 and the structural
`max(0, writes of a group - its last pass)` elsewhere. Each drain gets
`max(8, needed)` adders to keep up with its G inputs; the extra ones are priced.

## `ff_arch.json`: the full specification (schema `ff-arch/1`)

Everything the generator needs to emit the C, the Bambu runs, the assembly and the host data **without a decision**:
every field is a value, a list or a formula already evaluated for this point. `check/ff_arch.json` is the same accelerator
on the layer `check_layer()` picks: the smallest one on which every module is built as for the full layer.

| field | contents |
|---|---|
| `schema`, `family` | `"ff-arch/1"`, `"row-split-pipe"` |
| `board` | name, part |
| `workload` | M, C, P, Q, R, S, N, strides, dilations, `macs` |
| `precision`, `datatype` | fp32, IEEE-754 binary32 round to nearest even |
| `pe` | `kind` (vendor/bambu), `splice` (fp leaf modules replaced after HLS per module: grp 2, drain 1), `splice_cores` |
| `clock` | `kernel_mhz`; `bambu`: `release`, `device`, `hls_clock_period_ns`, common `flags`, `grp_units` and `drain_units` (the `-C` unit limits, formatted with the module's counts) |
| `array` | `groups`, `cols`, `lanes` (16), `macs`, `rows_split` {C, R, S} (the SARows factors), `chunk_split`, `block_W` |
| `schedule` | `n_pos`, `n_mb`, `pairs_per_group`, `n_pass`, `pass_order`, `afeed_K` |
| `index_map` | the formulas above, with this point's numbers: group, pair, lane, column, position |
| `modules[]` | one entry per module kind: `kind`, `count`, `instances` (names; afeeds with `group`, `module` (the shared generated module), `chunks`, `pairs`), `params`, `loops` (each nest outermost first, `{var, bound, step}`, with its body). afeed: `variants` (the local (slot, r, s) tables, `regular`), buffer size in 512-bit words, raw beats per master, K, pack, tail. grp: cols, lanes, W, blocks per pass, multiplier and adder units, tree, output beat width (`output_beat_bits`: 32 x W, or `link_bits`) and beats a block, leading zero block. wfeed: `count` = p_w, `outputs` (G/p_w per feeder), beats per pass, wline; with p_w > 1 the instances are `wfeed0..` and each names its `groups` (f*G/p_w + k; the one feeder of p_w = 1 is `wfeed` with no list, every earlier spec unchanged). drain: `inputs` (= G), `adders`, W, input beat width and beats a block (the grp's), accumulator word (8; gcd(W', 16) with `linear`) and words, passes per group, skip beats, stream_last, `partial` (with `linear`: the last output beat holds n_pos % 16 positions). Since 2026-12-17, only when not the default: grp `control` "nd" (its loops are the counters `pass`, `pairs` (k, one extra block of pairs in the last pass) and `block_pairs` (jj), read back from the C), wfeed `line_count` 1 (and the wfeed's AXI cache `line_count=1`), afeed `linear_positions` / `segment_positions` / `segments` / `remainder_positions` (its stream loops `mb, j, sg[, q]`). merge: inputs. writer: beats, beats per iteration, cache |
| `fifos[]` | every link: `from`, `to`, `width_bits` (afeed->grp 1024, wfeed->grp 512, grp->drain 32 x W or `link_bits`, drain->merge and merge->writer 512), `depth` (32) |
| `axi[]` | every AXI master: `bundle` number, `instance`, `port`, `bundle_name`, 512 bits, direction, `cache` pragma (null without one), host `buffer`, `hbm_bank`: the HBM bank the bundle is connected to (bundle number modulo the 8 banks that the kernel's 32-bit addresses reach) |
| `host_buffers[]` | `dram_i`: bundle, direction, bytes, layout (the beat-by-beat order of inputs, weights and outputs). Bundles: afeed g master i = masters*g + i, weight feeder f = masters*G + f (its groups' weights only), the writer last (masters*G + p_w) |
| `topology` | `instances`, `links`, `bundles`, `output_bundle`, `fifo_depth`, in the order that numbers the AXI ports |
| `accumulation` | group partial (balanced 16-way tree), pass value (balanced pairwise tree over groups in group order, odd element carried up), output (passes in pass order, the first initialises) |
| `padding` | input halo (none: a valid convolution; the padded rows/columns are host zeros), `P`, `Q` and `output_positions` padded by `hw_layer` (0 when 16 divides P x Q and Q is even), blocks (0), afeed raw pad beats, afeed stream tail, grp leading zero block; with `linear`: `P` = `Q` = 0, `output_positions` = the zero slots at the end of a pass, and `linear` {positions, input_rows, output_beats_per_group, rule} |
| `mapping` | FactorFlow's levels (factors and loop order), and the sentence that ties them to `index_map` |
| `predicted` | the model's prediction for the point: cycles, time, FactorFlow latency (= n_main), fixed cycles, cycles by path, resources, the best SLR floorplan (`floorplan`: `assignment` = the SLR of every instance, inside the routed envelope or not, pressure, per-SLR fill, per-boundary SLLs, the counted assignment; Bambu 2024.10 points), evidence and its basis |
| `point` | the target's parameters and key (checked: the point the modules build). `params.release` is the Bambu release the point is priced for and built with: the space offers only the flow's, **2024.10** (user decision 2026-11-18); `release=2026.11` (`diagnose.py --pin release=2026.11`, key suffix `/b2026.11`) is kept (`clock.bambu` names its device), tagged with its card evidence (s2n1_b2611 correct but 8.628 ms against 2024.10's 3.167, F256) |

| `provenance` | who made the file: `kind` (`choice`: FactorFlow's own; `diagnostic`: `diagnose.py`, with what was `imposed`), the request, the objective, the budget; in `check/ff_arch.json` also `check`: the full layer and the rule that picked the small one |

What is **not** in it yet: the HBM bank of each AXI bundle (the packaging step puts bundle i on bank i mod 8).
