# The row-split pipe family, described for FactorFlow

One of the hardware families FactorFlow can choose from. The search knows no hardware (`FactorFlow/design_space.py`,
`search.py`): what is specific to this family is in this folder, what is specific to a board in `FactorFlow/boards/`.

| file | what |
|---|---|
| `target.py` | the parameters of a point, the limits of what can be built, FactorFlow's architecture of a point, the simulation's layer |
| `hardware.py` | what a point is as hardware for a layer: positions of a pass, words of a link, the groups' share of the reduction |
| `cost.py` | what it costs: cycles, resources, and the clock it reaches (`clock_of`) |
| `bound.py` | what no mapping of a layer can beat with this family's PEs, whether it can be built or not |
| `floorplan.py` | where its modules sit, and what that asks of the chip's routing (`routing_of`) |
| `flow.py` | the word counts of the position flow |
| `spec.py` | the specification the next step builds from |

FactorFlow decides from the layer, the precision and the board's description. It doesn't know which designs were built,
simulated or run. Its numbers describe the technology or one block of hardware; `tests/results/` holds the builds, how each
number was obtained, and the error of every prediction.

## The hardware

G groups of 16 lanes on the rows, `cols` columns. In one pass a group computes one (chunk of 16 input channels, tap of the
kernel) pair of the reduction, for `cols` output channels at once, over all the positions of the output, two a cycle. An
activation feeder for each group, or for several, holds their part of the input, `p_w` weight feeders bring each pass's weights, a drain
for each column adds up the groups and accumulates the passes, and `p_out` merges, each with a writer and a memory port,
bring the results to memory. The parameters are listed at the top of `target.py`.

**Sets of groups** (`m_groups` = K, position flow). K sets of the G groups compute different output channels, `cols` each, and
share the G activation feeders: a feeder sends the same words to one FIFO of every set. Group module u = g*K + k is group g of set
k, drain k*cols + c is column c of set k, and output channel mb*(cols*K) + k*cols + c leaves from it in output-channel group mb.
Weight feeders deal their beats to the group modules in the order of u, merges take the drains in the order of theirs.

**The groups' pairs are the mapping.** The G groups split the reduction per dimension, (cg, rg, sg) with cg x rg x sg = G
(`rows_split`: as many chunks as G allows, then R, then S, which gives each group the fewest chunks to hold). In the position
flow `split` names any other one, such as `2x1x3`; the search leaves out the one that says the same as the rule. FactorFlow's
`SARows` (C: 16 cg, R: rg, S: sg) is the inner digit of each reduction dimension, `ABuf` (what is left of C, R, S) the outer
one, and the order of `ABuf`'s loops is the order of the passes:

    group g = (c_g*rg + r_g)*sg + s_g runs, in pass j = (ct, rt, st),
    chunk = ct*cg + c_g,  r = rt*rg + r_g,  s = st*sg + s_g

**Positions on the columns.** With `col_positions` = N > 1 (position flow only) each output channel has N columns: column
m\*N + n computes channel m on every N-th pair of positions, starting with pair n. The mapping says it with a factor Q: N in `SACols`. A
pass is N times shorter; an activation word is N times wider and the drains' memories N times shorter; the N columns of a
channel read one set of weight registers. The weights are as many words as without, in as many cycles. A feeder that keeps each
pixel once has 2N memories, a pixel in the one of its place modulo 2N. If 2N divides the positions of a row, a gap after each row in
the memories (`row_gap`) lets every word of a pass start in the same one, and its pixels need S different turns instead of 2N.

**Loaders of the memory ports** (`port_loaders`). A module of its own reads each activation port and hands the words to the feeder
through a FIFO, so the port's logic stays beside the memory and the feeder stays beside its groups.

**Memory ports as streams** (`port_streams`). An AXI port is two streams: the requests, and the data in their order. A small module
writes the requests, of 4 KB each, one after the other, and the data go straight into the FIFO of the module that uses them. Only
the first word waits for the memory, and then a word comes in every cycle in which the memory gives one. The output ports work in the
same way: the merge makes the memory words, the writer asks for their places and counts the confirmations. Without it, a cache that
Bambu generates asks for a line, waits for it and copies it out. A weight port that serves one group needs no feeder at all.

**Shared ports** (`shared_ports`). The activations are read before the first pass, the weights during all of them. So one port can bring
the pixels of an activation feeder and, behind them, the beats of a weight feeder, which passes the pixels on. A port less for each pair.

**The sum of the products** (`fused_sum`). Without it a column of a group is 16 fp32 multipliers and a tree of 15 fp32 adders, and a drain
adds the groups' sums, and those of the passes, with fp32 adders too: every one of them aligns, normalises and rounds. With it all the
products that a pass adds to an output are added in one operation (`src/generator/fused_sum.py`): a column shifts its 16 products to
the exponent of the largest, adds them as integers, and sends the sum as it is, with its power of 4; the drain shifts the groups' sums
and the output's sum so far to the largest of theirs, adds them, and only then normalises and rounds, once. That takes fewer LUTs,
registers and DSPs, and the average error is no larger. The mapping is the same. The outputs differ from the trees' in their last
bits, so the generator computes the expected outputs with the same arithmetic. A product takes one DSP for its larger part; the smaller
parts of two columns' products share another one, or are made in about 100 LUTs each in `fused_lut_lanes` of the 16 lanes.

**The sums of a pass in block RAM** (`drain_blocks`). A drain keeps the sum so far of every output of a pass, and reads them in the order
in which it writes them: a FIFO to itself. In LUTs, or in one block RAM a drain.

**Narrow links** (`narrow_links`). A word that is used once a pass, or every so many cycles, can cross the chip in pieces: a link brings it in
as many as the time leaves room for, over as many times fewer wires. The groups' sums, the weights, the outputs and the beats of the
ports: each link has its own number of pieces. The pixels' links are the widest. A feeder writes two words in two cycles and none in the next
two, so with `narrow_pixels` a small sender beside it holds one of them and sends halves in every cycle, to all its groups at once. The groups
then share the wires and the registers on the way to them: a word crosses a boundary of the chip once, however many of them lie beyond it.

**Weights on demand** (`weights_on_demand`). A group's loop reads a word of weights for every pair of positions, and a pass brings only as
many as the group has columns. Without this parameter a pacer in front of every group fills the gaps with zeros. With it the group itself writes a
bit in the cycle of each read, `take`: where it is 0 the read takes no word and doesn't wait for one. The pacer and its FIFO are gone, a
thousand LUTs and as many registers a group. After the last pass the group takes the weights of one more, zeros that lie in memory behind the
others, so that what it computes after its last output is zero.

**Modules of one state** (`one_state`). Without it the loops of a group and of a drain take two positions in two cycles: a unit and a register serve
both, and something in front of them chooses. With it they take one position every cycle, in a loop of one state (`src/generator/one_state.py`): there
are as many units, nothing chooses, and Bambu's output for these modules stays as it is, so `grp_coalesce` and `grp_zero_reset` don't touch them. What
is on its way through such a module never stops. So it takes a position only if the FIFOs behind it have room for all that is on its way: these say
"full" so many words early. A sum of 40 bits a cycle leaves on each of a group's links, in place of 80 every two cycles; the pixels come in halves, as
with `narrow_pixels`; the drains write their outputs in pieces themselves; the weights in use are kept in registers beside the group, and the sums that wait
for the next pass in block RAM, as with `drain_blocks`. So those two parameters say nothing here and stay off.

**One state up to the memory ports** (`one_state_ports`). The same form for the modules between the groups and drains of one state and the memory: an
activation feeder, what deals the beats of a port out, and a merge. An activation feeder stores a pixel and reads another in every cycle, in one block RAM
beside it, instead of reading two from two copies; so it has `masters_per_afeed` = 1 and no `afeed_memory` to choose. It reads a pixel as soon as that is
there, so the first pass runs while the input comes, and with several chunks a feeder the first pass of each does. Where a port is shared, the host lays the
pixels of a chunk behind the weights of the first pass that needs them, in place of all the input before all the weights. What is left of the load is the
time by which a pass's pixels and weights come later than one a cycle (`cost.late_passes()`). A merge sends a beat in every cycle, so its link carries one
beat and not two; and the drains need no word at the end that empties it. In these modules, and in the groups and drains beside them, a counter has the
bits it needs, where Bambu gives any other integer 32.

**Taps that share a stream of pixels** (`taps_per_afeed` = T; with `one_state_ports`). Groups that compute different taps of the filter for the same chunk need
the same pixels, each a few places later than the one before. So one feeder can serve T of them, one stream for the taps of a row of the filter: every group
takes from it the pixels of its own window (`skip` in the specification), and a pass lasts the few cycles longer that the windows of a row lie apart. The pixels
are in memory once instead of T times, over T times fewer ports. A feeder that serves several rows of the filter reads a pixel of each in every cycle, so its
memory is in as many banks: row h of the input lies in bank h mod their number, and what the banks give is turned to the taps that need it.

**Any number of input channels** (`lanes`). A pixel has the c channels that are computed at once, 16 at most: a layer whose channels don't come in whole chunks of 16
has smaller chunks or a few channels of zeros, whichever takes fewer passes. A single chunk can also have fewer channels than that, any divisor of theirs up to 8 (the fourth number of `split`): the products
of a group are then those of more taps and the passes more, and with 1 the input channels aren't computed in parallel at all. The products of a feeder's taps, c x T of them a column, are dealt to the fewest groups
of at most 16 lanes, one tap after the other, so that a group can have some of several taps (`shares()`, `packed()`). For c of 8 or less a memory word
holds several pixels, which the feeder puts away one by one.

**Several rows of the output at once** (`out_rows` = n; with `one_state_ports`). With P: n in `SARows` the array computes n rows of the output at the same time: n sets of
the columns, whose groups have the same weights and pixels one row of the input further down. A word of weights goes to the n groups at once, so there are
no more ports or feeders for them, and a pass is n times shorter. A layer with few output channels can use a large array only so. A feeder reads
n + R - 1 rows of the input in every cycle instead of R, in as many banks; tap r of output row p + n needs the same row of the input as tap r + n of row p, so they
share a stream. The n groups also share the wires of their weights, and the registers on the way: a word crosses a boundary of the chip once. The drains of set k x n + o hold rows o, n + o, 2n + o ... of the output, in the memory as they would lie as output channels.

**Several positions of a row at once** (`out_columns` = N of 1, 2, 4 or 8; with `one_state_ports` and a wide store). With Q: N in `SARows` N positions side by side are computed at the same
time, again by as many sets of groups with the same weights: set n has the columns n, N + n, 2N + n ... of the output. A feeder reads N neighbouring pixels of a row as one wide
pixel. Tap s of position Nk + n takes pixel (n + s) mod N of a wide one, and the wide one (n + s) div N places after the k-th: always the same wires, and a window of its own,
as without N. Where the columns of the filter aren't all computed at once, a pass whose first tap is in column s begins at wide pixel s div N, and the feeder turns the N pixels of each
by s mod N places (`columns_turn()`), as it turns the banks for the rows: the places that come round take theirs a cycle later. With both, P and Q, a pixel serves the taps of
all the positions around it in the same cycle.

**Wide stores** (`wide_store` = w, 1 to 8; with `one_state_ports`). A short pass over many positions waits for its pixels: one memory port brings a word in a
cycle. With w a feeder has w ports, and puts all the pixels of their w words away in one cycle, in a word of its memory that is as wide (w = 1: all those of one word,
where 0 puts them away one by one). Of the word that it reads it then takes one pixel. Every row of the input begins a new word. The pixels of a word can be any number: 3 of 3 ports,
or 15 of 3 ports that bring 5 pixels of 3 channels each. Its places are those of the next power of two, so that the lowest bits of a pixel's place still say which one of its word it is,
and the feeder passes over those that are left.

**Tiles of the output's rows, in one start** (`tiles` = n; with `one_state_ports`). P cut into n tiles outside the other loops, as with `strips` below, but the kernel goes
from one to the next by itself. A feeder keeps the R - 1 rows that a tile shares with the next, in a ring of rows, and takes the new ones in while it computes, so
nothing is read twice but the weights, and nothing starts anew. The host lays the pixels of a tile behind the weights of the first pass that needs them, where they
share a port.

**The order of the loops** (`m_inside`; with `one_state_ports`). What the array doesn't compute at once of M, in blocks, and of C, R and S, in passes over the positions, runs one after the
other, and the order says which operand waits on the chip. With the blocks outside (`M` in `DRAM`) every block needs the whole input again: the feeders hold all its chunks, the
drains the sums of one block. With the blocks inside (`M` in `Acc`) a chunk of the input is done with before the next one comes: the feeders hold it and the next one, the drains the
sums of all the blocks. No part is of another kind for it: a feeder goes from chunk to chunk as it goes from tile to tile, and takes each pass so many times; a drain has so
many times the positions (`feeder_loops()`, `drain_loops()`). The input then comes evenly over the whole run and the outputs all at its end; with the blocks outside it is the other way
round. With tiles of P the feeders still hold all the chunks, because they keep the rows that the next tile needs of each.

**Strips of the output's rows** (`strips` = n; with `one_state_ports`). The memories of a design hold the input of all the positions that
a pass computes, and for each column a sum of every one of them: with large feature maps more than the chip has. So the mapping can cut P into n parts, outside
all its other loops (`DRAM`): strips of rows, computed one after the other as layers of their own, each by a start of the kernel. The size of the
tile gives the size of the memories. It costs time: the R - 1 rows of the input at the border of two strips are read twice, the weights are read again
for every strip, and every strip starts anew. In the host's buffers the strips' data lie one after the other, each strip's as a
whole layer's would, and a start gets their addresses. More strips only make the memories smaller. The designs that differ only in how the
layer is cut are one family: the search first asks what none of them beats, and looks at them one by one only where a design that good could win (`CUTS`, `families()`,
`least()`, `search.py`).

**Shared memory words** (`drains_per_word` = N of 1, 2, 4 or 8, the flow's drains only). N drains each send 512/N bits of a memory
word, instead of a whole word each, and the merge joins them. The links and FIFOs between them are N times narrower, and the merge
smaller; the drain needs more cycles to write, because its FIFO takes one word every two cycles. The outputs lie in memory as
[set of output channels][word][block of N drains][drain], with zeros where the drains don't fill the last block.

**Registers on the links** (`link_registers`). A link between two regions of the chip has a register in every region it passes, in both
directions, and a FIFO that says "full" early enough for what is still on its way. The start and the reset reach every module, the
reset the links of every region, and every module's end the kernel's, through three registers that no region holds.

**A slower clock** (`slower` = n). The kernel asks for n of the card's 5 MHz steps less than it could reach. That saves only current,
so the search looks at slower clocks only as long as the current is a design's largest share (`Grid`).

**The first pass.** The drain and the groups start before the first real sums, by the pairs that fill their pipelines. The feeders send those
before the first pass: one pair for every column's weights and one more, instead of a whole pass.

## What is legal

`legal()` refuses a point only when the generator can't write it, and says why: the reduction doesn't divide among the groups, a
word doesn't divide a block, a request is longer than 4 KB, two forms of a module exclude each other. What only a floorplan tells
is checked when the point is built: a region needs more LUTs, DSPs, block RAM or wires than a design can use and still reach its
clock (`USABLE` of the board, `WIRE_PEAK`), or a boundary more wires than it has. Before it is built the search asks what share of the wires every floorplan of
the point takes, however its groups are dealt to the regions (`no_floorplan_beats()`): most points that fit nowhere are refused there, without a floorplan.

Nothing else limits the mapping but the kinds of modules there are. How much that costs is known for every layer: `bound.py` gives a value of the objective that no
mapping of it goes below, whatever loops run in parallel, in whatever tiles and order, if what brings the PEs their numbers cost nothing. `SUMMARY.txt`
says how far above it the choice lies. The mappings that can't be generated yet could win no more than that.

## The models

- **Cycles** (`core`, `predict`): `max(passes x pass + load, weights) + output tail + launch`, for each strip of the layer. A pass takes as long as its slowest
  stage: the compute group, the drains or the activation feeder. The array also waits for an output port that is slower than
  the passes, once the FIFOs before it are full (`tail`).
- **Resources** (`module_sizes`, `resources`): each module's size in a synthesis of its own, the FIFOs, and the platform, which
  grows with the number of memory ports.
- **Clock** (`clock_of`): the longest of a few paths: the loop of a one-cycle adder, with the levels of multiplexers that this kind of
  group and drain put in it; with slower units the longest stage of an adder and the wires of a group's control; with groups that add
  their products in one operation the wires to all the columns of a group, which are longer in a larger one. FactorFlow asks for the
  card's 5 MHz step at or below the predicted clock, or for a slower one; a routed kernel that reaches less runs at what it reaches.
- **Current** (`kernel_milliamps`, the board's `core_milliamps`): the same energy for every multiply-accumulate, whatever its circuit, so it
  grows with the array and with the clock. The platform's own current comes on top, and the leakage, which grows as the chip gets warmer.
- **Routing** (`routing_of(fp)`): the fullest region's share of its LUTs, DSPs and block RAM, the fullest boundary's share of its
  wires, and the wiring of the fullest region: the nets inside its modules and its ends of the links, against what a region has when its
  densest spot is full (`WIRE_PEAK`).

## `ff_arch.json`: the full specification (schema `ff-arch/1`)

Every value the generator needs: it decides nothing. `check/ff_arch.json` is the same accelerator on the layer `check_layer()`
picks, the smallest one on which every module is built as for the full layer.

| field | contents |
|---|---|
| `schema`, `family`, `board` | `ff-arch/1`, `row-split-pipe`; the board's name and part |
| `workload`, `precision` | the layer: M, C, P, Q, R, S, batch, strides, dilations; fp32 |
| `pe` | `kind` (vendor, bambu); `splice`: the floating-point cores replaced after HLS, for each module |
| `clock` | `kernel_mhz`, the clock to ask for; `bambu`: release, device, clock period, flags, unit limits |
| `array` | groups, columns, sets of groups if there are several (`m_groups`), lanes, multiply-accumulate units, `rows_split`, block length |
| `schedule` | positions a pass, output-channel groups, pairs a group, passes; `blocks_inside`: the blocks of output channels, if they are inside the reductions |
| `index_map` | which group, pass, lane, column and position computes what, as formulas with this point's numbers |
| `modules[]` | for each kind of module: its instances (an activation feeder's with its `chunks` and `pairs`), its variants, its `params` |
| `fifos[]` | every link: `from`, `to`, `width_bits`, `depth`; `regions`: those it passes, if it has a register in each; how its words go over, where that is not plainly one by one (`src/bambu/assemble.py`): `pieces`, `in_pieces`, `burst`, `ahead`, `valid_bit`, `on_demand`; a module's link to itself: `held`, `shown` or `stored` words |
| `axi[]` | every memory port: `bundle`, instance, port, direction, `cache`, host `buffer`, `hbm_bank` |
| `strips` | only of a layer cut into tiles of rows: `count`, the starts of the kernel, and `rows`, what each computes. `schedule`, `modules` and `fifos` are those of one start |
| `host_buffers[]` | every buffer: bundle, direction, bytes; with strips also `strip_bytes`, from the data of one start to those of the next, and `strip_data_bytes`, how many of them hold data |
| `topology` | the instances, in the order that numbers the memory ports; the output's bundle; `control_registers`: of each module's start and reset |
| `mapping` | FactorFlow's levels: the factors and the order of the loops |
| `predicted` | cycles, time, the clock asked for and the one reached, resources, `routing`, `floorplan.assignment` (the region of every instance) |
| `point` | the point's key and its parameters |
| `provenance` | who made the file: `choice`, or `diagnostic` with what was imposed; the request, the objective, the budget |
