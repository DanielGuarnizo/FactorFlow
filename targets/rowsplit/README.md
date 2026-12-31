# The row-split pipe family, described for FactorFlow

One of the hardware families FactorFlow can choose from. The search knows no hardware (`FactorFlow/design_space.py`,
`search.py`): what is specific to this family is in this folder, what is specific to a board in `FactorFlow/boards/`.

| file | what |
|---|---|
| `target.py` | the parameters of a point, the limits of what can be built, FactorFlow's architecture of a point, the simulation's layer |
| `hardware.py` | what a point is as hardware for a layer: positions of a pass, words of a link, the groups' share of the reduction |
| `cost.py` | what it costs: cycles, resources, and the clock it reaches (`clock_of`) |
| `floorplan.py` | where its modules sit, and what that asks of the chip's routing (`routing_of`) |
| `flow.py` | the word counts of the position flow |
| `spec.py` | the specification the next step builds from |

FactorFlow decides from the layer, the precision and the board's description. It doesn't know which designs were built,
simulated or run. Its numbers describe the technology or one block of hardware; `tests/results/` holds the builds, how each
number was obtained, and the error of every prediction.

## The hardware

G groups of 16 lanes on the rows, `cols` columns. In one pass a group computes one (chunk of 16 input channels, tap of the
kernel) pair of the reduction, for `cols` output channels at once, over all the positions of the output, two a cycle. An
activation feeder for each group holds the group's part of the input, `p_w` weight feeders bring each pass's weights, a drain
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

**Shared memory words** (`drains_per_word` = N of 1, 2, 4 or 8, the flow's drains only). N drains each send 512/N bits of a memory
word, instead of a whole word each, and the merge joins them. The links and FIFOs between them are N times narrower, and the merge
smaller; the drain needs more cycles to write, because its FIFO takes one word every two cycles. The outputs lie in memory as
[set of output channels][word][block of N drains][drain], with zeros where the drains don't fill the last block.

**Registers on the links** (`link_registers`). A link between two regions of the chip has a register in every region it passes, in both
directions, and a FIFO that says "full" early enough for what is still on its way. The start and the reset reach every module
through registers of its own.

## What is legal

`legal()` refuses a point only when the generator can't write it, and says why: the reduction doesn't divide among the groups, a
word doesn't divide a block, a request is longer than 4 KB, two forms of a module exclude each other. What only a floorplan tells
is checked when the point is built: a region needs more LUTs, DSPs, block RAM or wires than a design can use and still reach its
clock (`USABLE` of the board, `WIRE_PEAK`), or a boundary more wires than it has.

## The models

- **Cycles** (`core`, `predict`): `max(passes x pass + load, weights) + output tail + launch`. A pass takes as long as its slowest
  stage: the compute group, the drains or the activation feeder. The array also waits for an output port that is slower than
  the passes, once the FIFOs before it are full (`tail`).
- **Resources** (`module_sizes`, `resources`): each module's size in a synthesis of its own, the FIFOs, and the platform, which
  grows with the number of memory ports.
- **Clock** (`clock_of`): the loop of a one-cycle adder, with the levels of multiplexers that this kind of group and drain put
  in it. FactorFlow asks for the card's 5 MHz step that the design still reaches if the law is wrong by its largest error.
- **Routing** (`routing_of(fp)`): the fullest region's share of its LUTs, DSPs and block RAM, the fullest boundary's share of its
  wires, and the wiring of the fullest region. The last one only ranks floorplans: how much wiring a region can hold is not known.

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
| `schedule` | positions a pass, output-channel groups, pairs a group, passes |
| `index_map` | which group, pass, lane, column and position computes what, as formulas with this point's numbers |
| `modules[]` | for each kind of module: its instances (an activation feeder's with its `chunks` and `pairs`), its variants, its `params` |
| `fifos[]` | every link: `from`, `to`, `width_bits`, `depth`; `regions`: those it passes, if it has a register in each |
| `axi[]` | every memory port: `bundle`, instance, port, direction, `cache`, host `buffer`, `hbm_bank` |
| `host_buffers[]` | every buffer: bundle, direction, bytes |
| `topology` | the instances, in the order that numbers the memory ports; the output's bundle; `control_registers`: of each module's start and reset |
| `mapping` | FactorFlow's levels: the factors and the order of the loops |
| `predicted` | cycles, time, the clock asked for and the one reached, resources, `routing`, `floorplan.assignment` (the region of every instance) |
| `point` | the point's key and its parameters |
| `provenance` | who made the file: `choice`, or `diagnostic` with what was imposed; the request, the objective, the budget |
