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
for each column adds up the groups and accumulates the passes, a merge and a writer bring the results to memory. The
parameters are listed at the top of `target.py`.

**The groups' pairs are the mapping.** The G groups split the reduction per dimension, (cg, rg, sg) with cg x rg x sg = G
(`rows_split`: as many chunks as G allows, then R, then S, which gives each group the fewest chunks to hold). FactorFlow's
`SARows` (C: 16 cg, R: rg, S: sg) is the inner digit of each reduction dimension, `ABuf` (what is left of C, R, S) the outer
one, and the order of `ABuf`'s loops is the order of the passes:

    group g = (c_g*rg + r_g)*sg + s_g runs, in pass j = (ct, rt, st),
    chunk = ct*cg + c_g,  r = rt*rg + r_g,  s = st*sg + s_g

## What is legal

`legal()` refuses a point only when the generator can't write it, and says why: the reduction doesn't divide among the groups, a
word doesn't divide a block, a request is longer than 4 KB, two forms of a module exclude each other. What only a floorplan tells
is checked when the point is built: a region needs more LUTs, DSPs or block RAM than it has, or a boundary more wires.

## The models

- **Cycles** (`core`, `predict`): `max(passes x pass + load, weights) + output tail + launch`. A pass takes as long as its slowest
  stage: the compute group, the drains or the activation feeder.
- **Resources** (`module_sizes`, `resources`): each module's size in a synthesis of its own, the FIFOs, and the platform, which
  grows with the number of memory ports.
- **Clock** (`clock_of(p, wl, fp)`): the delay of the longest path of this kind of compute group, or that of a drain pulled apart by
  the links it gets from other regions, whichever is longer. FactorFlow asks for the card's 5 MHz step below it.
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
| `array` | groups, columns, lanes, multiply-accumulate units, `rows_split`, block length |
| `schedule` | positions a pass, output-channel groups, pairs a group, passes |
| `index_map` | which group, pass, lane, column and position computes what, as formulas with this point's numbers |
| `modules[]` | for each kind of module: its instances (an activation feeder's with its `chunks` and `pairs`), its variants, its `params` |
| `fifos[]` | every link: `from`, `to`, `width_bits`, `depth` |
| `axi[]` | every memory port: `bundle`, instance, port, direction, `cache`, host `buffer`, `hbm_bank` |
| `host_buffers[]` | every buffer: bundle, direction, bytes |
| `topology` | the instances, in the order that numbers the memory ports; the output's bundle |
| `mapping` | FactorFlow's levels: the factors and the order of the loops |
| `predicted` | cycles, time, the clock asked for and the one reached, resources, `routing`, `floorplan.assignment` (the region of every instance) |
| `point` | the point's key and its parameters |
| `provenance` | who made the file: `choice`, or `diagnostic` with what was imposed; the request, the objective, the budget |
