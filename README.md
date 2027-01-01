# FactorFlow

A promising design in the domain of modern deep learning hardware accelerators is **Spatial Architectures (SAs)**, which employ a multidimensional array of **Processing Elements (PEs)** that execute Multiply and Accumulate (MAC) operations paired with a dedicated **memory hierarchy** to enable data reuse.
Spatial architectures aim to reduce the energy and latency required for running kernels like **General Matrix Multiplications (GEMMs)** and convolutions, and are very flexible in how they can handle them.
They can pick between many ways to exploit parallelism, to allocate and move data between memories while reusing a specific part of it, and to distrubute MAC operations among PEs.
As such, to exploit the full capabilities of a SA it is crucial to decide the best **mapping** with which a computation is ran by the hardware.
However, finding such an optimal mapping is a complex taks due to the size of the map-space (the space of all possible mappings for a kernel-SA pair), thus requiring specialized approaches.

This repository presents **FactorFlow (FF)**, a framework for mapping GEMMs (now extended to convolutions as well) on SAs, comprising an analytical model and a mapper.
The analytical model within FF uses a description of a SA and a mapping to quickly estimate the performance of the two.
FF's mapper employs instead three steps to search the map-space for optimal mappings, while using the analytical model to gather feedback throughout its exploration.

## Authors

- **Marco Ronzani** ([marco.ronzani@polimi.it](mailto:marco.ronzani@polimi.it)), PhD Student, DEIB, Politecnico di Milano
- **Cristina Silvano** ([cristina.silvano@polimi.it](mailto:cristina.silvano@polimi.it)), Full Professor, DEIB, Politecnico di Milano

## Publications

Marco Ronzani and Cristina Silvano. 2025. **FactorFlow: Mapping GEMMs on Spatial Architectures through Adaptive Programming and Greedy Optimization.** In 30th Asia and South Pacific Design Automation Conference (ASPDAC ’25), January 20–23, 2025, Tokyo, Japan. ACM, New York, NY, USA, 7 pages. https://doi.org/10.1145/3658617.3697670

# Guide

## Setup

Requires [**Python 3.13 (with free-threading)**](https://docs.python.org/3/whatsnew/3.13.html#whatsnew313-free-threaded-cpython) or newer.

To setup FactorFlow run:
```bash
# clone this repository
git clone https://github.com/EMJzero/FactorFlow.git
cd FactorFlow
# install python dependencies
pip install -r requirements.txt
# test that everything works
python test.py
python main.py
```
> **Important**: to take advantage of free-threading in Python 3.13, replace `python` with `python3.13t` in any of the shown commands.
The resulting removal of the global interpreter lock will allow threads to truly run concurrently.

Optionally, install Accelergy through the instructions for the [Timeloop Infrastructure (native install)](https://timeloop.csail.mit.edu/v4/installation).
Install solely Accelergy, there is no need for Timeloop.<br>
This isn't required to used FactorFlow as long as you provide the component-level energy estimates yourself or use the provided examples in [`architectures.py`](architectures/architectures.py) or [`solutions_db.py`](architectures/solutions_db.py).
Installing Accelergy is instead mandatory whenever you intend for it to provide component level energy estimates (that is, whenever importing [`accelergy_hw_data.py`](architectures/accelergy_hw_data.py), like shown in [`architectures_hw_data.py`](architectures/architectures_hw_data.py)).<br>
If you installed Accelergy, but not as a Python package, you should change `ACCELERGY_PATH` in [`settings.py`](settings.py) to point to Accelergy's parent directory.<br>
To verify that Accelergy works correctly, run: `python -m architectures.accelergy_hw_data`.

## Usage

This version of FactorFlow chooses a whole accelerator with one command (see "Choosing an accelerator" below):

```bash
python FactorFlow/main_cli.py designs/L128/config.json
```

FactorFlow's original use, mapping a computation on an architecture you describe, can be launched in two ways:

- Run [`mapper_cli.py`](mapper_cli.py) and follow its help menu for more information.
This is intended for normal usage, it allows you to pick the architecture specification and the target computation through the CLI.
You may also provide your own python file with a custom architecture as shown in [`example_arch.py`](architectures/example_arch.py).
Some example commands:
  - `python mapper_cli.py -h`: prints the help menu;
  - `python mapper_cli.py eyeriss KQV`: run FF with the existing Eyeriss model for the KQV GEMM;
  - `python mapper_cli.py simba 128 768 512`: run FF with the existing Simba model and for a GEMM with $\mathrm{M}:128,\: \mathrm{K}:768,\: \mathrm{N}:512$.
  - `python mapper_cli.py eyeriss-conv 128 768 512 128 768 512`: run FF with the existing Eyeriss model and for a convoluion with $\mathrm{M}:128,\: \mathrm{P}:768,\: \mathrm{Q}:512$, $\mathrm{C}:128,\: \mathrm{R}:768,\: \mathrm{S}:512$.
  - `python mapper_cli.py simba-conv 128 768 512 128 768 512 2 2 1 1`: run FF with the existing Simba model and for a convoluion with $\mathrm{M}:128,\: \mathrm{P}:768,\: \mathrm{Q}:512$, $\mathrm{C}:128,\: \mathrm{R}:768,\: \mathrm{S}:512, \mathrm{Pstride}:2, \mathrm{Qstride}:2, \mathrm{Rdilation}:1, \mathrm{Sdilation}:1$.
  - `python mapper_cli.py architectures/example_arch.py architectures/example_comp.py`: run FF with the architecture provided in `example_arch.py` and for the computation and coupling in `example_comp.py`.

- Customize and run [`main.py`](main.py).
This is the best option to experiment with and modify FF, with `main.py` being a minimal script which runs FF on the hardcoded architecture and computation.
You may import in such script any of the files in this repository to explore its functionalities.

Additional scripts:

- [`explore_random_mappings.py`](comparisons/explore_random_mappings.py) enables the gathering of data for random mappings on a given architecture.
Run with `python -m comparisons.explore_random_mappings`, use `-h` for usage instructions.

- [`explore_starting_points.py`](comparisons/explore_starting_points.py) enables the gathering of data for FactorFlow optimization results when starting from a random mapping during local search on a given architecture.
Run with `python -m comparisons.explore_starting_points`, use `-h` for usage instructions.

At last, consider updating [`settings.py`](settings.py) to accomodate your needs, every setting is thereby documented.

## Spatial Architectures Modeling

<img src="static/SA.png" width="140px" padding-left="15px" align="right"/>

Spatial architectures in FactorFlow are modeled as a hierarchy of levels, practically built as a list in [`arch.py`](arch.py).
Level types, implemented in [`levels.py`](levels.py), are:

- **Memory Level (`MemLevel`)**: represents a storage component holding part of a kernel's three operands, described by its capacity, access energy, bandwidth, and which operand(s) it stores.
We say that a level "bypasses" an operand whenever it does not store it, delegating it to other levels.
The outermost level of any SA must be a memory where operands are loaded before the computation, usually representing DRAM or permanent storage.

- **Spatial Fanout Level (`FanoutLevel`)**: models the spatial replication of all subsequent components in a multidimensional array of instances.
Its key characteristics are the number of instances available and any spatial multicast/reduction capabilities.

- **Compute Level (`ComputeLevel`)**, represents a functional unit capable of performing MAC operations, defined by the energy and the number of clock cycles required for a MAC.
More than one MAC operation can be modeled to run in the specified cycles.
This level must occur only once and be the innermost one.

<!--<p align="center"><img style="centered; width: 450px" src="static/dataflows.png"></p>-->
<!--<img style="float: left; width: 400px; padding-right:15px" src="static/dataflows.png">-->
<img src="static/dataflows.png" width="400px" padding-right="15px" align="left"/>

All levels (memory ones in particular) significantly change their behaviour depending on the **dataflow** they employ.
A dataflow specifies how data moves in between two levels during each iteration of the computation, in particular determining which operands are loaded (read) from outer memories, which are offloaded (written/updated) to outer memories, and which may remain on inner memories.
Dataflows are essential in determining how data reuse is exploited on SAs. <br>
For each level of the memory hierarchy, we classify its dataflow according to which values are kept stationary and thus accessed more than once, or which sets of partial results are to be ready together for a single reduction:

- **Weight stationary**: each weight, or set of weights, remains stationary on a memory while multiple input and output values pass by to complete multiple MACs involving the same weight(s).
Weights thus leverage temporal and/or spatial multicast.

- **Input stationary**: each input, or set of inputs, remains stationary on a memory while multiple weights and output values pass by to complete multiple MACs involving the same input(s).
Inputs thus leverage temporal and/or spatial multicast.
Intuitively, an input stationary dataflow can always be obtained starting from a weight stationary one by swapping the inputs and weights and adequately reformulating the workload.

- **Output stationary**: multiple MAC operations updating the same output value, or set of values, are performed while keeping partial results on the same memory.
Outputs thus leverage temporal and/or spatial reduction.

## Mapping Representation

### Workload

<img src="static/GEMM.png" width="550px" padding-left="15px" align="right"/>
<img src="static/convolution.png" width="550px" padding-left="15px" align="right"/>

Our workload is a kernel in the form of three tensors (operands) indicized via several nested loops around a MAC operation: $Out = W \cdot In + Bias$.
The order of loops is arbitrary and data reuse opportunities arise from all three operands being orthogonal to different loops and remaining constant throughout them.
Moreover, some indices may operate along the same dimension of some tensor, also introducing halo (sliding window) reuse opportunities.
The $Bias$ term can be handled outside the loops nest, by initializing $Out$ with it and carrying out the sum through the first round of accumulation.
Hence, we consider as operands solely the input $In$, the weights $W$, and the output $Out$.

In FactorFlow a kernel is defined by a **coupling**, which specifies existing dimension and their relation with tensors, and a computation, which gives sizes to said dimensions.
Couplings for the GEMM and convolution kernels are already available, but any kernel of the above form can be specified via custom couplings and shapes.

For details, see the couplings and kernels defined in [`computations.py`](computations.py).
The definition of the `Coupling` and `Shape` classes, the former defining a kernel's structure and the latter the size of its dimensions, can be found in [`factors.py`](factors.py).

### Mapping Decisions

<img src="static/mapping.png" width="500px" padding-left="15px" align="right"/>

Let's introduce the three main decisions involved in a mapping:

- **Tiling**: to fit a kernel's tensors on the limited hardware resources of a SA, we repeatedly tile it into progressively smaller kernels throughout the SA's memory hierarchy.
Tile sizes are chosen to both fit in and exploit to the maximum the storage available at their level.
This is represented by replicating the kernel's loops nest across all memory levels of the SA, with each copy performing a subset of the total iterations along every dimension.
As a result, tile sizes are represented implicitly.
Loops on a memory level unfold over time, and each memory in the hierarchy only needs to store all the values used in iterations on its loops or inner ones, enabling their reuse across all such iterations.
In FF, tiling is encoded by the `factors` attribute of each SA memory level, together with the dynamically derived `tile_sizes` (see [`levels.py`](levels.py)).

- **Parallelism Strategy**: spatial fanout levels allow some iterations to unfold spatially across multiple instances of subsequent levels, each running the same inner loops concurrently on partially different data.
Hardware limitations on resources and flexibility constrain the maximum number of such spatial iterations and also which dimensions can exploit them.
Thus, a mapping must specify which dimension(s) leverage parallelism and allocate their spatial iterations.
This is modeled like tiling, by having a copy of one or more of a loop dedicated to each spatial fanout level.
Therefore, it si encoded by the `factors` attribute of each SA spatial level (see [`levels.py`](levels.py)).

- **Loop Ordering**: any level's group of loops within a tiled kernel can be arbitrarily reordered without affecting the correctness of the computation, but with relevant implications on data movements and reuse within the SA.
This is what determines the **dataflow**, a specific order of a loops and the data access patterns derived from it.
Each dataflow reuses the operand orthogonal to the dimension of the innermost iterations it performs, ignoring loops with a single iteration.
Orthogonality leads to complete stationarity of the operand (e.g. iterating $\mathrm{N}$ first for a GEMM yields weights stationarity), but another form of reuse also occurs when the innermost iteration goes over a dimension coupled to a sum of indices (e.g. the input's width or height of a convolution), creating a sliding window effect over the involved operand, and reusing part of its previous tile at ever subsequent iteration.
Anyway, loop orders are encoded in the `dataflow` list of each SA level, and are ordered from outermost to innermost (see [`levels.py`](levels.py)).

### Notation

Throughout FactorFlow, the following compact notation for triplets of nested loops on a level is used, omitting dimension with a single iteration:

<p align="center">
  <img src="static/compact_notation.png" width="450px"/>
</p>

Data regarding memory operations (MOPs) is always reported as comulative across instances (e.g. 4 reads from each register file of two PEs are reported as 8 reads on that register file).

Data for bandwidths is always in $words/clock\textrm{-}cycle$, and is divided between read, write, fill, and drain bandwidth, following the notation used for Buffets:

<p align="center">
  <img src="static/buffet.png" width="250px"/>
</p>

## Choosing an accelerator, not only a mapping

This version of FactorFlow is extended to decide a whole accelerator. The only input is a `config.json`:

```json
{"workload":  {"M": 128, "C": 128, "P": 28, "Q": 28, "R": 3, "S": 3},
 "precision": "fp32",
 "board":     "alveo-u55c"}
```

```bash
python FactorFlow/main_cli.py designs/L128/config.json      # -> designs/L128/1_factorflow/
```

FactorFlow chooses the array, the mapping, the memory interface, the clock and the floorplan together, and writes a
specification a generator can build without deciding anything. The command has no options, and a config with anything
else in it is refused. FactorFlow is self-contained: everything it needs is in this folder, and it imports nothing from
the repository around it.

| written to `1_factorflow/` | what |
|---|---|
| `ff_arch.json` | the full specification of the accelerator (`targets/rowsplit/README.md` documents every field): all the next step reads |
| `check/ff_arch.json` | the same accelerator on a small layer, for the simulation that checks the generated hardware |
| `SUMMARY.txt` | the choice in words: architecture, time, resources, the runner-ups, why it won |
| `search.json` | the search: the space, how many points were excluded and why, the chosen design, the best of each array size |

`provenance` in both `ff_arch.json` says who made it: `kind` is `choice` for this command.

### What it knows

The structure of the hardware, the board's physical description, and what the technology and each hardware block cost. It
doesn't know which designs were built or run, and never prefers or forbids one because of them.

### The objective

FactorFlow minimises **execution time / free part of the board**: it looks for the largest speed x free board. The time is all
the user waits, the host's start included. The free part is 1 - the design's share, which is the largest, over LUT, registers, DSP,
BRAM, memory channels, wires and the current of the chip's core supply, of what the design takes of the board, the vendor's shell
included. A small array is slow and a large one leaves no board, so every layer has one best size. The objective is part of FactorFlow, not an option.
`design_space.py` gives the reasons.

### The search

It is exact: no legal point is left out but for a value of the objective that it can't beat and that is worse than a design that can be built. The array sizes
are searched one by one, in the order of such bounds. In a size the target gives bounds for families of structures, then for each structure, then all the points of a structure at
once, with their resources and the time each takes at best, then the wires that every floorplan of a point takes. The floorplan itself, the clock that follows from it and FactorFlow's
mapping run are done only for the points that are left, best first. `search.py` states the argument, and `tests/factorflow/test_search.py` compares it with the search that visits
every point. It also gives the best design of each of the next best array sizes. The number of processes (at most 32, niced) never changes the result. A size of which no design could be built within 300 tries is listed without one.

`no_mapping_beats` in the output is a bound of another kind: what no mapping of the layer could beat with these PEs, whether the generator can build it or not. It says how much there
could still be to win.

| layer (M,C,P,Q,R,S) | array sizes | of them searched for the choice | whole command |
|---|---|---|---|
| 64,64,56,56,3,3 | 25,456 | 322 | 36 s |
| 128,128,28,28,3,3 | 29,468 | 436 | 73 s |
| 512,512,7,7,3,3 | 26,123 | 703 | 64 s |
| 16,3,224,224,3,3 | 24,232 | 1,615 | 231 s |
| 1,64,256,256,3,3 | 1,782 | 610 | 123 s |
| 6,1,28,28,5,5 | 1,824 | 568 | 19 s |

(32 processes on a 64-thread machine with a load of 40 to 70.)

### Where things are

| where | what |
|---|---|
| `main_cli.py` | the command above |
| `choose.py` | reads the config, runs the search, writes the output |
| `search.py` | the search, over worker processes |
| `design_space.py` | what a hardware family must define, the objective, the budget, one design's evaluation |
| `targets/<name>/` | one hardware family each: its parameters, limits, and models of cycles, resources, clock and routing |
| `boards/` | one board each: what the chip has, region by region, and what the shell takes |
| `diagnose.py` | pinned and filtered searches, for tests and diagnostics |
| `mapper_cli.py`, `main.py` | FactorFlow's original use: one computation on one architecture |

A family is a **target**: a parameter space, with what can be built and what every point costs on a board. To add one,
define what `design_space.py` lists in `targets/<name>/target.py`; `main_cli.py` searches every family there is.

### Tests and diagnostics

`diagnose.py` runs the same search with something imposed on it: a pinned parameter, a smaller budget, time
alone as the objective. Its output is marked `"kind": "diagnostic"` with everything imposed, so it can't be
mistaken for FactorFlow's choice, and it refuses to overwrite one.

```bash
python FactorFlow/diagnose.py config.json --out DIR --pin groups=4 --pin cols=8      # python FactorFlow/diagnose.py -h
```

`Settings.OBJECTIVE = "latency"` makes the original mapper look for the fastest mapping instead of the best WART
(FLOPs/EDPoU): the choice of an accelerator uses it, because its boards have no measured energy model. A memory level may
also declare `read_channels`: operands that reach the level below over separate interfaces, each with its own bandwidth
and blocking round-trip latency (see `readChannelsLatency` in `model.py`).

The tests are in `tests/factorflow/` of the repository around this folder; `python test.py` runs FactorFlow's original ones.
