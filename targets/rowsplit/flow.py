"""The word counts of the position flow (grp_ctrl = flow), for the models and the generators alike.

A flow kernel moves one word per position PAIR on every link of the array, N/2 pairs a pass of N positions, and no
stage ever waits for a block or a pass to end. N is what a column computes; where several columns share an output channel's
positions (col_positions), an activation word holds a pair for each of them, and the counts are the same. The stages' pipelines are filled and emptied by extra words:

  the grp   runs NP dummy pairs (NP = N/2: they bring the first pass's weights), the NPASS x NP real ones, and
            flush() more; its outputs lag 3 pairs (the tree's 2 and the output registers)
  the drain skips lead() words of each input, takes the real ones and words_after() more, which bring its last
            output beat to the bottom of the shift register and empty its pipeline; it reads one word ahead
  the afeed sends a dummy pass, the stream, and tail_words() words more (their data are never used)
            With floating-point units of more than one cycle (unit_cycles) the sums come late() pairs later: every pipeline is that
            much longer to fill and to empty
  the wpace sends the weights (cols a pass), then NP + tail_words() zero words, the last one the grp's end mark
"""


def tree_depth(n: int) -> int:
    """Levels of the balanced pairwise tree over n inputs (at least 1: the drain's carried read stage)."""
    return max(1, (n - 1).bit_length())


def slow_levels(nin: int):
    """The levels of a drain's tree whose adders need registers inside when the units have several cycles: the first, and the
    last if it adds a sum that a level with an odd number of them carried up (it waits in a register of another state, so
    its adder doesn't have two cycles). None: some sums would come later than those they are added to."""
    carried, levels, first = False, 0, True         # carried: the last node of the level is no adder's result
    while nin > 1:
        odd = nin % 2
        if first or carried and not odd:            # the carried sum is added at this level
            if odd or not first and nin > 2:
                return None
            levels += 1
        carried, first, nin = bool(odd), False, (nin + 1) // 2
    return levels


def late(nin: int, unit_cycles: int) -> int:
    """The pairs by which the sums reach a drain's accumulation later than with floating-point units of one cycle. Each
    further cycle takes one position at the multipliers and at each of the four levels of the group's tree, and one pair at
    each of slow_levels() of the drain's. The drain's other adders have two cycles as it is (src/bambu/pipeline_units.py)."""
    positions = (unit_cycles - 1) * 5
    assert positions % 2 == 0, "the sums of a pair would leave the group in two words"
    return positions // 2 + (unit_cycles - 1) * slow_levels(nin) if unit_cycles > 1 else 0


def lead(npos: int, nin: int, unit_cycles: int) -> int:
    """Words of each grp output before the first real one, as the drain counts them (gen_drain --skip)."""
    return npos // 2 + 3 + late(nin, unit_cycles)


def words_after(npos: int, nin: int) -> int:
    """Words the drain takes after the last real one (npos positions a pass, nin inputs)."""
    np_ = npos // 2
    return -(-np_ // 8) * 8 - np_ + tree_depth(nin) + 1


def spare(npos: int, nin: int, npass: int, unit_cycles: int) -> int:
    """1 when the afeed's word count would be odd, else 0: it sends two words an iteration, so the whole stream is one word
    longer. Every module takes that word: one left in a FIFO would come first in the next run of the kernel."""
    return ((npass + 1) * (npos // 2) + 4 + words_after(npos, nin) + 1 + late(nin, unit_cycles)) % 2


def drain_flush(npos: int, nin: int, npass: int, unit_cycles: int) -> int:
    """Words the drain takes after the last real one: words_after() and the spare one."""
    return words_after(npos, nin) + spare(npos, nin, npass, unit_cycles)


def flush(npos: int, nin: int, npass: int, unit_cycles: int) -> int:
    """Pairs the grp runs after its last real output (gen_grp --flush): drain_flush(), the one read ahead and late()."""
    return drain_flush(npos, nin, npass, unit_cycles) + 1 + late(nin, unit_cycles)


def tail_words(npos: int, nin: int, npass: int, unit_cycles: int) -> int:
    """Words after the npass passes (gen_afeed --tail / 2, gen_small --wpace-tail): the grp pipeline's 3 pairs, the
    word read ahead and flush()."""
    return 4 + flush(npos, nin, npass, unit_cycles)
