"""The word counts of the position flow (grp_ctrl = flow), for the models and the generators alike.

A flow kernel moves one word per position PAIR on every link of the array, N/2 pairs a pass of N positions, and no
stage ever waits for a block or a pass to end. N is what a column computes; where several columns share an output channel's
positions (col_positions), an activation word holds a pair for each of them, and the counts are the same. The stages' pipelines are filled and emptied by extra words:

  the grp   runs first_pairs() dummy pairs, which bring the first pass's weights as the last ones of each pass (of NP = N/2 pairs)
            bring the next one's, the NPASS x NP real ones, and flush() more; its outputs lag 3 pairs (the tree's 2 and the output registers)
  the drain skips lead() words of each input, takes the real ones and words_after() more, which bring its last
            output beat to the bottom of the shift register and empty its pipeline; it reads one word ahead
  the afeed sends first_pairs() words, the stream, and tail_words() words more (their data are never used)
            With floating-point units of more than one cycle (unit_cycles), or a group that adds its products in one operation
            (fused), the sums come late() pairs later: every pipeline is that much longer to fill and to empty. The drain of such a
            group adds in one operation too, of FUSED_DRAIN pairs whatever its inputs
            A drain that writes a word in every iteration (streams: src/generator/drain.py, valid_bit) sends its last output word an
            iteration later, and one word after it, which the merge needs to send that last one on: one pair more
  the wpace sends the weights (cols a pass, a zero for each other pair), then first_pairs() + tail_words() zero words, the last one
            the grp's end mark. A grp that asks for its weights (weights_on_demand) has no wpace: it takes the words itself, and those of
            a pass of zeros after the last one

With one_state none of these words exist. What is on its way in a grp or a drain moves on in every cycle, with a bit that says whether it is a
position, and they take the next one only if the FIFOs behind them have room for all that is on its way. So the links carry the positions and
nothing else, one a cycle; of the afeed's words the first two are marked as no words, and the last one if their number would be odd. An afeed of
one state (one_state_ports) gives the positions one by one, and no others.
"""


FUSED_GROUP, FUSED_DRAIN = 1, 3         # pairs: a fused group's seven levels take one more than the tree's five; the drain's seven
ONE_STATE_AHEAD = 10                    # positions that a grp or a drain of one state still writes after a FIFO behind it says that it is full: its levels and two
ONE_STATE_LEAD = 2                      # words the afeed marks before the first one: those that its registers hold when it starts
FEED_AHEAD = 5                          # positions that an afeed of one state still writes after a FIFO says that it is full: the levels of its memory and two
ROWS_AHEAD = 10                         # cycles after a pass begins in which one with its rows in banks (src/generator/rows_feeder.py) knows where the next begins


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


def late(nin: int, unit_cycles: int, fused: bool = False) -> int:
    """The pairs by which the sums reach a drain's accumulation later than with floating-point units of one cycle. Each
    further cycle takes one position at the multipliers and at each of the four levels of the group's tree, and one pair at
    each of slow_levels() of the drain's. The drain's other adders have two cycles as it is (src/bambu/pipeline_units.py).
    fused: the group and the drain have no such units."""
    if fused:
        return FUSED_GROUP
    positions = (unit_cycles - 1) * 5
    assert positions % 2 == 0, "the sums of a pair would leave the group in two words"
    return positions // 2 + (unit_cycles - 1) * slow_levels(nin) if unit_cycles > 1 else 0


def first_pairs(npos: int, cols: int) -> int:
    """The pairs before the first pass: one for each column's weights and one more, after which they change. As many as a pass has or
    an even number fewer, so that every pass starts where it would after a whole one; 4 at least, an iteration of the afeed."""
    pairs, least = npos // 2, max(cols + 1, 4)
    return least + (pairs - least) % 2


def lead(npos: int, cols: int, nin: int, unit_cycles: int, fused: bool = False) -> int:
    """Words of each grp output before the first real one, as the drain counts them."""
    return first_pairs(npos, cols) + 3 + late(nin, unit_cycles, fused)


def held_sums(npos: int, fused: bool = False) -> int:
    """The sums in the drain's FIFO to itself, where block RAM holds them between two passes: a pass's, less those in its pipeline and
    in its registers, the one just made and the next one used."""
    return npos // 2 - (FUSED_DRAIN if fused else 1) - 2


def held_depth(npos: int, fused: bool = False) -> int:
    """The words of that FIFO: a power of two, and at least one free."""
    return 1 << held_sums(npos, fused).bit_length()


def one_state_depth(npos: int) -> int:
    """The places for a pass's sums beside a drain of one state."""
    return 1 << (npos - 1).bit_length()


def one_state_tail(npos: int, npass: int) -> int:
    """Words the afeed marks after the last one of a design of one state: it sends two an iteration."""
    return npass * (npos // 2) % 2


def words_after(npos: int, nin: int, fused: bool = False, streams: bool = False) -> int:
    """Words the drain takes after the last real one (npos positions a pass, nin inputs)."""
    np_ = npos // 2
    return -(-np_ // 8) * 8 - np_ + (FUSED_DRAIN if fused else tree_depth(nin)) + 1 + streams


def spare(npos: int, nin: int, npass: int, unit_cycles: int, fused: bool = False, streams: bool = False) -> int:
    """1 when the afeed's word count would be odd, else 0: it sends two words an iteration, so the whole stream is one word
    longer (first_pairs() is odd when a pass is). Every module takes that word: one left in a FIFO would come first in the next run
    of the kernel."""
    return ((npass + 1) * (npos // 2) + 4 + words_after(npos, nin, fused, streams) + 1 + late(nin, unit_cycles, fused)) % 2


def drain_flush(npos: int, nin: int, npass: int, unit_cycles: int, fused: bool = False, streams: bool = False) -> int:
    """Words the drain takes after the last real one: words_after() and the spare one."""
    return words_after(npos, nin, fused, streams) + spare(npos, nin, npass, unit_cycles, fused, streams)


def flush(npos: int, nin: int, npass: int, unit_cycles: int, fused: bool = False, streams: bool = False) -> int:
    """Pairs the grp runs after its last real output (gen_grp --flush): drain_flush(), the one read ahead and late()."""
    return drain_flush(npos, nin, npass, unit_cycles, fused, streams) + 1 + late(nin, unit_cycles, fused)


def tail_words(npos: int, nin: int, npass: int, unit_cycles: int, fused: bool = False, streams: bool = False) -> int:
    """Words after the npass passes (gen_afeed --tail / 2, gen_small --wpace-tail): the grp pipeline's 3 pairs, the
    word read ahead and flush()."""
    return 4 + flush(npos, nin, npass, unit_cycles, fused, streams)
