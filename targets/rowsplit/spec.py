"""The specification of a design (ff_arch.json, schema ff-arch/1; README.md lists its fields): every value the next step
needs, so that the generator decides nothing."""
from __future__ import annotations

from targets.rowsplit import cost, floorplan
from targets.rowsplit import flow as F_
from boards.alveo_u55c import HBM_SLR
from targets.rowsplit.hardware import (AFEED_PACK, CHAIN_ADDERS_PER_COL, CONTROL_REGISTERS, FIFO_DEPTH, KNOB_DEFAULTS, LANES,
                                       OUTPUT_BEAT_POSITIONS, afeed_k, afeed_variants, drain_acc_word, drain_beat, group_pairs, hw_channels,
                                       hw_layer, input_pixels, is_chain, is_flow, knob, lean_drain, link_words, slots, writer_step,
                                       group_modules, column_positions, columns, drains_of, output_words, row_gap, output_pieces, pixels_in_halves,
                                       row_padding, REQUEST_BEATS, chunk_passes, merge_word, pieces, port_beats, shared_ports, simulated, strip, sums_in_blocks, weight_feeders, load_beats, zero_pass)
from targets.rowsplit.cost import REQUEST_BITS
from targets.rowsplit.target import NAME, key, split_of

SCHEMA = "ff-arch/1"
BEAT_BITS = 512                # every memory port and every word of 16 floats
BAMBU_DEVICE = "xcu55c-2Lfsvh2892-VVD"
BAMBU = {"release": "2024.10", "device": BAMBU_DEVICE, "hls_clock_period_ns": "8.0",
         "flags": ("bambu conv.c --top-fname=top_level --generate-interface=INFER --compiler=I386_CLANG16 --clock-period=8.0 "
                   f"--device-name={BAMBU_DEVICE} -O3 --range-analysis-mode=skip --disable-function-proxy"),
         "grp_units": "--pipelining=__float -C=__float_mule8m23b_127nih={nmul},__float_adde8m23b_127nih={nadd}",
         "drain_units": "--pipelining=__float -C=__float_adde8m23b_127nih={adders}"}
# ... and for a module of one state: what keeps its registers one memory each (src/generator/one_state.py)
ONE_STATE = {"one_state": '"--extra-gcc-options=-mllvm -memssa-check-limit=100000 -mllvm -disable-licm-promotion -mllvm -enable-load-pre=false"'}
KEPT_BITS = 35                 # of a weight that such a group keeps: its integer and its power (src/generator/fused_sum.py)
# Bambu's caches in front of the memory ports
READ_CACHE = "line_count={count} line_size={line} bus_size=512 ways=1"
WRITER_CACHE = "line_count=4 line_size=4 bus_size=512 ways=1 write_policy=wt num_write_outstanding={outstanding}"


def write(p: dict, wl: dict, bd, chosen_for: dict) -> dict:
    """Point p for layer wl. The clock and the floorplan are those of the layer it was chosen for. What the modules do is the same for each
    strip of rows, and their memory ports find the data of the strips one after the other."""
    run = p if wl == chosen_for else simulated(p)
    layer, wl, chosen_for, strips = wl, strip(run, wl), strip(p, chosen_for), knob(run, "strips")
    M, C, P, Q, R, S = (wl[k] for k in ("M", "C", "P", "Q", "R", "S"))
    G, cols, W, p_w, masters = p["groups"], p["cols"], p["block_W"], p["p_w"], p["masters_per_afeed"]
    flow, chain, lin = is_flow(p), is_chain(p), knob(p, "linear")
    # K sets of G compute groups, each with its own cols output channels; group module u = g*K + k is group g of set k
    K, units, drains = knob(p, "m_groups"), group_modules(p), drains_of(p)
    fp = floorplan.place(p, chosen_for)
    mhz = cost.asked_mhz(p, chosen_for, fp)
    c = cost.predict(p, wl, mhz)
    n_all, n_mb, n_pass, ppg, out_beats = c["n_pos"], c["n_mb"], c["n_pass"], c["ppg"], c["out_beats"]
    N, n_pos, array_cols = knob(p, "col_positions"), column_positions(p, wl), columns(p)     # n_pos: of a column in a pass
    cg, rg, sg = c["split"]
    link, words = link_words(p)
    pairs = group_pairs(wl, G, knob(p, "split"))
    fed = units // p_w                                       # the groups of a weight feeder
    Ph, Qh = (P, Q) if lin else hw_layer(P, Q)
    width = Qh + S - 1 + row_padding(p, wl)
    height = input_pixels(p, wl) // width
    one = knob(p, "one_state")                               # the groups and the drains take a position a cycle, and only when they can
    ports_one = knob(p, "one_state_ports")                   # and so do the modules between them and the memory ports
    demand = knob(p, "weights_on_demand") and not one   # the group says for each read of its weights' link if it takes a word: no pacer
    w_passes = n_pass + zero_pass(p)                         # those with weights: after the last pass's then come as many zeros as for one more
    a_beats, w_beats = port_beats(p, wl, c["nch"]), w_passes * fed * cols      # what a memory port of an activation feeder reads, and one of the weights
    stream = knob(p, "port_streams")
    # what follows the last pass on every link and empties the pipelines
    add, fused = knob(p, "unit_cycles"), knob(p, "fused_sum")
    late = add, fused, stream                            # what makes the sums and the last output word come later
    tail = 2 * (F_.one_state_tail(n_pos, n_pass) if one else F_.tail_words(n_pos, G, n_pass, *late)) if flow else W + 2
    first = F_.ONE_STATE_LEAD if one else F_.first_pairs(n_pos, cols)                  # the pairs before the first pass

    # ---- the modules
    def on(**kw):                                        # a rewrite or a mode is stated only where it is used
        return {k: v for k, v in kw.items() if v}
    tables, of = afeed_variants(pairs)
    paced = flow and not demand and not one
    memory, narrow = knob(p, "afeed_memory"), pixels_in_halves(p)         # one end sends the pixels in halves to all the groups of a feeder
    lines = 4 if memory == "unaligned" else 1            # requests a memory port of the feeder holds: it reads them in order
    afeed_name = [f"afeed{t}" if len(tables) > 1 else "afeed" for t in of]
    afeed = {"P": Ph, "Q": Qh, "R": R, "S": S, "H": height, "WD": width, "n_mb": n_mb, "masters": masters, "line": p["line"],
             "K": afeed_k(p, wl), "pack": AFEED_PACK, "tail_positions": tail, "chunks_per_group": c["nch"],
             **on(linear_positions=lin and n_all, zero_reset=flow and knob(p, "grp_zero_reset"), outputs=K > 1 and not narrow and K),
             **({"lead_words": first, "pairs_per_iteration": 2, "buffer_copies": 1 if memory == "parity" else 2 * N} if flow else {}),
             **({"memory": memory, "line_count": lines} if memory != "unaligned" else {}),
             **on(loaders=knob(p, "port_loaders"), load_beats=stream and load_beats(p, wl), valid_bit=one),
             **({"pack": AFEED_PACK * N, "col_positions": N, "row_width": width} if N > 1 else {}), **on(row_gap=row_gap(p, wl))}
    if ports_one:
        afeed = {"one_state": True, **{k: afeed[k] for k in ("P", "Q", "R", "S", "H", "WD", "n_mb", "masters", "chunks_per_group", "linear_positions")},
                 "n_pos": n_all, "n_pass": n_pass}
    loaders = [[f"aload{g}_{i}" for i in range(masters)] for g in range(G)] if knob(p, "port_loaders") else []
    grp = {"cols": cols, "lanes": LANES, "n_pos": n_pos, "n_pass": n_pass, "W": W, "blocks_per_pass": c["blocks"],
           "multipliers": array_cols * LANES, "adders": 0 if fused else array_cols * LANES, "output_beat_bits": link, "output_beats_per_block": words,
           "leading_zero_blocks": 0 if flow else 1,
           **on(control=knob(p, "grp_ctrl") if knob(p, "grp_ctrl") != "nested" else None, reduce="chain" if chain else None,
                lut_adders=knob(p, "grp_lut_adders") * array_cols, coalesce=knob(p, "grp_coalesce"), fuse_write=knob(p, "grp_fuse_write"),
                zero_reset=knob(p, "grp_zero_reset"), hold_enable=flow and knob(p, "grp_zero_reset"),
                unit_cycles=add > 1 and add, col_positions=N > 1 and N, fused_sum=fused, lut_lanes=fused and knob(p, "fused_lut_lanes"), weights_on_demand=demand),
           **({"first_pairs": first, "leading_words": F_.lead(n_pos, cols, G, add, fused), "flush_pairs": F_.flush(n_pos, G, n_pass, *late)} if flow else {})}
    if one:
        grp = {"one_state": True, "cols": cols, "lanes": LANES, "n_pos": n_pos, "n_pass": n_pass, "multipliers": array_cols * LANES, "output_beat_bits": link,
               "fused_sum": True, **on(lut_lanes=knob(p, "fused_lut_lanes"), sized_counters=ports_one)}
    out_bits, _, words_a_step = output_words(p, c["n_col"])
    body, lean = knob(p, "drain_body"), lean_drain(p)
    drain = {"inputs": 1 if chain else G, "adders": lean["bambu_adders"] if body == "lean" else c["drain_adders"], "W": drain_beat(p),
             "accumulator_word": AFEED_PACK if flow else drain_acc_word(p), "input_beat_bits": link, "input_beats_per_block": words,
             "n_pos": n_pos, "passes_per_group": ppg, "n_mb": n_mb, "skip_beats": F_.lead(n_pos, cols, G, add, fused) if flow else words,
             "stream_last": p["stream_last"], "output_beats_per_group": out_beats, **on(output_bits=knob(p, "drains_per_word") > 1 and out_bits, partial=lin, unit_cycles=add > 1 and add, fused_sum=fused, coalesce=fused, valid_bit=stream),
             **({"body": "lean", "positions_per_iteration": lean["pp"], "late_store": False, "slice": lean["slice"]} if body == "lean" else {}),
             **({"body": "flow", "positions_per_iteration": AFEED_PACK, "flush_words": F_.drain_flush(n_pos, G, n_pass, *late),
                 "zero_reset": bool(knob(p, "grp_zero_reset")),
                 **on(held_sums=knob(p, "drain_blocks") and F_.held_sums(n_pos, fused))} if flow else {})}
    if one:
        drain = {"one_state": True, "inputs": G, "input_beat_bits": link, "n_pos": n_pos, "passes_per_group": ppg, "n_mb": n_mb, "output_beats_per_group": out_beats,
                 "output_bits": out_bits, "positions_per_word": output_pieces(p), "fused_sum": True, **({"closing_word": False, "sized_counters": True} if ports_one else {})}
    wfeeds, wloads = ([f"{n}{f}" for f in range(p_w)] if p_w > 1 else [n] for n in ("wfeed", "wload"))
    fed_by = [{"groups": list(range(f * fed, (f + 1) * fed))} if p_w > 1 else {} for f in range(p_w)]
    # the first `both` ports bring the pixels of a loader and behind them the weights of the feeder of the same number, which passes the
    # pixels on; the ports after them bring one of the two, whichever has more ports
    both, own_loaders = shared_ports(p), [n for names in loaders for n in names][shared_ports(p):]

    behind = {"pixels_behind": chunk_passes(p, wl)} if ports_one else {}       # the passes behind whose weights the pixels of a chunk come

    def weight_side(kind, shared, names, params, **more):    # the modules of the weights' ports: those of shared ports are of another kind
        return [{"kind": k, "count": len(at), "instances": [{"name": names[f], **fed_by[f]} for f in at], "params": {**params, **x}}
                for k, at, x in ((shared, range(both), more), (kind, range(both, p_w), {})) if at]
    # each output port writes the columns of one merge, in column order
    p_out = knob(p, "p_out")
    joined, merges, writers = drains // p_out, *([f"{n}{k}" for k in range(p_out)] if p_out > 1 else [n] for n in ("merge", "writer"))
    beats, writer_cache = n_mb * words_a_step * out_beats, WRITER_CACHE.format(outstanding=knob(p, "write_outstanding"))
    modules = [
        {"kind": "afeed", "count": G,
         "instances": [{"name": f"afeed{g}", "group": g, "module": afeed_name[g], "chunks": slots(pairs[g]), "pairs": pairs[g]}
                       for g in range(G)],
         "variants": [{"module": afeed_name[of.index(t)], "local_pairs": table} for t, table in enumerate(tables)], "params": afeed},
        *([{"kind": "aload", "count": len(own_loaders),
            "instances": [{"name": n, "group": g} for g, names in enumerate(loaders) for n in names if n in own_loaders],
            "params": {"beats": a_beats, "burst": REQUEST_BEATS} if stream else
                      {"beats": a_beats, "beats_per_iteration": writer_step(a_beats), "line": p["line"], "line_count": lines}}]
          if own_loaders else []),
        *(weight_side("wload", "load", wloads, {"beats": w_beats, "burst": REQUEST_BEATS}, beats=a_beats + w_beats) if stream else []),
        {"kind": "grp", "count": units,
         "instances": [{"name": f"grp{g}", "group": g, **({"module": "grpc" if g else "grp"} if chain else {})} for g in range(units)],
         **({"variants": [{"module": "grp", "chain_input": False, "adders": cols * LANES},
                          {"module": "grpc", "chain_input": True, "adders": cols * CHAIN_ADDERS_PER_COL}]} if chain else {}),
         "params": grp},
        *(weight_side("wfeed", "feed", wfeeds, {**on(one_state=ports_one), "outputs": fed, "beats_per_pass": fed * cols, "n_pass": w_passes,
                       **({"stream": True} if stream else {"wline": p["wline"], **on(line_count=knob(p, "wline_count") == 1 and 1)})},
                      pixel_beats=a_beats, **behind) if weight_feeders(p) else []),
        *([{"kind": "wpace", "count": units, "instances": [{"name": f"wpace{g}", "group": g} for g in range(units)],
            "params": {"cols": cols, "words_per_pass": n_pos // 2, "n_pass": n_pass, "first_words": first, "tail_words": F_.tail_words(n_pos, G, n_pass, *late)}}]
          if paced else []),
        {"kind": "drain", "count": drains, "instances": [{"name": f"drain{c_}", "column": c_} for c_ in range(drains)], "params": drain},
        {"kind": "merge", "count": p_out, "instances": [{"name": n} for n in merges], "params": {**on(one_state=ports_one), "inputs": joined, "beats": beats,
                                                                                                     **on(drains_per_word=knob(p, "drains_per_word") > 1 and knob(p, "drains_per_word"),
                                                                                                          burst=stream and REQUEST_BEATS)}},
        {"kind": "writer", "count": p_out, "instances": [{"name": n} for n in writers],
         "params": {"beats": beats, "burst": REQUEST_BEATS} if stream else
                   {"beats": beats, "beats_per_iteration": writer_step(beats), "cache": writer_cache}}]

    # ---- the links between them; the order of the instances numbers the memory ports
    feeders = [[f"afeed{g}", "v_" + afeed_name[g]] for g in range(G)]
    dealers = [[n, "v_feed" if f < both else "v_wfeed"] for f, n in enumerate(wfeeds)] if weight_feeders(p) else []
    asking = [[n, "v_load" if f < both else "v_wload"] for f, n in enumerate(wloads)]
    readers = asking[:both] + [[n, "v_aload"] for n in own_loaders] + asking[both:]            # in the order of their ports
    instances = (readers if stream else ([[n, "v_aload"] for n in own_loaders] or feeders) + dealers) \
        + dealers * stream + [[n, "v_writer"] for n in writers] + [[n, "v_merge"] for n in merges] + feeders * bool(loaders)
    fifos = []
    # a memory port that is used as streams is the end of links, "memory<bundle>.requests", ".data" and, of one that is written,
    # ".confirmations"
    reads = [n for n, _ in readers]
    asks = reads + writers if stream else []
    regions = {**fp["regions"], **{f"memory{b}": HBM_SLR for b in range(len(asks))}}
    for b, n in enumerate(asks):
        fifos.append({"from": f"{n}.a", "to": f"memory{b}.requests", "width_bits": REQUEST_BITS, "depth": FIFO_DEPTH})

    cut = pieces(p, chosen_for)

    def fifo(a, b, bits, valid_bit=False, carries=None, on_demand=None):
        r0, r1 = (regions[x.split(".")[0]] for x in (a, b))
        passed = list(range(r0, r1 + 1) if r0 < r1 else range(r0, r1 - 1, -1))
        halves = one and {"pixels": "to", "outputs": "from"}.get(carries)               # the end that has the pieces itself
        # a drain that is read by a merge of output.py writes a word after its last one, too
        ahead = one and {"sums": F_.ONE_STATE_AHEAD, "outputs": F_.ONE_STATE_AHEAD + output_pieces(p) * (not ports_one)}.get(carries)
        if carries == "pixels" and ports_one:            # an activation feeder gives all its groups the positions, one a cycle
            fifos.append({"from": a, "to": b, "width_bits": BEAT_BITS, "depth": FIFO_DEPTH, "burst": 1, "ahead": F_.FEED_AHEAD,
                          **on(regions=knob(p, "link_registers") and r0 != r1 and passed)})
            return
        fifos.append({"from": a, "to": b, "width_bits": bits, "depth": FIFO_DEPTH,
                      **on(valid_bit=valid_bit, pieces=cut.get(carries, 1) > 1 and cut[carries], in_pieces=cut.get(carries, 1) > 1 and halves, ahead=ahead,
                           burst=carries == "pixels" and cut[carries] > 1 and AFEED_PACK, on_demand=on_demand, regions=knob(p, "link_registers") and r0 != r1 and passed)})
    for g in range(units):
        instances += [[f"wpace{g}", "v_wpace"]] * paced + [[f"grp{g}", "v_grpc" if chain and g else "v_grp"]]
        for i, name in enumerate(loaders[g // K] if loaders and g % K == 0 else ()):
            port = g // K * masters + i
            fifo(f"{wfeeds[port]}.a" if port < both else f"memory{port}.data" if stream else f"{name}.o", f"afeed{g // K}.d{i}", BEAT_BITS)
        if ports_one and g % K == 0:                     # its pixels wait beside it
            words = c["nch"] * input_pixels(p, wl)
            fifos.append({"from": f"afeed{g // K}.store", "to": f"afeed{g // K}.look", "width_bits": BEAT_BITS, "depth": words, "stored": words})
        fifo(f"afeed{g // K}.o{g % K if K > 1 and not narrow else ''}", f"grp{g}.a", AFEED_PACK * N * BEAT_BITS, one, carries="pixels")
        if stream and g % fed == 0 and weight_feeders(p):
            fifo(f"memory{reads.index(wloads[g // fed])}.data", f"{wfeeds[g // fed]}.d", BEAT_BITS)
        fifo(f"{wfeeds[g // fed]}.o{g % fed}" if weight_feeders(p) else f"memory{reads.index(wloads[g // fed])}.data",
             f"wpace{g}.w" if paced else f"grp{g}.w", BEAT_BITS, carries="weights", on_demand=demand and "take")
        if paced:
            fifo(f"wpace{g}.o", f"grp{g}.w", BEAT_BITS)
        for col in range(cols if chain and g else 0):
            fifo(f"grp{g - 1}.o{col}", f"grp{g}.ci{col}", link)
        if one:                                          # the weights it uses, and the next pass's, wait beside it
            fifos.append({"from": f"grp{g}.next", "to": f"grp{g}.kept", "width_bits": KEPT_BITS * LANES, "depth": cols, "shown": cols})
    for col in range(drains):
        instances.append([f"drain{col}", "v_drain"])
        for i, g in enumerate([G - 1] if chain else range(col // array_cols, units, K)):
            fifo(f"grp{g}.o{col % array_cols}", f"drain{col}.s{i}", link, carries="sums")
        fifo(f"drain{col}.sout", f"{merges[col // joined]}.i{col % joined}", out_bits, stream and not one, "outputs")
        if one:
            fifos.append({"from": f"drain{col}.keep", "to": f"drain{col}.back", "width_bits": 32, "depth": F_.one_state_depth(n_pos), "held": 0})
        elif sums_in_blocks(p):                          # its sums wait for the next pass in a FIFO to itself, in block RAM
            fifos.append({"from": f"drain{col}.keep", "to": f"drain{col}.back", "width_bits": AFEED_PACK * 32,
                          "depth": F_.held_depth(n_pos, fused), "held": F_.held_sums(n_pos, fused)})
    for b, (m, w) in enumerate(zip(merges, writers), len(reads)):
        fifo(f"{m}.o", f"memory{b}.data" if stream else f"{w}.i0", merge_word(p), stream and not ports_one, "beats")
        if stream:
            fifo(f"memory{b}.confirmations", f"{w}.b", 1)

    # ---- the memory ports: the activation feeders', the weight feeders', the writers'; each has a buffer of its own
    def cache(line, count=4):
        return READ_CACHE.format(count=count, line=line) if line > 1 else None
    if stream:
        own = {"v_load": a_beats + w_beats, "v_aload": a_beats, "v_wload": w_beats}
        ports = [(n, "a", f"memory{b}", "read", None, own[kind]) for b, (n, kind) in enumerate(readers)] \
            + [(n, "a", f"memory{b}", "write", None, beats) for b, n in enumerate(writers, len(readers))]
    else:
        ports = [(*((loaders[g][i], "d", "gmem") if loaders else (f"afeed{g}", f"d{i}", f"gmem{i}")), "read", cache(p["line"], lines), a_beats)
                 for g in range(G) for i in range(masters)]
        ports += [(n, "dw", "gmemw", "read", cache(p["wline"], knob(p, "wline_count")), w_beats) for n in wfeeds]
        ports += [(n, "dout", "gmemo", "write", writer_cache, beats) for n in writers]
    axi = [{"bundle": b, "instance": inst, "port": port, "bundle_name": name, "width_bits": BEAT_BITS, "direction": way,
            **on(streams=stream and way), "cache": ca, "buffer": f"dram_{b}", "hbm_bank": b % bd.hbm_banks}
           for b, (inst, port, name, way, ca, _) in enumerate(ports)]
    # a strip's part of a buffer: whole requests, which begin where the memory lets them
    parts = [-(-port[-1] // REQUEST_BEATS) * REQUEST_BEATS * BEAT_BITS // 8 for port in ports] if strips > 1 else []
    return {
        "schema": SCHEMA, "family": NAME, "board": {"name": bd.name, "part": bd.part},
        "workload": {**{k: layer[k] for k in ("M", "C", "P", "Q", "R", "S")},
                     **{k: wl.get(k, 1) for k in ("N", "Pstride", "Qstride", "Rdilation", "Sdilation")}},
        **on(strips=strips > 1 and {"count": strips, "rows": P}),
        "precision": p["precision"],
        "pe": {"kind": p["pe"], "splice": {**({} if fused else {"grp": 2, "drain": 1}), **({"grpc": 2} if chain else {})} if p["pe"] == "vendor" else {}},
        "clock": {"kernel_mhz": mhz, "bambu": {**BAMBU, **(ONE_STATE if one else {})}},
        "array": {"groups": G, "cols": cols, **on(col_positions=N > 1 and N), "lanes": LANES, "macs": units * array_cols * LANES,
                  "rows_split": {"C": LANES * cg, "R": rg, "S": sg}, "block_W": W, **on(m_groups=K > 1 and K)},
        "schedule": {"n_pos": n_all, "n_mb": n_mb, "pairs_per_group": ppg, "n_pass": n_pass},
        "index_map": {
            "group": f"g = (c_g*{rg} + r_g)*{sg} + s_g, c_g < {cg}, r_g < {rg}, s_g < {sg}",
            "pair": (f"pass j of group g: (ct, rt, st) = unravel(j, ({c['nch']}, {R // rg}, {S // sg})), chunk = ct*{cg} + c_g, "
                     f"r = rt*{rg} + r_g, s = st*{sg} + s_g"),
            "lane": "lane i of a group computes input channel 16*chunk + i",
            "column": f"column c of output-channel group mb computes output channel mb*{cols} + c" if K == N == 1 else
                      f"column c of set k, in output-channel group mb, computes output channel mb*{K * cols} + k*{cols} + c, and drain k*{cols} + c adds it up"
                      if N == 1 else
                      f"column c = m*{N} + n of output-channel group mb computes output channel mb*{cols} + m, of every {N} pairs of positions pair n",
            **on(set=K > 1 and f"compute group u = g*{K} + k is group g of set k, k < {K}; afeed g feeds the {K} groups g*{K} ... with "
                               f"the same words"),
            "position": f"n = p*{Qh} + q; block b = n // {W}; output beat k = n // {OUTPUT_BEAT_POSITIONS}" if N == 1 else
                        f"t = p*{Qh} + q is the pair t // 2 = i*{N} + n of the pass; column m*{N} + n holds it at place "
                        f"i*2 + t % 2 of its sequence, in output beat (i*2 + t % 2) // {OUTPUT_BEAT_POSITIONS}"},
        "modules": modules, "fifos": fifos, "axi": axi,
        "host_buffers": [{"name": a["buffer"], "bundle": a["bundle"], "direction": "in" if a["direction"] == "read" else "out",
                          **({"bytes": strips * part, "strip_bytes": part, "strip_data_bytes": port[-1] * BEAT_BITS // 8} if part else
                             {"bytes": port[-1] * BEAT_BITS // 8})}
                         for a, port, part in zip(axi, ports, parts or [0] * len(ports))],
        "topology": {"instances": instances, "output_bundle": len(axi) - p_out,
                     **on(control_registers=knob(p, "link_registers") and CONTROL_REGISTERS)},
        "mapping": {"levels": levels(run, layer)},
        "predicted": {"cycles": round(strips * c["cycles"], 3), "time_ms": round(strips * c["time_ms"], 6), "clock_mhz": mhz,
                      "reached_mhz": round(cost.clock_of(p, chosen_for, fp), 1), "factorflow_latency": round(strips * c["n_main"], 3),
                      "fixed_cycles": round(strips * c["fixed_cycles"], 3), "resources": cost.resources(p, wl, bd),
                      "routing": {r: round(v, 4) for r, v in floorplan.routing_of(fp).items()},
                      "floorplan": {"assignment": {n: fp["regions"][n] for n, _ in instances}}},
        "point": {"key": key(p), "params": {k: v for k, v in p.items() if k not in KNOB_DEFAULTS or v != KNOB_DEFAULTS[k]}},
    }


def levels(p: dict, wl: dict) -> list:
    """The mapping FactorFlow returns for point p, in its record's form: per level the loops that iterate, outermost first."""
    split = split_of(p, wl)
    loops = {n: {d: f for d, f in split.get(n, {}).items() if f > 1}
             for n in ("DRAM", "ABuf", "Acc", "SACols", "SARows", "InRegister", "WRegister", "OutRegister", "Compute")}
    return [{"name": n, "factors": f, "order": list(f)} for n, f in loops.items()]
