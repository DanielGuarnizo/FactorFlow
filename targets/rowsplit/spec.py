"""The specification of a design (ff_arch.json, schema ff-arch/1; README.md lists its fields): every value the next step
needs, so that the generator decides nothing."""
from __future__ import annotations

from targets.rowsplit import cost, floorplan
from targets.rowsplit import flow as F_
from targets.rowsplit.hardware import (AFEED_PACK, CHAIN_ADDERS_PER_COL, CONTROL_REGISTERS, FIFO_DEPTH, KNOB_DEFAULTS, LANES,
                                       OUTPUT_BEAT_POSITIONS, afeed_k, afeed_variants, drain_acc_word, group_pairs, hw_channels,
                                       hw_layer, input_pixels, is_chain, is_flow, knob, lean_drain, link_words, slots, writer_step,
                                       group_modules, column_positions, columns, drains_of, output_words, row_gap,
                                       row_padding)
from targets.rowsplit.target import NAME, key, split_of

SCHEMA = "ff-arch/1"
BEAT_BITS = 512                # every memory port and every word of 16 floats
BAMBU_DEVICE = "xcu55c-2Lfsvh2892-VVD"
BAMBU = {"release": "2024.10", "device": BAMBU_DEVICE, "hls_clock_period_ns": "8.0",
         "flags": ("bambu conv.c --top-fname=top_level --generate-interface=INFER --compiler=I386_CLANG16 --clock-period=8.0 "
                   f"--device-name={BAMBU_DEVICE} -O3 --range-analysis-mode=skip --disable-function-proxy"),
         "grp_units": "--pipelining=__float -C=__float_mule8m23b_127nih={nmul},__float_adde8m23b_127nih={nadd}",
         "drain_units": "--pipelining=__float -C=__float_adde8m23b_127nih={adders}"}
# Bambu's caches in front of the memory ports
READ_CACHE = "line_count={count} line_size={line} bus_size=512 ways=1"
WRITER_CACHE = "line_count=4 line_size=4 bus_size=512 ways=1 write_policy=wt num_write_outstanding={outstanding}"


def write(p: dict, wl: dict, bd, chosen_for: dict) -> dict:
    """Point p for layer wl. The clock and the floorplan are those of the layer it was chosen for."""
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
    port_beats = -(-c["nch"] * height * width // masters)         # what a memory port of an activation feeder reads
    # what follows the last pass on every link and empties the pipelines
    add = knob(p, "unit_cycles")
    tail = 2 * F_.tail_words(n_pos, G, n_pass, add) if flow else W + 2

    # ---- the modules
    def on(**kw):                                        # a rewrite or a mode is stated only where it is used
        return {k: v for k, v in kw.items() if v}
    tables, of = afeed_variants(pairs)
    memory = knob(p, "afeed_memory")
    lines = 4 if memory == "unaligned" else 1            # requests a memory port of the feeder holds: it reads them in order
    afeed_name = [f"afeed{t}" if len(tables) > 1 else "afeed" for t in of]
    afeed = {"P": Ph, "Q": Qh, "R": R, "S": S, "H": height, "WD": width, "n_mb": n_mb, "masters": masters, "line": p["line"],
             "K": afeed_k(p, wl), "pack": AFEED_PACK, "tail_positions": tail, "chunks_per_group": c["nch"],
             **on(linear_positions=lin and n_all, zero_reset=flow and knob(p, "grp_zero_reset"), outputs=K > 1 and K),
             **({"lead_words": n_pos // AFEED_PACK, "pairs_per_iteration": 2, "buffer_copies": 1 if memory == "parity" else 2 * N} if flow else {}),
             **({"memory": memory, "line_count": lines} if memory != "unaligned" else {}),
             **on(loaders=knob(p, "port_loaders")),
             **({"pack": AFEED_PACK * N, "col_positions": N, "row_width": width} if N > 1 else {}), **on(row_gap=row_gap(p, wl))}
    loaders = [[f"aload{g}_{i}" for i in range(masters)] for g in range(G)] if knob(p, "port_loaders") else []
    grp = {"cols": cols, "lanes": LANES, "n_pos": n_pos, "n_pass": n_pass, "W": W, "blocks_per_pass": c["blocks"],
           "multipliers": array_cols * LANES, "adders": array_cols * LANES, "output_beat_bits": link, "output_beats_per_block": words,
           "leading_zero_blocks": 0 if flow else 1,
           **on(control=knob(p, "grp_ctrl") if knob(p, "grp_ctrl") != "nested" else None, reduce="chain" if chain else None,
                lut_adders=knob(p, "grp_lut_adders") * array_cols, coalesce=knob(p, "grp_coalesce"), fuse_write=knob(p, "grp_fuse_write"),
                zero_reset=knob(p, "grp_zero_reset"), hold_enable=flow and knob(p, "grp_zero_reset"),
                unit_cycles=add > 1 and add, col_positions=N > 1 and N),
           **({"leading_words": F_.lead(n_pos, G, add), "flush_pairs": F_.flush(n_pos, G, n_pass, add)} if flow else {})}
    out_bits, _, words_a_step = output_words(p, c["n_col"])
    body, lean = knob(p, "drain_body"), lean_drain(p)
    drain = {"inputs": 1 if chain else G, "adders": lean["bambu_adders"] if body == "lean" else c["drain_adders"], "W": link // 32,
             "accumulator_word": AFEED_PACK if flow else drain_acc_word(p), "input_beat_bits": link, "input_beats_per_block": words,
             "n_pos": n_pos, "passes_per_group": ppg, "n_mb": n_mb, "skip_beats": F_.lead(n_pos, G, add) if flow else words,
             "stream_last": p["stream_last"], "output_beats_per_group": out_beats, **on(output_bits=knob(p, "drains_per_word") > 1 and out_bits, partial=lin, unit_cycles=add > 1 and add),
             **({"body": "lean", "positions_per_iteration": lean["pp"], "late_store": False, "slice": lean["slice"]} if body == "lean" else {}),
             **({"body": "flow", "positions_per_iteration": AFEED_PACK, "flush_words": F_.drain_flush(n_pos, G, n_pass, add),
                 "zero_reset": bool(knob(p, "grp_zero_reset"))} if flow else {})}
    wfeeds = [f"wfeed{f}" for f in range(p_w)] if p_w > 1 else ["wfeed"]
    # each output port writes the columns of one merge, in column order
    p_out = knob(p, "p_out")
    joined, merges, writers = drains // p_out, *([f"{n}{k}" for k in range(p_out)] if p_out > 1 else [n] for n in ("merge", "writer"))
    beats, writer_cache = n_mb * words_a_step * out_beats, WRITER_CACHE.format(outstanding=knob(p, "write_outstanding"))
    modules = [
        {"kind": "afeed", "count": G,
         "instances": [{"name": f"afeed{g}", "group": g, "module": afeed_name[g], "chunks": slots(pairs[g]), "pairs": pairs[g]}
                       for g in range(G)],
         "variants": [{"module": afeed_name[of.index(t)], "local_pairs": table} for t, table in enumerate(tables)], "params": afeed},
        *([{"kind": "aload", "count": G * masters, "instances": [{"name": n, "group": g} for g, names in enumerate(loaders) for n in names],
            "params": {"beats": port_beats, "beats_per_iteration": writer_step(port_beats), "line": p["line"], "line_count": lines}}]
          if loaders else []),
        {"kind": "grp", "count": units,
         "instances": [{"name": f"grp{g}", "group": g, **({"module": "grpc" if g else "grp"} if chain else {})} for g in range(units)],
         **({"variants": [{"module": "grp", "chain_input": False, "adders": cols * LANES},
                          {"module": "grpc", "chain_input": True, "adders": cols * CHAIN_ADDERS_PER_COL}]} if chain else {}),
         "params": grp},
        {"kind": "wfeed", "count": p_w,
         "instances": [{"name": n, **({"groups": list(range(f * fed, (f + 1) * fed))} if p_w > 1 else {})} for f, n in enumerate(wfeeds)],
         "params": {"outputs": fed, "beats_per_pass": fed * cols, "n_pass": n_pass, "wline": p["wline"],
                    **({"line_count": 1} if knob(p, "wline_count") == 1 else {})}},
        *([{"kind": "wpace", "count": units, "instances": [{"name": f"wpace{g}", "group": g} for g in range(units)],
            "params": {"cols": cols, "words_per_pass": n_pos // 2, "n_pass": n_pass, "tail_words": F_.tail_words(n_pos, G, n_pass, add)}}]
          if flow else []),
        {"kind": "drain", "count": drains, "instances": [{"name": f"drain{c_}", "column": c_} for c_ in range(drains)], "params": drain},
        {"kind": "merge", "count": p_out, "instances": [{"name": n} for n in merges], "params": {"inputs": joined, "beats": beats,
                                                                                                     **on(drains_per_word=knob(p, "drains_per_word") > 1 and knob(p, "drains_per_word"))}},
        {"kind": "writer", "count": p_out, "instances": [{"name": n} for n in writers],
         "params": {"beats": beats, "beats_per_iteration": writer_step(beats), "cache": writer_cache}}]

    # ---- the links between them; the order of the instances numbers the memory ports
    feeders = [[f"afeed{g}", "v_" + afeed_name[g]] for g in range(G)]
    instances = ([[n, "v_aload"] for names in loaders for n in names] or feeders) + [[n, "v_wfeed"] for n in wfeeds] \
        + [[n, "v_writer"] for n in writers] + [[n, "v_merge"] for n in merges] + feeders * bool(loaders)
    fifos = []

    def fifo(a, b, bits):
        r0, r1 = (fp["regions"][x.split(".")[0]] for x in (a, b))
        passed = list(range(r0, r1 + 1) if r0 < r1 else range(r0, r1 - 1, -1))
        fifos.append({"from": a, "to": b, "width_bits": bits, "depth": FIFO_DEPTH,
                      **on(regions=knob(p, "link_registers") and r0 != r1 and passed)})
    for g in range(units):
        instances += [[f"wpace{g}", "v_wpace"]] * flow + [[f"grp{g}", "v_grpc" if chain and g else "v_grp"]]
        for i, name in enumerate(loaders[g // K] if loaders and g % K == 0 else ()):
            fifo(f"{name}.o", f"afeed{g // K}.d{i}", BEAT_BITS)
        fifo(f"afeed{g // K}.o{g % K if K > 1 else ''}", f"grp{g}.a", AFEED_PACK * N * BEAT_BITS)
        fifo(f"{wfeeds[g // fed]}.o{g % fed}", f"wpace{g}.w" if flow else f"grp{g}.w", BEAT_BITS)
        if flow:
            fifo(f"wpace{g}.o", f"grp{g}.w", BEAT_BITS)
        for col in range(cols if chain and g else 0):
            fifo(f"grp{g - 1}.o{col}", f"grp{g}.ci{col}", link)
    for col in range(drains):
        instances.append([f"drain{col}", "v_drain"])
        for i, g in enumerate([G - 1] if chain else range(col // array_cols, units, K)):
            fifo(f"grp{g}.o{col % array_cols}", f"drain{col}.s{i}", link)
        fifo(f"drain{col}.sout", f"{merges[col // joined]}.i{col % joined}", out_bits)
    for m, w in zip(merges, writers):
        fifo(f"{m}.o", f"{w}.i0", BEAT_BITS)

    # ---- the memory ports: the activation feeders', the weight feeders', the writers'; each has a buffer of its own
    def cache(line, count=4):
        return READ_CACHE.format(count=count, line=line) if line > 1 else None
    ports = [(*((loaders[g][i], "d", "gmem") if loaders else (f"afeed{g}", f"d{i}", f"gmem{i}")), "read", cache(p["line"], lines), port_beats)
             for g in range(G) for i in range(masters)]
    ports += [(n, "dw", "gmemw", "read", cache(p["wline"], knob(p, "wline_count")), n_pass * fed * cols) for n in wfeeds]
    ports += [(n, "dout", "gmemo", "write", writer_cache, beats) for n in writers]
    axi = [{"bundle": b, "instance": inst, "port": port, "bundle_name": name, "width_bits": BEAT_BITS, "direction": way,
            "cache": ca, "buffer": f"dram_{b}", "hbm_bank": b % bd.hbm_banks}
           for b, (inst, port, name, way, ca, _) in enumerate(ports)]
    return {
        "schema": SCHEMA, "family": NAME, "board": {"name": bd.name, "part": bd.part},
        "workload": {**{k: wl[k] for k in ("M", "C", "P", "Q", "R", "S")},
                     **{k: wl.get(k, 1) for k in ("N", "Pstride", "Qstride", "Rdilation", "Sdilation")}},
        "precision": p["precision"],
        "pe": {"kind": p["pe"], "splice": {"grp": 2, "drain": 1, **({"grpc": 2} if chain else {})} if p["pe"] == "vendor" else {}},
        "clock": {"kernel_mhz": mhz, "bambu": dict(BAMBU)},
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
                          "bytes": port[-1] * BEAT_BITS // 8} for a, port in zip(axi, ports)],
        "topology": {"instances": instances, "output_bundle": len(axi) - p_out,
                     **on(control_registers=knob(p, "link_registers") and CONTROL_REGISTERS)},
        "mapping": {"levels": levels(p, wl)},
        "predicted": {"cycles": round(c["cycles"], 3), "time_ms": round(c["time_ms"], 6), "clock_mhz": mhz,
                      "reached_mhz": round(cost.clock_of(p, chosen_for, fp), 1), "factorflow_latency": round(c["n_main"], 3),
                      "fixed_cycles": round(c["fixed_cycles"], 3), "resources": cost.resources(p, wl, bd),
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
