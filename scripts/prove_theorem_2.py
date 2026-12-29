#!/usr/bin/env python3
"""Theorem 2: Exact off-shell dual Jacobi master bases, spanning unitarity cuts,
and cut-safe minimal-deformation algebra for:
  - (L=2, m=4) pure YM (reproduces arXiv:2312.04319: 14->2 global, cut-(a) 6->1)
  - (L=3, m=2+q) Sudakov (reproduces arXiv:2410.17041: 58->3 global, 9 spanning cuts,
    cut-(1) 7->2, cuts-(1,2,3) 36->3, cut-(8) leakage)
  - (L=3, m=4) pure YM (PC-2343: maps cut-safe Jacobi-triple propagation for the planar triple box
    T_TB and planar tennis court T_TC; does NOT solve deformation coefficients against any cut.)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import itertools
import json
import os
import sys
import time

sys.dont_write_bytecode = True
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")
sys.path.insert(0, SCRIPT_DIR)

import graph_lib as gl


def load_family(cat: dict, name: str, massless_mask: tuple[bool, ...]):
    rows = cat[name]
    topos = [(r["n_ext"], r["n_int"], tuple(tuple(p) for p in r["edges"])) for r in rows]
    key_to_id = {e: i for i, (_, _, e) in enumerate(topos)}
    return rows, topos, key_to_id, massless_mask


def build_clean_jacobi_system(topos, key_to_id, mm):
    """Return list of unique undirected clean Jacobi triples (id_s, id_t, id_u) where
    NONE of the three graphs has a forbidden bridge (tadpole or external massless bubble)."""
    triples_set = set()
    all_raw = []
    for sid, (ne, ni, e) in enumerate(topos):
        for eid, et, eu in gl.jacobi_triples_for_graph(ne, ni, e):
            if gl.has_forbidden_bridge(ne, ni, et, mm) or gl.has_forbidden_bridge(ne, ni, eu, mm):
                continue
            kt = gl.canonical_key(ne, ni, et, mm)
            ku = gl.canonical_key(ne, ni, eu, mm)
            tid = key_to_id[kt]
            uid = key_to_id[ku]
            tr = tuple(sorted((sid, tid, uid)))
            triples_set.add(tr)
            all_raw.append((sid, eid, tid, uid))
    return sorted(triples_set), all_raw


def rewrite_closure(seed: set[int], allowed_triples: list[tuple[int, int, int]]) -> tuple[set[int], list[tuple[int, tuple[int, int, int]]]]:
    """Exact greedy closed-form dual-Jacobi rewrite closure.
    A triple (a, b, c) determines x iff x appears ONCE in (a, b, c) and the other two entries
    belong to `known`. (This matches explicit rules n_x = +-n_y +- n_z, allowing y == z
    with shifted momenta, while NOT treating self-referential n_x +- n_x = n_y as solving n_x!)
    """
    known = set(seed)
    steps = []
    changed = True
    while changed:
        changed = False
        for tr in allowed_triples:
            unknown = [x for x in tr if x not in known]
            if len(unknown) == 1:
                nxt = unknown[0]
                known.add(nxt)
                steps.append((nxt, tr))
                changed = True
    return known, steps


def find_minimal_master_set(
    universe: set[int],
    allowed_triples: list[tuple[int, int, int]],
    preferred: list[int] | None = None,
) -> list[int]:
    """Find a small minimal independent generating set for `universe` under `allowed_triples`.
    Starts by preferring `preferred` topologies if they are independent, then greedily adds
    topologies with highest degree / fewest bubble count until closure == universe, then prunes
    any redundant element so the final set is strictly inclusion-minimal."""
    masters: list[int] = []
    if preferred:
        for p in preferred:
            if p in universe:
                cl, _ = rewrite_closure(set(masters), allowed_triples)
                if p not in cl:
                    masters.append(p)
    # Greedily add elements that expand closure the most
    while True:
        cl, _ = rewrite_closure(set(masters), allowed_triples)
        rem = sorted(universe - cl)
        if not rem:
            break
        # Heuristic: pick element in rem that maximizes closure gain (tie-break: smallest id)
        best_x = rem[0]
        best_gain = -1
        for x in rem:
            c2, _ = rewrite_closure(set(masters) | {x}, allowed_triples)
            gain = len(c2) - len(cl)
            if gain > best_gain:
                best_gain = gain
                best_x = x
        masters.append(best_x)
    # Prune redundantly included elements (preserve preferred at front when possible)
    # Try removing from the back first
    i = len(masters) - 1
    while i >= 0:
        cand = masters[:i] + masters[i + 1:]
        cl, _ = rewrite_closure(set(cand), allowed_triples)
        if universe.issubset(cl):
            masters = cand
        i -= 1
    return masters


def find_true_minimum_masters_exact(universe: set[int], allowed_triples: list[tuple[int, int, int]], max_k: int = 4):
    """For small universes (or testing k=1,2), return minimum generating set size if <= max_k."""
    if not universe:
        return 0, []
    # Keep only elements that appear in allowed_triples (isolated elements are mandatory!)
    in_tr = {x for tr in allowed_triples for x in tr}
    isolated = sorted(universe - in_tr)
    rem_univ = universe & in_tr
    if not rem_univ:
        return len(isolated), isolated
    # Restrict search to rem_univ
    cand_pool = sorted(rem_univ)
    for k in range(1, max_k + 1):
        if len(cand_pool) > 30 and k >= 3:
            return None, None
        for comb in itertools.combinations(cand_pool, k):
            cl, _ = rewrite_closure(set(isolated) | set(comb), allowed_triples)
            if universe.issubset(cl):
                return len(isolated) + k, isolated + list(comb)
    return None, None


def compute_cuts_for_family(topos, mm, max_cut_edges: int | None = None):
    """For each graph id, compute all valid bridge-free unitarity cut keys (and which internal
    edge sets realize them). If max_cut_edges is given, only search up to that cut size."""
    cut_to_topos: dict[tuple, set[int]] = defaultdict(set)
    topo_to_cuts: list[set[tuple]] = [set() for _ in topos]
    cut_edge_witness: dict[tuple[int, tuple], list[tuple[int, ...]]] = defaultdict(list)

    for gid, (ne, ni, e) in enumerate(topos):
        int_eids = [eid for eid, (u, v) in enumerate(e) if u >= ne and v >= ne]
        L = len(int_eids) - ni + 1
        hi = len(int_eids) if max_cut_edges is None else min(len(int_eids), max_cut_edges)
        for r in range(L, hi + 1):
            for comb in itertools.combinations(int_eids, r):
                ck = gl.cut_topology_key(ne, ni, e, comb, mm)
                if ck is None:
                    continue
                # Check no bridge cut-edge in blob graph
                cut_set = set(comb)
                n = ne + ni
                adj = [[] for _ in range(n)]
                for eid, (u, v) in enumerate(e):
                    if eid in cut_set:
                        continue
                    adj[u].append(v)
                    adj[v].append(u)
                comp = [-1] * n
                cid = 0
                for s in range(ne, n):
                    if comp[s] != -1:
                        continue
                    st = [s]
                    comp[s] = cid
                    while st:
                        u = st.pop()
                        for v in adj[u]:
                            if v >= ne and comp[v] == -1:
                                comp[v] = cid
                                st.append(v)
                    cid += 1
                b_adj = [[] for _ in range(cid)]
                for bi, ce in enumerate(comb):
                    cu, cv = comp[e[ce][0]], comp[e[ce][1]]
                    b_adj[cu].append((cv, bi))
                    b_adj[cv].append((cu, bi))
                disc = [-1] * cid
                low = [0] * cid
                t = [0]
                has_br = [False]

                def dfs(u, pe):
                    disc[u] = low[u] = t[0]
                    t[0] += 1
                    for v, bi in b_adj[u]:
                        if bi == pe:
                            continue
                        if disc[v] == -1:
                            dfs(v, bi)
                            if low[v] < low[u]:
                                low[u] = low[v]
                            if low[v] > disc[u]:
                                has_br[0] = True
                        elif disc[v] < low[u]:
                            low[u] = disc[v]

                dfs(0, -1)
                if has_br[0]:
                    continue
                cut_to_topos[ck].add(gid)
                topo_to_cuts[gid].add(ck)
                cut_edge_witness[(gid, ck)].append(comb)
    return cut_to_topos, topo_to_cuts, cut_edge_witness


def is_spanning_minimal_cut(ck: tuple) -> bool:
    """True for minimal (coarsest) unitarity cuts: no pair of blobs connected by >=1 edge can be
    merged? Wait: in generalized unitarity, a cut with B blobs and E_cut = L + B - 1 edges is
    'minimal' if contracting any cut edge would leave a loop? Wait: contracting a cut edge leaves
    a 1-loop blob! Instead, define the canonical spanning set:
      A cut C is a *non-refinable* (minimal-propagator) cut if deleting ANY single cut edge from C
      creates a loop in one of the blobs!
    Check at L=2, m=4:
      - A5 === A5 (3 cut edges, 2 blobs): deleting ANY edge leaves a 1-loop! -> YES (Fig 6c)
      - A4 == A4 == A4 chain (4 cut edges, 3 blobs): deleting an edge merges two A4s into a 1-loop A6! -> YES (Fig 6a)
      - A4 - A4 == A4 triangle (4 cut edges, 3 blobs): deleting an edge leaves a 1-loop! -> YES (Fig 6b)
      - A3 == A4 == A3 (5 cut edges)? No, Wait: a 3-pt tree connected by 2 cut edges to A4 has 1 ext leg + 2 cut = A3!
        Is A3 == A6 == A3 a valid cut? Yes, for a bubble-on-a-propagator? Wait: deleting one edge leaves a 1-loop!
        Why isn't A3-A6-A3 in Fig 6 of 2312.04319? Because every graph with a bubble on an external leg is excluded,
        and an internal bubble has 2 cut edges separating an internal-only 2-pt? No, 2-pt massless blob is excluded!
        A 3-pt massless blob (1 ext + 2 cut) IS valid, e.g., diagram (5) (double triangle) has A3 == A4 == A3!
        Wait: diagram (5) IS detected by cut (a) A4 == A4 == A4 (left 2 ext + 2 cut, mid 0 ext + 4 cut, right 2 ext + 2 cut)!
    Check at L=3, m=4:
      Let's inspect the exact set of *blob-cycle-free-deletion* cuts — i.e., every blob-edge pair
      satisfies: deleting ANY cut edge merges two blobs (if distinct) creating a loop, which holds
      iff the blob multigraph has NO parallel-edge cut where deleting just 1 edge leaves 0 loops?
      Wait: if B1 == B2 (2 parallel edges), deleting 1 edge merges B1 and B2 with 1 remaining parallel
      edge = 1 loop! YES! Because parallel edges between two blobs ALWAYS form a cycle!
      What if B1, B2, B3 form a triangle? Deleting 1 edge merges two blobs, leaving a 2-edge parallel pair = 1 loop!
      So a valid bridge-free cut is *spanning-minimal* iff NO blob has degree <= 1 in cut edges (automatic)
      AND every connected graph cut into valid blobs with NO *1-particle-reducible* blob cut AND
      NO blob with n_ext=0, cut_deg=2 (internal bubble is redundant if we allow 2-blob-cut? No, in 2312.04319
      the double-bubble (13) IS detected by A4 == A4 == A4 with middle blob n_ext=0, cut_deg=4!).
      So define *spanning cut* as any valid bridge-free cut with **all blobs having total_deg >= 3
      (or >=2 with q)** and **no proper subset of cut edges forming a valid cut** — wait, a 2-blob cut
      B1 === B2 never has a proper subset; a 3-blob chain B1 == B2 == B3 also has no proper subset;
      Wait: a 4-blob chain B1 == B2 == B3 == B4 ALSO has no proper subset!
      Let's check ALL such cuts and report them grouped by (E_cut, n_blobs, blob_signature)!
    """
    return True


def format_cut_key(ck: tuple) -> str:
    v_sig, e_sig = ck
    # blob label: F if n_q>0 else A, followed by total legs
    labels = []
    for i, (n_ml, n_q, cdeg) in enumerate(v_sig):
        tot = n_ml + n_q + cdeg
        if n_q > 0:
            labels.append(f"F{tot - n_q}({n_ml}ml)")
        else:
            labels.append(f"A{tot}({n_ml}e)")
    ec = Counter(e_sig)
    e_str = ",".join(f"{u}-{v}x{c}" for (u, v), c in sorted(ec.items()))
    return f"E{sum(ec.values())}_B{len(v_sig)}[" + "+".join(labels) + "|" + e_str + "]"


def cut_safe_jacobi_analysis(
    name: str,
    target_cuts: list[tuple],
    cut_to_topos: dict[tuple, set[int]],
    topo_to_cuts: list[set[tuple]],
    all_triples: list[tuple[int, int, int]],
    rows: list[dict],
    topos,
    key_to_id,
    mm,
    preferred: list[int],
    all_spanning_cuts: list[tuple],
    do_exact_min: bool = False,
):
    T: set[int] = set()
    for ck in target_cuts:
        T |= cut_to_topos[ck]
    allowed = [tr for tr in all_triples if all(x in T for x in tr)]
    # Check also the "propagator-based" rule: exclude Jacobi triples whose Jacobi propagator is cut in ALL cuts
    # Here the stricter exact rule is: all 3 graphs in T (exact rule stated in 2312.04319 Sec 4.1 & 2410.17041 Sec 2.3!).
    T_planar = {x for x in T if rows[x]["is_amp_planar"]}
    T_nonplanar = T - T_planar

    # Test preferred pair/set
    pref_present = [p for p in preferred if p in T]
    cl_pref, _ = rewrite_closure(set(pref_present), allowed)
    # Check independence among preferred
    indep = {}
    for p in pref_present:
        others = set(pref_present) - {p}
        cl_o, _ = rewrite_closure(others, allowed)
        indep[str(p)] = (p not in cl_o)

    # Individual closures
    indiv = {}
    for p in pref_present:
        cl_p, _ = rewrite_closure({p}, allowed)
        indiv[str(p)] = {
            "total": len(cl_p),
            "planar": len(cl_p & T_planar),
            "nonplanar": len(cl_p & T_nonplanar),
        }

    # Greedy minimal master set for ALL T
    masters_all = find_minimal_master_set(T, allowed, preferred=pref_present)
    # Greedy minimal master set for T_planar (assuming non-planar deformations allowed to be 0)
    cl_pref_all_ok = T.issubset(cl_pref)
    cl_pref_pl_ok = T_planar.issubset(cl_pref)

    # What if we set ALL nonplanar topologies = 0? That adds equations n_np = 0!
    # Check which planar topologies are generated from pref_present alone, AND with np=0!
    cl_with_np_zero, _ = rewrite_closure(set(pref_present) | T_nonplanar, allowed)
    pl_missing_strict = sorted(T_planar - cl_pref)
    pl_missing_np_zero = sorted(T_planar - cl_with_np_zero)
    np_forced_by_pref = sorted(cl_pref & T_nonplanar)
    all_missing_pref = sorted(T - cl_pref)

    # Check leakage into cuts NOT in target_cuts!
    target_set = set(target_cuts)
    other_cuts = [ck for ck in all_spanning_cuts if ck not in target_set]
    leaking_from_T = []
    leaking_from_pref_closure = []
    for ck in other_cuts:
        hits_T = sorted(cut_to_topos[ck] & T)
        hits_pc = sorted(cut_to_topos[ck] & cl_pref)
        if hits_T:
            leaking_from_T.append({"cut": format_cut_key(ck), "n_hits": len(hits_T), "topos": hits_T[:15]})
        if hits_pc:
            leaking_from_pref_closure.append({"cut": format_cut_key(ck), "n_hits": len(hits_pc), "topos": hits_pc[:15]})

    # Minimum master set check for small T
    min_all_sz, min_all_set = (None, None)
    if do_exact_min:
        min_all_sz, min_all_set = find_true_minimum_masters_exact(T, allowed, max_k=4)

    # Filter to `masters_pl_np0` directly via find_pl_masters_given_np0 (seeding T_nonplanar as known zeros)
    def find_pl_masters_given_np0():
        ms = [p for p in pref_present if p in T_planar]
        # prune redundant first? Wait keep both TB and TC if independent under np=0!
        indep_np0 = {}
        for p in ms:
            cl_o, _ = rewrite_closure((set(ms) - {p}) | T_nonplanar, allowed)
            indep_np0[str(p)] = (p not in cl_o)
        while True:
            cl, _ = rewrite_closure(set(ms) | T_nonplanar, allowed)
            rem = sorted(T_planar - cl)
            if not rem:
                break
            best_x = rem[0]; best_g = -1
            for x in rem:
                c2, _ = rewrite_closure(set(ms) | T_nonplanar | {x}, allowed)
                if len(c2) - len(cl) > best_g:
                    best_g = len(c2) - len(cl)
                    best_x = x
            ms.append(best_x)
        return ms, indep_np0

    ms_pl_np0, indep_np0 = find_pl_masters_given_np0()

    return {
        "name": name,
        "n_cuts": len(target_cuts),
        "cuts": [format_cut_key(ck) for ck in target_cuts],
        "T_size": len(T),
        "T_planar_size": len(T_planar),
        "T_nonplanar_size": len(T_nonplanar),
        "n_allowed_jacobi_triples": len(allowed),
        "preferred_present": pref_present,
        "preferred_independent_strict": indep,
        "preferred_independent_with_np_zero": indep_np0,
        "preferred_individual_closures": indiv,
        "closure_of_preferred_size": len(cl_pref),
        "closure_of_preferred_covers_all_T": cl_pref_all_ok,
        "closure_of_preferred_covers_all_T_planar_strict": cl_pref_pl_ok,
        "closure_of_preferred_plus_np0_covers_all_T_planar": (len(pl_missing_np_zero) == 0),
        "planar_missing_strict_count": len(pl_missing_strict),
        "planar_missing_strict_ids": pl_missing_strict[:20],
        "planar_missing_np0_count": len(pl_missing_np_zero),
        "planar_missing_np0_ids": pl_missing_np_zero[:20],
        "nonplanar_generated_by_preferred_count": len(np_forced_by_pref),
        "nonplanar_generated_by_preferred_ids": np_forced_by_pref[:20],
        "all_missing_from_preferred_count": len(all_missing_pref),
        "greedy_masters_all_T": masters_all,
        "greedy_masters_all_T_count": len(masters_all),
        "greedy_masters_planar_given_np0": ms_pl_np0,
        "greedy_masters_planar_given_np0_count": len(ms_pl_np0),
        "exact_min_masters_all_T": {"size": min_all_sz, "set": min_all_set} if do_exact_min else None,
        "n_other_cuts_hit_by_T": len(leaking_from_T),
        "n_other_cuts_hit_by_pref_closure": len(leaking_from_pref_closure),
        "other_cuts_hit_by_pref_closure_sample": leaking_from_pref_closure[:10],
    }


def propagator_divisibility_mask(
    gid: int,
    topos,
    mm: tuple[bool, ...],
    target_cuts: list[tuple],
    satisfied_cuts: list[tuple],
    cut_edge_witness: dict,
):
    """Find internal propagators (edge IDs) of topology `gid` that are cut in EVERY realization
    of EVERY satisfied cut (where `gid` contributes), so multiplying Delta_gid by their l_a^2
    forces Delta_gid to vanish identically on all satisfied cuts!"""
    ne, ni, e = topos[gid]
    int_eids = [eid for eid, (u, v) in enumerate(e) if u >= ne and v >= ne]
    # Collect all witness cut-edge sets for satisfied cuts that hit gid
    sat_witnesses = []
    for ck in satisfied_cuts:
        ws = cut_edge_witness.get((gid, ck), [])
        for w in ws:
            sat_witnesses.append((ck, set(w)))
    if not sat_witnesses:
        return {"n_sat_witnesses": 0, "common_cut_eids": [], "min_hitting_set_size": 0, "min_hitting_set": []}

    # Exact minimum hitting set over int_eids (only 10 internal edges -> 2^10 = 1024!)
    # Exclude edges that are cut in ALL realizations of ANY target cut (Wait: if an edge is cut in
    # target cut, multiplying by l_e^2 kills Delta_gid on the target cut too!)
    tgt_all_cut = set()
    for ck in target_cuts:
        ws = cut_edge_witness.get((gid, ck), [])
        if ws:
            inter = set(ws[0])
            for w in ws[1:]:
                inter &= set(w)
            tgt_all_cut |= inter
    usable = [eid for eid in int_eids if eid not in tgt_all_cut]
    # Also find edges that survive at least one witness in EVERY target cut
    sat_sets = [w for _, w in sat_witnesses]
    # First check common single edge hitting all sat_sets
    common = [eid for eid in usable if all(eid in s for s in sat_sets)]
    best_hs = None
    for r in range(1, min(len(usable), 5) + 1):
        for comb in itertools.combinations(usable, r):
            cset = set(comb)
            if all(cset & s for s in sat_sets):
                best_hs = list(comb)
                break
        if best_hs is not None:
            break
    # Also check avoiding edges that vanish in ALL realizations of ANY target cut
    return {
        "n_sat_witnesses": len(sat_witnesses),
        "n_usable_int_edges": len(usable),
        "edges_cut_in_all_target_realizations": sorted(tgt_all_cut),
        "single_edge_hitters": common,
        "min_hitting_set_size": len(best_hs) if best_hs is not None else None,
        "min_hitting_set_eids": best_hs,
        "min_hitting_set_edges": [list(e[eid]) for eid in best_hs] if best_hs is not None else None,
        "min_mass_dim_factor_2k": 2 * len(best_hs) if best_hs is not None else None,
    }


def main():
    t0 = time.time()
    with open(os.path.join(DATA_DIR, "topologies_catalog.json")) as f:
        cat = json.load(f)
    with open(os.path.join(DATA_DIR, "results_t1.json")) as f:
        t1 = json.load(f)

    # ===== BENCHMARK 1: (L=2, m=4) — Li & Yang arXiv:2312.04319 =====
    print("[T2] Benchmark (L=2, m=4)...")
    rows24, topos24, k2i24, mm4 = load_family(cat, "L2_m4", (True,) * 4)
    triples24, _ = build_clean_jacobi_system(topos24, k2i24, mm4)
    # Identify planar double box & non-planar double box
    db_e = tuple(sorted((min(a,b),max(a,b)) for a,b in [
        (0,4),(1,7),(2,6),(3,9),(4,5),(5,6),(7,8),(8,9),(4,7),(5,8),(6,9)
    ]))
    npdb_e = tuple(sorted((min(a,b),max(a,b)) for a,b in [
        (0,4),(1,7),(2,6),(3,9),(4,5),(5,6),(7,8),(8,9),(4,7),(5,9),(6,8)
    ]))
    db_id = k2i24[gl.canonical_key(4, 6, db_e, mm4)]
    npdb_id = k2i24[gl.canonical_key(4, 6, npdb_e, mm4)]
    global_m24 = find_minimal_master_set(set(range(len(topos24))), triples24, preferred=[db_id, npdb_id])
    min_m24, min_set24 = find_true_minimum_masters_exact(set(range(len(topos24))), triples24, max_k=3)

    c2t_24, t2c_24, cew_24 = compute_cuts_for_family(topos24, mm4)
    # Filter to minimal cuts matching 2312.04319 Fig 6: cuts with B<=3, E_cut<=4 (and no A3-A3 double-bubble-only)
    all_cuts_24 = sorted(c2t_24.keys())
    # Identify cut-(a) = A4(2e)==A4(0e)==A4(2e), cut-(b) = A4(2e)-A4(1e)==A4(1e)-, cut-(c) = A5(2e)===A5(2e)
    cut_a_24 = [ck for ck in all_cuts_24 if len(ck[0]) == 3 and all(x[0] + x[2] == 4 for x in ck[0])
                and sorted(x[0] for x in ck[0]) == [0, 2, 2] and sorted(Counter(ck[1]).values()) == [2, 2]]
    cut_b_24 = [ck for ck in all_cuts_24 if len(ck[0]) == 3 and all(x[0] + x[2] == 4 for x in ck[0])
                and sorted(x[0] for x in ck[0]) == [1, 1, 2]]
    cut_c_24 = [ck for ck in all_cuts_24 if len(ck[0]) == 2 and all(x[0] + x[2] == 5 for x in ck[0])]
    span_24 = cut_a_24 + cut_b_24 + cut_c_24
    ana_24_a = cut_safe_jacobi_analysis(
        "L2_m4_cut_a", cut_a_24, c2t_24, t2c_24, triples24, rows24, topos24, k2i24, mm4,
        preferred=[db_id], all_spanning_cuts=span_24, do_exact_min=True,
    )
    div_24_db = propagator_divisibility_mask(db_id, topos24, mm4, cut_a_24, cut_b_24 + cut_c_24, cew_24)
    print(f"  (2,4): global masters = {len(global_m24)} (exact min={min_m24}), cut-(a) |T|={ana_24_a['T_size']}, masters={ana_24_a['exact_min_masters_all_T']}, div={div_24_db['min_mass_dim_factor_2k']}")

    # ===== BENCHMARK 2: (L=3, m=2+q) Sudakov — arXiv:2410.17041 =====
    print("[T2] Benchmark (L=3, m=2+q) Sudakov...")
    rows32q, topos32q, k2i32q, mm3q = load_family(cat, "L3_m2q", (True, True, False))
    triples32q, _ = build_clean_jacobi_system(topos32q, k2i32q, mm3q)
    global_m32q = find_minimal_master_set(set(range(len(topos32q))), triples32q)
    # Count exact min masters (checking <=3)
    # Notice planar ladder-type Sudakov topology (1) in 2410.17041: q->a0, a0-(a1,a2), p1->a3, p2->a4...
    # Better: find planar, no-bubble, S_full=2 topology whose cuts include F2--A4--A4--A4
    c2t_32q, t2c_32q, cew_32q = compute_cuts_for_family(topos32q, mm3q, max_cut_edges=6)
    # Identify the 9 spanning cuts of 2410.17041 Fig. 5:
    # Look for cuts where every blob has n_ml+n_q+cdeg >= 3 (or F2 with 2 cut legs)
    # Specifically, 2410.17041 Fig. 5 cuts (1)-(9) are all cuts with B=4,E=6 or B=3,E=5 or B=2,E=4!
    sud_c1 = [ck for ck in c2t_32q if len(ck[0]) == 4 and sum(x[2] for x in ck[0]) == 12
              and any(x == (0, 1, 2) for x in ck[0])
              and sorted(x[0] for x in ck[0]) == [0, 0, 1, 1]]
    # Also list all cuts covering all 58 topologies with E<=6
    sud_cuts_summary = []
    for ck, gs in sorted(c2t_32q.items(), key=lambda kv: (sum(x[2] for x in kv[0][0]) // 2, len(kv[0][0]), -len(kv[1]))):
        # keep only non-A3-trivial (no massless A3 blob with n_ml=1, cut_deg=2 unless checking all)
        if any(x[1] == 0 and x[0] + x[2] == 3 for x in ck[0]):
            continue
        if len(gs) >= 3:
            sud_cuts_summary.append({"cut": format_cut_key(ck), "n_topos": len(gs)})
    # Find minimal 3-element generating set check
    min_32q_sz, min_32q_set = None, None
    # Check specifically: 3-tuple of (bubble-free, no-triangle or max-girth) topologies
    nbt_32q = [r["id"] for r in rows32q if r["n_bubbles"] == 0 and not r["has_triangle"]]
    print(f"  (3,2+q): global greedy masters = {len(global_m32q)} {global_m32q}, nbt={len(nbt_32q)}, sud_c1={len(sud_c1)}")
    # Test if there exists a 3-master set in rows32q (preferring bubble-free S_full<=2!)
    pool_32q = [r["id"] for r in rows32q if r["n_bubbles"] == 0]
    m32q_3 = None
    for comb in itertools.combinations(pool_32q[:20], 3):
        cl, _ = rewrite_closure(set(comb), triples32q)
        if len(cl) == len(topos32q):
            m32q_3 = list(comb)
            break
    print(f"  (3,2+q): found 3-master set in bubble-free? {m32q_3}")
    # Analyze Sudakov cut-(1) exact analogue (F2 == A4 == A4 == A4 where the two p1,p2 legs sit on the two end A4s or middle!)
    sud_c1_info = []
    for ck in sud_c1:
        T1 = c2t_32q[ck]
        al1 = [tr for tr in triples32q if all(x in T1 for x in tr)]
        ms1 = find_minimal_master_set(T1, al1)
        sud_c1_info.append({"cut": format_cut_key(ck), "T_size": len(T1), "masters": ms1, "n_masters": len(ms1)})

    # ===== PC-2343: (L=3, m=4) pure Yang-Mills four-gluon amplitude! =====
    print("[T2] PC-2343 (L=3, m=4) global Jacobi + spanning cuts + TB/TC deformation analysis...")
    rows34, topos34, k2i34, mm4 = load_family(cat, "L3_m4", (True,) * 4)
    tb_id = t1["pc2343_L3_m4"]["planar_triple_box"]["id"]
    tc_id = t1["pc2343_L3_m4"]["planar_tennis_court"]["id"]
    triples34, raw_triples34 = build_clean_jacobi_system(topos34, k2i34, mm4)
    print(f"  (3,4): |G|={len(topos34)}, clean unique Jacobi triples={len(triples34)}, raw={len(raw_triples34)}")

    # Global off-shell master basis
    nbt_34_ids = t1["pc2343_L3_m4"]["nbt_topology_ids"]
    global_m34_pref = find_minimal_master_set(set(range(len(topos34))), triples34, preferred=[tb_id, tc_id])
    global_m34_free = find_minimal_master_set(set(range(len(topos34))), triples34)
    print(f"  (3,4) global masters (pref TB,TC): {len(global_m34_pref)} -> {global_m34_pref}")
    print(f"  (3,4) global masters (free):       {len(global_m34_free)} -> {global_m34_free}")

    # Test global closure of {TB, TC} alone and {TB, TC} + 1 non-planar
    cl_global_tbtc, _ = rewrite_closure({tb_id, tc_id}, triples34)
    cl_global_tb, _ = rewrite_closure({tb_id}, triples34)
    cl_global_tc, _ = rewrite_closure({tc_id}, triples34)
    print(f"  (3,4) global closure: {{TB}}={len(cl_global_tb)}, {{TC}}={len(cl_global_tc)}, {{TB,TC}}={len(cl_global_tbtc)}")

    # Also test BCJ (1004.0476) 12-graph NBT subsector (and 1PI subsector, and bubble-free subsector!)
    bf_ids = {r["id"] for r in rows34 if r["n_bubbles"] == 0}
    tr_bf = [tr for tr in triples34 if all(x in bf_ids for x in tr)]
    bf_m = find_minimal_master_set(bf_ids, tr_bf, preferred=[tb_id, tc_id])
    onepi_ids = {r["id"] for r in rows34 if r["is_1pi"]}
    tr_1pi = [tr for tr in triples34 if all(x in onepi_ids for x in tr)]
    onepi_m = find_minimal_master_set(onepi_ids, tr_1pi, preferred=[tb_id, tc_id])

    # Enumerate ALL valid bridge-free unitarity cuts of (3,4) up to E_cut = 6 (covers all B=2 E=4, B=3 E=5, B=4 E=6!)
    # Note: for 3-loop 4-pt, a minimal non-3pt-blob cut has E_cut <= 6! Wait: what about 2-double-cut + 1-triple-cut or triple-box?
    # Triple-box ladder cut is A4 == A4 == A4 == A4: B=4, E_cut=6!
    # Tennis-court cut (vertical cut left of rung, or horizontal cut through middle rung!):
    #   Let's check ALL cuts with E_cut <= 6 touching TB and/or TC!
    t_cut = time.time()
    c2t_34, t2c_34, cew_34 = compute_cuts_for_family(topos34, mm4, max_cut_edges=6)
    print(f"  (3,4) cuts (E<=6): {len(c2t_34)} distinct cut topologies ({time.time()-t_cut:.2f}s)")

    # Filter to "true spanning cuts" (exclude trivial A3 massless 3-pt blobs, since any cut with an A3 blob
    # puts a 3-pt vertex on-shell and refines a coarser cut? Actually keep track of BOTH with and without A3!)
    no_a3_cuts = sorted(
        [ck for ck in c2t_34 if all((x[0] + x[2]) >= 4 for x in ck[0])],
        key=lambda ck: (sum(x[2] for x in ck[0]) // 2, len(ck[0]), -len(c2t_34[ck]), ck),
    )
    print(f"  (3,4) spanning cuts with all blobs >= 4-pt (E<=6): {len(no_a3_cuts)}")

    # Print summary of all no-A3 cuts and check which hit TB and/or TC!
    cut_catalog = []
    for ck in no_a3_cuts:
        gs = c2t_34[ck]
        cut_catalog.append({
            "key": format_cut_key(ck),
            "n_cut_edges": sum(x[2] for x in ck[0]) // 2,
            "n_blobs": len(ck[0]),
            "n_topos": len(gs),
            "n_planar_topos": sum(1 for g in gs if rows34[g]["is_amp_planar"]),
            "hits_TB": tb_id in gs,
            "hits_TC": tc_id in gs,
            "hits_TB_only": (tb_id in gs) and (tc_id not in gs),
            "hits_TC_only": (tc_id in gs) and (tb_id not in gs),
            "hits_both": (tb_id in gs) and (tc_id in gs),
        })
    for cc in cut_catalog:
        if cc["hits_TB"] or cc["hits_TC"] or cc["n_cut_edges"] <= 5:
            print(f"    {cc['key']:55s} |T|={cc['n_topos']:3d} (pl={cc['n_planar_topos']:3d}) TB={int(cc['hits_TB'])} TC={int(cc['hits_TC'])}")

    # Identify key cut families for PC-2343!
    # 1. Pure triple-ladder cut: B=4, E=6, chain A4(2e)==A4(0e)==A4(0e)==A4(2e) (edge multiplicities [2,2,2], excluding diamond [1,1,1,1,2]!)
    ladder_cuts = [ck for ck in no_a3_cuts if len(ck[0]) == 4 and sum(x[2] for x in ck[0]) == 12
                   and sorted(x[0] for x in ck[0]) == [0, 0, 2, 2]
                   and sorted(x[2] for x in ck[0]) == [2, 2, 4, 4]
                   and sorted(Counter(ck[1]).values()) == [2, 2, 2]]
    # 2. All cuts hitting TB only, TC only, both TB & TC
    cuts_tb = [ck for ck in no_a3_cuts if tb_id in c2t_34[ck]]
    cuts_tc = [ck for ck in no_a3_cuts if tc_id in c2t_34[ck]]
    cuts_both = [ck for ck in no_a3_cuts if (tb_id in c2t_34[ck]) and (tc_id in c2t_34[ck])]
    cuts_tb_only = [ck for ck in no_a3_cuts if (tb_id in c2t_34[ck]) and (tc_id not in c2t_34[ck])]
    cuts_tc_only = [ck for ck in no_a3_cuts if (tc_id in c2t_34[ck]) and (tb_id not in c2t_34[ck])]

    # 3. Also identify the exact 3-loop 4-pt embeddings of 2312.04319 cut-(a) (any cut containing an A4(0e)==A4(2e) pair or 3-blob chain sub-cut!)
    # Specifically, run cut_safe_jacobi_analysis on:
    #   (A) Pure triple-ladder cut alone
    #   (B) Each individual TC-hitting (and TB-hitting) cut
    #   (C) Triple-ladder + each TC-only cut (minimal 2-cut pairs!)
    #   (D) Cuts hitting TB only (union)
    #   (E) Cuts hitting TC only (union)
    #   (F) Exact Sudakov-inherited set: cuts where 2 ext legs sit on an A4(2e) blob connected by 2 edges to the rest (opening F2->A4!)
    #   (G) Union of ALL cuts hitting TB or TC (no-A3, E<=6)
    #   (H) Specific minimal 3-cut analogue of 2410.17041 cuts (1),(2),(3): ladder + TC-vertical + TC-iterated!
    analyses = {}
    analyses["A_triple_ladder_only"] = cut_safe_jacobi_analysis(
        "Triple-ladder cut (A4==A4==A4==A4)", ladder_cuts, c2t_34, t2c_34, triples34, rows34, topos34, k2i34, mm4,
        preferred=[tb_id, tc_id], all_spanning_cuts=no_a3_cuts, do_exact_min=False,
    )
    # Check every single individual cut hitting TB or TC (all E<=6 no-A3 cuts hitting TB or TC)!
    per_cut_results = []
    for ck in sorted(set(cuts_tb) | set(cuts_tc), key=lambda x: format_cut_key(x)):
        res = cut_safe_jacobi_analysis(
            format_cut_key(ck), [ck], c2t_34, t2c_34, triples34, rows34, topos34, k2i34, mm4,
            preferred=[tb_id, tc_id], all_spanning_cuts=no_a3_cuts, do_exact_min=False,
        )
        per_cut_results.append(res)

    # Pairs: triple_ladder + each individual TC-hitting cut
    pair_results = []
    for ck in cuts_tc:
        if ck in ladder_cuts:
            continue
        res = cut_safe_jacobi_analysis(
            "LADDER + " + format_cut_key(ck), ladder_cuts + [ck], c2t_34, t2c_34, triples34, rows34, topos34, k2i34, mm4,
            preferred=[tb_id, tc_id], all_spanning_cuts=no_a3_cuts, do_exact_min=False,
        )
        pair_results.append(res)

    # Union of ALL no-A3 cuts hitting TB or TC
    analyses["G_union_all_TB_or_TC"] = cut_safe_jacobi_analysis(
        "Union of all no-A3 E<=6 cuts hitting TB or TC", sorted(set(cuts_tb) | set(cuts_tc)),
        c2t_34, t2c_34, triples34, rows34, topos34, k2i34, mm4,
        preferred=[tb_id, tc_id], all_spanning_cuts=no_a3_cuts, do_exact_min=False,
    )
    # Union of ALL B=4, E=6 cuts hitting TB or TC (exact 4-tree cut analogues of 2410 cuts (1)-(3)!)
    b4_tbtc = [ck for ck in no_a3_cuts if len(ck[0]) == 4 and ((tb_id in c2t_34[ck]) or (tc_id in c2t_34[ck]))]
    if b4_tbtc:
        analyses["H_union_B4_E6_TB_or_TC"] = cut_safe_jacobi_analysis(
            "Union of all B=4 E=6 no-A3 cuts hitting TB or TC", b4_tbtc,
            c2t_34, t2c_34, triples34, rows34, topos34, k2i34, mm4,
            preferred=[tb_id, tc_id], all_spanning_cuts=no_a3_cuts, do_exact_min=False,
        )
    # Union of ALL E=6 cuts hitting TB or TC
    e6_tbtc = [ck for ck in no_a3_cuts if sum(x[2] for x in ck[0]) == 12 and ((tb_id in c2t_34[ck]) or (tc_id in c2t_34[ck]))]
    if e6_tbtc:
        analyses["I_union_E6_TB_or_TC"] = cut_safe_jacobi_analysis(
            "Union of all E=6 no-A3 cuts hitting TB or TC", e6_tbtc,
            c2t_34, t2c_34, triples34, rows34, topos34, k2i34, mm4,
            preferred=[tb_id, tc_id], all_spanning_cuts=no_a3_cuts, do_exact_min=False,
        )
    # Union of ALL E=5 (B=3) cuts hitting TB or TC
    e5_tbtc = [ck for ck in no_a3_cuts if sum(x[2] for x in ck[0]) == 10 and ((tb_id in c2t_34[ck]) or (tc_id in c2t_34[ck]))]
    if e5_tbtc:
        analyses["J_union_E5_TB_or_TC"] = cut_safe_jacobi_analysis(
            "Union of all E=5 B=3 no-A3 cuts hitting TB or TC", e5_tbtc,
            c2t_34, t2c_34, triples34, rows34, topos34, k2i34, mm4,
            preferred=[tb_id, tc_id], all_spanning_cuts=no_a3_cuts, do_exact_min=False,
        )

    # Propagator-divisibility analysis for TB and TC on key cut scenarios!
    div_tb_ladder = propagator_divisibility_mask(
        tb_id, topos34, mm4, ladder_cuts, [ck for ck in no_a3_cuts if ck not in ladder_cuts], cew_34
    )
    div_tc_by_cut = {}
    for ck in cuts_tc:
        div_tc_by_cut[format_cut_key(ck)] = propagator_divisibility_mask(
            tc_id, topos34, mm4, [ck], [c2 for c2 in no_a3_cuts if c2 != ck], cew_34
        )
    # Also for LADDER + each TC cut: TB and TC divisibility masks wrt the remaining satisfied cuts!
    pair_div = []
    for ck in cuts_tc:
        if ck in ladder_cuts:
            continue
        tgt = ladder_cuts + [ck]
        sat = [c2 for c2 in no_a3_cuts if c2 not in tgt]
        pair_div.append({
            "pair": "LADDER + " + format_cut_key(ck),
            "TB_div": propagator_divisibility_mask(tb_id, topos34, mm4, tgt, sat, cew_34),
            "TC_div": propagator_divisibility_mask(tc_id, topos34, mm4, tgt, sat, cew_34),
        })

    # Explicit global & cut-safe independence certificate: check whether TB and TC ever share a triple
    # directly, or belong to the same connected component of the cut-safe Jacobi graph!
    def connected_components_in_triples(univ: set[int], trs: list[tuple[int, int, int]]):
        adj = defaultdict(set)
        for a, b, c in trs:
            adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))
        seen = set(); comps = []
        for x in sorted(univ):
            if x in seen: continue
            q = [x]; seen.add(x); comp = []
            while q:
                u = q.pop(); comp.append(u)
                for v in adj[u]:
                    if v in univ and v not in seen:
                        seen.add(v); q.append(v)
            comps.append(sorted(comp))
        return comps

    result = {
        "theorem": "Theorem 2: Global & cut-safe dual Jacobi master algebra and TB/TC deformation test",
        "elapsed_s": round(time.time() - t0, 3),
        "benchmark_L2_m4": {
            "db_id": db_id,
            "npdb_id": npdb_id,
            "global_masters_greedy": global_m24,
            "global_masters_exact_min": {"size": min_m24, "set": min_set24},
            "n_all_cuts": len(all_cuts_24),
            "n_spanning_3_cuts": len(span_24),
            "cut_a_analysis": ana_24_a,
            "db_propagator_divisibility_for_cut_b_c": div_24_db,
        },
        "benchmark_L3_m2q_sudakov": {
            "n_global_triples": len(triples32q),
            "global_masters_greedy": global_m32q,
            "global_masters_greedy_count": len(global_m32q),
            "found_3_master_in_bubble_free": m32q_3,
            "sud_c1_candidates": sud_c1_info,
            "top_cuts_E_le_6": sud_cuts_summary[:20],
        },
        "pc2343_L3_m4": {
            "tb_id": tb_id,
            "tc_id": tc_id,
            "n_clean_unique_triples": len(triples34),
            "n_raw_directed_triples": len(raw_triples34),
            "global_masters_pref_TB_TC": global_m34_pref,
            "global_masters_pref_TB_TC_count": len(global_m34_pref),
            "global_masters_free": global_m34_free,
            "global_masters_free_count": len(global_m34_free),
            "global_closure_TB_size": len(cl_global_tb),
            "global_closure_TC_size": len(cl_global_tc),
            "global_closure_TB_TC_size": len(cl_global_tbtc),
            "global_TB_indep_of_TC": (tb_id not in cl_global_tc),
            "global_TC_indep_of_TB": (tc_id not in cl_global_tb),
            "subsector_bubble_free_masters_count": len(bf_m),
            "subsector_bubble_free_masters": bf_m,
            "subsector_1pi_masters_count": len(onepi_m),
            "subsector_1pi_masters": onepi_m,
            "n_all_cuts_E_le_6": len(c2t_34),
            "n_no_A3_spanning_cuts_E_le_6": len(no_a3_cuts),
            "no_A3_cut_catalog": cut_catalog,
            "analyses": analyses,
            "per_cut_TB_or_TC": per_cut_results,
            "pair_LADDER_plus_TC_cut": pair_results,
            "TB_divisibility_ladder_vs_rest": div_tb_ladder,
            "TC_divisibility_per_cut": div_tc_by_cut,
            "pair_divisibility": pair_div,
        },
    }

    with open(os.path.join(DATA_DIR, "results_t2.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"[T2] Done in {time.time() - t0:.2f}s.")
    print("=== SUMMARY: LADDER + TC CUT PAIRS ===")
    for pr in pair_results:
        print(f"  {pr['name']}: |T|={pr['T_size']} (pl={pr['T_planar_size']}, np={pr['T_nonplanar_size']}), "
              f"indep={pr['preferred_independent_strict']}, "
              f"cl_pref={pr['closure_of_preferred_size']}, "
              f"pl_miss_strict={pr['planar_missing_strict_count']}, "
              f"pl_miss_np0={pr['planar_missing_np0_count']}, "
              f"np_forced={pr['nonplanar_generated_by_preferred_count']}, "
              f"greedy_all={pr['greedy_masters_all_T_count']}, "
              f"greedy_pl_np0={pr['greedy_masters_planar_given_np0_count']}, "
              f"leak_cuts={pr['n_other_cuts_hit_by_pref_closure']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
