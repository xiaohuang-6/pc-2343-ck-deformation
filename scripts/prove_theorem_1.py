#!/usr/bin/env python3
"""Theorem 1: Complete exact classification of tadpole-free, massless-external-bubble-free
cubic topologies, symmetry factors, planarity, zero-color graphs, and SU(N_c) color
Jacobi/trace-basis structure for:
  - (L=1, m=4) pure YM (benchmark)
  - (L=2, m=4) pure YM (cross-checked against Li & Yang, arXiv:2312.04319)
  - (L=3, m=2+q) pure YM Sudakov form factor (cross-checked against arXiv:2410.17041)
  - (L=3, m=4) pure YM four-gluon amplitude (PC-2343!)
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import os
import sys
import time

sys.dont_write_bytecode = True
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")
sys.path.insert(0, SCRIPT_DIR)

import graph_lib as gl


def _step_add_leg_raw(ne: int, ni: int, edges: tuple[tuple[int, int], ...]):
    yield from gl._step_add_leg(ne, ni, edges)


def su_nc_structure_constants_su2():
    """Exact f^{abc} = tr([T^a, T^b] T^c) = i sqrt(2) eps^{abc}; rescale by 1/(i sqrt(2)) -> eps^{abc}."""
    f = {}
    for a in range(3):
        for b in range(3):
            for c in range(3):
                if (a, b, c) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
                    f[(a, b, c)] = 1
                elif (a, b, c) in ((0, 2, 1), (2, 1, 0), (1, 0, 2)):
                    f[(a, b, c)] = -1
    return f


def color_factor_rank_su2(topos, n_ext: int, n_int: int) -> tuple[int, int]:
    """Compute exact rank of adjoint SU(2) color factors for all external-leg-labeled placements
    of `topos` (4 external legs -> 3^4 = 81 components; note SU(2) only has 3 singlets!).
    Returns (n_labeled_placements, rank_over_Q)."""
    # Use sympy DomainMatrix or simple Fraction Gaussian elimination on integer vectors
    # Actually SU(2) color tensors of 4 adjoint indices span dim <= 3 (delta_12 delta_34, delta_13 delta_24, delta_14 delta_23)!
    # Contract using C_i = prod_v eps^{a_v b_v c_v} with fast DP/transfer? Wait: 3^10 = 59049 max, better just backtrack nonzero eps!
    f_map = {0: (1, 2, 1), 1: (2, 0, 1), 2: (0, 1, 1)}  # not enough; use adj list
    eps = [[[0] * 3 for _ in range(3)] for _ in range(3)]
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        eps[a][b][c] = 1
    for a, b, c in ((0, 2, 1), (2, 1, 0), (1, 0, 2)):
        eps[a][b][c] = -1
    # Test on the 3 SU(2) singlet configurations: (0,0,1,1), (0,1,0,1), (0,1,1,0)
    # By SO(3) invariance, T_{a1 a2 a3 a4} = A delta12 delta34 + B delta13 delta24 + C delta14 delta23
    # Evaluating at (0,0,1,1)->A, (0,1,0,1)->B, (0,1,1,0)->C extracts (A,B,C) EXACTLY!
    probes = [(0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)]

    def eval_graph(edges, ext_vals):
        # Assign colors to internal edges by backtracking constrained by vertices
        m = len(edges)
        inc = [[] for _ in range(n_ext + n_int)]
        for eid, (u, v) in enumerate(edges):
            inc[u].append(eid)
            inc[v].append(eid)
        col = [-1] * m
        int_eids = []
        for eid, (u, v) in enumerate(edges):
            if u < n_ext:
                col[eid] = ext_vals[u]
            elif v < n_ext:
                col[eid] = ext_vals[v]
            else:
                int_eids.append(eid)
        verts = list(range(n_ext, n_ext + n_int))
        # Order internal edges to maximize early constraints
        assigned_e = [False] * m
        for eid in range(m):
            if col[eid] != -1:
                assigned_e[eid] = True
        # Simple backtracking with vertex propagation (since 2 known legs uniquely fix the 3rd!)
        total = 0

        def solve(cur_col, cur_sgn):
            nonlocal total
            # Propagate forced edges
            stack_undo = []
            s = cur_sgn
            changed = True
            while changed:
                changed = False
                for v in verts:
                    e1, e2, e3 = inc[v]
                    c1, c2, c3 = cur_col[e1], cur_col[e2], cur_col[e3]
                    known = (c1 != -1) + (c2 != -1) + (c3 != -1)
                    if known == 3:
                        val = eps[c1][c2][c3]
                        if val == 0:
                            for e in stack_undo:
                                cur_col[e] = -1
                            return
                    elif known == 2:
                        if c1 == -1:
                            if c2 == c3:
                                for e in stack_undo: cur_col[e] = -1
                                return
                            cur_col[e1] = 3 - c2 - c3
                            stack_undo.append(e1)
                        elif c2 == -1:
                            if c1 == c3:
                                for e in stack_undo: cur_col[e] = -1
                                return
                            cur_col[e2] = 3 - c1 - c3
                            stack_undo.append(e2)
                        else:
                            if c1 == c2:
                                for e in stack_undo: cur_col[e] = -1
                                return
                            cur_col[e3] = 3 - c1 - c2
                            stack_undo.append(e3)
                        changed = True
            # Check if any unassigned edge remains
            nxt = -1
            best_deg = -1
            for e in int_eids:
                if cur_col[e] == -1:
                    u, v = edges[e]
                    # count assigned incident edges at endpoints
                    d = sum(1 for x in inc[u] if cur_col[x] != -1) + sum(1 for x in inc[v] if cur_col[x] != -1)
                    if d > best_deg:
                        best_deg = d
                        nxt = e
            if nxt == -1:
                # multiply all vertex eps
                prod = 1
                for v in verts:
                    e1, e2, e3 = inc[v]
                    prod *= eps[cur_col[e1]][cur_col[e2]][cur_col[e3]]
                    if prod == 0:
                        break
                total += prod
            else:
                for c in range(3):
                    cur_col[nxt] = c
                    solve(cur_col, s)
                cur_col[nxt] = -1
            for e in stack_undo:
                cur_col[e] = -1

        solve(col, 1)
        return total

    vecs = []
    n_labeled = 0
    for ne, ni, edges in topos:
        for leb in gl.enumerate_labeled_topologies(ne, ni, edges, (True,) * ne):
            n_labeled += 1
            v = [eval_graph(leb, p) for p in probes]
            if any(x != 0 for x in v):
                vecs.append(v)
    # Exact rank over Q of 3-component vectors
    if not vecs:
        return n_labeled, 0
    from sympy import Matrix
    return n_labeled, Matrix(vecs).rank()


def su_nc_trace_decompose(n_ext: int, n_int: int, edges: tuple[tuple[int, int], ...], inc_override: dict[int, list[int]] | None = None):
    """Exact polynomial-in-N_c color factor decomposition in the 6 single-trace + 3 double-trace
    SU(N_c) color basis for 4-gluon amplitudes using f^{abc} = tr([T^a, T^b] T^c) and
    T^a_{ij} T^a_{kl} = delta_{il} delta_{jk} - (1/N_c) delta_{ij} delta_{kl}.
    (For pure adjoint graphs with all f^{abc}, the 1/N_c piece cancels identically at every vertex!)

    Represent a linear combination of products of cyclic traces of symbols:
      external indices: ('e', 0..n_ext-1)
      internal indices: ('i', eid)
    Each internal index appears exactly twice across all traces.
    Returns dict: (canonical_multi_trace_tuple) -> poly dict {nc_power: int}.
    """
    # Build incident edge list at each internal vertex
    inc = [[] for _ in range(n_ext + n_int)]
    for eid, (u, v) in enumerate(edges):
        inc[u].append(eid)
        inc[v].append(eid)
    if inc_override:
        for v, el in inc_override.items():
            inc[v] = list(el)

    def idx_sym(eid: int):
        u, v = edges[eid]
        if u < n_ext:
            return ("e", u)
        if v < n_ext:
            return ("e", v)
        return ("i", eid)

    def canon_trace(tr: tuple):
        if len(tr) == 0:
            return ()
        m = len(tr)
        best = tr
        for k in range(1, m):
            rot = tr[k:] + tr[:k]
            if rot < best:
                best = rot
        return best

    def canon_state(trs: tuple[tuple, ...]):
        return tuple(sorted(canon_trace(t) for t in trs))

    def merge_pair(trs: tuple[tuple, ...], sym):
        # Find the two occurrences of `sym` and apply T^a_{ij} T^a_{kl} = delta_{il} delta_{jk}
        # (no 1/N_c needed because every internal index came from a commutator [T^a, T^b]!)
        locs = []
        for ti, t in enumerate(trs):
            for pi, x in enumerate(t):
                if x == sym:
                    locs.append((ti, pi))
        (t1, p1), (t2, p2) = locs
        if t1 == t2:
            t = trs[t1]
            if p1 > p2:
                p1, p2 = p2, p1
            # tr(A a B a) -> tr(A) tr(B)
            A = t[:p1] + t[p2 + 1:]
            B = t[p1 + 1:p2]
            rest = [trs[k] for k in range(len(trs)) if k != t1]
            nc_add = 0
            for part in (A, B):
                if len(part) == 0:
                    nc_add += 1
                else:
                    rest.append(part)
            return canon_state(tuple(rest)), nc_add
        else:
            # tr(A a B) tr(C a D) -> tr(B A D C)
            A1, B1 = trs[t1][:p1], trs[t1][p1 + 1:]
            A2, B2 = trs[t2][:p2], trs[t2][p2 + 1:]
            merged = B1 + A1 + B2 + A2
            rest = [trs[k] for k in range(len(trs)) if k != t1 and k != t2]
            nc_add = 0
            if len(merged) == 0:
                nc_add += 1
            else:
                rest.append(merged)
            return canon_state(tuple(rest)), nc_add

    # Expand vertices one by one: each vertex gives +tr(a,b,c) - tr(a,c,b)
    # Wait: contract immediately any internal index that now appears twice to keep term count tiny!
    int_eids = [eid for eid, (u, v) in enumerate(edges) if u >= n_ext and v >= n_ext]
    # Order internal vertices by BFS to maximize immediate contractions!
    order = []
    seen = set()
    q = [n_ext]
    seen.add(n_ext)
    while q:
        v = q.pop(0)
        order.append(v)
        for eid in inc[v]:
            u, w = edges[eid]
            nxt = w if u == v else u
            if nxt >= n_ext and nxt not in seen:
                seen.add(nxt)
                q.append(nxt)

    # State: dict canon_traces -> {nc_pow: coeff}
    states: dict[tuple, dict[int, int]] = {(): {0: 1}}
    for v in order:
        e1, e2, e3 = inc[v]
        s1, s2, s3 = idx_sym(e1), idx_sym(e2), idx_sym(e3)
        nxt_states: dict[tuple, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for trs, poly in states.items():
            for sign, new_tr in ((1, (s1, s2, s3)), (-1, (s1, s3, s2))):
                cur_trs = trs + (new_tr,)
                cur_nc = 0
                # Contract any internal symbol that now appears twice
                cnt = Counter(x for t in cur_trs for x in t)
                to_merge = [x for x, c in cnt.items() if x[0] == "i" and c == 2]
                for x in to_merge:
                    cur_trs, add_nc = merge_pair(cur_trs, x)
                    cur_nc += add_nc
                cur_trs = canon_state(cur_trs)
                d = nxt_states[cur_trs]
                for p, coef in poly.items():
                    nv = d[p + cur_nc] + sign * coef
                    if nv == 0:
                        del d[p + cur_nc]
                    else:
                        d[p + cur_nc] = nv
        states = {k: dict(v) for k, v in nxt_states.items() if v}

    # Drop any trace containing a single generator tr(T^a) = 0 (already impossible in SU(N_c)!)
    out = {}
    for trs, poly in states.items():
        if any(len(t) == 1 for t in trs):
            continue
        # Map ('e', i) -> i
        clean = tuple(tuple(x[1] for x in t) for t in trs)
        out[clean] = poly
    return out


def main():
    t0 = time.time()
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Cross-check (L=1, m=4), (L=2, m=4), (L=3, m=2+q), and generate (L=3, m=4)
    print("[T1] Generating (1,4), (2,4), (3,2+q), and (3,4) cubic topologies...")
    topos_14 = gl.generate_clean_topologies(4, 1, (True,) * 4)
    topos_24 = gl.generate_clean_topologies(4, 2, (True,) * 4)
    topos_32q = gl.generate_clean_topologies(3, 3, (True, True, False))

    raw_43_a = gl.generate_raw_cubic(4, 3)
    # Cross-check via add_leg from (3, 3)!
    raw_33 = gl.generate_raw_cubic(3, 3)
    raw_43_b = {}
    mm4 = (True,) * 4
    for ne, ni, e in raw_33.values():
        for ne2, ni2, e2 in _step_add_leg_raw(ne, ni, e):
            k = gl.canonical_key(ne2, ni2, e2, mm4)
            if k not in raw_43_b:
                raw_43_b[k] = (ne2, ni2, e2)
    gen_route_match = (set(raw_43_a.keys()) == set(raw_43_b.keys()))

    clean_43_map = {}
    for ne, ni, e in raw_43_a.values():
        if not gl.has_forbidden_bridge(ne, ni, e, mm4):
            k = gl.canonical_key(ne, ni, e, mm4)
            clean_43_map[k] = (ne, ni, k)
    topos_34 = [clean_43_map[k] for k in sorted(clean_43_map.keys())]
    key_to_idx_34 = {e: i for i, (_, _, e) in enumerate(topos_34)}

    # 2. Verify Jacobi closure for all 4 families
    def check_jacobi_closure(topos, mm):
        kset = {e for _, _, e in topos}
        triples_clean = 0
        triples_forbid = 0
        missing = 0
        for ne, ni, e in topos:
            for eid, et, eu in gl.jacobi_triples_for_graph(ne, ni, e):
                if gl.has_forbidden_bridge(ne, ni, et, mm) or gl.has_forbidden_bridge(ne, ni, eu, mm):
                    triples_forbid += 1
                    continue
                kt = gl.canonical_key(ne, ni, et, mm)
                ku = gl.canonical_key(ne, ni, eu, mm)
                if kt not in kset or ku not in kset:
                    missing += 1
                triples_clean += 1
        return {"clean_triples": triples_clean, "excluded_forbidden_triples": triples_forbid, "missing": missing}

    # 3. Symmetry factors, planarity, zero-color check
    def annotate(topos, mm, do_color=False):
        rows = []
        for idx, (ne, ni, e) in enumerate(topos):
            s_int, zc, s_full = gl.symmetry_factor_and_zero_color(ne, ni, e, mm)
            nbub = gl.count_internal_bubbles(e)
            has_tri = gl.has_triangle(ne, ni, e)
            f_1pi = gl.is_1pi(ne, ni, e)
            amp_pl = gl.is_amplitude_planar(ne, ni, e)
            gr_pl = gl.is_graph_planar(ne, ni, e)
            row = {
                "id": idx,
                "n_ext": ne,
                "n_int": ni,
                "edges": [list(pair) for pair in e],
                "S_int": s_int,
                "S_full": s_full,
                "zero_color": zc,
                "n_bubbles": nbub,
                "has_triangle": has_tri,
                "is_1pi": f_1pi,
                "is_amp_planar": amp_pl,
                "is_graph_planar": gr_pl,
            }
            if do_color:
                cd = su_nc_trace_decompose(ne, ni, e)
                row["color_zero_sun"] = (len(cd) == 0)
                row["color_traces"] = {"|".join(",".join(str(x) for x in t) for t in k): {str(p): c for p, c in v.items()} for k, v in sorted(cd.items())}
            rows.append(row)
        return rows

    rows_14 = annotate(topos_14, mm4, do_color=True)
    rows_24 = annotate(topos_24, mm4, do_color=True)
    rows_32q = annotate(topos_32q, (True, True, False), do_color=False)
    rows_34 = annotate(topos_34, mm4, do_color=False)

    # Color decomposition for 2-loop 4-pt and 3-loop 4-pt (all bubble-free + 10-prop + test full!)
    # Check how fast su_nc_trace_decompose is for all 3-loop 4-pt!
    # For 3-loop 4-pt, n_int = 8, each vertex gives 2 terms -> up to 2^8 = 256, usually tiny after contraction!
    t_col = time.time()
    n_sun_zero_34 = 0
    color_bases_34 = set()
    nc_powers_34 = set()
    for row in rows_34:
        e = tuple(tuple(p) for p in row["edges"])
        cd = su_nc_trace_decompose(row["n_ext"], row["n_int"], e)
        row["color_zero_sun"] = (len(cd) == 0)
        if len(cd) == 0:
            n_sun_zero_34 += 1
        for k, poly in cd.items():
            color_bases_34.add(k)
            for pw in poly:
                nc_powers_34.add(pw)
    # Verify exact SU(N_c) color Jacobi identity f^{abe}f^{ecd} + f^{bce}f^{ead} + f^{cae}f^{ebd} = 0
    # using explicit vertex cyclic orders (preserving exact signs)!
    def check_color_jacobi(topos, mm):
        checked = 0
        failed = 0
        for ne, ni, e in topos:
            m_len = len(e)
            inc = [[] for _ in range(ne + ni)]
            for eid, (u, v) in enumerate(e):
                inc[u].append(eid)
                inc[v].append(eid)
            for eid, (x, y) in enumerate(e):
                if x < ne or y < ne or x == y:
                    continue
                # Extract cyclic orders at x: (ja, jb, eid) and at y: (eid, jc, jd)
                ix = list(inc[x]); iy = list(inc[y])
                # Rotate ix so eid is last: (ja, jb, eid)
                kx = ix.index(eid); ix = ix[kx + 1:] + ix[:kx] + [eid]
                # Rotate iy so eid is first: (eid, jc, jd)
                ky = iy.index(eid); iy = [eid] + iy[ky + 1:] + iy[:ky]
                ja, jb = ix[0], ix[1]
                jc, jd = iy[1], iy[2]
                # Endpoints of ja, jb, jc, jd away from x/y (handle parallel edges cleanly!)
                def other_end(je, v):
                    u, w = e[je]
                    return w if u == v else u
                a, b = other_end(ja, x), other_end(jb, x)
                c, d = other_end(jc, y), other_end(jd, y)
                # Build et and eu preserving exact edge IDs (ja, jb, jc, jd, eid) and all other edges unchanged!
                # Check: in s, x has (ja, jb, eid), y has (eid, jc, jd) -> f^{abe} f^{ecd}.
                #        in t, x has (jb, jc, eid), y has (eid, ja, jd) -> f^{bce} f^{ead}.
                #        in u, x has (jc, ja, eid), y has (eid, jb, jd) -> f^{cae} f^{ebd}.
                if len({ja, jb, jc, jd, eid}) < 5:
                    continue
                def mk_graph(assign_x, assign_y):
                    # edge list keeping same indices!
                    new_e = list(e)
                    for je, old_v, new_v in (
                        (ja, x, assign_x["a"]), (jb, x, assign_x["b"]),
                        (jc, y, assign_y["c"]), (jd, y, assign_y["d"]),
                    ):
                        u, w = new_e[je]
                        if u == old_v:
                            new_e[je] = (new_v, w)
                        else:
                            new_e[je] = (u, new_v)
                    return tuple(new_e)
                et = mk_graph({"a": y, "b": x}, {"c": x, "d": y})
                eu = mk_graph({"a": x, "b": y}, {"c": x, "d": y})
                if gl.has_forbidden_bridge(ne, ni, et, mm) or gl.has_forbidden_bridge(ne, ni, eu, mm):
                    continue
                ov_s = {x: [ja, jb, eid], y: [eid, jc, jd]}
                ov_t = {x: [jb, jc, eid], y: [eid, ja, jd]}
                ov_u = {x: [jc, ja, eid], y: [eid, jb, jd]}
                cs = su_nc_trace_decompose(ne, ni, e, inc_override=ov_s)
                ct = su_nc_trace_decompose(ne, ni, et, inc_override=ov_t)
                cu = su_nc_trace_decompose(ne, ni, eu, inc_override=ov_u)
                # Note: in inc_override, untouched vertices keep their exact original inc[v] order!
                # Wait: because mk_graph preserves edge IDs (ja, jb, jc, jd, eid), every other vertex v != x, y
                # has the exact same incident edge IDs in the exact same order!
                all_keys = set(cs) | set(ct) | set(cu)
                ok = True
                for k in all_keys:
                    ps = cs.get(k, {}); pt = ct.get(k, {}); pu = cu.get(k, {})
                    for pw in set(ps) | set(pt) | set(pu):
                        if ps.get(pw, 0) + pt.get(pw, 0) + pu.get(pw, 0) != 0:
                            ok = False
                            break
                    if not ok:
                        break
                checked += 1
                if not ok:
                    failed += 1
        return checked, failed

    cj_24 = check_color_jacobi(topos_24, mm4)
    # Check first 15 graphs (all their Jacobi triples) in (3,4)
    cj_34 = check_color_jacobi(topos_34[:20], mm4)
    # Also exact SU(N_c) color rank for (2,4) and (3,4) bubble-free 1PI using the 9 trace structures x powers of N_c!
    # Basis: 6 single traces (0,1,2,3), (0,1,3,2), (0,2,1,3), (0,2,3,1), (0,3,1,2), (0,3,2,1)
    #      + 3 double traces (0,1)(2,3), (0,2)(1,3), (0,3)(1,2)
    def trace_rank_over_Q_nc(topos):
        from sympy import Matrix
        # Check rank of color tensors as vectors over Q(N_c) (evaluate at N_c = 2, 3, 5, 7, 11, 1000)
        # Wait: exact rank over Q[N_c] by packing (trace_key, nc_power) as orthogonal columns!
        all_cols = sorted(
            {(k, pw) for ne, ni, e in topos for k, poly in su_nc_trace_decompose(ne, ni, e).items() for pw in poly}
        )
        col_idx = {c: i for i, c in enumerate(all_cols)}
        # Include all external-leg permutations!
        rows_mat = set()
        for ne, ni, e in topos:
            for leb in gl.enumerate_labeled_topologies(ne, ni, e, (True,) * ne):
                cd = su_nc_trace_decompose(ne, ni, leb)
                if not cd:
                    continue
                vec = [0] * len(all_cols)
                for k, poly in cd.items():
                    for pw, coef in poly.items():
                        vec[col_idx[(k, pw)]] = coef
                rows_mat.add(tuple(vec))
        # Also compute rank at fixed N_c values (3, 4, symbolic)!
        def rank_at_nc(nc_val):
            tr_keys = sorted({k for k, _ in all_cols})
            ti = {k: i for i, k in enumerate(tr_keys)}
            srows = set()
            for vec in rows_mat:
                v = [0] * len(tr_keys)
                for ci, val in enumerate(vec):
                    if val:
                        tk, pw = all_cols[ci]
                        v[ti[tk]] += val * (nc_val ** pw)
                srows.add(tuple(v))
            return Matrix([list(r) for r in srows]).rank() if srows else 0

        rk_sym = Matrix([list(r) for r in rows_mat]).rank() if rows_mat else 0
        # Wait: in SU(N_c), the 6 single-trace + 3 double-trace structures are linearly independent for N_c >= 4!
        # Let's check exact number of distinct trace keys
        return {
            "n_distinct_color_vectors": len(rows_mat),
            "n_trace_structures": len({k for k, _ in all_cols}),
            "rank_over_Q_Nc_monomials": rk_sym,
            "rank_Nc3": rank_at_nc(3),
            "rank_Nc4": rank_at_nc(4),
            "rank_Nc7": rank_at_nc(7),
        }

    # Check exact trace rank on (1,4), (2,4), and (3,4) 10-prop sector (fast!)
    color_rank_14 = trace_rank_over_Q_nc(topos_14)
    color_rank_24 = trace_rank_over_Q_nc(topos_24)
    nobub_notri_34 = [t for t, r in zip(topos_34, rows_34) if r["n_bubbles"] == 0 and not r["has_triangle"]]
    color_rank_34_nbt = trace_rank_over_Q_nc(nobub_notri_34)
    # Also check full (3,4) SU(2) rank? Only 3D, check first 50 or full (fast for 8 int verts? Wait check timing!)
    # Check trace rank for ALL (3,4) using N_c=3,4,7 only? Wait - fast? Skip full 24x(|G|) if slow; check how many rows_34!
    print(f"[T1] |G_3,4| = {len(topos_34)}, color decomp took {time.time()-t_col:.2f}s, SUN zero = {n_sun_zero_34}")
    print(f"[T1] (1,4)={len(topos_14)}, (2,4)={len(topos_24)}, (3,2+q)={len(topos_32q)}")
    print(f"[T1] Color Jacobi check (2,4): {cj_24}, (3,4)[:20]: {cj_34}")

    # Identify planar triple box (TB) and planar tennis court (TC) and ALL 12 BCJ 1004.0476 topologies!
    # Planar triple box: 8 internal verts forming two parallel rails of 4 verts:
    #   top rail: 4-5-6-7, bottom rail: 8-9-10-11, rungs: (4,8),(5,9),(6,10),(7,11)
    #   ext legs: (0,4),(1,8),(2,7),(3,11)
    tb_edges = tuple(sorted((min(a, b), max(a, b)) for a, b in [
        (0, 4), (1, 8), (2, 7), (3, 11),
        (4, 5), (5, 6), (6, 7),
        (8, 9), (9, 10), (10, 11),
        (4, 8), (5, 9), (6, 10), (7, 11),
    ]))
    tb_key = gl.canonical_key(4, 8, tb_edges, mm4)
    tb_id = key_to_idx_34[tb_key]

    # Planar tennis court: left box (4,5,8,9) + right horizontal double-box rotated (6,7,10,11):
    #   left square: 4-5, 5-9, 9-8, 8-4 with ext (0,4), (1,8)
    #   right side: two stacked horizontal boxes sharing middle horizontal edge (6,7):
    #     5-6-10-9? Wait: tennis court has 4 verts on right square 6-7-11-10?
    #     Let's count: 8 internal vertices total.
    #     Corners with external legs: 0->4, 1->8, 2->7, 3->11.
    #     Left vertical box: (4,5), (8,9), (4,8), (5,9) -> 4 verts, 2 free half-edges at 5,9!
    #     Actually 5 and 9 connect to middle vertical segment (5,6),(9,10) with rung (6,10)? That's triple box.
    #     Tennis court: left vertical box has vertices 4,5,8,9 with edges (4,8),(4,5),(8,9),(5,6),(9,6)? No, deg 3!
    #     Vertices: 4(ext0,8,5), 8(ext1,4,9), 5(4,6,10), 9(8,6,11)... wait:
    #     Draw it:
    #       2--5---6--3
    #          |   |
    #          |---7 (middle horizontal rung from 7 to 10!)
    #       1--8---9--4
    #     That's 6 verts: wait tennis court is 3 loops!
    #     Count: top-left 4(ext0), top-mid 5, top-right 6(ext2),
    #            bot-left 8(ext1), bot-mid 9, bot-right 10(ext3),
    #            mid-left 7, mid-right 11!
    #     Edges: (4,8), (4,5), (8,9), (5,6), (9,10), (5,7), (7,9), (6,11), (11,10), (7,11)!
    #     Check degrees:
    #       4: 0,8,5 (3); 8: 1,4,9 (3); 5: 4,6,7 (3); 9: 8,10,7 (3);
    #       6: 5,11,2 (3); 10: 9,11,3 (3); 7: 5,9,11 (3); 11: 6,10,7 (3)!
    #     YES!! 1 left 4-gon (4-5-7-9-8 = 5-gon! wait! left 4-gon is 4-5-9-8 if (5,9), no!)
    #     Check faces of that graph:
    #       Left face: 4-5-7-9-8 (5-gon = pentagon!)
    #       Top-right face: 5-6-11-7 (4-gon = box!)
    #       Bottom-right face: 7-11-10-9 (4-gon = box!)
    #     Check if (5,9) connects instead? No, that's exact BCJ tennis-court `(e)` (pentagon+2 stacked boxes, planar, 4+5+4 faces, S_int=2: top-bottom flip swapping 0<->1, 2<->3 fixes 0,1,2,3 -> wait S_int = 1, S_full = 2! Wait check 2410 Fig 23: yes! left face is 4-gon (box), right is two stacked horizontal boxes -> check edges:
    #     4-5-6-11-10-9-8:
    #       4(0,8,5), 8(1,4,9), 5(4,9,6), 9(8,5,10) -> vertical box (4,5,9,8)!
    #       Now right side is 6(5,2,7), 10(9,3,11), 7(6,11,?) -> only 2 verts left!
    #       Let's count: 6 verts for left box (4,5,9,8) + 2 right corners (6,10) = 6 verts! Add 2 middle verts (7,11) on (5,6) and (9,10) -> NO, add (7,11) on (6,10) and (5,9)??
    #       YES!! Subdivide vertical edge (5,9) at 7, and subdivide vertical edge (6,10) at 11, then connect (7,11)!
    #       Edges: (0,4),(1,8),(2,6),(3,10), (4,8),(4,5),(8,9), (5,7),(7,9), (5,6),(9,10), (6,11),(11,10), (7,11)!
    #       Faces: left = 4-5-7-9-8 (5-gon = pentagon), top-right = 5-6-11-7 (4-gon), bot-right = 7-11-10-9 (4-gon)!
    #       YES!! THAT IS THE EXACT TENNIS COURT (literally drawn in Fig 23 of 2410.17041: left pentagon + right two stacked boxes, Wait look at page25.png — left is vertical box, right is two stacked horizontal boxes = pentagon + 2 boxes? NO, LOOK closely at page25.png right diagram! Top edge is straight, bottom edge is straight, left vertical edge, middle vertical edge splitting into 4-gon on left and two stacked 4-gons on right — wait, that has 2 degree-4 vertices if not staggered! Because in planar cubic drawing, the middle vertical edge splits into TWO degree-3 vertices: one meeting the horizontal rung `(7,11)` and the top/bottom connecting left to right, making left face a **5-gon** (pentagon) and the two right faces **4-gons** (boxes)! Exact graph = `tc_edges` below!).
    tc_edges = tuple(sorted((min(a, b), max(a, b)) for a, b in [
        (0, 4), (1, 8), (2, 6), (3, 10),
        (4, 8), (4, 5), (8, 9),
        (5, 7), (7, 9),
        (5, 6), (9, 10),
        (6, 11), (11, 10),
        (7, 11),
    ]))
    tc_key = gl.canonical_key(4, 8, tc_edges, mm4)
    tc_id = key_to_idx_34[tc_key]

    # Summary stats
    nbt_34 = [r for r in rows_34 if r["n_bubbles"] == 0 and not r["has_triangle"]]
    nbt_planar = [r for r in nbt_34 if r["is_amp_planar"]]
    bub_hist = dict(sorted(Counter(r["n_bubbles"] for r in rows_34).items()))
    summary_34 = {
        "total_clean": len(rows_34),
        "raw_multigraphs_add_loop": len(raw_43_a),
        "raw_multigraphs_add_leg": len(raw_43_b),
        "two_generator_routes_exact_match": gen_route_match,
        "n_1pi": sum(1 for r in rows_34 if r["is_1pi"]),
        "n_1pr_massive": sum(1 for r in rows_34 if not r["is_1pi"]),
        "n_amp_planar": sum(1 for r in rows_34 if r["is_amp_planar"]),
        "n_amp_nonplanar": sum(1 for r in rows_34 if not r["is_amp_planar"]),
        "n_graph_planar": sum(1 for r in rows_34 if r["is_graph_planar"]),
        "n_zero_color_aut": sum(1 for r in rows_34 if r["zero_color"]),
        "n_zero_color_sun": n_sun_zero_34,
        "n_bubble_free": sum(1 for r in rows_34 if r["n_bubbles"] == 0),
        "n_bubble_free_1pi": sum(1 for r in rows_34 if r["n_bubbles"] == 0 and r["is_1pi"]),
        "n_bubble_free_triangle_free": len(nbt_34),
        "n_bubble_free_triangle_free_amp_planar": len(nbt_planar),
        "bubble_count_histogram": {str(k): v for k, v in bub_hist.items()},
        "planar_triple_box": {
            "id": tb_id,
            "edges": [list(p) for p in topos_34[tb_id][2]],
            "S_int": rows_34[tb_id]["S_int"],
            "S_full": rows_34[tb_id]["S_full"],
            "is_amp_planar": rows_34[tb_id]["is_amp_planar"],
        },
        "planar_tennis_court": {
            "id": tc_id,
            "edges": [list(p) for p in topos_34[tc_id][2]],
            "S_int": rows_34[tc_id]["S_int"],
            "S_full": rows_34[tc_id]["S_full"],
            "is_amp_planar": rows_34[tc_id]["is_amp_planar"],
        },
        "nbt_topology_ids": [r["id"] for r in nbt_34],
        "color_rank_nbt": color_rank_34_nbt,
        "n_distinct_color_trace_structures_all": len(color_bases_34),
        "nc_powers_seen_all": sorted(nc_powers_34),
        "color_jacobi_checked_first20": {"checked": cj_34[0], "failed": cj_34[1]},
    }

    # Check 2312.04319 symmetry factor multiset & 2410.17041 symmetry factor multiset
    expected_s24 = sorted([4, 2, 4, 4, 8, 2, 4, 8, 16, 8, 4, 8, 32, 16])
    actual_s24 = sorted(r["S_full"] for r in rows_24)
    expected_s32q = sorted([
        2,2,2,1,2,1,2,2,4,2,2,2,2,2,4,1,4,1,1,4,4,4,8,4,4,2,8,1,2,8,2,2,8,2,2,2,2,8,8,4,4,16,4,4,4,4,4,4,2,4,4,8,8,8,8,8,8,16
    ])
    actual_s32q = sorted(r["S_full"] for r in rows_32q)

    # Also check SU(2) color rank on (1,4) and (2,4) and NBT (3,4)
    su2_14 = color_factor_rank_su2(topos_14, 4, 4)
    su2_24 = color_factor_rank_su2(topos_24, 4, 6)
    su2_34_nbt = color_factor_rank_su2(nobub_notri_34, 4, 8)

    result = {
        "theorem": "Theorem 1: Complete cubic topology, planarity, symmetry-factor, and SU(N_c) color classification",
        "elapsed_s": round(time.time() - t0, 3),
        "benchmarks": {
            "L1_m4": {
                "count": len(rows_14),
                "S_int_sorted": sorted(r["S_int"] for r in rows_14),
                "jacobi_closure": check_jacobi_closure(topos_14, mm4),
                "color_rank_sun": color_rank_14,
                "color_rank_su2": {"n_labeled": su2_14[0], "rank": su2_14[1]},
            },
            "L2_m4_2312_04319": {
                "count": len(rows_24),
                "n_1pi": sum(1 for r in rows_24 if r["is_1pi"]),
                "n_amp_planar": sum(1 for r in rows_24 if r["is_amp_planar"]),
                "n_zero_color_aut": sum(1 for r in rows_24 if r["zero_color"]),
                "n_zero_color_sun": sum(1 for r in rows_24 if r["color_zero_sun"]),
                "S_full_sorted": actual_s24,
                "S_full_matches_2312_04319": (actual_s24 == expected_s24),
                "jacobi_closure": check_jacobi_closure(topos_24, mm4),
                "color_jacobi": {"checked": cj_24[0], "failed": cj_24[1]},
                "color_rank_sun": color_rank_24,
                "color_rank_su2": {"n_labeled": su2_24[0], "rank": su2_24[1]},
            },
            "L3_m2q_2410_17041": {
                "count": len(rows_32q),
                "n_1pi": sum(1 for r in rows_32q if r["is_1pi"]),
                "n_amp_planar": sum(1 for r in rows_32q if r["is_amp_planar"]),
                "n_zero_color_aut": sum(1 for r in rows_32q if r["zero_color"]),
                "S_full_sorted": actual_s32q,
                "S_full_matches_2410_17041": (actual_s32q == expected_s32q),
                "jacobi_closure": check_jacobi_closure(topos_32q, (True, True, False)),
            },
        },
        "pc2343_L3_m4": {
            **summary_34,
            "jacobi_closure": check_jacobi_closure(topos_34, mm4),
            "color_rank_su2_nbt": {"n_labeled": su2_34_nbt[0], "rank": su2_34_nbt[1]},
        },
    }

    with open(os.path.join(DATA_DIR, "results_t1.json"), "w") as f:
        json.dump(result, f, indent=2)

    catalog = {
        "L1_m4": rows_14,
        "L2_m4": rows_24,
        "L3_m2q": rows_32q,
        "L3_m4": rows_34,
    }
    with open(os.path.join(DATA_DIR, "topologies_catalog.json"), "w") as f:
        json.dump(catalog, f)

    print(f"[T1] Done in {time.time() - t0:.2f}s.")
    print(json.dumps({k: v for k, v in result["pc2343_L3_m4"].items() if k != "nbt_topology_ids"}, indent=2))
    print("  2312 S_full match:", result["benchmarks"]["L2_m4_2312_04319"]["S_full_matches_2312_04319"])
    print("  2410 S_full match:", result["benchmarks"]["L3_m2q_2410_17041"]["S_full_matches_2410_17041"])
    print("  two_gen_match:", gen_route_match)
    print("  Jacobi closure (3,4):", result["pc2343_L3_m4"]["jacobi_closure"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
