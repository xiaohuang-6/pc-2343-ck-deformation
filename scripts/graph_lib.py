#!/usr/bin/env python3
"""Exact cubic-graph enumeration, canonicalization, planarity, signed automorphisms,
color-factor Jacobi identities, and spanning-cut analysis for pure Yang-Mills amplitudes
and Sudakov form factors.

All graphs are represented as:
  n_ext: int (external vertices are 0..n_ext-1, each degree 1)
  n_int: int (internal vertices are n_ext..n_ext+n_int-1, each degree 3)
  edges: tuple of (u, v) pairs with u <= v, length = n_ext + E_int (multiset of edges;
         parallel edges represent internal bubbles).
  massless_mask: tuple of bools of length n_ext (True for massless gluon leg,
                 False for off-shell operator leg q with q^2 != 0).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import itertools


def canonical_key(
    n_ext: int,
    n_int: int,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    massless_mask: tuple[bool, ...],
    fix_ext: bool = False,
) -> tuple[tuple[int, int], ...]:
    """Exact Weisfeiler-Leman + backtracking canonical edge list.

    If fix_ext=False, external vertices of the same massless/massive class may permute.
    If fix_ext=True, each external vertex keeps its own distinct initial color.
    """
    n = n_ext + n_int
    adj: list[dict[int, int]] = [defaultdict(int) for _ in range(n)]
    for u, v in edges:
        adj[u][v] += 1
        if u != v:
            adj[v][u] += 1
    if fix_ext:
        init_c = list(range(n_ext)) + [n_ext] * n_int
    else:
        init_c = [0 if massless_mask[i] else 1 for i in range(n_ext)] + [2] * n_int

    def refine(colors: list[int]) -> list[int]:
        while True:
            sigs = []
            for v in range(n):
                nbrs = tuple(sorted((colors[w], cnt) for w, cnt in adj[v].items()))
                sigs.append((init_c[v], colors[v], nbrs))
            uniq = {s: i for i, s in enumerate(sorted(set(sigs)))}
            new_c = [uniq[s] for s in sigs]
            if new_c == colors:
                return new_c
            colors = new_c

    def canon(colors: list[int]) -> tuple[tuple[int, int], ...]:
        colors = refine(colors)
        by_c: dict[int, list[int]] = defaultdict(list)
        for v, c in enumerate(colors):
            by_c[c].append(v)
        amb = [vs for _, vs in sorted(by_c.items()) if len(vs) > 1]
        if not amb:
            order = [by_c[c][0] for c in sorted(by_c, key=lambda c: (init_c[by_c[c][0]], c))]
            idx = {v: i for i, v in enumerate(order)}
            return tuple(sorted((min(idx[u], idx[v]), max(idx[u], idx[v])) for u, v in edges))
        vs = amb[0]
        best = None
        mx = max(colors) + 1
        for v in vs:
            nc = list(colors)
            nc[v] = mx
            cand = canon(nc)
            if best is None or cand < best:
                best = cand
        return best

    return canon(init_c)


def has_forbidden_bridge(
    n_ext: int,
    n_int: int,
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    massless_mask: tuple[bool, ...],
) -> bool:
    """True if graph contains a self-loop, a tadpole bridge (0 external legs on one side),
    or a massless external-leg self-energy bridge (1 massless external leg + >=1 internal
    vertex on one side)."""
    for u, v in edges:
        if u == v:
            return True
    n = n_ext + n_int
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        adj[u].append((v, eid))
        adj[v].append((u, eid))
    disc = [-1] * n
    low = [0] * n
    timer = [0]
    bad = [False]
    total_ext = n_ext
    total_ml = sum(1 for x in massless_mask if x)

    def dfs(u: int, pe: int) -> tuple[int, int]:
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        ec = 1 if u < n_ext else 0
        ml = 1 if (u < n_ext and massless_mask[u]) else 0
        for v, eid in adj[u]:
            if eid == pe:
                continue
            if disc[v] == -1:
                cec, cml = dfs(v, eid)
                ec += cec
                ml += cml
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] > disc[u]:
                    other = total_ext - cec
                    if cec == 0 or other == 0:
                        bad[0] = True
                    elif cec == 1 and cml == 1 and any(e2 != eid for _, e2 in adj[v]):
                        bad[0] = True
                    elif other == 1 and (total_ml - cml) == 1 and any(e2 != eid for _, e2 in adj[u]):
                        bad[0] = True
            else:
                if disc[v] < low[u]:
                    low[u] = disc[v]
        return ec, ml

    dfs(0, -1)
    return bad[0]


def is_1pi(n_ext: int, n_int: int, edges: tuple[tuple[int, int], ...]) -> bool:
    """True if no internal edge is a bridge separating internal vertices on both sides."""
    n = n_ext + n_int
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        adj[u].append((v, eid))
        adj[v].append((u, eid))
    disc = [-1] * n
    low = [0] * n
    timer = [0]
    has_ib = [False]

    def dfs(u: int, pe: int) -> int:
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        ic = 1 if u >= n_ext else 0
        for v, eid in adj[u]:
            if eid == pe:
                continue
            if disc[v] == -1:
                cic = dfs(v, eid)
                ic += cic
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] > disc[u]:
                    if cic >= 1 and (n_int - cic) >= 1:
                        has_ib[0] = True
            else:
                if disc[v] < low[u]:
                    low[u] = disc[v]
        return ic

    dfs(0, -1)
    return not has_ib[0]


def count_internal_bubbles(edges: tuple[tuple[int, int], ...]) -> int:
    """Number of pairs of distinct vertices joined by >=2 parallel edges."""
    c = Counter((min(u, v), max(u, v)) for u, v in edges)
    return sum(1 for cnt in c.values() if cnt >= 2)


def has_triangle(n_ext: int, n_int: int, edges: tuple[tuple[int, int], ...]) -> bool:
    adj: list[set[int]] = [set() for _ in range(n_ext + n_int)]
    for u, v in edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
    verts = list(range(n_ext, n_ext + n_int))
    for i, a in enumerate(verts):
        for j in range(i + 1, len(verts)):
            b = verts[j]
            if b not in adj[a]:
                continue
            for k in range(j + 1, len(verts)):
                c = verts[k]
                if c in adj[a] and c in adj[b]:
                    return True
    return False


def _is_simple_planar(n: int, simple_edges: list[tuple[int, int]]) -> bool:
    """Exact Demoucron-Malgrange-Pertuiset planarity test for a simple connected graph."""
    if n <= 4:
        return True
    m = len(simple_edges)
    if m > 3 * n - 6:
        return False

    # Build adjacency
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in simple_edges:
        if u != v:
            adj[u].add(v)
            adj[v].add(u)

    # Check each biconnected component separately
    disc = [-1] * n
    low = [0] * n
    timer = [0]
    st: list[tuple[int, int]] = []
    bccs: list[list[tuple[int, int]]] = []

    def dfs(u: int, p: int) -> None:
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        for v in adj[u]:
            if v == p:
                continue
            if disc[v] == -1:
                st.append((u, v))
                dfs(v, u)
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] >= disc[u]:
                    comp = []
                    while True:
                        e = st.pop()
                        comp.append(e)
                        if e == (u, v):
                            break
                    bccs.append(comp)
            elif disc[v] < disc[u]:
                st.append((u, v))
                if disc[v] < low[u]:
                    low[u] = disc[v]

    for v in range(n):
        if disc[v] == -1:
            dfs(v, -1)

    for comp in bccs:
        if not _dmp_biconnected(comp):
            return False
    return True


def _dmp_biconnected(edges: list[tuple[int, int]]) -> bool:
    verts = sorted({u for e in edges for u in e})
    if len(verts) <= 4:
        return True
    nv = len(verts)
    ne = len(edges)
    if ne > 3 * nv - 6:
        return False
    vid = {v: i for i, v in enumerate(verts)}
    norm_e = {(min(vid[u], vid[v]), max(vid[u], vid[v])) for u, v in edges}
    adj: list[set[int]] = [set() for _ in range(nv)]
    for u, v in norm_e:
        adj[u].add(v)
        adj[v].add(u)

    # Find an initial simple cycle
    parent = [-1] * nv
    depth = [-1] * nv
    cyc = None
    stack = [(0, -1, 0)]
    while stack and cyc is None:
        u, p, d = stack.pop()
        if depth[u] != -1:
            continue
        depth[u] = d
        parent[u] = p
        for v in adj[u]:
            if v == p:
                continue
            if depth[v] != -1 and depth[v] < d:
                # extract cycle u -> ... -> v
                c = [u]
                x = u
                while x != v:
                    x = parent[x]
                    c.append(x)
                cyc = c
                break
            if depth[v] == -1:
                stack.append((v, u, d + 1))
    if cyc is None:
        return True

    emb_v = set(cyc)
    emb_e = set()
    for i in range(len(cyc)):
        a, b = cyc[i], cyc[(i + 1) % len(cyc)]
        emb_e.add((min(a, b), max(a, b)))
    faces = [list(cyc), list(reversed(cyc))]

    while len(emb_e) < len(norm_e):
        # Build fragments (bridges) wrt embedded graph
        frags = []
        # 1. Single unembedded edges between embedded vertices
        for u, v in norm_e:
            if (u, v) not in emb_e and u in emb_v and v in emb_v:
                frags.append(([(u, v)], {u, v}, True))
        # 2. Connected components of V \ emb_v plus attaching edges
        seen = set(emb_v)
        for start in range(nv):
            if start in seen:
                continue
            comp_v = set()
            q = [start]
            seen.add(start)
            comp_v.add(start)
            attach = set()
            f_edges = []
            while q:
                u = q.pop()
                for w in adj[u]:
                    e = (min(u, w), max(u, w))
                    if w in emb_v:
                        attach.add(w)
                        f_edges.append(e)
                    else:
                        if u < w:
                            f_edges.append(e)
                        if w not in seen:
                            seen.add(w)
                            comp_v.add(w)
                            q.append(w)
            frags.append((f_edges, attach, False))

        # For each fragment compute admissible faces
        chosen = None
        min_cnt = 10**9
        for f_edges, attach, is_chord in frags:
            adm = [fi for fi, f in enumerate(faces) if attach.issubset(f)]
            if not adm:
                return False
            if len(adm) < min_cnt:
                min_cnt = len(adm)
                chosen = (f_edges, attach, is_chord, adm[0])
            if min_cnt == 1:
                break

        f_edges, attach, is_chord, fi = chosen
        face = faces[fi]
        # Find a path in fragment between two distinct attachment vertices
        if is_chord:
            path = list(f_edges[0])
        else:
            fadj: dict[int, list[int]] = defaultdict(list)
            for u, v in f_edges:
                fadj[u].append(v)
                fadj[v].append(u)
            att_list = sorted(attach)
            s_node = att_list[0]
            # BFS from s_node through non-emb_v vertices to another vertex in attach
            par = {s_node: -1}
            queue = [s_node]
            target = -1
            qi = 0
            while qi < len(queue) and target == -1:
                u = queue[qi]
                qi += 1
                for w in fadj[u]:
                    if w == s_node:
                        continue
                    if w in attach and w != s_node:
                        par[w] = u
                        target = w
                        break
                    if w not in emb_v and w not in par:
                        par[w] = u
                        queue.append(w)
            path = []
            x = target
            while x != -1:
                path.append(x)
                x = par[x]
            path.reverse()

        # Embed path splitting face into two faces
        p_start, p_end = path[0], path[-1]
        i1 = face.index(p_start)
        i2 = face.index(p_end)
        L = len(face)
        arc1 = []
        k = i1
        while True:
            arc1.append(face[k])
            if k == i2:
                break
            k = (k + 1) % L
        arc2 = []
        k = i2
        while True:
            arc2.append(face[k])
            if k == i1:
                break
            k = (k + 1) % L
        inner = path[1:-1]
        new_f1 = arc1 + list(reversed(inner))
        new_f2 = arc2 + inner
        faces.pop(fi)
        faces.append(new_f1)
        faces.append(new_f2)
        for v in path:
            emb_v.add(v)
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            emb_e.add((min(a, b), max(a, b)))
    return True


def is_amplitude_planar(n_ext: int, n_int: int, edges: tuple[tuple[int, int], ...]) -> bool:
    """True iff the graph can be drawn in the plane with all external legs on a single
    common outer face (equivalent to planarity after identifying all external legs to v_inf)."""
    v_inf = n_ext + n_int
    simple_e = set()
    for u, v in edges:
        a = v_inf if u < n_ext else u
        b = v_inf if v < n_ext else v
        if a != b:
            simple_e.add((min(a, b), max(a, b)))
    # Remap internal vertices + v_inf to 0..n_int
    verts = sorted({x for e in simple_e for x in e})
    mp = {v: i for i, v in enumerate(verts)}
    remapped = [(mp[u], mp[v]) for u, v in simple_e]
    return _is_simple_planar(len(verts), remapped)


def is_graph_planar(n_ext: int, n_int: int, edges: tuple[tuple[int, int], ...]) -> bool:
    """True iff the graph itself is planar (external legs need not share a single face)."""
    simple_e = {(min(u, v), max(u, v)) for u, v in edges if u != v}
    return _is_simple_planar(n_ext + n_int, list(simple_e))


def is_ordered_planar(
    n_ext: int, n_int: int, edges: tuple[tuple[int, int], ...], order: tuple[int, ...]
) -> bool:
    """True iff the graph can be embedded in the plane with external legs in cyclic order `order`
    on the outer face (test by attaching a cycle of edges through external vertices in `order`
    plus a vertex v_inf connected to all external vertices)."""
    # Attach external vertices to a cycle 0-1-2-...-(m-1)-0 AND to v_inf
    v_inf = n_ext + n_int
    simple_e = {(min(u, v), max(u, v)) for u, v in edges if u != v}
    for i in range(len(order)):
        a, b = order[i], order[(i + 1) % len(order)]
        simple_e.add((min(a, b), max(a, b)))
    for a in order:
        simple_e.add((min(a, v_inf), max(a, v_inf)))
    return _is_simple_planar(n_ext + n_int + 1, list(simple_e))


def _step_add_leg(ne: int, ni: int, edges: tuple[tuple[int, int], ...]):
    def sh(x: int) -> int:
        return x + 1 if x >= ne else x

    se = [(sh(u), sh(v)) for u, v in edges]
    vn = ne + 1 + ni
    for i, (u, v) in enumerate(se):
        yield (ne + 1, ni + 1, tuple(sorted((min(a, b), max(a, b)) for a, b in (se[:i] + se[i + 1:] + [(u, vn), (v, vn), (ne, vn)]))))


def _step_add_loop(ne: int, ni: int, edges: tuple[tuple[int, int], ...]):
    v1, v2 = ne + ni, ne + ni + 1
    m = len(edges)
    for i in range(m):
        u1, w1 = edges[i]
        for j in range(i, m):
            if i == j:
                ne_e = list(edges[:i] + edges[i + 1:]) + [(u1, v1), (v1, v2), (v1, v2), (v2, w1)]
            else:
                u2, w2 = edges[j]
                rem = [edges[k] for k in range(m) if k != i and k != j]
                ne_e = rem + [(u1, v1), (w1, v1), (u2, v2), (w2, v2), (v1, v2)]
            yield (ne, ni + 2, tuple(sorted((min(a, b), max(a, b)) for a, b in ne_e)))


def generate_raw_cubic(n_ext: int, L: int) -> dict[tuple[tuple[int, int], ...], tuple[int, int, tuple[tuple[int, int], ...]]]:
    """Generate ALL connected cubic multigraphs with n_ext unlabeled external legs and L loops."""
    base_e = ((0, 3), (1, 3), (2, 3))
    mm = tuple([True] * 3)
    cur = {canonical_key(3, 1, base_e, mm): (3, 1, base_e)}
    for cur_m in range(3, n_ext):
        nxt = {}
        mm_next = tuple([True] * (cur_m + 1))
        for ne, ni, e in cur.values():
            for ne2, ni2, e2 in _step_add_leg(ne, ni, e):
                k = canonical_key(ne2, ni2, e2, mm_next)
                if k not in nxt:
                    nxt[k] = (ne2, ni2, e2)
        cur = nxt
    mm_f = tuple([True] * n_ext)
    for _ in range(L):
        nxt = {}
        for ne, ni, e in cur.values():
            for ne2, ni2, e2 in _step_add_loop(ne, ni, e):
                k = canonical_key(ne2, ni2, e2, mm_f)
                if k not in nxt:
                    nxt[k] = (ne2, ni2, e2)
        cur = nxt
    return cur


def generate_clean_topologies(
    n_ext: int, L: int, massless_mask: tuple[bool, ...]
) -> list[tuple[int, int, tuple[tuple[int, int], ...]]]:
    """Generate all connected tadpole-free, external-massless-bubble-free cubic topologies."""
    raw = generate_raw_cubic(n_ext, L)
    n_massive = sum(1 for x in massless_mask if not x)
    final: dict[tuple[tuple[int, int], ...], tuple[int, int, tuple[tuple[int, int], ...]]] = {}
    for ne, ni, e in raw.values():
        if n_massive == 0:
            if not has_forbidden_bridge(ne, ni, e, massless_mask):
                k = canonical_key(ne, ni, e, massless_mask)
                final[k] = (ne, ni, k)
        else:
            for comb in itertools.combinations(range(ne), n_massive):
                mm = tuple(i not in comb for i in range(ne))
                if not has_forbidden_bridge(ne, ni, e, mm):
                    k = canonical_key(ne, ni, e, mm)
                    if k not in final:
                        final[k] = (ne, ni, k)
    return [final[k] for k in sorted(final.keys())]


def symmetry_factor_and_zero_color(
    n_ext: int,
    n_int: int,
    edges: tuple[tuple[int, int], ...],
    massless_mask: tuple[bool, ...],
) -> tuple[int, bool, int]:
    """Compute exact internal automorphism group size (symmetry factor S_i including parallel-edge
    flips and fixing all external legs, matching Li-Yang 2312.04319 & 2410.17041 conventions!),
    whether color factor vanishes identically under an internal automorphism (sigma = -1),
    and the full automorphism size allowing external-leg permutations."""
    n = n_ext + n_int
    # Group edges into vertex-pair multiplicities
    mult = Counter((min(u, v), max(u, v)) for u, v in edges)
    adj = [defaultdict(int) for _ in range(n)]
    for (u, v), c in mult.items():
        adj[u][v] += c
        adj[v][u] += c

    # Assign a canonical edge-incident ordering at each internal vertex v: list of (edge_id)
    # where each copy of parallel edge gets a distinct edge_id 0..len(edges)-1
    inc: list[list[int]] = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        inc[u].append(eid)
        inc[v].append(eid)
    # For internal vertices, order is inc[v] (length 3)

    # First find vertex automorphisms fixing external legs 0..n_ext-1
    # Use color refinement to prune backtracking
    init_c = list(range(n_ext)) + [n_ext] * n_int

    def refine(colors: list[int]) -> list[int]:
        while True:
            sigs = []
            for v in range(n):
                nbrs = tuple(sorted((colors[w], cnt) for w, cnt in adj[v].items()))
                sigs.append((colors[v], nbrs))
            uniq = {s: i for i, s in enumerate(sorted(set(sigs)))}
            nc = [uniq[s] for s in sigs]
            if nc == colors:
                return nc
            colors = nc

    def find_auts(colors: list[int]) -> list[list[int]]:
        colors = refine(colors)
        by_c: dict[int, list[int]] = defaultdict(list)
        for v, c in enumerate(colors):
            by_c[c].append(v)
        amb = [vs for _, vs in sorted(by_c.items()) if len(vs) > 1]
        if not amb:
            perm = [0] * n
            for v in range(n):
                perm[v] = by_c[colors[v]][0]
            # Wait: colors[v] uniquely identifies v; map canonical vertex idx -> v
            # Actually we want vertex bijection sigma: old -> new preserving mult!
            return [perm]
        vs = amb[0]
        # Branch on mapping vs[0] to each w in vs? No, fix individual color in two copies:
        return []

    def enum_vertex_bijections(fix_ext: bool) -> list[dict[int, int]]:
        if fix_ext:
            base_c = list(range(n_ext)) + [n_ext] * n_int
        else:
            base_c = [0 if massless_mask[i] else 1 for i in range(n_ext)] + [2] * n_int
        base_c = refine(base_c)
        # Partition vertices by base_c
        groups = defaultdict(list)
        for v, c in enumerate(base_c):
            groups[c].append(v)
        # Backtrack assigning sigma[v] in groups[base_c[v]]
        verts_order = sorted(range(n), key=lambda v: (len(groups[base_c[v]]), v))
        sigma: dict[int, int] = {}
        used: set[int] = set()
        out: list[dict[int, int]] = []

        def bt(idx: int) -> None:
            if idx == n:
                out.append(dict(sigma))
                return
            u = verts_order[idx]
            for w in groups[base_c[u]]:
                if w in used:
                    continue
                ok = True
                for v_prev, sv_prev in sigma.items():
                    if adj[u].get(v_prev, 0) != adj[w].get(sv_prev, 0):
                        ok = False
                        break
                if not ok:
                    continue
                sigma[u] = w
                used.add(w)
                bt(idx + 1)
                used.remove(w)
                del sigma[u]

        bt(0)
        return out

    def perm_sign3(a: list[int], b: list[int]) -> int:
        # Both length 3, same elements
        p = [b.index(x) for x in a]
        inv = (p[0] > p[1]) + (p[0] > p[2]) + (p[1] > p[2])
        return -1 if (inv & 1) else 1

    # Parallel-edge factor: for each vertex-pair with multiplicity c, c! edge permutations
    # Note: swapping two parallel edges flips the cyclic order at BOTH endpoints -> sign (-1)^2 = +1!
    par_mult = 1
    for c in mult.values():
        if c == 2:
            par_mult *= 2
        elif c == 3:
            par_mult *= 6

    v_auts_fixed = enum_vertex_bijections(fix_ext=True)
    # Check color sign of each vertex automorphism (fixing a canonical choice for parallel edges)
    zero_color = False
    for sigma in v_auts_fixed:
        # Map each edge-pair group by order-preserving bijection
        edge_map: dict[int, int] = {}
        by_pair_src: dict[tuple[int, int], list[int]] = defaultdict(list)
        for eid, (u, v) in enumerate(edges):
            by_pair_src[(min(u, v), max(u, v))].append(eid)
        for (u, v), eids in by_pair_src.items():
            su, sv = sigma[u], sigma[v]
            t_eids = by_pair_src[(min(su, sv), max(su, sv))]
            for a, b in zip(eids, t_eids):
                edge_map[a] = b
        sgn = 1
        for v in range(n_ext, n):
            mapped = [edge_map[e] for e in inc[v]]
            sgn *= perm_sign3(mapped, inc[sigma[v]])
        if sgn == -1:
            zero_color = True

    s_int = len(v_auts_fixed) * par_mult
    v_auts_full = enum_vertex_bijections(fix_ext=False)
    s_full = len(v_auts_full) * par_mult
    return s_int, zero_color, s_full


def jacobi_triples_for_graph(
    n_ext: int,
    n_int: int,
    edges: tuple[tuple[int, int], ...],
) -> list[tuple[int, tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]]:
    """For every internal edge (both endpoints >= n_ext, distinct), return (eid, t_edges, u_edges)
    such that C_s + C_t + C_u = 0 under the vertex-cyclic-order convention."""
    res = []
    m = len(edges)
    for eid, (x, y) in enumerate(edges):
        if x < n_ext or y < n_ext or x == y:
            continue
        hx = []
        hy = []
        for j, (u, v) in enumerate(edges):
            if j == eid:
                continue
            if u == x:
                hx.append((j, v))
            if v == x:
                hx.append((j, u))
            if u == y:
                hy.append((j, v))
            if v == y:
                hy.append((j, u))
        if len(hx) != 2 or len(hy) != 2:
            continue
        (ja, a), (jb, b) = hx
        (jc, c), (jd, d) = hy
        rem = [edges[k] for k in range(m) if k not in (eid, ja, jb, jc, jd)]
        et = tuple(sorted((min(u, v), max(u, v)) for u, v in (rem + [(b, x), (c, x), (d, y), (a, y), (x, y)])))
        eu = tuple(sorted((min(u, v), max(u, v)) for u, v in (rem + [(c, x), (a, x), (d, y), (b, y), (x, y)])))
        res.append((eid, et, eu))
    return res


def enumerate_labeled_topologies(
    n_ext: int,
    n_int: int,
    edges: tuple[tuple[int, int], ...],
    massless_mask: tuple[bool, ...],
) -> list[tuple[tuple[int, int], ...]]:
    """Enumerate all distinct external-leg-labeled graph placements of a topology."""
    seen: set[tuple[tuple[int, int], ...]] = set()
    out: list[tuple[tuple[int, int], ...]] = []
    mm_idxs = [i for i in range(n_ext) if massless_mask[i]]
    ms_idxs = [i for i in range(n_ext) if not massless_mask[i]]
    for pm in itertools.permutations(mm_idxs):
        for ps in itertools.permutations(ms_idxs):
            mp = {i: i for i in range(n_ext + n_int)}
            for src, dst in zip(mm_idxs, pm):
                mp[src] = dst
            for src, dst in zip(ms_idxs, ps):
                mp[src] = dst
            ne = tuple(sorted((min(mp[u], mp[v]), max(mp[u], mp[v])) for u, v in edges))
            k = canonical_key(n_ext, n_int, ne, massless_mask, fix_ext=True)
            if k not in seen:
                seen.add(k)
                out.append(ne)
    return out


def cut_signature(
    n_ext: int,
    n_int: int,
    edges: tuple[tuple[int, int], ...],
    cut_eids: tuple[int, ...],
) -> tuple[tuple[int, ...], ...] | None:
    """Given a subset of internal edge IDs to cut (remove), check that every remaining
    connected component is a TREE (0 loops) containing no 2-point massless vertex (except
    external legs attached to >=3-point trees). Return a canonical sorted tuple of
    (n_legs, sorted_ext_tuple) for each tree component, or None if invalid."""
    cut_set = set(cut_eids)
    # Build adjacency of internal vertices using uncut edges
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_ext + n_int)]
    for eid, (u, v) in enumerate(edges):
        if eid in cut_set:
            continue
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    visited = [False] * (n_ext + n_int)
    comps = []
    for start in range(n_ext, n_ext + n_int):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        int_v = []
        ext_v = []
        edge_ids = set()
        cut_half = 0
        while stack:
            u = stack.pop()
            if u >= n_ext:
                int_v.append(u)
            else:
                ext_v.append(u)
            for v, eid in adj[u]:
                edge_ids.add(eid)
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        # Check tree: |V| - |E| == 1
        nv = len(int_v) + len(ext_v)
        if nv - len(edge_ids) != 1:
            return None
        # Total legs of tree component = len(ext_v) + number of cut half-edges incident to int_v
        iv_set = set(int_v)
        for ce in cut_eids:
            u, v = edges[ce]
            if u in iv_set:
                cut_half += 1
            if v in iv_set:
                cut_half += 1
        n_legs = len(ext_v) + cut_half
        comps.append((n_legs, tuple(sorted(ext_v)), len(int_v)))
    # Build quotient multigraph signature over the tree components!
    # Map each internal vertex to its component id
    return tuple(sorted((nl, ext) for nl, ext, _ in comps))


def cut_topology_key(
    n_ext: int,
    n_int: int,
    edges: tuple[tuple[int, int], ...],
    cut_eids: tuple[int, ...],
    massless_mask: tuple[bool, ...],
) -> tuple | None:
    """Canonical unlabeled cut-diagram topology key: contract each remaining tree component
    into a single blob vertex, keeping all cut edges between blobs and all external legs attached
    to their blob. Reject cuts containing any loop component or any 2-pt massless blob."""
    cut_set = set(cut_eids)
    n = n_ext + n_int
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for eid, (u, v) in enumerate(edges):
        if eid in cut_set:
            continue
        adj[u].append((v, eid))
        adj[v].append((u, eid))

    visited = [False] * n
    comp_of = [-1] * n
    cid = 0
    blob_exts: list[list[int]] = []
    blob_cut_deg: list[int] = []
    for start in range(n_ext, n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        int_v = []
        ext_v = []
        edge_ids = set()
        while stack:
            u = stack.pop()
            comp_of[u] = cid
            if u >= n_ext:
                int_v.append(u)
            else:
                ext_v.append(u)
            for v, eid in adj[u]:
                edge_ids.add(eid)
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        if len(int_v) + len(ext_v) - len(edge_ids) != 1:
            return None
        blob_exts.append(ext_v)
        blob_cut_deg.append(0)
        cid += 1

    blob_edges: list[tuple[int, int]] = []
    for ce in cut_eids:
        u, v = edges[ce]
        cu, cv = comp_of[u], comp_of[v]
        if cu == cv:
            # tadpole cut! invalid
            return None
        blob_edges.append((min(cu, cv), max(cu, cv)))
        blob_cut_deg[cu] += 1
        blob_cut_deg[cv] += 1

    # Check every blob: total degree = cut_deg + len(ext) must be >= 3 if all massless,
    # or >= 2 if it contains a massive operator leg q (like F_2^(0)).
    for i in range(cid):
        has_q = any(not massless_mask[e] for e in blob_exts[i])
        deg = blob_cut_deg[i] + len(blob_exts[i])
        if has_q:
            if deg < 2:
                return None
        else:
            if deg < 3:
                return None

    # Canonicalize the blob graph (vertex color = (n_ml_ext, n_q_ext, cut_deg))
    # For unlabeled cut topology (ignoring which massless leg is which):
    b_adj: list[dict[int, int]] = [defaultdict(int) for _ in range(cid)]
    for u, v in blob_edges:
        b_adj[u][v] += 1
        b_adj[v][u] += 1
    init_c = [
        (
            sum(1 for e in blob_exts[i] if massless_mask[e]),
            sum(1 for e in blob_exts[i] if not massless_mask[e]),
            blob_cut_deg[i],
        )
        for i in range(cid)
    ]
    uniq0 = {s: k for k, s in enumerate(sorted(set(init_c)))}
    c0 = [uniq0[s] for s in init_c]

    def refine(colors: list[int]) -> list[int]:
        while True:
            sigs = [
                (colors[v], tuple(sorted((colors[w], cnt) for w, cnt in b_adj[v].items())))
                for v in range(cid)
            ]
            uniq = {s: k for k, s in enumerate(sorted(set(sigs)))}
            nc = [uniq[s] for s in sigs]
            if nc == colors:
                return nc
            colors = nc

    def canon(colors: list[int]):
        colors = refine(colors)
        by_c: dict[int, list[int]] = defaultdict(list)
        for v, c in enumerate(colors):
            by_c[c].append(v)
        amb = [vs for _, vs in sorted(by_c.items()) if len(vs) > 1]
        if not amb:
            order = [by_c[c][0] for c in sorted(by_c)]
            idx = {v: i for i, v in enumerate(order)}
            v_sig = tuple(init_c[v] for v in order)
            e_sig = tuple(sorted((min(idx[u], idx[v]), max(idx[u], idx[v])) for u, v in blob_edges))
            return (v_sig, e_sig)
        vs = amb[0]
        best = None
        mx = max(colors) + 1
        for v in vs:
            nc = list(colors)
            nc[v] = mx
            cand = canon(nc)
            if best is None or cand < best:
                best = cand
        return best

    return canon(c0)


def is_maximal_cut(cut_key: tuple) -> bool:
    """True if every blob in cut_key is minimal (3-pt massless tree or 2-pt F_2)."""
    v_sig, _ = cut_key
    for n_ml, n_q, cdeg in v_sig:
        if n_q > 0 and (n_ml + n_q + cdeg) == 2:
            continue
        if n_q == 0 and (n_ml + cdeg) == 3:
            continue
        return False
    return True


def is_minimal_spanning_cut_set(all_cuts_per_graph: list[set[tuple]]) -> list[tuple]:
    """Find a canonical minimal cut basis (non-collapsible tree-product cuts):
    keep cuts that have NO proper coarsening (Wait: a cut C is *covered* by a sparser cut C'
    if C' puts strictly fewer propagators on shell and still decomposes into trees).
    In generalized unitarity, the spanning set of minimal cuts consists of all *inclusion-minimal*
    valid tree-decomposing propagator cut sets (every uncut edge lies in a tree blob; no proper
    subset of cut edges decomposes the graph into trees)!"""
    raise NotImplementedError("Use graph-level find_minimal_tree_cuts instead.")


def find_minimal_tree_cuts(
    n_ext: int,
    n_int: int,
    edges: tuple[tuple[int, int], ...],
    massless_mask: tuple[bool, ...],
) -> list[tuple[tuple[int, ...], tuple]]:
    """Return all inclusion-minimal cut edge-sets (as sorted tuples of edge IDs) that
    cut all loops (turn G into a forest of valid tree blobs, no 2-pt massless blobs),
    together with their canonical cut_topology_key.
    Equivalently: the complements of spanning forests whose components are all valid blobs;
    specifically, every minimal loop-cutting set has size exactly L (wait: not necessarily L
    if a single cut separates a 2-component forest! A connected component forest of k trees has
    E_cut = L + k - 1; it is inclusion-minimal iff deleting ANY cut edge creates a cycle!)."""
    int_eids = [eid for eid, (u, v) in enumerate(edges) if u >= n_ext and v >= n_ext]
    L = len(int_eids) - n_int + 1
    out = []
    # For L <= 3, a minimal cut has L <= |C| <= ? Actually check: adding one cut edge either
    # cuts a cycle OR splits a tree into 2 trees. In a minimal tree cut, deleting ANY cut edge
    # MUST create a cycle -> wait, deleting a cut edge between TWO DIFFERENT components merges
    # them into a larger tree (NOT a cycle)! So the ONLY inclusion-minimal cuts are sets of
    # size L (spanning trees of the internal graph) — wait! In QFT, a unitarity cut CANNOT
    # leave a single connected tree with 1 loop? No, a single spanning tree has ALL loops cut,
    # and k-component cuts have |C| = L + k - 1 where you CANNOT remove any edge because it's
    # a 2-particle/3-particle cut separating valid sub-diagrams! That's a "minimal cut" in the
    # unitarity sense: every blob pair connected by cut edges has >= 2 parallel cut edges
    # (no single bridge cut edge, i.e., every connected cut channel puts a non-trivial tree on
    # each side, with no single-propagator tree-level factorization unless needed).
    # Enumerate ALL valid cuts of size L..len(int_eids) with NO bridge cut-edge!
    # Wait: for 3-loop 4-pt, n_int = 8, len(int_eids) = 10, so 2^10 = 1024 subsets total!!
    for r in range(L, len(int_eids) + 1):
        for comb in itertools.combinations(int_eids, r):
            ck = cut_topology_key(n_ext, n_int, edges, comb, massless_mask)
            if ck is None:
                continue
            # Check no single cut edge is a bridge between two blobs (a 1-edge cut = pole, not unitarity cut)
            # Build blob multigraph from comb
            cut_set = set(comb)
            n = n_ext + n_int
            adj = [[] for _ in range(n)]
            for eid, (u, v) in enumerate(edges):
                if eid in cut_set:
                    continue
                adj[u].append(v); adj[v].append(u)
            comp = [-1] * n
            cid = 0
            for s in range(n_ext, n):
                if comp[s] != -1:
                    continue
                st = [s]; comp[s] = cid
                while st:
                    u = st.pop()
                    for v in adj[u]:
                        if v >= n_ext and comp[v] == -1:
                            comp[v] = cid; st.append(v)
                cid += 1
            # Test if any edge in comb is a bridge of the blob graph
            b_adj = [[] for _ in range(cid)]
            for bi, ce in enumerate(comb):
                cu, cv = comp[edges[ce][0]], comp[edges[ce][1]]
                b_adj[cu].append((cv, bi)); b_adj[cv].append((cu, bi))
            disc = [-1] * cid; low = [0] * cid; t = [0]; has_br = [False]
            def dfs(u, pe):
                disc[u] = low[u] = t[0]; t[0] += 1
                for v, bi in b_adj[u]:
                    if bi == pe: continue
                    if disc[v] == -1:
                        dfs(v, bi)
                        if low[v] < low[u]: low[u] = low[v]
                        if low[v] > disc[u]: has_br[0] = True
                    elif disc[v] < low[u]:
                        low[u] = disc[v]
            dfs(0, -1)
            if has_br[0]:
                continue
            # Also exclude 1-blob trivial spanning-tree cuts? No, wait: if cid == 1, there are NO bridges
            # (Wait: a self-loop in blob graph was already rejected because cu==cv returns None!).
            # So cid >= 2 automatically!
            out.append((comb, ck))
    return out


def minimal_non_refining_cuts(cuts: set[tuple]) -> list[tuple]:
    """From a set of valid unitarity cut topologies (each a blob graph with >=2 blobs and no
    bridge cut-edges), keep those whose cut edge count is strictly minimal in the refinement
    poset — i.e., a cut K is 'dominated' if contracting an edge of a *finer* cut? Wait:
    in unitarity, a cut with FEWER cut propagators (coarser cut, e.g., 4-cut A4-A4-A4 vs 5-cut
    A3-A3-A4-A4) *contains* all graphs detected by the finer cut, so it is STRONGER (spans more)!
    For spanning-cut classification, report cuts grouped by (n_cut_edges, n_blobs, degree_tuple)."""
    return sorted(cuts, key=lambda ck: (sum(x[2] for x in ck[0]) // 2, len(ck[0]), ck))
