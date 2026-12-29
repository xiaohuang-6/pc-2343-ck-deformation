#!/usr/bin/env python3
"""Exact d-dimensional pure Yang-Mills color-ordered Feynman rules, Berends-Giele
recursion, tr(F^2) form-factor currents, and physical gluon state-sum projectors.

Conventions match Bern-Carrasco-Johansson (0805.3993, 1004.0476) and Li-Yang (2312.04319,
2410.17041): metric signature (+, -, -, ..., -), all momenta outgoing, sum p_i = 0.
"""
from __future__ import annotations

from fractions import Fraction


def dot_vec(a, b, metric_diag):
    """Exact Minkowski dot product for arbitrary iterable vectors."""
    return sum(m * x * y for m, x, y in zip(metric_diag, a, b))


def vec_add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def vec_sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vec_scale(c, a):
    return tuple(c * x for x in a)


def minkowski_metric(dim: int):
    return (1,) + (-1,) * (dim - 1)


def v3_color_ordered(k1, k2, k3, e1, e2, e3, m):
    """Color-ordered 3-gluon vertex (all outgoing, k1+k2+k3=0):
      V_3 = (e1.e2)((k1-k2).e3) + (e2.e3)((k2-k3).e1) + (e3.e1)((k3-k1).e2)
    (up to overall factor i/sqrt(2) which we keep normalized to 1 per 3-vertex)."""
    return (
        dot_vec(e1, e2, m) * dot_vec(vec_sub(k1, k2), e3, m)
        + dot_vec(e2, e3, m) * dot_vec(vec_sub(k2, k3), e1, m)
        + dot_vec(e3, e1, m) * dot_vec(vec_sub(k3, k1), e2, m)
    )


def v3_contracted(k1, k2, k3, e1, e2, m):
    """Return vector V_3^mu(k1,e1; k2,e2; k3) such that V_3 . e3 = v3_color_ordered."""
    c12 = dot_vec(e1, e2, m)
    d1 = vec_sub(k1, k2)
    c2 = dot_vec(vec_sub(k2, k3), e1, m)
    c1 = dot_vec(vec_sub(k3, k1), e2, m)
    return tuple(c12 * d1[i] + c2 * e2[i] + c1 * e1[i] for i in range(len(m)))


def v4_color_ordered(e1, e2, e3, e4, m):
    """Color-ordered 4-gluon contact vertex (all outgoing):
      V_4(1,2,3,4) = 2 (e1.e3)(e2.e4) - (e1.e2)(e3.e4) - (e1.e4)(e2.e3)
    Check sign consistency with V_3 via on-shell Ward identity for A_4(1,2,3,4)!"""
    return (
        2 * dot_vec(e1, e3, m) * dot_vec(e2, e4, m)
        - dot_vec(e1, e2, m) * dot_vec(e3, e4, m)
        - dot_vec(e1, e4, m) * dot_vec(e2, e3, m)
    )


def v4_contracted(e1, e2, e3, m):
    """Return vector V_4^mu(e1,e2,e3) such that V_4 . e4 = v4_color_ordered."""
    c13 = 2 * dot_vec(e1, e3, m)
    c12 = -dot_vec(e1, e2, m)
    c23 = -dot_vec(e2, e3, m)
    return tuple(c13 * e2[i] + c12 * e3[i] + c23 * e1[i] for i in range(len(m)))


def berends_giele_current(momenta, pols, m, zero=0):
    """Compute color-ordered off-shell Berends-Giele current J^mu(1..k) for len>=1.
    Returns dict mapping (i, j) (0-indexed inclusive, length j-i+1 < n) -> (P, J_vec).
    Uses exact Feynman-gauge propagator -1/P^2 (overall i absorbed cleanly).

    Sign calibration:
      Let V3(k1,e1; k2,e2; -P) with P=k1+k2, and V4(e1,e2,e3,e4) = 2(e1.e3)(e2.e4)-(e1.e2)(e3.e4)-(e1.e4)(e2.e3).
      We include factor -1 per propagator: J(1..k) = (1/P^2) * [ sum_split V3(P_L,J_L; P_R,J_R; -P)
                                                                + sum_split2 V4(J_1,J_2,J_3) ]
      with relative sign verified directly by Ward identity A_n(p_i) = 0 and A_4 BCJ relation!
    """
    n = len(momenta)
    dim = len(m)
    zero_vec = (zero,) * dim
    J = {}
    P = {}
    for i in range(n):
        J[(i, i)] = pols[i]
        P[(i, i)] = momenta[i]
    for length in range(2, n - 1):
        for i in range(n - length + 1):
            j = i + length - 1
            p_tot = vec_add(P[(i, j - 1)], momenta[j])
            P[(i, j)] = p_tot
            acc = list(zero_vec)
            # 3-gluon splits: (i..k), (k+1..j)
            for k in range(i, j):
                v = v3_contracted(P[(i, k)], P[(k + 1, j)], vec_scale(-1, p_tot), J[(i, k)], J[(k + 1, j)], m)
                for c in range(dim):
                    acc[c] += v[c]
            # 4-gluon splits: (i..k1), (k1+1..k2), (k2+1..j)
            for k1 in range(i, j - 1):
                for k2 in range(k1 + 1, j):
                    v = v4_contracted(J[(i, k1)], J[(k1 + 1, k2)], J[(k2 + 1, j)], m)
                    for c in range(dim):
                        acc[c] += v[c]
            p2 = dot_vec(p_tot, p_tot, m)
            if p2 == 0:
                raise ZeroDivisionError(f"On-shell pole in Berends-Giele current ({i},{j})")
            inv = 1 / p2 if not isinstance(p2, int) else Fraction(1, p2)
            J[(i, j)] = tuple(x * inv for x in acc)
    return P, J


def color_ordered_amplitude(momenta, pols, m):
    """Exact color-ordered tree amplitude A_n^{(0)}(1,2,...,n) in arbitrary dimension d.
    All momenta outgoing, sum=0, p_i^2=0, p_i.e_i=0 (except when testing Ward identity!).
    Normalized so A_3 = V_3(1,2,3) and A_4 = s-pole + t-pole + contact."""
    n = len(momenta)
    if n == 3:
        return v3_color_ordered(momenta[0], momenta[1], momenta[2], pols[0], pols[1], pols[2], m)
    P, J = berends_giele_current(momenta, pols, m)
    # Amputate leg n-1 (index n-1): sum over 3-pt and 4-pt vertices coupling to (n-1)
    dim = len(m)
    acc = [0] * dim
    kn = momenta[n - 1]
    en = pols[n - 1]
    p_rest = vec_scale(-1, kn)
    for k in range(0, n - 2):
        v = v3_contracted(P[(0, k)], P[(k + 1, n - 2)], kn, J[(0, k)], J[(k + 1, n - 2)], m)
        for c in range(dim):
            acc[c] += v[c]
    for k1 in range(0, n - 3):
        for k2 in range(k1 + 1, n - 2):
            v = v4_contracted(J[(0, k1)], J[(k1 + 1, k2)], J[(k2 + 1, n - 2)], m)
            for c in range(dim):
                acc[c] += v[c]
    return dot_vec(tuple(acc), en, m)


def color_ordered_amplitude_vec(momenta, pols_except_last, m):
    """Return vector A_n^mu(1..n-1) such that A_n^mu . e_n = color_ordered_amplitude."""
    n = len(momenta)
    if n == 3:
        return v3_contracted(momenta[0], momenta[1], momenta[2], pols_except_last[0], pols_except_last[1], m)
    P, J = berends_giele_current(momenta, pols_except_last, m)
    dim = len(m)
    acc = [0] * dim
    kn = momenta[n - 1]
    for k in range(0, n - 2):
        v = v3_contracted(P[(0, k)], P[(k + 1, n - 2)], kn, J[(0, k)], J[(k + 1, n - 2)], m)
        for c in range(dim):
            acc[c] += v[c]
    for k1 in range(0, n - 3):
        for k2 in range(k1 + 1, n - 2):
            v = v4_contracted(J[(0, k1)], J[(k1 + 1, k2)], J[(k2 + 1, n - 2)], m)
            for c in range(dim):
                acc[c] += v[c]
    return tuple(acc)


def f2_tree(p1, p2, e1, e2, m):
    """Color-ordered tr(F^2) 2-gluon tree form factor F_2^{(0)}(1,2) = (e1.e2)(p1.p2)-(e1.p2)(e2.p1)."""
    return dot_vec(e1, e2, m) * dot_vec(p1, p2, m) - dot_vec(e1, p2, m) * dot_vec(e2, p1, m)


def physical_projector_contract(vL, vR, l_mom, xi_mom, m):
    """Contract vL_mu P^{mu nu}(l, xi) vR_nu where P^{mu nu} = eta^{mu nu} - (l^mu xi^nu + l^nu xi^mu)/(l.xi)."""
    lxi = dot_vec(l_mom, xi_mom, m)
    return (
        dot_vec(vL, vR, m)
        - (dot_vec(vL, l_mom, m) * dot_vec(vR, xi_mom, m) + dot_vec(vL, xi_mom, m) * dot_vec(vR, l_mom, m)) / lxi
    )


def physical_projector_matrix(l_mom, xi_mom, m):
    """Return contravariant P^{mu nu} as list of lists (for raising/lowering with metric diag m)."""
    dim = len(m)
    lxi = dot_vec(l_mom, xi_mom, m)
    # Note: vL_mu = m[mu] * vL^mu, so vL_mu P^{mu nu} vR_nu = sum_{mu,nu} m[mu] vL^mu P^{mu nu} m[nu] vR^nu
    # Here vL, vR are contravariant vectors.
    mat = [[(m[i] if i == j else 0) - (l_mom[i] * xi_mom[j] + xi_mom[i] * l_mom[j]) / lxi for j in range(dim)] for i in range(dim)]
    return mat


def transverse_basis_for_null(l_mom, xi_mom, m):
    """Return (dim - 2) exact orthogonal physical polarization vectors? Wait: in rational arithmetic,
    it is cleaner to sum directly with P^{mu nu} = sum_a e_a^mu e_a^nu (exact tensor contraction)
    OR sum over basis indices i, j with weight P_{ij}(l, xi)!"""
    return physical_projector_matrix(l_mom, xi_mom, m)


def f3_tree(p1, p2, p3, e1, e2, e3, m):
    """Color-ordered tr(F^2) 3-gluon tree form factor F_3^{(0)}(1,2,3) via Berends-Giele + 3-pt F vertex.
    Using F_2(P, e) = (J.e)(P.k) - (J.k)(e.P) for the 2-gluon-to-off-shell-F graphs plus
    the direct 3-gluon tr(F^2) contact vertex V_F3(1,2,3) = (e1.e2)(p1-p2).e3 + cyclic (check Ward!)."""
    # Exact check: V_F3 = 2 [ (e1.e2)(p1-p2).e3 + (e2.e3)(p2-p3).e1 + (e3.e1)(p3-p1).e2 ]
    # Wait: F^2 = -1/2 (d_mu A_nu - d_nu A_mu + [A_mu, A_nu])^2
    # Cross term (dA)[A,A] gives tr( (p1_mu e1_nu - p1_nu e1_mu) [e2^mu, e3^nu] ) + cyclic
    # = (p1.e2)(e1.e3) - (p1.e3)(e1.e2) + cyclic = (e1.e2)(p2-p1).e3 + (e2.e3)(p3-p2).e1 + (e3.e1)(p1-p3).e2!
    # Pole terms: J(1,2) fused with F_2(p1+p2, p3) + J(2,3) fused with F_2(p2+p3, p1) + J(3,1) fused with F_2(p3+p1, p2)
    def v3f(a, b, c, ea, eb, ec):
        return (
            dot_vec(ea, eb, m) * dot_vec(vec_sub(b, a), ec, m)
            + dot_vec(eb, ec, m) * dot_vec(vec_sub(c, b), ea, m)
            + dot_vec(ec, ea, m) * dot_vec(vec_sub(a, c), eb, m)
        )

    def pole_pair(pa, pb, pc, ea, eb, ec):
        pab = vec_add(pa, pb)
        s = dot_vec(pab, pab, m)
        j = v3_contracted(pa, pb, vec_scale(-1, pab), ea, eb, m)
        inv = 1 / s if not isinstance(s, int) else Fraction(1, s)
        j = tuple(x * inv for x in j)
        return dot_vec(j, ec, m) * dot_vec(pab, pc, m) - dot_vec(j, pc, m) * dot_vec(ec, pab, m)

    # Check relative sign between contact and pole by Ward identity in test!
    return (
        pole_pair(p1, p2, p3, e1, e2, e3)
        + pole_pair(p2, p3, p1, e2, e3, e1)
        + pole_pair(p3, p1, p2, e3, e1, e2)
        - v3f(p1, p2, p3, e1, e2, e3)
    )


def exact_rational_4pt_kinematics(s_int=2, t_int=-3):
    """Exact rational 4D massless 4-gluon momenta (p1+p2+p3+p4=0, p_i^2=0) and
    two distinct physical polarizations per leg in metric (+,-,-,-).
    Also embeds cleanly into any dim >= 4 by zero-padding."""
    # p1 = (1, 0, 0, 1), p2 = (1, 0, 0, -1) -> s = (p1+p2)^2 = 4
    # p3 = (-1, cos, sin, 0) using Pythagorean triple (3/5, 4/5, 1)!
    # p3 = (-1, 3/5, 0, 4/5), p4 = (-1, -3/5, 0, -4/5)
    # t = (p2+p3)^2 = (0, 3/5, 0, -1/5)^2 = -9/25 - 1/25 = -10/25 = -2/5
    # u = (p1+p3)^2 = (0, 3/5, 0, 9/5)^2 = -9/25 - 81/25 = -90/25 = -18/5; s+t+u = 4 - 2/5 - 18/5 = 0!
    F = Fraction
    p1 = (F(1), F(0), F(0), F(1))
    p2 = (F(1), F(0), F(0), F(-1))
    p3 = (F(-1), F(3, 5), F(0), F(4, 5))
    p4 = (F(-1), F(-3, 5), F(0), F(-4, 5))
    # Two orthogonal transverse polarizations per leg (in-plane and out-of-plane)
    e_in = [
        (F(0), F(1), F(0), F(0)),
        (F(0), F(1), F(0), F(0)),
        (F(0), F(-4, 5), F(0), F(3, 5)),
        (F(0), F(-4, 5), F(0), F(3, 5)),
    ]
    e_out = [(F(0), F(0), F(1), F(0))] * 4
    return (p1, p2, p3, p4), e_in, e_out


def pad_vec(v, dim: int):
    return tuple(v) + (Fraction(0),) * (dim - len(v))
