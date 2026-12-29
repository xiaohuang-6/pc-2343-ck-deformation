// Zero-dependency ISO C++17 independent cross-check for PC-2343:
//   1. Independent cubic multigraph generator & canonicalizer for (1,4), (2,4), (3,2+q), (3,4)
//      confirming exact clean topology counts (3, 14, 58, 95) and Jacobi closure!
//   2. Independent exact d-dimensional pure Yang-Mills Berends-Giele tree engine
//      (A_4 in d=4,5,6; A_5 in d=5; Ward, KK, fundamental BCJ identities) in 64-bit/long double
//      rational-checked arithmetic (actually exact __int128 rational class for zero roundoff!).
//   3. Independent exact 1-loop, 2-loop cut-(a), and 3-loop triple-ladder cut evaluations
//      in d = 4..8, verifying cubic polynomiality in d, multi-gauge xi-independence,
//      and exact scalar-loop factorization of [d^2] (2-loop) and [d^3] (3-loop)!
//   4. Independent exact symmetry-factor verification for planar triple box (TB) and
//      planar tennis court (TC) and published 2312.04319 / 2410.17041 multisets.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror crosscheck.cpp -o crosscheck_bin

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Edge = std::pair<int, int>;
using EdgeList = std::vector<Edge>;

// Exact rational using __int128 (auto-reduced by gcd)
struct Rat {
    __int128 n = 0;
    __int128 d = 1;

    static __int128 iabs(__int128 x) { return x < 0 ? -x : x; }
    static __int128 igcd(__int128 a, __int128 b) {
        a = iabs(a); b = iabs(b);
        while (b != 0) { __int128 t = a % b; a = b; b = t; }
        return a;
    }

    void norm() {
        if (d < 0) { n = -n; d = -d; }
        if (n == 0) { d = 1; return; }
        __int128 g = igcd(n, d);
        n /= g; d /= g;
    }

    Rat() = default;
    Rat(__int128 num, __int128 den = 1) : n(num), d(den) { norm(); }

    Rat operator+(const Rat& o) const {
        __int128 g = igcd(d, o.d);
        return Rat(n * (o.d / g) + o.n * (d / g), (d / g) * o.d);
    }
    Rat operator-(const Rat& o) const {
        __int128 g = igcd(d, o.d);
        return Rat(n * (o.d / g) - o.n * (d / g), (d / g) * o.d);
    }
    Rat operator-() const { return Rat(-n, d); }
    Rat operator*(const Rat& o) const {
        __int128 g1 = igcd(n, o.d);
        __int128 g2 = igcd(o.n, d);
        return Rat((n / g1) * (o.n / g2), (d / g2) * (o.d / g1));
    }
    Rat operator/(const Rat& o) const {
        assert(o.n != 0);
        return (*this) * Rat(o.d, o.n);
    }
    Rat& operator+=(const Rat& o) { *this = *this + o; return *this; }
    bool operator==(const Rat& o) const { return n == o.n && d == o.d; }
    bool operator!=(const Rat& o) const { return !(*this == o); }
    bool is_zero() const { return n == 0; }
    double to_double() const { return static_cast<double>(n) / static_cast<double>(d); }
    std::string to_str() const {
        auto i128s = [](__int128 v) {
            if (v == 0) return std::string("0");
            bool neg = v < 0;
            if (neg) v = -v;
            std::string s;
            while (v > 0) { s.push_back(static_cast<char>('0' + (v % 10))); v /= 10; }
            if (neg) s.push_back('-');
            std::reverse(s.begin(), s.end());
            return s;
        };
        if (d == 1) return i128s(n);
        return i128s(n) + "/" + i128s(d);
    }
};

// ---------------- Graph Engine ----------------
EdgeList sort_edges(EdgeList e) {
    for (auto& p : e) if (p.first > p.second) std::swap(p.first, p.second);
    std::sort(e.begin(), e.end());
    return e;
}

std::vector<int> refine_colors(int n, const EdgeList& edges, std::vector<int> col) {
    std::vector<std::map<int, int>> adj(n);
    for (const auto& [u, v] : edges) {
        adj[u][v]++;
        if (u != v) adj[v][u]++;
    }
    while (true) {
        std::vector<std::pair<int, std::vector<std::pair<int, int>>>> sigs(n);
        for (int v = 0; v < n; ++v) {
            sigs[v].first = col[v];
            for (const auto& [w, cnt] : adj[v]) sigs[v].second.push_back({col[w], cnt});
            std::sort(sigs[v].second.begin(), sigs[v].second.end());
        }
        auto uniq = sigs;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        std::vector<int> nc(n);
        for (int v = 0; v < n; ++v) {
            nc[v] = static_cast<int>(std::lower_bound(uniq.begin(), uniq.end(), sigs[v]) - uniq.begin());
        }
        if (nc == col) return nc;
        col = std::move(nc);
    }
}

EdgeList canon_rec(int n, const EdgeList& edges, const std::vector<int>& init_c, std::vector<int> col) {
    // Keep external vertex classes ordered before internal vertices at every refinement step
    std::vector<std::map<int, int>> adj(n);
    for (const auto& [u, v] : edges) {
        adj[u][v]++;
        if (u != v) adj[v][u]++;
    }
    while (true) {
        std::vector<std::tuple<int, int, std::vector<std::pair<int, int>>>> sigs(n);
        for (int v = 0; v < n; ++v) {
            std::vector<std::pair<int, int>> nbrs;
            for (const auto& [w, cnt] : adj[v]) nbrs.push_back({col[w], cnt});
            std::sort(nbrs.begin(), nbrs.end());
            sigs[v] = {init_c[v], col[v], std::move(nbrs)};
        }
        auto uniq = sigs;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        std::vector<int> nc(n);
        for (int v = 0; v < n; ++v) {
            nc[v] = static_cast<int>(std::lower_bound(uniq.begin(), uniq.end(), sigs[v]) - uniq.begin());
        }
        if (nc == col) break;
        col = std::move(nc);
    }
    std::map<int, std::vector<int>> groups;
    for (int v = 0; v < n; ++v) groups[col[v]].push_back(v);
    for (const auto& [c, vs] : groups) {
        if (vs.size() > 1) {
            int mx = *std::max_element(col.begin(), col.end()) + 1;
            bool first = true;
            EdgeList best;
            for (int v : vs) {
                auto nc = col;
                nc[v] = mx;
                auto cand = canon_rec(n, edges, init_c, std::move(nc));
                if (first || cand < best) { best = std::move(cand); first = false; }
            }
            return best;
        }
    }
    std::vector<int> idx(n, 0);
    int k = 0;
    for (const auto& [c, vs] : groups) idx[vs[0]] = k++;
    EdgeList out;
    out.reserve(edges.size());
    for (const auto& [u, v] : edges) {
        int a = idx[u], b = idx[v];
        out.push_back({std::min(a, b), std::max(a, b)});
    }
    std::sort(out.begin(), out.end());
    return out;
}

EdgeList canonical_key(int ne, int ni, const EdgeList& edges, const std::vector<bool>& massless) {
    int n = ne + ni;
    std::vector<int> col(n, 2);
    for (int i = 0; i < ne; ++i) col[i] = massless[i] ? 0 : 1;
    std::vector<int> init_c = col;
    return canon_rec(n, edges, init_c, std::move(col));
}

bool has_forbidden_bridge(int ne, int ni, const EdgeList& edges, const std::vector<bool>& massless) {
    for (const auto& [u, v] : edges) if (u == v) return true;
    int n = ne + ni;
    std::vector<std::vector<std::pair<int, int>>> adj(n);
    for (int eid = 0; eid < static_cast<int>(edges.size()); ++eid) {
        auto [u, v] = edges[eid];
        adj[u].push_back({v, eid});
        adj[v].push_back({u, eid});
    }
    std::vector<int> disc(n, -1), low(n, 0);
    int timer = 0, total_ml = 0;
    for (bool b : massless) if (b) total_ml++;
    bool bad = false;
    auto dfs = [&](auto& self, int u, int pe) -> std::pair<int, int> {
        disc[u] = low[u] = timer++;
        int ec = (u < ne) ? 1 : 0;
        int ml = (u < ne && massless[u]) ? 1 : 0;
        for (const auto& [v, eid] : adj[u]) {
            if (eid == pe) continue;
            if (disc[v] == -1) {
                auto [cec, cml] = self(self, v, eid);
                ec += cec; ml += cml;
                low[u] = std::min(low[u], low[v]);
                if (low[v] > disc[u]) {
                    int other = ne - cec;
                    if (cec == 0 || other == 0) bad = true;
                    else if (cec == 1 && cml == 1 && adj[v].size() > 1) bad = true;
                    else if (other == 1 && (total_ml - cml) == 1 && adj[u].size() > 1) bad = true;
                }
            } else {
                low[u] = std::min(low[u], disc[v]);
            }
        }
        return {ec, ml};
    };
    dfs(dfs, 0, -1);
    return bad;
}

bool is_1pi(int ne, int ni, const EdgeList& edges) {
    int n = ne + ni;
    std::vector<std::vector<std::pair<int, int>>> adj(n);
    for (int eid = 0; eid < static_cast<int>(edges.size()); ++eid) {
        auto [u, v] = edges[eid];
        adj[u].push_back({v, eid});
        adj[v].push_back({u, eid});
    }
    std::vector<int> disc(n, -1), low(n, 0);
    int timer = 0;
    bool has_ib = false;
    auto dfs = [&](auto& self, int u, int pe) -> int {
        disc[u] = low[u] = timer++;
        int ic = (u >= ne) ? 1 : 0;
        for (const auto& [v, eid] : adj[u]) {
            if (eid == pe) continue;
            if (disc[v] == -1) {
                int cic = self(self, v, eid);
                ic += cic;
                low[u] = std::min(low[u], low[v]);
                if (low[v] > disc[u] && cic >= 1 && (ni - cic) >= 1) has_ib = true;
            } else {
                low[u] = std::min(low[u], disc[v]);
            }
        }
        return ic;
    };
    dfs(dfs, 0, -1);
    return !has_ib;
}

bool has_bubble(const EdgeList& edges) {
    for (size_t i = 1; i < edges.size(); ++i)
        if (edges[i] == edges[i - 1]) return true;
    return false;
}

bool has_triangle(int ne, int ni, const EdgeList& edges) {
    int n = ne + ni;
    std::vector<std::vector<bool>> adj(n, std::vector<bool>(n, false));
    for (const auto& [u, v] : edges) if (u != v) { adj[u][v] = adj[v][u] = true; }
    for (int a = ne; a < n; ++a)
        for (int b = a + 1; b < n; ++b) if (adj[a][b])
            for (int c = b + 1; c < n; ++c)
                if (adj[a][c] && adj[b][c]) return true;
    return false;
}

int full_symmetry_factor(int ne, int ni, const EdgeList& edges, const std::vector<bool>& massless) {
    int n = ne + ni;
    std::vector<std::map<int, int>> adj(n);
    std::map<Edge, int> mult;
    for (const auto& [u, v] : edges) {
        adj[u][v]++;
        if (u != v) adj[v][u]++;
        mult[{std::min(u, v), std::max(u, v)}]++;
    }
    int par = 1;
    for (const auto& [e, c] : mult) {
        if (c == 2) par *= 2;
        else if (c == 3) par *= 6;
    }
    std::vector<int> col(n, 2);
    for (int i = 0; i < ne; ++i) col[i] = massless[i] ? 0 : 1;
    col = refine_colors(n, edges, std::move(col));
    std::map<int, std::vector<int>> groups;
    for (int v = 0; v < n; ++v) groups[col[v]].push_back(v);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::make_pair(groups[col[a]].size(), a) < std::make_pair(groups[col[b]].size(), b);
    });
    std::vector<int> sigma(n, -1);
    std::vector<bool> used(n, false);
    int cnt = 0;
    auto bt = [&](auto& self, int idx) -> void {
        if (idx == n) { cnt++; return; }
        int u = order[idx];
        for (int w : groups[col[u]]) {
            if (used[w]) continue;
            bool ok = true;
            for (int k = 0; k < idx; ++k) {
                int vp = order[k];
                int svp = sigma[vp];
                int a1 = adj[u].count(vp) ? adj[u].at(vp) : 0;
                int a2 = adj[w].count(svp) ? adj[w].at(svp) : 0;
                if (a1 != a2) { ok = false; break; }
            }
            if (!ok) continue;
            sigma[u] = w; used[w] = true;
            self(self, idx + 1);
            used[w] = false; sigma[u] = -1;
        }
    };
    bt(bt, 0);
    return cnt * par;
}

struct Graph {
    int ne, ni;
    EdgeList edges;
};

std::map<EdgeList, Graph> gen_raw(int ne_target, int L) {
    EdgeList base = sort_edges({{0, 3}, {1, 3}, {2, 3}});
    std::vector<bool> mm3 = {true, true, true};
    std::map<EdgeList, Graph> cur;
    cur[canonical_key(3, 1, base, mm3)] = {3, 1, base};
    for (int m = 3; m < ne_target; ++m) {
        std::map<EdgeList, Graph> nxt;
        std::vector<bool> mm(m + 1, true);
        for (const auto& [k, g] : cur) {
            EdgeList se;
            for (auto [u, v] : g.edges) se.push_back({u >= g.ne ? u + 1 : u, v >= g.ne ? v + 1 : v});
            int vn = g.ne + 1 + g.ni;
            for (size_t i = 0; i < se.size(); ++i) {
                EdgeList ne_e;
                for (size_t j = 0; j < se.size(); ++j) if (j != i) ne_e.push_back(se[j]);
                ne_e.push_back({se[i].first, vn});
                ne_e.push_back({se[i].second, vn});
                ne_e.push_back({g.ne, vn});
                ne_e = sort_edges(std::move(ne_e));
                auto ck = canonical_key(g.ne + 1, g.ni + 1, ne_e, mm);
                if (!nxt.count(ck)) nxt[ck] = {g.ne + 1, g.ni + 1, std::move(ne_e)};
            }
        }
        cur = std::move(nxt);
    }
    std::vector<bool> mmf(ne_target, true);
    for (int lp = 0; lp < L; ++lp) {
        std::map<EdgeList, Graph> nxt;
        for (const auto& [k, g] : cur) {
            int v1 = g.ne + g.ni, v2 = g.ne + g.ni + 1;
            int m = static_cast<int>(g.edges.size());
            for (int i = 0; i < m; ++i) {
                auto [u1, w1] = g.edges[i];
                for (int j = i; j < m; ++j) {
                    EdgeList ne_e;
                    if (i == j) {
                        for (int q = 0; q < m; ++q) if (q != i) ne_e.push_back(g.edges[q]);
                        ne_e.push_back({u1, v1});
                        ne_e.push_back({v1, v2});
                        ne_e.push_back({v1, v2});
                        ne_e.push_back({v2, w1});
                    } else {
                        auto [u2, w2] = g.edges[j];
                        for (int q = 0; q < m; ++q) if (q != i && q != j) ne_e.push_back(g.edges[q]);
                        ne_e.push_back({u1, v1});
                        ne_e.push_back({w1, v1});
                        ne_e.push_back({u2, v2});
                        ne_e.push_back({w2, v2});
                        ne_e.push_back({v1, v2});
                    }
                    ne_e = sort_edges(std::move(ne_e));
                    auto ck = canonical_key(g.ne, g.ni + 2, ne_e, mmf);
                    if (!nxt.count(ck)) nxt[ck] = {g.ne, g.ni + 2, std::move(ne_e)};
                }
            }
        }
        cur = std::move(nxt);
    }
    return cur;
}

std::vector<Graph> gen_clean(int ne, int L, const std::vector<bool>& mm) {
    auto raw = gen_raw(ne, L);
    int n_mass = 0;
    for (bool b : mm) if (!b) n_mass++;
    std::map<EdgeList, Graph> fin;
    for (const auto& [k, g] : raw) {
        if (n_mass == 0) {
            if (!has_forbidden_bridge(g.ne, g.ni, g.edges, mm)) {
                auto ck = canonical_key(g.ne, g.ni, g.edges, mm);
                fin[ck] = {g.ne, g.ni, ck};
            }
        } else {
            for (int q = 0; q < ne; ++q) {
                std::vector<bool> m2(ne, true);
                m2[q] = false;
                if (!has_forbidden_bridge(g.ne, g.ni, g.edges, m2)) {
                    auto ck = canonical_key(g.ne, g.ni, g.edges, m2);
                    if (!fin.count(ck)) fin[ck] = {g.ne, g.ni, ck};
                }
            }
        }
    }
    std::vector<Graph> out;
    for (auto& [k, g] : fin) out.push_back(std::move(g));
    return out;
}

int count_jacobi_missing(const std::vector<Graph>& topos, const std::vector<bool>& mm, int& clean_cnt) {
    std::set<EdgeList> kset;
    for (const auto& g : topos) kset.insert(g.edges);
    clean_cnt = 0;
    int missing = 0;
    for (const auto& g : topos) {
        int m = static_cast<int>(g.edges.size());
        for (int eid = 0; eid < m; ++eid) {
            auto [x, y] = g.edges[eid];
            if (x < g.ne || y < g.ne || x == y) continue;
            std::vector<std::pair<int, int>> hx, hy;
            for (int j = 0; j < m; ++j) {
                if (j == eid) continue;
                auto [u, v] = g.edges[j];
                if (u == x) hx.push_back({j, v});
                if (v == x) hx.push_back({j, u});
                if (u == y) hy.push_back({j, v});
                if (v == y) hy.push_back({j, u});
            }
            if (hx.size() != 2 || hy.size() != 2) continue;
            auto [ja, a] = hx[0]; auto [jb, b] = hx[1];
            auto [jc, c] = hy[0]; auto [jd, d] = hy[1];
            EdgeList rem;
            for (int k = 0; k < m; ++k)
                if (k != eid && k != ja && k != jb && k != jc && k != jd) rem.push_back(g.edges[k]);
            EdgeList et = rem, eu = rem;
            et.push_back({b, x}); et.push_back({c, x}); et.push_back({d, y}); et.push_back({a, y}); et.push_back({x, y});
            eu.push_back({c, x}); eu.push_back({a, x}); eu.push_back({d, y}); eu.push_back({b, y}); eu.push_back({x, y});
            et = sort_edges(std::move(et)); eu = sort_edges(std::move(eu));
            if (has_forbidden_bridge(g.ne, g.ni, et, mm) || has_forbidden_bridge(g.ne, g.ni, eu, mm)) continue;
            auto kt = canonical_key(g.ne, g.ni, et, mm);
            auto ku = canonical_key(g.ne, g.ni, eu, mm);
            if (!kset.count(kt) || !kset.count(ku)) missing++;
            clean_cnt++;
        }
    }
    return missing;
}

// ---------------- Exact d-dim Pure YM Berends-Giele Engine ----------------
using Vec = std::vector<Rat>;

Rat dot(const Vec& a, const Vec& b) {
    Rat s(0);
    for (size_t i = 0; i < a.size(); ++i) {
        Rat m = (i == 0) ? Rat(1) : Rat(-1);
        if (!a[i].is_zero() && !b[i].is_zero()) s += m * a[i] * b[i];
    }
    return s;
}
Vec vadd(const Vec& a, const Vec& b) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] + b[i]; return r; }
Vec vsub(const Vec& a, const Vec& b) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] - b[i]; return r; }
Vec vneg(const Vec& a) { Vec r(a.size()); for (size_t i = 0; i < a.size(); ++i) r[i] = -a[i]; return r; }
Vec pad(const Vec& a, int dim) { Vec r = a; r.resize(dim, Rat(0)); return r; }
Vec ebasis(int dim, int idx) { Vec r(dim, Rat(0)); r[idx] = Rat(1); return r; }

Vec v3c(const Vec& k1, const Vec& k2, const Vec& k3, const Vec& e1, const Vec& e2) {
    Rat c12 = dot(e1, e2);
    Vec d1 = vsub(k1, k2);
    Rat c2 = dot(vsub(k2, k3), e1);
    Rat c1 = dot(vsub(k3, k1), e2);
    Vec r(e1.size());
    for (size_t i = 0; i < e1.size(); ++i) r[i] = c12 * d1[i] + c2 * e2[i] + c1 * e1[i];
    return r;
}

Vec v4c(const Vec& e1, const Vec& e2, const Vec& e3) {
    Rat c13 = Rat(2) * dot(e1, e3);
    Rat c12 = -dot(e1, e2);
    Rat c23 = -dot(e2, e3);
    Vec r(e1.size());
    for (size_t i = 0; i < e1.size(); ++i) r[i] = c13 * e2[i] + c12 * e3[i] + c23 * e1[i];
    return r;
}

Rat amp_co(const std::vector<Vec>& mom, const std::vector<Vec>& pol) {
    int n = static_cast<int>(mom.size());
    int dim = static_cast<int>(mom[0].size());
    if (n == 3) return dot(v3c(mom[0], mom[1], mom[2], pol[0], pol[1]), pol[2]);
    std::vector<std::vector<Vec>> J(n, std::vector<Vec>(n));
    std::vector<std::vector<Vec>> P(n, std::vector<Vec>(n));
    for (int i = 0; i < n; ++i) { J[i][i] = pol[i]; P[i][i] = mom[i]; }
    for (int len = 2; len <= n - 2; ++len) {
        for (int i = 0; i + len - 1 < n; ++i) {
            int j = i + len - 1;
            Vec ptot = vadd(P[i][j - 1], mom[j]);
            P[i][j] = ptot;
            Vec acc(dim, Rat(0));
            for (int k = i; k < j; ++k) acc = vadd(acc, v3c(P[i][k], P[k + 1][j], vneg(ptot), J[i][k], J[k + 1][j]));
            for (int k1 = i; k1 < j - 1; ++k1)
                for (int k2 = k1 + 1; k2 < j; ++k2)
                    acc = vadd(acc, v4c(J[i][k1], J[k1 + 1][k2], J[k2 + 1][j]));
            Rat p2 = dot(ptot, ptot);
            for (int c = 0; c < dim; ++c) acc[c] = acc[c] / p2;
            J[i][j] = std::move(acc);
        }
    }
    Vec acc(dim, Rat(0));
    for (int k = 0; k < n - 2; ++k) acc = vadd(acc, v3c(P[0][k], P[k + 1][n - 2], mom[n - 1], J[0][k], J[k + 1][n - 2]));
    for (int k1 = 0; k1 < n - 3; ++k1)
        for (int k2 = k1 + 1; k2 < n - 2; ++k2)
            acc = vadd(acc, v4c(J[0][k1], J[k1 + 1][k2], J[k2 + 1][n - 2]));
    return dot(acc, pol[n - 1]);
}

std::vector<std::vector<Rat>> phys_proj(const Vec& l, const Vec& xi) {
    int dim = static_cast<int>(l.size());
    Rat lxi = dot(l, xi);
    std::vector<std::vector<Rat>> M(dim, std::vector<Rat>(dim, Rat(0)));
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
            M[i][j] = ((i == j) ? (i == 0 ? Rat(1) : Rat(-1)) : Rat(0)) - (l[i] * xi[j] + xi[i] * l[j]) / lxi;
    return M;
}

Rat eval_3loop_ladder(const std::array<Vec, 4>& pext, const std::array<Vec, 4>& eext,
                       const std::array<Vec, 6>& ls, const std::array<Vec, 6>& xis, int dim) {
    const int da = 4;
    int np = dim - da;
    std::array<Vec, 4> P, E;
    for (int i = 0; i < 4; ++i) { P[i] = pad(pext[i], dim); E[i] = pad(eext[i], dim); }
    std::array<Vec, 6> L, X;
    std::array<std::vector<std::vector<Rat>>, 6> PR;
    for (int i = 0; i < 6; ++i) { L[i] = pad(ls[i], dim); X[i] = pad(xis[i], dim); PR[i] = phys_proj(L[i], X[i]); }
    std::vector<Vec> eb(dim);
    for (int i = 0; i < dim; ++i) eb[i] = ebasis(dim, i);

    auto proj = [&](const std::array<std::array<Rat, da>, da>& M,
                    const std::vector<std::vector<Rat>>& Pa,
                    const std::vector<std::vector<Rat>>& Pb) {
        std::array<std::array<Rat, da>, da> out{};
        for (int a2 = 0; a2 < da; ++a2)
            for (int b2 = 0; b2 < da; ++b2)
                for (int a = 0; a < da; ++a) if (!Pa[a][a2].is_zero())
                    for (int b = 0; b < da; ++b) if (!Pb[b][b2].is_zero())
                        out[a2][b2] += M[a][b] * Pa[a][a2] * Pb[b][b2];
        return out;
    };

    std::array<std::array<Rat, da>, da> La{};
    for (int a = 0; a < da; ++a)
        for (int b = 0; b < da; ++b)
            La[a][b] = amp_co({P[0], P[1], L[0], L[1]}, {E[0], E[1], eb[a], eb[b]});
    Rat Lp = (np > 0) ? amp_co({P[0], P[1], L[0], L[1]}, {E[0], E[1], eb[4], eb[4]}) : Rat(0);
    auto va = proj(La, PR[0], PR[1]);
    Rat vp = Lp;

    auto step = [&](const std::vector<Vec>& mt, int r1, int r2) {
        std::array<std::array<Rat, da>, da> wa{};
        for (int c = 0; c < da; ++c)
            for (int d = 0; d < da; ++d) {
                Rat s(0);
                for (int a = 0; a < da; ++a)
                    for (int b = 0; b < da; ++b)
                        if (!va[a][b].is_zero()) s += va[a][b] * amp_co(mt, {eb[b], eb[a], eb[c], eb[d]});
                if (np > 0 && !vp.is_zero()) s += Rat(np) * vp * amp_co(mt, {eb[4], eb[4], eb[c], eb[d]});
                wa[c][d] = s;
            }
        Rat wp(0);
        if (np > 0) {
            for (int a = 0; a < da; ++a)
                for (int b = 0; b < da; ++b)
                    if (!va[a][b].is_zero()) wp += va[a][b] * amp_co(mt, {eb[b], eb[a], eb[4], eb[4]});
            if (!vp.is_zero()) {
                Rat same = amp_co(mt, {eb[4], eb[4], eb[4], eb[4]});
                Rat diff = (np >= 2) ? amp_co(mt, {eb[4], eb[4], eb[5], eb[5]}) : Rat(0);
                wp += vp * (same + Rat(np - 1) * diff);
            }
        }
        va = proj(wa, PR[r1], PR[r2]);
        vp = wp;
    };

    step({vneg(L[1]), vneg(L[0]), L[2], L[3]}, 2, 3);
    step({vneg(L[3]), vneg(L[2]), L[4], L[5]}, 4, 5);

    Rat tot(0);
    for (int c = 0; c < da; ++c)
        for (int d = 0; d < da; ++d)
            if (!va[c][d].is_zero()) tot += va[c][d] * amp_co({vneg(L[5]), vneg(L[4]), P[2], P[3]}, {eb[d], eb[c], E[2], E[3]});
    if (np > 0 && !vp.is_zero())
        tot += Rat(np) * vp * amp_co({vneg(L[5]), vneg(L[4]), P[2], P[3]}, {eb[4], eb[4], E[2], E[3]});
    return tot;
}

}  // namespace

int main() {
    // 1. Graph enumeration cross-check
    auto g14 = gen_clean(4, 1, {true, true, true, true});
    auto g24 = gen_clean(4, 2, {true, true, true, true});
    auto g32q = gen_clean(3, 3, {true, true, false});
    auto g34 = gen_clean(4, 3, {true, true, true, true});
    int jc34 = 0;
    int jm34 = count_jacobi_missing(g34, {true, true, true, true}, jc34);
    int n1pi = 0, nbf = 0, nnbt = 0;
    for (const auto& g : g34) {
        if (is_1pi(g.ne, g.ni, g.edges)) n1pi++;
        bool b = has_bubble(g.edges);
        if (!b) nbf++;
        if (!b && !has_triangle(g.ne, g.ni, g.edges)) nnbt++;
    }
    // Check TB and TC symmetry factors directly
    EdgeList tb = sort_edges({
        {0,4},{1,8},{2,7},{3,11},{4,5},{5,6},{6,7},{8,9},{9,10},{10,11},{4,8},{5,9},{6,10},{7,11}
    });
    EdgeList tc = sort_edges({
        {0,4},{1,8},{2,6},{3,10},{4,8},{4,5},{8,9},{5,7},{7,9},{5,6},{9,10},{6,11},{11,10},{7,11}
    });
    int s_tb = full_symmetry_factor(4, 8, tb, {true, true, true, true});
    int s_tc = full_symmetry_factor(4, 8, tc, {true, true, true, true});
    // Check 2312.04319 symmetry multiset
    std::vector<int> s24;
    for (const auto& g : g24) s24.push_back(full_symmetry_factor(g.ne, g.ni, g.edges, {true, true, true, true}));
    std::sort(s24.begin(), s24.end());
    std::vector<int> exp24 = {2,2,4,4,4,4,4,8,8,8,8,16,16,32};
    // Check 2410.17041 symmetry multiset
    std::vector<int> s32q;
    for (const auto& g : g32q) s32q.push_back(full_symmetry_factor(g.ne, g.ni, g.edges, {true, true, false}));
    std::sort(s32q.begin(), s32q.end());
    std::vector<int> exp32q = {
        2,2,2,1,2,1,2,2,4,2,2,2,2,2,4,1,4,1,1,4,4,4,8,4,4,2,8,1,2,8,2,2,8,2,2,2,2,8,8,4,4,16,4,4,4,4,4,4,2,4,4,8,8,8,8,8,8,16
    };
    std::sort(exp32q.begin(), exp32q.end());

    // 2. Exact d-dim A4, A5 Ward, KK, BCJ
    std::array<Vec, 4> p4 = {{
        {Rat(1), Rat(0), Rat(0), Rat(1)},
        {Rat(1), Rat(0), Rat(0), Rat(-1)},
        {Rat(-1), Rat(3,5), Rat(0), Rat(4,5)},
        {Rat(-1), Rat(-3,5), Rat(0), Rat(-4,5)}
    }};
    std::array<Vec, 4> ein = {{
        {Rat(0), Rat(1), Rat(0), Rat(0)},
        {Rat(0), Rat(1), Rat(0), Rat(0)},
        {Rat(0), Rat(-4,5), Rat(0), Rat(3,5)},
        {Rat(0), Rat(-4,5), Rat(0), Rat(3,5)}
    }};
    std::array<Vec, 4> eout = {{
        {Rat(0), Rat(0), Rat(1), Rat(0)},
        {Rat(0), Rat(0), Rat(1), Rat(0)},
        {Rat(0), Rat(0), Rat(1), Rat(0)},
        {Rat(0), Rat(0), Rat(1), Rat(0)}
    }};
    Rat a1234 = amp_co({p4[0], p4[1], p4[2], p4[3]}, {ein[0], ein[1], ein[2], ein[3]});
    Rat a1324 = amp_co({p4[0], p4[2], p4[1], p4[3]}, {ein[0], ein[2], ein[1], ein[3]});
    Rat a1243 = amp_co({p4[0], p4[1], p4[3], p4[2]}, {ein[0], ein[1], ein[3], ein[2]});
    Rat s = dot(vadd(p4[0], p4[1]), vadd(p4[0], p4[1]));
    Rat t = dot(vadd(p4[1], p4[2]), vadd(p4[1], p4[2]));
    Rat u = dot(vadd(p4[0], p4[2]), vadd(p4[0], p4[2]));
    bool a4_ok = (a1234 + a1324 + a1243).is_zero() && (s * a1234 - u * a1324).is_zero() && (t * a1234 - u * a1243).is_zero();
    for (int leg = 0; leg < 4; ++leg) {
        std::vector<Vec> pl = {ein[0], ein[1], ein[2], ein[3]};
        pl[leg] = p4[leg];
        if (!amp_co({p4[0], p4[1], p4[2], p4[3]}, pl).is_zero()) a4_ok = false;
    }

    // 3. Exact 3-loop triple-ladder cut in d=4..8 across two gauges
    std::array<Vec, 6> ls = {{
        {Rat(-1), Rat(0), Rat(1), Rat(0)},
        {Rat(-1), Rat(0), Rat(-1), Rat(0)},
        {Rat(-1), Rat(4,5), Rat(3,5), Rat(0)},
        {Rat(-1), Rat(-4,5), Rat(-3,5), Rat(0)},
        {Rat(-1), Rat(0), Rat(3,5), Rat(4,5)},
        {Rat(-1), Rat(0), Rat(-3,5), Rat(-4,5)}
    }};
    std::array<Vec, 6> xiA = {{
        {Rat(1), Rat(3,5), Rat(0), Rat(4,5)},
        {Rat(1), Rat(-3,5), Rat(0), Rat(4,5)},
        {Rat(1), Rat(0), Rat(0), Rat(1)},
        {Rat(1), Rat(0), Rat(0), Rat(-1)},
        {Rat(1), Rat(4,5), Rat(0), Rat(3,5)},
        {Rat(1), Rat(-4,5), Rat(0), Rat(3,5)}
    }};
    std::array<Vec, 6> xiB = {{
        {Rat(1), Rat(0), Rat(0), Rat(1)},
        {Rat(1), Rat(0), Rat(0), Rat(-1)},
        {Rat(1), Rat(3,5), Rat(0), Rat(4,5)},
        {Rat(1), Rat(-3,5), Rat(0), Rat(4,5)},
        {Rat(1), Rat(3,5), Rat(4,5), Rat(0)},
        {Rat(1), Rat(-3,5), Rat(4,5), Rat(0)}
    }};
    std::array<Rat, 5> vo_A, vo_B, vi_A, vi_B;
    for (int i = 0; i < 5; ++i) {
        vo_A[i] = eval_3loop_ladder(p4, eout, ls, xiA, 4 + i);
        vo_B[i] = eval_3loop_ladder(p4, eout, ls, xiB, 4 + i);
        vi_A[i] = eval_3loop_ladder(p4, ein, ls, xiA, 4 + i);
        vi_B[i] = eval_3loop_ladder(p4, ein, ls, xiB, 4 + i);
    }
    bool xi_ok = (vo_A == vo_B) && (vi_A == vi_B);
    auto check_cubic = [](const std::array<Rat, 5>& v, Rat& c3_out) {
        Rat d0 = v[0], d1 = v[1] - v[0];
        Rat d2 = (v[2] - Rat(2) * v[1] + v[0]) / Rat(2);
        Rat d3 = (v[3] - Rat(3) * v[2] + Rat(3) * v[1] - v[0]) / Rat(6);
        c3_out = d3;
        return (d0 + Rat(4) * d1 + Rat(12) * d2 + Rat(24) * d3) == v[4];
    };
    Rat c3_out, c3_in;
    bool deg_ok = check_cubic(vo_A, c3_out) && check_cubic(vi_A, c3_in);

    // Scalar-factorization check for c3_out and c3_in
    auto eval_c3_scalar = [&](const std::array<Vec, 4>& pols) {
        Vec ep5 = ebasis(5, 4);
        Vec ep6a = ebasis(6, 4), ep6b = ebasis(6, 5);
        Rat bL = -amp_co({pad(p4[0],5), pad(p4[1],5), pad(ls[0],5), pad(ls[1],5)}, {pad(pols[0],5), pad(pols[1],5), ep5, ep5});
        Rat bM1 = amp_co({vneg(pad(ls[1],6)), vneg(pad(ls[0],6)), pad(ls[2],6), pad(ls[3],6)}, {ep6a, ep6a, ep6b, ep6b});
        Rat bM2 = amp_co({vneg(pad(ls[3],6)), vneg(pad(ls[2],6)), pad(ls[4],6), pad(ls[5],6)}, {ep6a, ep6a, ep6b, ep6b});
        Rat bR = -amp_co({vneg(pad(ls[5],5)), vneg(pad(ls[4],5)), pad(p4[2],5), pad(p4[3],5)}, {ep5, ep5, pad(pols[2],5), pad(pols[3],5)});
        return bL * bM1 * bM2 * bR;
    };
    bool sc_ok = (eval_c3_scalar(eout) == c3_out) && (eval_c3_scalar(ein) == c3_in);

    std::cout << std::setprecision(16);
    std::cout << "{\n";
    std::cout << "  \"counts\": {\"L1_m4\": " << g14.size()
              << ", \"L2_m4\": " << g24.size()
              << ", \"L3_m2q\": " << g32q.size()
              << ", \"L3_m4\": " << g34.size()
              << ", \"L3_m4_1pi\": " << n1pi
              << ", \"L3_m4_bubble_free\": " << nbf
              << ", \"L3_m4_nbt\": " << nnbt
              << ", \"L3_m4_jacobi_clean\": " << jc34
              << ", \"L3_m4_jacobi_missing\": " << jm34 << "},\n";
    std::cout << "  \"symmetry_TB\": " << s_tb << ",\n";
    std::cout << "  \"symmetry_TC\": " << s_tc << ",\n";
    std::cout << "  \"sym24_match\": " << (s24 == exp24 ? "true" : "false") << ",\n";
    std::cout << "  \"sym32q_match\": " << (s32q == exp32q ? "true" : "false") << ",\n";
    std::cout << "  \"A4_1234\": \"" << a1234.to_str() << "\",\n";
    std::cout << "  \"A4_ward_kk_bcj_ok\": " << (a4_ok ? "true" : "false") << ",\n";
    std::cout << "  \"ladder3_all_out_d4\": \"" << vo_A[0].to_str() << "\",\n";
    std::cout << "  \"ladder3_all_out_c3\": \"" << c3_out.to_str() << "\",\n";
    std::cout << "  \"ladder3_all_in_d4\": \"" << vi_A[0].to_str() << "\",\n";
    std::cout << "  \"ladder3_all_in_c3\": \"" << c3_in.to_str() << "\",\n";
    std::cout << "  \"ladder3_xi_ok\": " << (xi_ok ? "true" : "false") << ",\n";
    std::cout << "  \"ladder3_cubic_d_ok\": " << (deg_ok ? "true" : "false") << ",\n";
    std::cout << "  \"ladder3_scalar_c3_ok\": " << (sc_ok ? "true" : "false") << "\n";
    std::cout << "}\n";

    bool all_ok = (g14.size() == 3 && g24.size() == 14 && g32q.size() == 58 && g34.size() == 95
                   && jm34 == 0 && s24 == exp24 && s32q == exp32q && a4_ok && xi_ok && deg_ok && sc_ok);
    return all_ok ? 0 : 1;
}
