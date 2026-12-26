// axe_hk_supercounter_v4_avx512.cpp — AVX-512 Contiguous Row-Span Exact OEIS A383683 h(k) Engine (P0 = 7, {2,3,5})
// Upgrades over v3:
//   - Replaces random-access StateList point-scatters with contiguous (e5, e3) row-span tables.
//   - Every shift (d5, d3, d2) streams sequentially over [lo2..hi2] using auto-vectorized
//     AVX-512 vpminub (64 keys/cycle for N <= 254) / vpminuw (32 keys/cycle for N >= 255).
//   - Row-level dirty tracking (touched_rows: ~1000x fewer entries than touched keys, sequential fill clear).
//   - Zero hard-coded exceptional limits; 100% exact for any N with __uint128_t accumulators.
//
// Build: g++ -O3 -std=c++20 -march=native -fopenmp -funroll-loops axe_hk_supercounter_v4_avx512.cpp -o axe_hk_v4
// Usage: ./axe_hk_v4 <N> [threads] [out_file]

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <omp.h>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using u128 = unsigned __int128;
using u64  = uint64_t;
using u32  = uint32_t;
using u16  = uint16_t;
using u8   = uint8_t;

static string u128_str(u128 v) {
    if (v == 0) return "0";
    string s;
    while (v > 0) { s.push_back(char('0' + int(v % 10))); v /= 10; }
    reverse(s.begin(), s.end());
    return s;
}

struct SmoothKey3 { u16 e2, e3, e5; };
struct ExcPart { int j; u16 s2, s3, s5; vector<pair<int, int>> bp; };
using Sig = vector<pair<int, int>>;

struct Global {
    int N, R2, R2_PAD, R3, R5;
    size_t NROWS, VOL_PAD;
    int max_ord_depth;
    vector<int> large_primes, p_to_lidx, multi_primes;
    vector<vector<SmoothKey3>> first_sm;
    vector<u32> sm_cum_cnt;
    vector<u128> Q_master;
    vector<ExcPart> exc_parts;
};

static Global G;

static int exact_max_coord(int N, int q) {
    vector<int> dp(N + 1, 0);
    for (int j = q; j <= N; j += q) {
        int tmp = j, v = 0;
        while (tmp % q == 0) { tmp /= q; v++; }
        int val = v * (j / q);
        for (int w = j; w <= N; ++w)
            if (dp[w - j] + val > dp[w]) dp[w] = dp[w - j] + val;
    }
    return dp[N] + 1;
}

static void init_global(int N) {
    G.N = N;
    G.R2 = exact_max_coord(N, 2);
    G.R2_PAD = (G.R2 + 63) & ~63; // 64-aligned row stride for AVX-512!
    G.R3 = exact_max_coord(N, 3);
    G.R5 = exact_max_coord(N, 5);
    G.NROWS = (size_t)G.R5 * (size_t)G.R3;
    G.VOL_PAD = G.NROWS * (size_t)G.R2_PAD;

    vector<bool> is_p(N + 1, true);
    is_p[0] = is_p[1] = false;
    for (int i = 2; i * i <= N; ++i)
        if (is_p[i]) for (int j = i * i; j <= N; j += i) is_p[j] = false;

    G.p_to_lidx.assign(N + 1, -1);
    for (int p = 7; p <= N; ++p) {
        if (is_p[p]) {
            G.p_to_lidx[p] = (int)G.large_primes.size();
            G.large_primes.push_back(p);
            if (2 * p <= N) G.multi_primes.push_back(G.p_to_lidx[p]);
        }
    }

    int sum2p = 0, dcnt = 0;
    for (int lidx : G.multi_primes) {
        if (sum2p + 2 * G.large_primes[lidx] > N) break;
        sum2p += 2 * G.large_primes[lidx];
        dcnt++;
    }
    G.max_ord_depth = max(1, dcnt);

    struct SmItem { u16 s2, s3, s5; int w; };
    vector<SmItem> smooth_items;
    for (int j = 2; j <= N; ++j) {
        int rem = j, c2 = 0, c3 = 0, c5 = 0;
        while (rem % 2 == 0) { rem /= 2; c2++; }
        while (rem % 3 == 0) { rem /= 3; c3++; }
        while (rem % 5 == 0) { rem /= 5; c5++; }
        u16 s2 = (u16)(c2 * (j / 2)), s3 = (u16)(c3 * (j / 3)), s5 = (u16)(c5 * (j / 5));
        if (rem == 1) {
            smooth_items.push_back({s2, s3, s5, j});
        } else {
            int tmp = rem, tot_large_mult = 0;
            vector<pair<int, int>> bp;
            for (int lidx = 0; lidx < (int)G.large_primes.size(); ++lidx) {
                int p = G.large_primes[lidx];
                if (p * p > tmp) break;
                int cnt = 0;
                while (tmp % p == 0) { tmp /= p; cnt++; }
                if (cnt) { tot_large_mult += cnt; bp.push_back({lidx, cnt * (j / p)}); }
            }
            if (tmp > 1) {
                int lidx = G.p_to_lidx[tmp];
                assert(lidx >= 0);
                tot_large_mult += 1;
                bp.push_back({lidx, j / tmp});
            }
            if (tot_large_mult >= 2) {
                sort(bp.begin(), bp.end());
                G.exc_parts.push_back({j, s2, s3, s5, bp});
            }
        }
    }

    // Bucketed shortest-path DP for 5-smooth {2, 3, 5}
    u16 INF16 = (u16)(N + 1);
    vector<u16> cost(G.VOL_PAD, INF16);
    auto pack_idx = [&](u16 e5, u16 e3, u16 e2) -> u32 {
        return (u32)(((size_t)e5 * G.R3 + e3) * G.R2_PAD + e2);
    };
    vector<vector<u32>> bkt(N + 1);
    cost[0] = 0;
    bkt[0].push_back(0);
    G.first_sm.resize(N + 1);
    for (int c = 0; c <= N; ++c) {
        for (u32 key : bkt[c]) {
            if (cost[key] != (u16)c) continue;
            u16 e2 = (u16)(key % G.R2_PAD);
            u32 r  = key / G.R2_PAD;
            u16 e3 = (u16)(r % G.R3);
            u16 e5 = (u16)(r / G.R3);
            G.first_sm[c].push_back({e2, e3, e5});
            for (const auto &it : smooth_items) {
                if (c + it.w > N) break;
                u32 nk = pack_idx((u16)(e5 + it.s5), (u16)(e3 + it.s3), (u16)(e2 + it.s2));
                if (cost[nk] > (u16)(c + it.w)) {
                    cost[nk] = (u16)(c + it.w);
                    bkt[c + it.w].push_back(nk);
                }
            }
        }
        vector<u32>().swap(bkt[c]);
    }
    G.sm_cum_cnt.resize(N + 1);
    u32 acc = 0;
    for (int c = 0; c <= N; ++c) { acc += (u32)G.first_sm[c].size(); G.sm_cum_cnt[c] = acc; }

    G.Q_master.assign(N + 1, 0);
    G.Q_master[0] = 1;
    for (int p : G.large_primes)
        for (int i = N; i >= p; --i) G.Q_master[i] += G.Q_master[i - p];
}

static bool has_exc_subpattern(const Sig &sig) {
    for (const auto &ep : G.exc_parts) {
        bool ok = true;
        size_t si = 0;
        for (auto [pl, req] : ep.bp) {
            while (si < sig.size() && sig[si].first < pl) ++si;
            if (si == sig.size() || sig[si].first != pl || sig[si].second < req) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

static int ord_mass_of(const Sig &sig) {
    int s = 0;
    for (auto [pl, b] : sig) s += G.large_primes[pl] * b;
    return s;
}

static inline void q_div(vector<u128> &Q, int p, int max_deg) {
    for (int i = p; i <= max_deg; ++i) Q[i] -= Q[i - p];
}
static inline void q_mul(vector<u128> &Q, int p, int max_deg) {
    for (int i = max_deg; i >= p; --i) Q[i] += Q[i - p];
}

template<typename CostT>
struct Engine {
    CostT INF;

    struct RowMeta {
        u16 e5, e3, lo2, hi2;
        CostT min_c;
        u32 off;
    };
    struct RowTable {
        vector<RowMeta> rows;
        vector<CostT> data;
    };

    struct WorkGrid {
        vector<CostT> grid;
        vector<u16> row_lo, row_hi;
        vector<u32> touched_rows;
        void ensure_alloc(CostT inf_v) {
            if (grid.empty()) {
                grid.assign(G.VOL_PAD, inf_v);
                row_lo.assign(G.NROWS, 0xffffu);
                row_hi.assign(G.NROWS, 0u);
            }
        }
        void clear(CostT inf_v) {
            for (u32 dr : touched_rows) {
                u16 lo = row_lo[dr], hi = row_hi[dr];
                CostT *dp = grid.data() + (size_t)dr * G.R2_PAD + lo;
                fill(dp, dp + (hi - lo + 1), inf_v);
                row_lo[dr] = 0xffffu;
            }
            touched_rows.clear();
        }
    };

    RowTable root_rt;

    struct ThreadCtx {
        vector<u128> delta;
        vector<WorkGrid> pool;
        void init(int max_d) {
            delta.assign(G.N + 1, 0);
            pool.resize(max_d);
        }
        WorkGrid &get(int d, CostT inf_v) {
            pool[d].ensure_alloc(inf_v);
            return pool[d];
        }
    };

    // Contiguous AVX-512 auto-vectorized shift-min: dst[x + shift] = min(dst[x + shift], src[x] + add_cost)
    static inline void apply_shift(WorkGrid &dst, const RowTable &src,
                                   u16 d5, u16 d3, u16 d2, CostT rem_cap) {
        const CostT * __restrict sdata = src.data.data();
        CostT * __restrict dgrid = dst.grid.data();
        const int R3 = G.R3, R5 = G.R5, R2 = G.R2;
        const size_t R2P = (size_t)G.R2_PAD;
        for (const auto &rw : src.rows) {
            if (rw.min_c > rem_cap) continue;
            int ne5 = (int)rw.e5 + (int)d5;
            int ne3 = (int)rw.e3 + (int)d3;
            int nl_i = (int)rw.lo2 + (int)d2;
            if (ne5 >= R5 || ne3 >= R3 || nl_i >= R2) continue;
            int len = (int)(rw.hi2 - rw.lo2 + 1);
            if (nl_i + len > R2) len = R2 - nl_i;
            u32 dr = (u32)ne5 * (u32)R3 + (u32)ne3;
            u16 nl = (u16)nl_i;
            u16 nh = (u16)(nl_i + len - 1);
            if (dst.row_lo[dr] == 0xffffu) {
                dst.touched_rows.push_back(dr);
                dst.row_lo[dr] = nl;
                dst.row_hi[dr] = nh;
            } else {
                if (nl < dst.row_lo[dr]) dst.row_lo[dr] = nl;
                if (nh > dst.row_hi[dr]) dst.row_hi[dr] = nh;
            }
            CostT * __restrict dp = dgrid + (size_t)dr * R2P + nl;
            const CostT * __restrict sp = sdata + rw.off;
            for (int i = 0; i < len; ++i) {
                CostT v = sp[i];
                if (v < dp[i]) dp[i] = v;
            }
        }
    }

    // Same, adding a constant fixed_cost to src values (for multi-realization exc merge!)
    inline void apply_shift_add(WorkGrid &dst, const RowTable &src,
                                u16 d5, u16 d3, u16 d2, CostT fixed_cost) const {
        const CostT rem_cap = (CostT)(G.N - (int)fixed_cost);
        const CostT * __restrict sdata = src.data.data();
        CostT * __restrict dgrid = dst.grid.data();
        const int R3 = G.R3, R5 = G.R5, R2 = G.R2;
        const size_t R2P = (size_t)G.R2_PAD;
        for (const auto &rw : src.rows) {
            if (rw.min_c > rem_cap) continue;
            int ne5 = (int)rw.e5 + (int)d5;
            int ne3 = (int)rw.e3 + (int)d3;
            int nl_i = (int)rw.lo2 + (int)d2;
            if (ne5 >= R5 || ne3 >= R3 || nl_i >= R2) continue;
            int len = (int)(rw.hi2 - rw.lo2 + 1);
            if (nl_i + len > R2) len = R2 - nl_i;
            u32 dr = (u32)ne5 * (u32)R3 + (u32)ne3;
            u16 nl = (u16)nl_i;
            u16 nh = (u16)(nl_i + len - 1);
            if (dst.row_lo[dr] == 0xffffu) {
                dst.touched_rows.push_back(dr);
                dst.row_lo[dr] = nl;
                dst.row_hi[dr] = nh;
            } else {
                if (nl < dst.row_lo[dr]) dst.row_lo[dr] = nl;
                if (nh > dst.row_hi[dr]) dst.row_hi[dr] = nh;
            }
            CostT * __restrict dp = dgrid + (size_t)dr * R2P + nl;
            const CostT * __restrict sp = sdata + rw.off;
            for (int i = 0; i < len; ++i) {
                CostT sv = sp[i];
                if (sv <= rem_cap) {
                    CostT tv = (CostT)(sv + fixed_cost);
                    if (tv < dp[i]) dp[i] = tv;
                }
            }
        }
    }

    RowTable pack_rows(const WorkGrid &src, CostT rem_cap) const {
        RowTable rt;
        rt.rows.reserve(src.touched_rows.size());
        size_t est_data = 0;
        for (u32 dr : src.touched_rows) est_data += (src.row_hi[dr] - src.row_lo[dr] + 1);
        rt.data.reserve(est_data);
        const CostT *g = src.grid.data();
        const size_t R2P = (size_t)G.R2_PAD;
        for (u32 dr : src.touched_rows) {
            u16 lo = src.row_lo[dr], hi = src.row_hi[dr];
            const CostT *rp = g + (size_t)dr * R2P;
            u16 nlo = hi + 1, nhi = 0;
            CostT mc = INF;
            for (u16 j = lo; j <= hi; ++j) {
                CostT c = rp[j];
                if (c <= rem_cap) {
                    if (nlo > hi) nlo = j;
                    nhi = j;
                    if (c < mc) mc = c;
                }
            }
            if (nlo <= hi) {
                u32 off = (u32)rt.data.size();
                rt.data.insert(rt.data.end(), rp + nlo, rp + nhi + 1);
                rt.rows.push_back({(u16)(dr / G.R3), (u16)(dr % G.R3), nlo, nhi, mc, off});
            }
        }
        return rt;
    }

    void add_histogram_rt(vector<u128> &delta, const RowTable &rt, int used, const vector<u128> &Q) const {
        int rem = G.N - used;
        vector<u32> h(rem + 1, 0);
        const CostT *sd = rt.data.data();
        for (const auto &rw : rt.rows) {
            if (rw.min_c > (CostT)rem) continue;
            const CostT *sp = sd + rw.off;
            int len = (int)(rw.hi2 - rw.lo2 + 1);
            for (int i = 0; i < len; ++i) {
                CostT c = sp[i];
                if (c <= (CostT)rem) h[c]++;
            }
        }
        for (int c = 0; c <= rem; ++c) {
            if (!h[c]) continue;
            u128 hu = h[c];
            int max_q = rem - c;
            for (int q = 0; q <= max_q; ++q)
                if (Q[q]) delta[used + c + q] += hu * Q[q];
        }
    }

    void add_histogram_grid(vector<u128> &delta, const WorkGrid &wg, int used, const vector<u128> &Q) const {
        int rem = G.N - used;
        vector<u32> h(rem + 1, 0);
        const CostT *g = wg.grid.data();
        const size_t R2P = (size_t)G.R2_PAD;
        for (u32 dr : wg.touched_rows) {
            u16 lo = wg.row_lo[dr], hi = wg.row_hi[dr];
            const CostT *rp = g + (size_t)dr * R2P;
            for (u16 j = lo; j <= hi; ++j) {
                CostT c = rp[j];
                if (c <= (CostT)rem) h[c]++;
            }
        }
        for (int c = 0; c <= rem; ++c) {
            if (!h[c]) continue;
            u128 hu = h[c];
            int max_q = rem - c;
            for (int q = 0; q <= max_q; ++q)
                if (Q[q]) delta[used + c + q] += hu * Q[q];
        }
    }

    void dfs_ord(int depth, int start_mi, int used, const RowTable &parent,
                 Sig &cur_sig, vector<u128> &Q, ThreadCtx &ctx) const {
        if (has_exc_subpattern(cur_sig)) return;
        add_histogram_rt(ctx.delta, parent, used, Q);

        auto &wg = ctx.get(depth, INF);
        for (int mi = start_mi; mi < (int)G.multi_primes.size(); ++mi) {
            int lidx = G.multi_primes[mi];
            int p = G.large_primes[lidx];
            if (used + 2 * p > G.N) break;

            q_div(Q, p, G.N);
            int rem_first = G.N - used - 2 * p;
            apply_shift(wg, parent, 0, 0, 0, (CostT)rem_first);

            for (int m = 2; used + p * m <= G.N; ++m) {
                cur_sig.push_back({lidx, m});
                if (has_exc_subpattern(cur_sig)) { cur_sig.pop_back(); break; }

                int rem_m = G.N - used - p * m;
                for (const auto &sk : G.first_sm[m]) {
                    apply_shift(wg, parent, (u16)(p * sk.e5), (u16)(p * sk.e3), (u16)(p * sk.e2), (CostT)rem_m);
                }

                bool can_rec = (mi + 1 < (int)G.multi_primes.size() &&
                                used + p * m + 2 * G.large_primes[G.multi_primes[mi + 1]] <= G.N);
                if (!can_rec) {
                    add_histogram_grid(ctx.delta, wg, used + p * m, Q);
                } else {
                    RowTable child_rt = pack_rows(wg, (CostT)rem_m);
                    dfs_ord(depth + 1, mi + 1, used + p * m, child_rt, cur_sig, Q, ctx);
                }
                cur_sig.pop_back();
            }

            wg.clear(INF);
            q_mul(Q, p, G.N);
        }
    }

    void dfs_exc_single(int depth, int lidx_start, int used, const Sig &base_sig,
                        const RowTable &parent, Sig &cur_sig, vector<u128> &Q,
                        const set<Sig> &multi_sigs, ThreadCtx &ctx) const {
        if (multi_sigs.find(cur_sig) == multi_sigs.end()) {
            add_histogram_rt(ctx.delta, parent, used, Q);
        }

        auto &wg = ctx.get(depth, INF);
        for (int lidx = lidx_start; lidx < (int)G.large_primes.size(); ++lidx) {
            int p = G.large_primes[lidx];
            if (used + p > G.N) break;
            bool in_base = false;
            for (auto [k, v] : base_sig) if (k == lidx) { in_base = true; break; }
            int m_min = in_base ? 1 : 2;
            if (used + p * m_min > G.N) continue;

            if (!in_base) q_div(Q, p, G.N);
            int rem_first = G.N - used - p * m_min;
            apply_shift(wg, parent, 0, 0, 0, (CostT)rem_first);

            int sig_pos = -1;
            for (int i = 0; i < (int)cur_sig.size(); ++i)
                if (cur_sig[i].first == lidx) { sig_pos = i; break; }
            Sig saved_sig = cur_sig;

            for (int m = m_min; used + p * m <= G.N; ++m) {
                int rem_m = G.N - used - p * m;
                if (m >= 2) {
                    for (const auto &sk : G.first_sm[m]) {
                        apply_shift(wg, parent, (u16)(p * sk.e5), (u16)(p * sk.e3), (u16)(p * sk.e2), (CostT)rem_m);
                    }
                }
                cur_sig = saved_sig;
                if (sig_pos >= 0) cur_sig[sig_pos].second += m;
                else { cur_sig.push_back({lidx, m}); sort(cur_sig.begin(), cur_sig.end()); }

                bool can_rec = false;
                for (int nl = lidx + 1; nl < (int)G.large_primes.size(); ++nl) {
                    int np = G.large_primes[nl];
                    if (used + p * m + np > G.N) break;
                    bool nb = false;
                    for (auto [k, v] : base_sig) if (k == nl) { nb = true; break; }
                    if (used + p * m + np * (nb ? 1 : 2) <= G.N) { can_rec = true; break; }
                }

                if (!can_rec) {
                    if (multi_sigs.find(cur_sig) == multi_sigs.end()) {
                        add_histogram_grid(ctx.delta, wg, used + p * m, Q);
                    }
                } else {
                    RowTable child_rt = pack_rows(wg, (CostT)rem_m);
                    dfs_exc_single(depth + 1, lidx + 1, used + p * m, base_sig, child_rt,
                                   cur_sig, Q, multi_sigs, ctx);
                }
            }

            cur_sig = saved_sig;
            wg.clear(INF);
            if (!in_base) q_mul(Q, p, G.N);
        }
    }

    struct ExcRealization { u16 s5, s3, s2; int base_used; vector<pair<int, int>> ord_adds; };

    static void enum_exc_multisets(int pos, int used, u16 s5, u16 s3, u16 s2, Sig &sig,
                                   vector<tuple<Sig, u16, u16, u16, int>> &out) {
        if (!sig.empty()) out.push_back({sig, s5, s3, s2, used});
        for (int i = pos; i < (int)G.exc_parts.size(); ++i) {
            const auto &ep = G.exc_parts[i];
            if (used + ep.j > G.N) continue;
            Sig nsig = sig;
            for (auto [pl, add] : ep.bp) {
                bool found = false;
                for (auto &[k, v] : nsig) if (k == pl) { v += add; found = true; break; }
                if (!found) nsig.push_back({pl, add});
            }
            sort(nsig.begin(), nsig.end());
            enum_exc_multisets(i, used + ep.j, (u16)(s5 + ep.s5), (u16)(s3 + ep.s3), (u16)(s2 + ep.s2), nsig, out);
        }
    }

    static void collect_exc_sigs(int lidx_start, int used, const Sig &base_sig,
                                 u16 bs5, u16 bs3, u16 bs2, int base_used,
                                 Sig &cur_sig, vector<pair<int, int>> &ord_adds,
                                 map<Sig, vector<ExcRealization>> &exc_groups) {
        exc_groups[cur_sig].push_back({bs5, bs3, bs2, base_used, ord_adds});
        for (int lidx = lidx_start; lidx < (int)G.large_primes.size(); ++lidx) {
            int p = G.large_primes[lidx];
            if (used + p > G.N) break;
            bool in_base = false;
            for (auto [k, v] : base_sig) if (k == lidx) { in_base = true; break; }
            int m_min = in_base ? 1 : 2;
            if (used + p * m_min > G.N) continue;
            for (int m = m_min; used + p * m <= G.N; ++m) {
                Sig nsig = cur_sig;
                bool found = false;
                for (auto &[k, v] : nsig) if (k == lidx) { v += m; found = true; break; }
                if (!found) { nsig.push_back({lidx, m}); sort(nsig.begin(), nsig.end()); }
                ord_adds.push_back({lidx, m});
                collect_exc_sigs(lidx + 1, used + p * m, base_sig, bs5, bs3, bs2, base_used,
                                 nsig, ord_adds, exc_groups);
                ord_adds.pop_back();
            }
        }
    }

    vector<u128> run(int threads) {
        INF = (CostT)(G.N + 1);
        auto t0 = chrono::steady_clock::now();

        // Build root_rt from G.first_sm
        {
            WorkGrid wg;
            wg.ensure_alloc(INF);
            for (int c = 0; c <= G.N; ++c) {
                for (const auto &sk : G.first_sm[c]) {
                    u32 dr = (u32)sk.e5 * (u32)G.R3 + (u32)sk.e3;
                    if (wg.row_lo[dr] == 0xffffu) {
                        wg.touched_rows.push_back(dr);
                        wg.row_lo[dr] = wg.row_hi[dr] = sk.e2;
                    } else {
                        if (sk.e2 < wg.row_lo[dr]) wg.row_lo[dr] = sk.e2;
                        if (sk.e2 > wg.row_hi[dr]) wg.row_hi[dr] = sk.e2;
                    }
                    wg.grid[(size_t)dr * G.R2_PAD + sk.e2] = (CostT)c;
                }
            }
            root_rt = pack_rows(wg, (CostT)G.N);
        }

        vector<u128> global_delta(G.N + 1, 0);
        // Empty core sig
        for (int c = 0; c <= G.N; ++c) {
            u32 h = (u32)G.first_sm[c].size();
            if (!h) continue;
            u128 hu = h;
            for (int q = 0; q <= G.N - c; ++q)
                if (G.Q_master[q]) global_delta[c + q] += hu * G.Q_master[q];
        }

        vector<ThreadCtx> ctxs(threads);
        for (int tid = 0; tid < threads; ++tid) ctxs[tid].init(G.max_ord_depth + 3);

        // === PHASE 1: PARALLEL S_ord (Parallel Level-1 -> Parallel Level-2 -> Dynamic DFS) ===
        struct SubTask { int next_mi; int used; Sig sig; RowTable rt; };
        vector<vector<SubTask>> lvl1_per_thr(threads);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto &wg = ctxs[tid].get(0, INF);
            #pragma omp for schedule(dynamic, 1)
            for (int mi = 0; mi < (int)G.multi_primes.size(); ++mi) {
                int lidx = G.multi_primes[mi];
                int p = G.large_primes[lidx];
                if (2 * p > G.N) continue;
                apply_shift(wg, root_rt, 0, 0, 0, (CostT)(G.N - 2 * p));
                for (int m = 2; p * m <= G.N; ++m) {
                    Sig s1 = {{lidx, m}};
                    if (has_exc_subpattern(s1)) break;
                    int rem_m = G.N - p * m;
                    for (const auto &sk : G.first_sm[m])
                        apply_shift(wg, root_rt, (u16)(p * sk.e5), (u16)(p * sk.e3), (u16)(p * sk.e2), (CostT)rem_m);
                    RowTable rt = pack_rows(wg, (CostT)rem_m);
                    lvl1_per_thr[tid].push_back({mi + 1, p * m, std::move(s1), std::move(rt)});
                }
                wg.clear(INF);
            }
        }
        vector<SubTask> lvl1_tasks;
        for (int tid = 0; tid < threads; ++tid)
            for (auto &tk : lvl1_per_thr[tid]) lvl1_tasks.push_back(std::move(tk));
        lvl1_per_thr.clear();
        sort(lvl1_tasks.begin(), lvl1_tasks.end(), [](const SubTask &a, const SubTask &b) {
            return a.used < b.used;
        });

        vector<vector<SubTask>> lvl2_per_thr(threads);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto &wg = ctxs[tid].get(0, INF);
            vector<u128> Q = G.Q_master;
            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < (int)lvl1_tasks.size(); ++ti) {
                auto &t1 = lvl1_tasks[ti];
                int p1 = G.large_primes[t1.sig[0].first];
                q_div(Q, p1, G.N);
                if (t1.used * 3 > G.N) {
                    Sig cs = t1.sig;
                    dfs_ord(0, t1.next_mi, t1.used, t1.rt, cs, Q, ctxs[tid]);
                } else {
                    add_histogram_rt(ctxs[tid].delta, t1.rt, t1.used, Q);
                    for (int mi = t1.next_mi; mi < (int)G.multi_primes.size(); ++mi) {
                        int lidx = G.multi_primes[mi];
                        int p = G.large_primes[lidx];
                        if (t1.used + 2 * p > G.N) break;
                        apply_shift(wg, t1.rt, 0, 0, 0, (CostT)(G.N - t1.used - 2 * p));
                        for (int m = 2; t1.used + p * m <= G.N; ++m) {
                            Sig s2 = t1.sig;
                            s2.push_back({lidx, m});
                            if (has_exc_subpattern(s2)) break;
                            int rem_m = G.N - t1.used - p * m;
                            for (const auto &sk : G.first_sm[m])
                                apply_shift(wg, t1.rt, (u16)(p * sk.e5), (u16)(p * sk.e3), (u16)(p * sk.e2), (CostT)rem_m);
                            RowTable rt = pack_rows(wg, (CostT)rem_m);
                            lvl2_per_thr[tid].push_back({mi + 1, t1.used + p * m, std::move(s2), std::move(rt)});
                        }
                        wg.clear(INF);
                    }
                }
                q_mul(Q, p1, G.N);
                t1.rt = RowTable{};
            }
        }
        lvl1_tasks.clear();
        vector<SubTask> lvl2_tasks;
        for (int tid = 0; tid < threads; ++tid)
            for (auto &tk : lvl2_per_thr[tid]) lvl2_tasks.push_back(std::move(tk));
        lvl2_per_thr.clear();
        sort(lvl2_tasks.begin(), lvl2_tasks.end(), [](const SubTask &a, const SubTask &b) {
            return a.used < b.used;
        });
        auto t1 = chrono::steady_clock::now();

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            vector<u128> Q = G.Q_master;
            #pragma omp for schedule(dynamic, 1)
            for (int ti = 0; ti < (int)lvl2_tasks.size(); ++ti) {
                auto &tk = lvl2_tasks[ti];
                for (auto [pl, _] : tk.sig) q_div(Q, G.large_primes[pl], G.N);
                Sig cur_sig = tk.sig;
                dfs_ord(0, tk.next_mi, tk.used, tk.rt, cur_sig, Q, ctxs[tid]);
                for (auto [pl, _] : tk.sig) q_mul(Q, G.large_primes[pl], G.N);
                tk.rt = RowTable{};
            }
        }
        lvl2_tasks.clear();
        for (int tid = 0; tid < threads; ++tid) {
            for (int c = 0; c <= G.N; ++c) global_delta[c] += ctxs[tid].delta[c];
            ctxs[tid].delta.assign(G.N + 1, 0);
        }
        auto t2 = chrono::steady_clock::now();

        // === PHASE 2: S_exc INDEXING ===
        vector<tuple<Sig, u16, u16, u16, int>> base_excs;
        { Sig tmp; enum_exc_multisets(0, 0, 0, 0, 0, tmp, base_excs); }
        map<Sig, vector<ExcRealization>> exc_groups;
        for (const auto &[bsig, bs5, bs3, bs2, bused] : base_excs) {
            Sig csig = bsig;
            vector<pair<int, int>> oadds;
            collect_exc_sigs(0, bused, bsig, bs5, bs3, bs2, bused, csig, oadds, exc_groups);
        }

        set<Sig> multi_sigs;
        vector<Sig> multi_sig_vec;
        for (auto &[sig, reals] : exc_groups) {
            if (ord_mass_of(sig) <= G.N) reals.push_back({0, 0, 0, 0, sig});
            if (reals.size() >= 2) {
                multi_sigs.insert(sig);
                multi_sig_vec.push_back(sig);
            }
        }
        auto t3 = chrono::steady_clock::now();

        // === PHASE 3: PARALLEL SINGLE-REALIZATION S_exc ===
        struct ExcSubTask { int next_lidx; int used; Sig base_sig; Sig cur_sig; RowTable rt; };
        vector<vector<ExcSubTask>> exc_sub_per_thr(threads);
        sort(base_excs.begin(), base_excs.end(), [](const auto &a, const auto &b) {
            return get<4>(a) < get<4>(b);
        });

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto &wg = ctxs[tid].get(0, INF);
            vector<u128> Q = G.Q_master;
            #pragma omp for schedule(dynamic, 1)
            for (int bi = 0; bi < (int)base_excs.size(); ++bi) {
                const auto &[bsig, bs5, bs3, bs2, bused] = base_excs[bi];
                bool any_ord = false;
                for (int nl = 0; nl < (int)G.large_primes.size(); ++nl) {
                    int np = G.large_primes[nl];
                    if (bused + np > G.N) break;
                    bool nb = false;
                    for (auto [k, v] : bsig) if (k == nl) { nb = true; break; }
                    if (bused + np * (nb ? 1 : 2) <= G.N) { any_ord = true; break; }
                }
                for (auto [pl, _] : bsig) q_div(Q, G.large_primes[pl], G.N);
                if (!any_ord) {
                    if (multi_sigs.find(bsig) == multi_sigs.end()) {
                        int rem = G.N - bused;
                        for (int c = 0; c <= rem; ++c) {
                            u32 h = (u32)G.first_sm[c].size();
                            if (!h) continue;
                            u128 hu = h;
                            for (int q = 0; q <= rem - c; ++q)
                                if (Q[q]) ctxs[tid].delta[bused + c + q] += hu * Q[q];
                        }
                    }
                } else if (bused * 2 > G.N) {
                    // Build tight sub-table of root_rt up to rem = N - bused
                    int rem = G.N - bused;
                    apply_shift(wg, root_rt, 0, 0, 0, (CostT)rem);
                    RowTable base_rt = pack_rows(wg, (CostT)rem);
                    wg.clear(INF);
                    Sig csig = bsig;
                    dfs_exc_single(0, 0, bused, bsig, base_rt, csig, Q, multi_sigs, ctxs[tid]);
                } else {
                    if (multi_sigs.find(bsig) == multi_sigs.end()) {
                        int rem = G.N - bused;
                        for (int c = 0; c <= rem; ++c) {
                            u32 h = (u32)G.first_sm[c].size();
                            if (!h) continue;
                            u128 hu = h;
                            for (int q = 0; q <= rem - c; ++q)
                                if (Q[q]) ctxs[tid].delta[bused + c + q] += hu * Q[q];
                        }
                    }
                    for (int lidx = 0; lidx < (int)G.large_primes.size(); ++lidx) {
                        int p = G.large_primes[lidx];
                        if (bused + p > G.N) break;
                        bool in_base = false;
                        for (auto [k, v] : bsig) if (k == lidx) { in_base = true; break; }
                        int m_min = in_base ? 1 : 2;
                        if (bused + p * m_min > G.N) continue;

                        apply_shift(wg, root_rt, 0, 0, 0, (CostT)(G.N - bused - p * m_min));
                        int sig_pos = -1;
                        for (int i = 0; i < (int)bsig.size(); ++i)
                            if (bsig[i].first == lidx) { sig_pos = i; break; }

                        for (int m = m_min; bused + p * m <= G.N; ++m) {
                            int rem_m = G.N - bused - p * m;
                            if (m >= 2) {
                                for (const auto &sk : G.first_sm[m])
                                    apply_shift(wg, root_rt, (u16)(p * sk.e5), (u16)(p * sk.e3), (u16)(p * sk.e2), (CostT)rem_m);
                            }
                            Sig cs = bsig;
                            if (sig_pos >= 0) cs[sig_pos].second += m;
                            else { cs.push_back({lidx, m}); sort(cs.begin(), cs.end()); }
                            RowTable rt = pack_rows(wg, (CostT)rem_m);
                            exc_sub_per_thr[tid].push_back({lidx + 1, bused + p * m, bsig, std::move(cs), std::move(rt)});
                        }
                        wg.clear(INF);
                    }
                }
                for (auto [pl, _] : bsig) q_mul(Q, G.large_primes[pl], G.N);
            }
        }
        vector<ExcSubTask> exc_subs;
        for (int tid = 0; tid < threads; ++tid)
            for (auto &st : exc_sub_per_thr[tid]) exc_subs.push_back(std::move(st));
        exc_sub_per_thr.clear();
        sort(exc_subs.begin(), exc_subs.end(), [](const ExcSubTask &a, const ExcSubTask &b) {
            return a.used < b.used;
        });

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            vector<u128> Q = G.Q_master;
            #pragma omp for schedule(dynamic, 1)
            for (int ei = 0; ei < (int)exc_subs.size(); ++ei) {
                auto &st = exc_subs[ei];
                for (auto [pl, _] : st.cur_sig) q_div(Q, G.large_primes[pl], G.N);
                Sig cs = st.cur_sig;
                dfs_exc_single(0, st.next_lidx, st.used, st.base_sig, st.rt, cs, Q, multi_sigs, ctxs[tid]);
                for (auto [pl, _] : st.cur_sig) q_mul(Q, G.large_primes[pl], G.N);
                st.rt = RowTable{};
            }
        }
        exc_subs.clear();
        for (int tid = 0; tid < threads; ++tid) {
            for (int c = 0; c <= G.N; ++c) global_delta[c] += ctxs[tid].delta[c];
            ctxs[tid].delta.assign(G.N + 1, 0);
        }
        auto t4 = chrono::steady_clock::now();

        // === PHASE 4: PARALLEL AVX-512 MULTI-REALIZATION S_exc MERGER ===
        sort(multi_sig_vec.begin(), multi_sig_vec.end(), [&](const Sig &a, const Sig &b) {
            int ma = G.N, mb = G.N;
            for (const auto &er : exc_groups[a]) {
                int u = er.base_used; for (auto [pl, m] : er.ord_adds) u += G.large_primes[pl] * m;
                ma = min(ma, u);
            }
            for (const auto &er : exc_groups[b]) {
                int u = er.base_used; for (auto [pl, m] : er.ord_adds) u += G.large_primes[pl] * m;
                mb = min(mb, u);
            }
            return ma < mb;
        });

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto &best_wg = ctxs[tid].get(0, INF);
            auto &work_wg = ctxs[tid].get(1, INF);
            vector<u128> Q = G.Q_master;

            #pragma omp for schedule(dynamic, 1)
            for (int si = 0; si < (int)multi_sig_vec.size(); ++si) {
                const Sig &sig = multi_sig_vec[si];
                for (const auto &er : exc_groups[sig]) {
                    int tot_fixed = er.base_used;
                    for (auto [pl, m] : er.ord_adds) tot_fixed += G.large_primes[pl] * m;
                    if (tot_fixed > G.N) continue;
                    int rem = G.N - tot_fixed;

                    bool any_m2 = false;
                    for (auto [pl, m] : er.ord_adds) if (m >= 2) { any_m2 = true; break; }
                    if (!any_m2) {
                        apply_shift_add(best_wg, root_rt, er.s5, er.s3, er.s2, (CostT)tot_fixed);
                        continue;
                    }

                    auto adds = er.ord_adds;
                    sort(adds.begin(), adds.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
                    apply_shift(work_wg, root_rt, er.s5, er.s3, er.s2, (CostT)rem);
                    RowTable cur_rt = pack_rows(work_wg, (CostT)rem);
                    work_wg.clear(INF);

                    for (auto [pl, m] : adds) {
                        if (m <= 1) continue;
                        int p = G.large_primes[pl];
                        for (int cm = 0; cm <= m; ++cm)
                            for (const auto &sk : G.first_sm[cm])
                                apply_shift(work_wg, cur_rt, (u16)(p * sk.e5), (u16)(p * sk.e3), (u16)(p * sk.e2), (CostT)rem);
                        cur_rt = pack_rows(work_wg, (CostT)rem);
                        work_wg.clear(INF);
                    }
                    apply_shift_add(best_wg, cur_rt, 0, 0, 0, (CostT)tot_fixed);
                }

                for (auto [pl, _] : sig) q_div(Q, G.large_primes[pl], G.N);
                add_histogram_grid(ctxs[tid].delta, best_wg, 0, Q);
                best_wg.clear(INF);
                for (auto [pl, _] : sig) q_mul(Q, G.large_primes[pl], G.N);
            }
        }
        for (int tid = 0; tid < threads; ++tid)
            for (int c = 0; c <= G.N; ++c) global_delta[c] += ctxs[tid].delta[c];
        auto t5 = chrono::steady_clock::now();

        cerr << "[v4 AVX512 P0=7] N=" << G.N << " thr=" << threads
             << " VOL=" << G.VOL_PAD << " (" << (G.VOL_PAD * sizeof(CostT) / 1e6) << "MB/grid)"
             << " | lvl12=" << chrono::duration<double>(t1 - t0).count() << "s"
             << " ord_dfs=" << chrono::duration<double>(t2 - t1).count() << "s"
             << " exc_idx=" << chrono::duration<double>(t3 - t2).count() << "s"
             << " exc_1r=" << chrono::duration<double>(t4 - t3).count() << "s"
             << " exc_mr=" << chrono::duration<double>(t5 - t4).count() << "s (" << multi_sig_vec.size() << "/" << exc_groups.size() << " multi)"
             << " TOTAL=" << chrono::duration<double>(t5 - t0).count() << "s\n";
        return global_delta;
    }
};

int main(int argc, char **argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 160;
    int threads = (argc > 2) ? atoi(argv[2]) : min(16, omp_get_max_threads());
    string out_file = (argc > 3) ? argv[3] : "";
    omp_set_num_threads(threads);

    auto ti0 = chrono::steady_clock::now();
    init_global(N);
    auto ti1 = chrono::steady_clock::now();
    cerr << "[v4 AVX512 P0=7] init=" << chrono::duration<double>(ti1 - ti0).count()
         << "s R=(" << G.R2 << "/" << G.R2_PAD << "," << G.R3 << "," << G.R5 << ") nrows=" << G.NROWS
         << " |S5(N)|=" << G.sm_cum_cnt[N] << " exc_parts=" << G.exc_parts.size()
         << " max_depth=" << G.max_ord_depth << "\n";

    vector<u128> delta;
    if (N <= 254) { Engine<u8> eng; delta = eng.run(threads); }
    else          { Engine<u16> eng; delta = eng.run(threads); }

    ostream *os = &cout;
    ofstream fout;
    if (!out_file.empty()) { fout.open(out_file); os = &fout; }
    u128 h = 0;
    for (int c = 0; c <= N; ++c) {
        h += delta[c];
        (*os) << c << ' ' << u128_str(h) << '\n';
    }
    return 0;
}
