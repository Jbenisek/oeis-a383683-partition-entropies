// axe_hk_p11_dualcheck.cpp — Completely Independent Exact Dual-Verifier for OEIS A383683 (P0 = 11, {2,3,5,7})
// Valid for ALL N <= 241 (where all exceptional parts with >=2 prime factors >=11 are {121,143,169,187,209,221},
// 100% pairwise disjoint and disjoint from all ordinary sectors since min collision mass is 2*121 = 242!).
// Uses 1-bit packed seen bitset + exact singleton-prime polynomial Q(x) = prod_{p>=11}(1+x^p) + OpenMP!
//
// Build: g++ -O3 -std=c++20 -march=native -fopenmp axe_hk_p11_dualcheck.cpp -o axe_hk_p11
// Usage: ./axe_hk_p11 <N <= 241> [threads] [out_file]

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <string>
#include <utility>
#include <vector>

using namespace std;
using u128 = unsigned __int128;
using u64  = uint64_t;
using u32  = uint32_t;
using u8   = uint8_t;

static string u128_str(u128 v) {
    if (v == 0) return "0";
    string s;
    while (v > 0) { s.push_back(char('0' + int(v % 10))); v /= 10; }
    reverse(s.begin(), s.end());
    return s;
}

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

static int N_G;
static u64 VOL_G;
static vector<int> large_p, multi_p;
static vector<vector<u64>> first7;
static vector<u128> Q_master;

static inline void q_div(vector<u128> &Q, int p) {
    for (int i = p; i <= N_G; ++i) Q[i] -= Q[i - p];
}
static inline void q_mul(vector<u128> &Q, int p) {
    for (int i = N_G; i >= p; --i) Q[i] += Q[i - p];
}

struct TaskP11 {
    int next_mi;
    int used;
    int p1;
    vector<u64> offsets;
};

static void dfs_p11(int start_mi, int used, const vector<u64> &offsets,
                    vector<u128> &Q, vector<u128> &delta,
                    vector<u64> &seen_bits, vector<u64> &touched) {
    int rem = N_G - used;
    touched.clear();
    for (int c = 0; c <= rem; ++c) {
        u32 h = 0;
        for (u64 sh : offsets) {
            for (u64 key : first7[c]) {
                u64 s = sh + key;
                u64 w = s >> 6, bit = 1ULL << (s & 63);
                if (!(seen_bits[w] & bit)) {
                    seen_bits[w] |= bit;
                    touched.push_back(s);
                    h++;
                }
            }
        }
        if (h) {
            u128 hu = h;
            int max_q = rem - c;
            for (int q = 0; q <= max_q; ++q)
                if (Q[q]) delta[used + c + q] += hu * Q[q];
        }
    }
    for (u64 s : touched) seen_bits[s >> 6] = 0;
    touched.clear();

    for (int mi = start_mi; mi < (int)multi_p.size(); ++mi) {
        int p = multi_p[mi];
        if (used + 2 * p > N_G) break;
        q_div(Q, p);
        vector<u64> next_off = offsets;
        for (int m = 2; used + p * m <= N_G; ++m) {
            for (u64 k : first7[m])
                for (u64 old : offsets)
                    next_off.push_back(old + (u64)p * k);
            dfs_p11(mi + 1, used + p * m, next_off, Q, delta, seen_bits, touched);
        }
        q_mul(Q, p);
    }
}

int main(int argc, char **argv) {
    N_G = (argc > 1) ? atoi(argv[1]) : 160;
    int threads = (argc > 2) ? atoi(argv[2]) : min(12, omp_get_max_threads());
    string out_file = (argc > 3) ? argv[3] : "";
    assert(N_G >= 5 && N_G <= 241); // Exact disjoint-exceptional regime (first collision at 2*121=242)
    omp_set_num_threads(threads);

    auto t0 = chrono::steady_clock::now();
    array<int, 4> small = {2, 3, 5, 7};
    array<int, 4> rad;
    VOL_G = 1;
    for (int i = 0; i < 4; ++i) {
        rad[i] = exact_max_coord(N_G, small[i]);
        VOL_G *= (u64)rad[i];
    }
    vector<pair<u64, int>> items;
    vector<int> exc_parts;
    for (int j = 2; j <= N_G; ++j) {
        int rem = j;
        u64 key = 0, stride = 1;
        for (int i = 0; i < 4; ++i) {
            int q = small[i];
            while (rem % q == 0) { key += (u64)(j / q) * stride; rem /= q; }
            stride *= (u64)rad[i];
        }
        if (rem == 1) items.push_back({key, j});
        else if (rem == j) {
            // Check if prime or exceptional (product of two primes >= 11)
            bool prime = true;
            for (int d = 2; d * d <= j; ++d) if (j % d == 0) { prime = false; break; }
            if (prime) { large_p.push_back(j); if (2 * j <= N_G) multi_p.push_back(j); }
            else exc_parts.push_back(j);
        }
    }

    // Bucketed shortest-path DP for 7-smooth {2, 3, 5, 7}
    vector<u8> best(VOL_G, (u8)(N_G + 1));
    vector<vector<u64>> bkt(N_G + 1);
    best[0] = 0;
    bkt[0].push_back(0);
    first7.resize(N_G + 1);
    for (int c = 0; c <= N_G; ++c) {
        for (u64 key : bkt[c]) {
            if (best[key] != (u8)c) continue;
            first7[c].push_back(key);
            for (auto [off, w] : items) {
                if (c + w > N_G) break;
                u64 nk = key + off;
                assert(nk < VOL_G);
                if (best[nk] > (u8)(c + w)) {
                    best[nk] = (u8)(c + w);
                    bkt[c + w].push_back(nk);
                }
            }
        }
        vector<u64>().swap(bkt[c]);
    }
    vector<u8>().swap(best); // free 7-smooth DP table before thread bitsets!

    Q_master.assign(N_G + 1, 0);
    Q_master[0] = 1;
    for (int p : large_p)
        for (int i = N_G; i >= p; --i) Q_master[i] += Q_master[i - p];

    vector<u128> global_delta(N_G + 1, 0);
    // Empty core sig
    for (int c = 0; c <= N_G; ++c) {
        u128 hu = first7[c].size();
        if (!hu) continue;
        for (int q = 0; q <= N_G - c; ++q)
            if (Q_master[q]) global_delta[c + q] += hu * Q_master[q];
    }

    // Build level-1 tasks (mi, m) for OpenMP
    vector<TaskP11> tasks;
    for (int mi = 0; mi < (int)multi_p.size(); ++mi) {
        int p = multi_p[mi];
        vector<u64> off = {0};
        for (int m = 2; p * m <= N_G; ++m) {
            for (u64 k : first7[m]) off.push_back((u64)p * k);
            tasks.push_back({mi + 1, p * m, p, off});
        }
    }
    sort(tasks.begin(), tasks.end(), [](const TaskP11 &a, const TaskP11 &b) { return a.used < b.used; });
    auto t1 = chrono::steady_clock::now();

    vector<vector<u128>> thr_deltas(threads, vector<u128>(N_G + 1, 0));
    u64 nwords = (VOL_G + 63) >> 6;
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        vector<u64> seen_bits(nwords, 0);
        vector<u64> touched;
        vector<u128> Q = Q_master;
        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < (int)tasks.size(); ++ti) {
            const auto &tk = tasks[ti];
            q_div(Q, tk.p1);
            dfs_p11(tk.next_mi, tk.used, tk.offsets, Q, thr_deltas[tid], seen_bits, touched);
            q_mul(Q, tk.p1);
        }
    }
    for (int tid = 0; tid < threads; ++tid)
        for (int c = 0; c <= N_G; ++c) global_delta[c] += thr_deltas[tid][c];

    // Cumulative sum -> ordinary h(n), then add disjoint exceptional families {121, 143, 169, 187, 209, 221}
    vector<u128> h(N_G + 1, 0);
    u128 acc = 0;
    for (int n = 0; n <= N_G; ++n) { acc += global_delta[n]; h[n] = acc; }
    // Notice: since N <= 241, for every exc j in exc_parts, h[n - j] has n - j <= 120 < 121,
    // so ordinary h[n - j] == exact full h[n - j]!
    for (int n = 0; n <= N_G; ++n) {
        u128 add = 0;
        for (int ej : exc_parts) if (n >= ej) add += h[n - ej];
        h[n] += add;
    }

    auto t2 = chrono::steady_clock::now();
    cerr << "[DUAL P0=11] N=" << N_G << " thr=" << threads
         << " VOL=" << VOL_G << " (" << (nwords * 8 / 1e6) << "MB/thr bitset)"
         << " exc=" << exc_parts.size()
         << " | init=" << chrono::duration<double>(t1 - t0).count() << "s"
         << " dfs=" << chrono::duration<double>(t2 - t1).count() << "s"
         << " TOTAL=" << chrono::duration<double>(t2 - t0).count() << "s\n";

    ostream *os = &cout;
    ofstream fout;
    if (!out_file.empty()) { fout.open(out_file); os = &fout; }
    for (int c = 0; c <= N_G; ++c) (*os) << c << ' ' << u128_str(h[c]) << '\n';
    return 0;
}
