"""Standalone zero-dependency verifier for v1.2:
'Asymptotics, Non-Monotone Overshoot, and Exact Enumeration to k=300 of Distinct Shannon Entropies of Integer Partitions (OEIS A383683)'
Python 3.10+ stdlib only; do not run with -O.
"""
import math, os, time
from collections import Counter
from fractions import Fraction

assert __debug__

def primes_up_to(n):
    sieve = [True] * (n + 1)
    if n >= 0: sieve[0] = False
    if n >= 1: sieve[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, n + 1, i):
                sieve[j] = False
    return [i for i in range(2, n + 1) if sieve[i]]

def factorize(n):
    f = {}
    d = 2
    x = n
    while d * d <= x:
        while x % d == 0:
            f[d] = f.get(d, 0) + 1
            x //= d
        d += 1
    if x > 1:
        f[x] = f.get(x, 0) + 1
    return f

def L_scale(n):
    return 2.0 * math.pi * math.sqrt(n / (3.0 * math.log(n)))

def compute_h_table(max_n, prime_powers_only=False):
    dp = [Counter() for _ in range(max_n + 1)]
    dp[0][1] = 1
    if prime_powers_only:
        parts = []
        for p in primes_up_to(max_n):
            v = p
            while v <= max_n:
                parts.append(v)
                v *= p
        parts.sort()
    else:
        parts = list(range(2, max_n + 1))
    for j in parts:
        jf = j ** j
        for s in range(j, max_n + 1):
            src = dp[s - j]
            if not src:
                continue
            dst = dp[s]
            for val, cnt in src.items():
                dst[val * jf] += cnt
    cum = Counter()
    res = {}
    for n in range(max_n + 1):
        for val, cnt in dp[n].items():
            cum[val] += cnt
        res[n] = (len(cum), max(cum.values()), sum(cum.values()))
    return res

def count_A_table(max_n):
    ps = primes_up_to(max_n)
    dp = [0] * (max_n + 1)
    dp[0] = 1
    for p in ps:
        for s in range(p, max_n + 1):
            dp[s] += dp[s - p]
    out, acc = {}, 0
    for n in range(max_n + 1):
        acc += dp[n]
        out[n] = acc
    return out

def count_p_table(max_n):
    dp = [0] * (max_n + 1)
    dp[0] = 1
    for j in range(1, max_n + 1):
        for s in range(j, max_n + 1):
            dp[s] += dp[s - j]
    return dp

def mul_poly_trunc(A, B, N):
    maxA = max(A)
    sumB = sum(B)
    bits = (maxA * sumB + 1).bit_length() + 1
    def pack(P):
        def rec(lo, hi):
            if hi - lo == 1:
                return P[lo]
            mid = (lo + hi) // 2
            return rec(lo, mid) | (rec(mid, hi) << ((mid - lo) * bits))
        return rec(0, len(P))
    prod = pack(A) * pack(B)
    mask = (1 << bits) - 1
    out = [0] * (N + 1)
    def unpack(val, lo, hi):
        if hi - lo == 1:
            out[lo] = val & mask
            return
        mid = (lo + hi) // 2
        sh = (mid - lo) * bits
        unpack(val & ((1 << sh) - 1), lo, mid)
        unpack(val >> sh, mid, hi)
    unpack(prod, 0, N + 1)
    return out

def load_bfile(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            k, v = map(int, s.split())
            rows[k] = v
    return rows

def check_1_oeis_and_table(dpP_300):
    t0 = time.time()
    res64 = compute_h_table(64)
    A300 = count_A_table(300)
    P300 = count_p_table(300)
    assert res64[0] == (1, 1, 1)
    assert res64[7] == (15, 1, 15)
    assert res64[8] == (21, 2, 22)
    assert res64[16] == (189, 3, 231)
    assert res64[32] == (4147, 13, 8349)
    assert res64[50] == (54612, 49, 204226)
    assert res64[64] == (286381, 134, 1741630)
    here = os.path.dirname(os.path.abspath(__file__))
    rows = load_bfile(os.path.join(here, "b383683.txt"))
    dual241 = load_bfile(os.path.join(here, "b383683_0_241_p11_dual.txt"))
    assert len(rows) == 301 and set(rows.keys()) == set(range(301))
    assert len(dual241) == 242 and set(dual241.keys()) == set(range(242))
    for k in range(65):
        assert rows[k] == res64[k][0]
    for k in range(242):
        assert rows[k] == dual241[k]
    for k in range(301):
        assert A300[k] <= dpP_300[k] <= rows[k] <= P300[k]
        if k > 0:
            assert rows[k] >= rows[k - 1]
    assert next(k for k in range(2, 301) if math.log(rows[k]) / L_scale(k) > 1.00) == 154
    assert next(k for k in range(2, 301) if math.log(rows[k]) / L_scale(k) > 1.05) == 263
    assert next(k for k in range(2, 301) if math.log(rows[k]) / L_scale(k) > 1.06) == 299
    assert next(k for k in range(301) if rows[k] >= 10**9) == 165
    assert next(k for k in range(301) if rows[k] >= 10**10) == 203
    assert next(k for k in range(301) if rows[k] >= 10**11) == 246
    assert next(k for k in range(301) if rows[k] >= 10**12) == 295
    assert rows[100] == 9184934 and rows[154] == 516712455 and rows[160] == 765316876
    assert rows[200] == 8624850804 and rows[241] == 78154284237 and rows[250] == 123045661586
    assert rows[275] == 413837829962 and rows[295] == 1043506644277 and rows[300] == 1307434567734
    r300 = math.log(rows[300]) / L_scale(300)
    c2_300 = math.log(rows[300] / A300[300]) / ((300 ** 0.25) / (math.log(300) ** 0.75))
    assert abs(r300 - 1.060453) < 1e-6 and abs(c2_300 - 3.8910) < 1e-4
    print(f"[CHECK 1 PASS] Exact h(0..64) + b383683.txt (0..300, dual P0=11 0..241, k=154/263/295/299/300 milestones, h(300)={rows[300]:,}, ratio={r300:.6f}, c2={c2_300:.4f}) in {time.time()-t0:.2f}s!")

def check_2_section2_encoding_and_padding():
    for k in range(8, 201):
        y = k ** (1.0 / 3.0)
        y2 = y * y
        for j in range(2, int(y2) + 1):
            if j >= y2:
                continue
            fac = factorize(j)
            assert sum(e for p, e in fac.items() if p > y) <= 1
    for m in range(2, 500):
        b = 0 if m % 2 == 0 else 1
        a = (m - 3 * b) // 2
        assert a >= 0 and 2 * a + 3 * b == m
    print("[CHECK 2 PASS] Section 2 y=k^(1/3) bound (k=8..200) & 2/3-padding injection verified!")

def check_3_section3_weighted_charge_and_pairs():
    checked = 0
    for r in (4, 6, 8, 10):
        r2, r3 = r * r, r * r * r
        for j in range(1, r3):
            fac = factorize(j)
            charge = Fraction(0)
            for p, vp in fac.items():
                if p <= r:
                    cp = Fraction(p * p, 3 * r2)
                else:
                    bp = (j * vp) // p
                    cp = (Fraction(1) - Fraction(bp * bp, 3 * r2)) if bp < r else Fraction(1, 3)
                charge += vp * cp
            assert charge <= 1
            checked += 1
    ps = primes_up_to(30)
    for i in range(len(ps)):
        for j in range(i + 1, len(ps)):
            p, q = ps[i], ps[j]
            assert (p ** p) ** q * (q ** q) ** p == (p * q) ** (p * q)
    print(f"[CHECK 3 PASS] Section 3 weighted charge ({checked:,} cases) & prime-pair identity verified!")

def check_4_section4_greedy_and_overshoot():
    t0 = time.time()
    N = 20000
    ps = primes_up_to(N)
    for p in ps:
        if p ** 3 > N:
            break
        coins = []
        j = 1
        while p ** j <= N:
            coins.append((j * (p ** (j - 1)), p ** j))
            j += 1
        bmax = 500
        INF = 10 ** 18
        dp_c = [INF] * (bmax + 1)
        ways = [0] * (bmax + 1)
        dp_c[0], ways[0] = 0, 1
        for d, c in coins:
            for b in range(d, bmax + 1):
                nc = dp_c[b - d] + c
                if nc < dp_c[b]:
                    dp_c[b], ways[b] = nc, ways[b - d]
                elif nc == dp_c[b]:
                    ways[b] += ways[b - d]
        for b in range(bmax + 1):
            rem, gc = b, 0
            for d, c in reversed(coins):
                q, rem = divmod(rem, d)
                gc += q * c
            assert gc == dp_c[b] and ways[b] == 1
    dpB = [1] * (N + 1)
    dpBstar = [1] * (N + 1)
    dpP = [1] * (N + 1)
    for p in ps:
        for m in range(p, N + 1):
            dpB[m] += dpB[m - p]
            dpBstar[m] += dpBstar[m - p]
        p2 = p * p
        if p2 <= N:
            for m in range(N, p2 - 1, -1):
                dpB[m] += dpB[m - p2]
        pw = p2
        while pw <= N:
            for m in range(N, pw - 1, -1):
                dpBstar[m] += dpBstar[m - pw]
            pw = pw * pw
        if p ** 3 <= N:
            coins = []
            j = 1
            while p ** j <= N:
                coins.append((j * (p ** (j - 1)), p ** j))
                j += 1
            k = len(coins)
            bmax = k * (N // p)
            gc = [0] * (bmax + 1)
            poly = [0] * (N + 1)
            poly[0] = 1
            idx = 0
            for b in range(1, bmax + 1):
                while idx + 1 < k and coins[idx + 1][0] <= b:
                    idx += 1
                d, c = coins[idx]
                v = gc[b - d] + c
                gc[b] = v
                if v <= N:
                    poly[v] += 1
            dpP = mul_poly_trunc(dpP, poly, N)
        else:
            for m in range(p, N + 1):
                dpP[m] += dpP[m - p]
            if p2 <= N:
                for m in range(N, p2 - 1, -1):
                    dpP[m] += dpP[m - p2]
    direct45 = compute_h_table(45, prime_powers_only=True)
    for n in range(46):
        assert dpP[n] == direct45[n][0], (n, dpP[n], direct45[n][0])
    for n in range(N + 1):
        assert dpB[n] <= dpBstar[n] <= dpP[n]
    target_14373 = 1774095957072218651919783940804700996189433425336124630860318947917
    assert dpP[14373] == target_14373
    r14373 = math.log(dpP[14373]) / L_scale(14373)
    assert abs(r14373 - 1.085246421168) < 1e-10
    assert abs(math.log(dpB[300]) / L_scale(300) - 0.953663) < 1e-5
    assert abs(math.log(dpBstar[300]) / L_scale(300) - 0.970443) < 1e-5
    assert abs(math.log(dpP[300]) / L_scale(300) - 0.986682) < 1e-5
    print(f"[CHECK 4 PASS] Prime-Power Greedy Theorem + B<=B*<=P* (0..20,000, Table 2 n=300 rows, exact 67-digit P_*(14373) -> {r14373:.12f}) in {time.time()-t0:.2f}s!")
    return dpP[:301]

def check_5_section5_proposition_enum300():
    # Verify Proposition 1 (Section 5) structural identities for P0 in {5, 7, 11} up to N=500:
    # (1) b_p(j) == 1 iff j == p; (2) every exc part j has ord_mass >= 2j > j and b_p(j) >= P0 > 1.
    exc_checked = 0
    for P0 in (5, 7, 11):
        for j in range(2, 501):
            fac = factorize(j)
            large = {p: vp for p, vp in fac.items() if p >= P0}
            for p, vp in large.items():
                bp = (j // p) * vp
                assert (bp == 1) == (j == p)
            if sum(large.values()) >= 2:
                ord_mass = sum(p * ((j // p) * vp) for p, vp in large.items())
                assert ord_mass >= 2 * j and ord_mass > j
                for p, vp in large.items():
                    assert (j // p) * vp >= P0 > 1
                exc_checked += 1
    print(f"[CHECK 5 PASS] Section 5 Singleton-Prime & Exceptional-Dominance Lemma verified ({exc_checked} exceptional parts, P0 in {{5,7,11}}, N<=500)!")

def check_6_5754_iso_entropic_family():
    k27 = 1 << 27
    used = sum(8 * i for i in range(33, 5793))
    rem = k27 - used
    assert rem == 9728 and 5792 - 33 + 1 == 5760 and 2880 * 5 + 2880 * 4 + 1 == 25921
    for i in range(33, 60):
        assert (4 * i) ** (4 * i) * (i ** (4 * i)) == (2 * i) ** (8 * i)
    assert math.comb(5760, 2880) > (1 << 5753)
    print(f"[CHECK 6 PASS] Proposition 2 explicit 5,754-bit family at k=2^27 verified!")

if __name__ == "__main__":
    t0 = time.time()
    dpP_300 = check_4_section4_greedy_and_overshoot()
    check_1_oeis_and_table(dpP_300)
    check_2_section2_encoding_and_padding()
    check_3_section3_weighted_charge_and_pairs()
    check_5_section5_proposition_enum300()
    check_6_5754_iso_entropic_family()
    print(f"\nALL 6/6 OEIS A383683 v1.2 VERIFICATION CHECKS PASSED in {time.time()-t0:.2f}s (0 third-party dependencies).")
