# Asymptotics, Non-Monotone Overshoot, and Exact Enumeration to k = 300 of Distinct Shannon Entropies of Integer Partitions (OEIS A383683)

Jeremy Benisek (CyberAxe), Don't Panic Business Technologies (https://dontpanic.biz). Standalone note **v1.2, 25 December 2026** (extends the v1.1 note of 20 December 2026: exact census from k = 160 to k = 300).
Paper: `Asymptotics_Non-Monotone_Overshoot_and_Exact_Enumeration_to_k300_of_Distinct_Shannon_Entropies_of_Integer_Partitions_OEIS_A383683_Jeremy_Benisek_CyberAxe_v1.2_2026-12-25.pdf` (LaTeX source `paper.tex`, LNCS class in `source/`). The v1.1 PDF is kept for the record.

For an integer partition lambda of k with a_j parts of size j, its normalized Shannon entropy
H_2(lambda/k) = log2 k - (1/k) log2 J(lambda) is uniquely indexed by the integer J(lambda) = prod_j j^(j a_j).
Let h(k) count the distinct Shannon entropy values across all partitions of k (OEIS A383683) and A(k) count the
partitions of k into primes and ones (OEIS A034891). Moon and Rosenberg (2026) established A(k) <= h(k); Elgart and
Rosenberg (August 2026) bracketed ln h(k) between leading coefficients 2 pi and 2 pi sqrt(2) in units of
sqrt(k / (3 ln k)). This note closes that sqrt(2) gap by an elementary twelve-line encoding proof,
A(k) <= h(k) <= A(k) exp(O(k^(1/3) ln k)), hence ln h(k) ~ 2 pi sqrt(k / (3 ln k)); proves the sharp second-order
refinement ln(h(k)/A(k)) = Theta(k^(1/4) / (ln k)^(3/4)); and establishes a non-monotone overshoot phenomenon.

## What is new in v1.2

- **Exact enumeration extended from k = 160 to k = 300**: h(300) = 1,307,434,567,734, computed in 153.4 s on a single
  desktop CPU (AMD Ryzen 9 7900X, no GPU) by three exact structural upgrades (singleton-prime polynomial factorization,
  incremental tropical min-plus convolution DFS on the 5-smooth lattice, a general exceptional-part merger), a 28.9x
  speedup at k = 160 (0.157 s against 4.54 s in v1.1).
- **Independent dual verification**: the census agrees across the distinct prime cutoffs P0 = 7 and P0 = 11 through
  k = 241 (`b383683_0_241_p11_dual.txt`) and across independent data structures and truncations through k = 300.
- **The overshoot, measured**: the normalized ratio ln h(k) / (2 pi sqrt(k / (3 ln k))) first exceeds 1 at k = 154
  (1.000231), h(k) first exceeds 10^12 at k = 295 (h(295) = 1,043,506,644,277), and the overshoot passes +6% at k = 299
  (1.060205; 1.060453 at k = 300, empirical second-order ratio c_2(300) = 3.8910).
- **Return below 1**: combining the encoding upper bound with Vaughan's (2018) corrected negative term for prime
  partitions proves the ratio must eventually return below 1 and approach its limit from underneath.
- **Prime-Power Greedy Theorem** (lower side): certifies an 8.524642% overshoot at k = 14,373 (`prime_power_floor.py`,
  `star_floor.py`, `star_replay.cpp`).
- **Zero-dependency verifier**: `verify_oeis_a383683.py` (Python 3.10+, standard library only) re-derives the
  published values and checks.

## Verify

Quick exact enumeration of the sequence (v1.1 enumerator, Python 3 standard library, integer arithmetic only):

```
python a383683_distinct_entropies.py 60
```

prints k, h(k) for k = 1..60 in well under a second; the first terms are
1, 2, 3, 5, 7, 11, 15, 21, 29, 39, 52, 68, 89, 116, 149, 189, 240, 298, 373, 455, ... (OEIS A383683).

Full v1.2 verification (do not run with `-O`; it asserts its checks):

```
python3 verify_oeis_a383683.py
```

The exact census itself is `axe_hk_supercounter_v4_avx512.cpp` (C++20, AVX-512; build flags and usage in its header)
and the independent P0 = 11 dual check is `axe_hk_p11_dualcheck.cpp`.

## Files

- `Asymptotics_Non-Monotone_Overshoot_and_Exact_Enumeration_to_k300_of_Distinct_Shannon_Entropies_of_Integer_Partitions_OEIS_A383683_Jeremy_Benisek_CyberAxe_v1.2_2026-12-25.pdf`, `paper.tex`, `source/` - the v1.2 note and its LaTeX (LNCS class).
- `Asymptotics_and_Non-Monotone_Overshoot_of_Distinct_Shannon_Entropies_of_Integer_Partitions_OEIS_A383683_Jeremy_Benisek_CyberAxe_v1.1_2026-12-20.pdf` - the v1.1 note (kept for the record).
- `b383683.txt` - b-file: n, a(n) for n = 0..300 (exact).
- `b383683_0_241_p11_dual.txt` - the independent P0 = 11 dual-verified table, n = 0..241.
- `entropy_counts_0_300.csv` - the census table to k = 300 (h, first crossings, A(k), prime-power count, normalized ratio, c_2).
- `axe_hk_supercounter_v4_avx512.cpp`, `axe_hk_p11_dualcheck.cpp` - the exact enumerators (C++20, AVX-512) and the dual check.
- `prime_power_floor.py`, `star_floor.py`, `star_replay.cpp` - the lower-bound (prime-power greedy) certificates.
- `verify_oeis_a383683.py` - zero-dependency verifier of the v1.2 claims; `a383683_distinct_entropies.py` - the v1.1 exact enumerator.
- `ARXIV_METADATA.txt` - category, abstract and submission metadata; `OEIS_EDIT_COPY_PASTE.txt` - the OEIS edit text.
- `SHA256SUMS` - hashes of every file in this repository.

## License

Paper text: CC BY 4.0. Code: Apache-2.0. Please cite as: J. Benisek, "Asymptotics, Non-Monotone Overshoot, and Exact
Enumeration to k = 300 of Distinct Shannon Entropies of Integer Partitions (OEIS A383683)", standalone note v1.2,
December 2026.
