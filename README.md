# Asymptotics and Non-Monotone Overshoot of Distinct Shannon Entropies of Integer Partitions (OEIS A383683)

Jeremy Benisek (CyberAxe), Don't Panic Business Technologies (https://dontpanic.biz). Standalone note v1.1, 20 December 2026.
Paper: `Asymptotics_and_Non-Monotone_Overshoot_of_Distinct_Shannon_Entropies_of_Integer_Partitions_OEIS_A383683_Jeremy_Benisek_CyberAxe_v1.1_2026-12-20.pdf` (LaTeX source `paper.tex`, LNCS class in `source/`). OEIS entry: https://oeis.org/A383683. Contact: jb@dontpanic.biz, @cyberaxe on X.

For an integer partition lambda of k with a_j parts of size j, its normalized Shannon entropy
H_2(lambda/k) = log2 k - (1/k) log2 J(lambda) is uniquely indexed by the integer J(lambda) = prod_j j^(j a_j).
Let h(k) count the distinct Shannon entropy values across all partitions of k (OEIS A383683) and A(k) count the
partitions of k into primes and ones. Moon and Rosenberg (2026) established A(k) <= h(k); Elgart and Rosenberg
(August 2026) bracketed ln h(k) between leading coefficients 2 pi and 2 pi sqrt(2) in units of sqrt(k / (3 ln k)).
This note closes that sqrt(2) gap by an elementary twelve-line encoding proof,
A(k) <= h(k) <= A(k) exp(O(k^(1/3) ln k)), hence ln h(k) ~ 2 pi sqrt(k / (3 ln k)); proves the sharp second-order
refinement ln(h(k)/A(k)) = Theta(k^(1/4) / (ln k)^(3/4)) via a weighted prime-exponent charge and disjoint
prime-pair substitutions; and establishes a non-monotone overshoot phenomenon: exact enumeration to k = 160
(h(160) = 765,316,876) shows the normalized ratio ln h(k) / (2 pi sqrt(k/(3 ln k))) first crossing 1 at k = 154.
The full abstract and arXiv metadata are in `ARXIV_METADATA.txt`.

## Verify the sequence (Python 3 standard library only)

`a383683_distinct_entropies.py` enumerates h(k) exactly (integer arithmetic, no floating point) by a
partition dynamic programme over the distinct values of J(lambda):

```
python a383683_distinct_entropies.py 60
```

It prints k, h(k) for k = 1..60 in well under a second; the first terms are
1, 2, 3, 5, 7, 11, 15, 21, 29, 39, 52, 68, 89, 116, 149, 189, 240, 298, 373, 455, ... (OEIS A383683).
Larger k follow by raising the argument (memory grows with the number of distinct J values; k = 160 is the
paper's enumeration limit and takes hours).

## Files

- `Asymptotics_and_Non-Monotone_Overshoot_of_Distinct_Shannon_Entropies_of_Integer_Partitions_OEIS_A383683_Jeremy_Benisek_CyberAxe_v1.1_2026-12-20.pdf`, `paper.tex`, `source/` - the note and its LaTeX source (LNCS class).
- `a383683_distinct_entropies.py` - exact enumerator of OEIS A383683.
- `ARXIV_METADATA.txt` - category, abstract and submission metadata.
- `SHA256SUMS` - hashes of every file in this repository.

## License

Paper text: CC BY 4.0. Code: Apache-2.0. Please cite as: J. Benisek, "Asymptotics and Non-Monotone Overshoot of
Distinct Shannon Entropies of Integer Partitions (OEIS A383683)", standalone note v1.1, December 2026.
