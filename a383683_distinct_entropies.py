#!/usr/bin/env python3
"""Exact enumeration of OEIS A383683: h(k) = number of distinct Shannon entropy values
over all integer partitions of k.  For a partition lambda |- k with a_j parts of size j the
normalized entropy H_2(lambda/k) = log2 k - (1/k) log2 J(lambda) is uniquely indexed by the
integer J(lambda) = prod_j j^(j*a_j), so h(k) = |{J(lambda) : lambda |- k}|.

Usage:  python a383683_distinct_entropies.py [kmax]      (default kmax = 60; exact, no floats)
Prints k, h(k) for k = 1..kmax.  Standard library only.
"""
import sys

def distinct_J(kmax):
    # dp[k] = set of J values reachable by partitions of k using parts <= j (processed in increasing j)
    dp = [set() for _ in range(kmax + 1)]
    dp[0].add(1)
    for j in range(1, kmax + 1):
        w = j ** j  # each part of size j multiplies J by j^j
        for k in range(j, kmax + 1):
            new = {J * w for J in dp[k - j]}
            dp[k] |= new
    return [len(dp[k]) for k in range(kmax + 1)]

if __name__ == "__main__":
    kmax = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    h = distinct_J(kmax)
    for k in range(1, kmax + 1):
        print(k, h[k])
