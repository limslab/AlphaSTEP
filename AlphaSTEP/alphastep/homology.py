"""Numba-accelerated edit distance for homology filtering."""

import numba
import numpy as np


@numba.njit(fastmath=True, nogil=True)
def calc_levenshtein_distance(s1: np.ndarray, s2: np.ndarray) -> int:
    """Return the global Levenshtein edit distance between two uint8 arrays.

    Uses a single dynamic-programming row, i.e. O(min(n, m)) memory.
    """
    n = len(s1)
    m = len(s2)
    if n == 0:
        return m
    if m == 0:
        return n

    # Keep s2 as the shorter sequence so the DP row is as short as possible.
    if n < m:
        return calc_levenshtein_distance(s2, s1)

    # dp[j] holds row i-1 before it is overwritten; previous_diagonal holds dp[i-1][j-1].
    dp = np.arange(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        previous_diagonal = dp[0]
        dp[0] = i
        residue = s1[i - 1]
        for j in range(1, m + 1):
            previous_row = dp[j]
            substitution_cost = 0 if residue == s2[j - 1] else 1

            insertion = dp[j] + 1
            deletion = dp[j - 1] + 1
            substitution = previous_diagonal + substitution_cost

            value = insertion if insertion < deletion else deletion
            if substitution < value:
                value = substitution
            dp[j] = value
            previous_diagonal = previous_row

    return dp[m]


def identity_from_distance(distance, length_a, length_b):
    """Sequence identity = 1 - edit_distance / max(length_a, length_b)."""
    return 1.0 - distance / max(length_a, length_b)
