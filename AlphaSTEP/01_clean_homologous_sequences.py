"""Step 01 - Remove L peptides that are homologous to D peptides.

Purpose
-------
An L peptide whose sequence identity with any D peptide is at least
IDENTITY_THRESHOLD is removed, so that near-identical sequences cannot appear
in both classes. Sequence identity is 1 - edit_distance / max(length_L, length_D),
using the global Levenshtein edit distance. All D peptides are kept.

Search strategy
---------------
1. Build a k-mer inverted index of the D sequences.
2. For each L sequence, keep only D candidates with a compatible length and
   enough shared k-mers (pigeonhole bound: each edit destroys at most k k-mers).
3. Compute the exact edit distance for the remaining candidates (Numba).

Inputs
------
data/D_peptides.xlsx                          D peptides (column "Sequence", else first column)
data/L_peptides.xlsx                          L peptides (column "Sequence", else first column)

Outputs
-------
intermediate_files/01_D_peptides_cleaned.xlsx  D peptides (unchanged rows)
intermediate_files/01_L_peptides_cleaned.xlsx  L peptides without D homologs
outputs/01_removed_homologous_L_peptides.xlsx  Removed L peptides and their closest D match
                                               (written only if at least one L peptide is removed)

Usage
-----
python 01_clean_homologous_sequences.py
"""

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from alphastep.config import ensure_directories
from alphastep.homology import calc_levenshtein_distance, identity_from_distance
from alphastep.paths import step01_paths

# =============================================================================
# Configuration
# =============================================================================

IDENTITY_THRESHOLD = 0.70  # remove L if identity with any D is >= this value
KMER_SIZE = 3              # k-mer length of the candidate index
EARLY_STOP_IDENTITY = 0.95  # stop searching an L sequence once a match this close is found
PROGRESS_STEP = 25000      # print progress every N L sequences
SAVE_REMOVED_LOG = True    # write the table of removed L peptides

# =============================================================================
# Functions
# =============================================================================


def load_sequences(path, label):
    """Read an Excel file and add a normalized upper-case "Sequence" column."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    print(f"Loading {label} from {path} ...", flush=True)
    df = pd.read_excel(path)
    seq_col = "Sequence" if "Sequence" in df.columns else df.columns[0]
    df["Sequence"] = df[seq_col].astype(str).str.strip().str.upper()
    df = df[df["Sequence"] != ""].copy().reset_index(drop=True)
    print(f"  -> Loaded {len(df):,} valid sequences for {label}.", flush=True)
    return df


def build_d_kmer_index(d_seqs, k=3):
    """Map every k-mer to the indices of the D sequences that contain it."""
    print(f"\n[Step 1/3] Building {k}-mer inverted index for D sequences...", flush=True)
    t0 = time.time()
    d_kmer_index = defaultdict(list)

    for d_idx, seq in enumerate(d_seqs):
        seen = set()
        seq_len = len(seq)
        for i in range(seq_len - k + 1):
            kmer = seq[i : i + k]
            if kmer not in seen:
                seen.add(kmer)
                d_kmer_index[kmer].append(d_idx)

    elapsed = time.time() - t0
    print(f"  -> Indexed {len(d_seqs):,} D sequences ({len(d_kmer_index):,} unique {k}-mers) in {elapsed:.2f}s.")
    return d_kmer_index


def find_homology_conflicts(l_seqs, d_seqs, d_kmer_index, identity_threshold, k, progress_step):
    """Return one record per L sequence whose identity with some D sequence is >= the threshold."""
    print(
        f"\n[Step 2/3] Searching L sequences for homology conflicts with D (Identity >= {identity_threshold:.1%})...",
        flush=True,
    )
    t0 = time.time()

    # Pre-encode sequences as ASCII byte arrays for Numba.
    d_bytes = [np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in d_seqs]
    l_bytes = [np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in l_seqs]
    d_lens = [len(s) for s in d_seqs]

    # Trigger Numba compilation before the timed search.
    calc_levenshtein_distance(d_bytes[0], d_bytes[0])

    conflicts = []
    total_l = len(l_seqs)

    for l_idx in range(total_l):
        if (l_idx + 1) % progress_step == 0 or (l_idx + 1) == total_l:
            elapsed = time.time() - t0
            speed = (l_idx + 1) / elapsed if elapsed > 0 else 0
            print(
                f"  -> Processed {l_idx + 1:,} / {total_l:,} L sequences "
                f"({(l_idx + 1) / total_l * 100:.1f}%) | "
                f"Conflicts found: {len(conflicts):,} | "
                f"Speed: {speed:.0f} seq/s",
                flush=True,
            )

        l_seq = l_seqs[l_idx]
        l_len = len(l_seq)

        # Length bounds implied by the identity threshold.
        max_edits = int(np.floor(l_len * (1.0 - identity_threshold)))
        min_d_len = int(np.ceil(l_len * identity_threshold))
        max_d_len = int(np.floor(l_len / identity_threshold))

        # Minimum number of shared k-mers: each edit destroys at most k k-mers.
        total_l_kmers = l_len - k + 1
        if total_l_kmers <= 0:
            min_kmers_required = 1
        else:
            min_kmers_required = max(1, total_l_kmers - max_edits * k)

        # Count shared k-mers per D candidate.
        kmer_counts = defaultdict(int)
        for i in range(total_l_kmers):
            kmer = l_seq[i : i + k]
            if kmer in d_kmer_index:
                for d_idx in d_kmer_index[kmer]:
                    kmer_counts[d_idx] += 1

        # Exact edit distance for candidates that pass both filters.
        l_arr = l_bytes[l_idx]
        is_conflict = False
        best_id = 0.0
        best_d_seq = None

        for d_idx, shared_count in kmer_counts.items():
            d_len = d_lens[d_idx]
            if d_len < min_d_len or d_len > max_d_len:
                continue
            if shared_count < min_kmers_required:
                continue

            dist = calc_levenshtein_distance(l_arr, d_bytes[d_idx])
            id_score = identity_from_distance(dist, l_len, d_len)

            if id_score >= identity_threshold:
                is_conflict = True
                if id_score > best_id:
                    best_id = id_score
                    best_d_seq = d_seqs[d_idx]
                # A near-exact match is enough to remove this L sequence.
                if id_score >= EARLY_STOP_IDENTITY:
                    break

        if is_conflict:
            conflicts.append({
                "L_Index": l_idx,
                "L_Sequence": l_seq,
                "Matched_D_Sequence": best_d_seq,
                "Identity": best_id,
            })

    total_elapsed = time.time() - t0
    print(f"  -> Homology search completed in {total_elapsed:.2f}s.")
    return conflicts


def export_and_summarize(df_d, df_l, conflicts, identity_threshold, paths):
    """Write the cleaned D/L tables and the removed-L log, then print a summary."""
    print("\n[Step 3/3] Exporting cleaned datasets...", flush=True)
    n_d_orig = len(df_d)
    n_l_orig = len(df_l)

    conflict_df = pd.DataFrame(conflicts)
    l_indices_to_drop = set(conflict_df["L_Index"].tolist()) if not conflict_df.empty else set()

    df_l_cleaned = df_l.drop(index=list(l_indices_to_drop)).reset_index(drop=True)
    df_d_cleaned = df_d.copy().reset_index(drop=True)

    df_d_cleaned.to_excel(paths["d_cleaned"], index=False)
    df_l_cleaned.to_excel(paths["l_cleaned"], index=False)

    if SAVE_REMOVED_LOG and not conflict_df.empty:
        conflict_export = conflict_df.sort_values(by="Identity", ascending=False)
        conflict_export["Identity"] = conflict_export["Identity"].apply(lambda x: f"{x:.1%}")
        conflict_export.to_excel(paths["removed_log"], index=False)
        print(f"  -> Saved removed L peptides to: {paths['removed_log']}")

    print("\n" + "=" * 68)
    print(f"  HOMOLOGY REDUNDANCY CLEANING SUMMARY (Identity >= {identity_threshold:.1%})")
    print("=" * 68)
    print(f"  Original D samples (Positive):  {n_d_orig:,}")
    print(f"  Original L samples (Negative):  {n_l_orig:,}")
    print(f"  Total sequences processed:      {n_d_orig + n_l_orig:,}")
    print("-" * 68)
    print(f"  Deleted L samples (Homologous): {len(l_indices_to_drop):,} ({len(l_indices_to_drop) / n_l_orig * 100:.2f}% of L)")
    print(f"  Retained D samples:             {len(df_d_cleaned):,} -> {paths['d_cleaned']}")
    print(f"  Retained L samples:             {len(df_l_cleaned):,} -> {paths['l_cleaned']}")
    print("=" * 68)

    if not conflict_df.empty:
        print("\nSample removed homologous L sequences (Top 5 highest identity):")
        sample_conflicts = conflict_df.sort_values(by="Identity", ascending=False).head(5)
        for _, row in sample_conflicts.iterrows():
            print(
                f"  L: {row['L_Sequence']:<25} <->  D: {row['Matched_D_Sequence']:<25} "
                f"(Identity: {row['Identity']:.1%})"
            )
        print("-" * 68)


def main():
    paths = step01_paths()
    ensure_directories(paths["d_cleaned"], paths["l_cleaned"], paths["removed_log"])

    df_d = load_sequences(paths["d_input"], "D (Positive)")
    df_l = load_sequences(paths["l_input"], "L (Negative)")

    d_seqs = df_d["Sequence"].tolist()
    l_seqs = df_l["Sequence"].tolist()

    d_index = build_d_kmer_index(d_seqs, k=KMER_SIZE)
    conflicts = find_homology_conflicts(
        l_seqs=l_seqs,
        d_seqs=d_seqs,
        d_kmer_index=d_index,
        identity_threshold=IDENTITY_THRESHOLD,
        k=KMER_SIZE,
        progress_step=PROGRESS_STEP,
    )

    export_and_summarize(df_d, df_l, conflicts, IDENTITY_THRESHOLD, paths)


if __name__ == "__main__":
    main()
