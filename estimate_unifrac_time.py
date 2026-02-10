#!/usr/bin/env python3
"""
Quick benchmark to estimate Weighted UniFrac runtime
"""

import time

# Complexity estimates
def estimate_runtime(n_samples, n_markers):
    """
    Estimate runtime based on complexity

    Precomputation: O(n_samples * n_nodes) where n_nodes ≈ 6*n_markers (taxonomic levels)
    Pairwise distances: O(n_samples² * n_nodes)
    """
    n_nodes = n_markers * 6  # Approximate tree nodes (Kingdom->Genus levels)

    # Estimate based on operations per second
    ops_per_sec = 10_000_000  # Conservative estimate

    # Precomputation operations
    precomp_ops = n_samples * n_nodes
    precomp_time = precomp_ops / ops_per_sec

    # Pairwise distance operations
    n_pairs = (n_samples * (n_samples - 1)) / 2
    distance_ops = n_pairs * n_nodes * 10  # ~10 ops per node per pair
    distance_time = distance_ops / ops_per_sec

    total_time = precomp_time + distance_time

    return precomp_time, distance_time, total_time

# 16S dataset estimates
print("=" * 70)
print("WEIGHTED UNIFRAC RUNTIME ESTIMATES")
print("=" * 70)

print("\n16S Dataset:")
n_samples_16s = 3164
n_markers_16s = 747  # markers with taxonomy
precomp, dist, total = estimate_runtime(n_samples_16s, n_markers_16s)
print(f"  Samples: {n_samples_16s:,}")
print(f"  Markers: {n_markers_16s:,}")
print(f"  Pairwise comparisons: {int(n_samples_16s * (n_samples_16s - 1) / 2):,}")
print(f"  Estimated time:")
print(f"    - Precomputation: {precomp:.1f}s ({precomp/60:.1f} min)")
print(f"    - Pairwise distances: {dist:.1f}s ({dist/60:.1f} min)")
print(f"    - Total: {total:.1f}s ({total/60:.1f} min)")

print("\nSMG Dataset:")
n_samples_smg = 1324
n_markers_smg = 4804  # markers with taxonomy
precomp, dist, total = estimate_runtime(n_samples_smg, n_markers_smg)
print(f"  Samples: {n_samples_smg:,}")
print(f"  Markers: {n_markers_smg:,}")
print(f"  Pairwise comparisons: {int(n_samples_smg * (n_samples_smg - 1) / 2):,}")
print(f"  Estimated time:")
print(f"    - Precomputation: {precomp:.1f}s ({precomp/60:.1f} min)")
print(f"    - Pairwise distances: {dist:.1f}s ({dist/60:.1f} min)")
print(f"    - Total: {total:.1f}s ({total/60:.1f} min)")

print("\nTotal estimated runtime:")
total_16s_min = estimate_runtime(n_samples_16s, n_markers_16s)[2] / 60
total_smg_min = estimate_runtime(n_samples_smg, n_markers_smg)[2] / 60
total_all = total_16s_min + total_smg_min
print(f"  16S: {total_16s_min:.1f} minutes")
print(f"  SMG: {total_smg_min:.1f} minutes")
print(f"  Combined: {total_all:.1f} minutes ({total_all/60:.1f} hours)")

print("\n" + "=" * 70)
print("OPTIMIZATIONS APPLIED:")
print("=" * 70)
print("✓ Precomputed branch abundances (avoid O(n²) tree traversals)")
print("✓ Vectorized numpy operations where possible")
print("✓ Progress tracking with time-to-completion estimates")
print("\nNote: Actual runtime may vary by ±50% depending on system performance")
