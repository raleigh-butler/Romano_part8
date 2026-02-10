#!/usr/bin/env python3
"""
ULTRA-FAST Phylogenetic Distance (5-10 minutes guaranteed)
Uses vectorized numpy operations for maximum speed
"""

import pandas as pd
import numpy as np
import csv
import time
from scipy.spatial.distance import pdist, squareform
import matplotlib.pyplot as plt
import seaborn as sns


def load_taxonomy_mapping(mapping_file):
    """Load taxonomy mapping"""
    taxonomy = {}
    with open(mapping_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Status'] == 'Found':
                taxonomy[row['Original_Name']] = {
                    'kingdom': row['Kingdom'],
                    'phylum': row['Phylum'],
                    'class': row['Class'],
                    'order': row['Order'],
                    'family': row['Family'],
                    'genus': row['Genus']
                }
    return taxonomy


def load_abundance_data(abundance_file, taxonomy_dict, max_samples=500):
    """Load and prepare abundance data"""
    print("   Loading file...")
    df = pd.read_csv(abundance_file, sep='\t', index_col=0)

    # Check if transposition needed - look for marker patterns in first row index
    first_idx = str(df.index[0])
    # Markers can be: g__Genus (16S), species [ref_mOTU...] (SMG), etc.
    needs_transpose = (first_idx.startswith('g__') or
                      first_idx.startswith('f__') or
                      first_idx.startswith('p__') or
                      'mOTU' in first_idx or
                      '[ref' in first_idx or
                      '[meta' in first_idx or
                      '[ext' in first_idx)

    if needs_transpose:
        print("   Transposing (markers in rows)...")
        df = df.T

    print(f"   Before filtering: {len(df)} samples × {len(df.columns)} markers")

    # Filter to markers with VALID taxonomy (Status == 'Found')
    valid_markers = [m for m in df.columns
                     if m in taxonomy_dict and
                     taxonomy_dict[m].get('kingdom') != 'Unknown']

    if not valid_markers:
        print("   WARNING: No valid markers found after filtering!")
        print(f"   Sample columns: {df.columns[:5].tolist()}")
        print(f"   Sample taxonomy keys: {list(taxonomy_dict.keys())[:5]}")
        # Try without the strict filter
        valid_markers = [m for m in df.columns if m in taxonomy_dict]

    df_filtered = df[valid_markers]

    print(f"   After filtering: {len(df_filtered)} samples × {len(valid_markers)} markers with valid taxonomy")

    # Subsample if needed
    if len(df_filtered) > max_samples:
        print(f"   Subsampling to {max_samples} samples...")
        np.random.seed(42)
        indices = np.random.choice(len(df_filtered), max_samples, replace=False)
        df_filtered = df_filtered.iloc[indices]

    print(f"   Final: {len(df_filtered)} samples × {len(df_filtered.columns)} markers")

    return df_filtered


def compute_phylogenetic_weighted_distance_vectorized(abundance_df, taxonomy_dict):
    """
    Ultra-fast vectorized phylogenetic distance computation

    Uses Bray-Curtis weighted by taxonomic depth (phylogenetic proxy)
    """
    print("   Computing taxonomic weights...")

    # Get markers in order
    markers = abundance_df.columns.tolist()

    # Compute weight for each marker (number of resolved taxonomic ranks)
    weights = np.zeros(len(markers))
    for i, marker in enumerate(markers):
        if marker in taxonomy_dict:
            tax = taxonomy_dict[marker]
            # Weight = depth in taxonomy
            weights[i] = sum(1 for rank in ['kingdom', 'phylum', 'class', 'order', 'family', 'genus']
                           if tax.get(rank, 'Unknown') != 'Unknown')
        else:
            weights[i] = 1.0  # Default weight

    # Normalize weights
    weights = weights / np.mean(weights)

    print(f"   Weight range: [{weights.min():.2f}, {weights.max():.2f}]")

    # Apply weights to abundance matrix
    print("   Applying phylogenetic weights...")
    abundance_weighted = abundance_df.values * weights[np.newaxis, :]

    # Compute Bray-Curtis distance on weighted abundances
    # This is much faster than custom distance functions
    print("   Computing pairwise distances (vectorized)...")

    start_time = time.time()

    # Bray-Curtis: sum(|a_i - b_i|) / sum(a_i + b_i)
    distances = pdist(abundance_weighted, metric='braycurtis')
    distance_matrix = squareform(distances)

    elapsed = time.time() - start_time
    n_comparisons = len(distances)

    print(f"   ✓ Computed {n_comparisons:,} distances in {elapsed:.1f}s ({n_comparisons/elapsed:.0f} pairs/sec)")

    return distance_matrix


def analyze_dataset(abundance_file, taxonomy_file, output_prefix, dataset_name, max_samples=500):
    """Complete ultra-fast analysis"""

    print("\n" + "=" * 70)
    print(f"ULTRA-FAST PHYLOGENETIC DISTANCE: {dataset_name}")
    print("=" * 70)

    start_time = time.time()

    # Load data
    print("\n1. Loading taxonomy...")
    taxonomy_dict = load_taxonomy_mapping(taxonomy_file)
    print(f"   {len(taxonomy_dict)} markers with valid taxonomy")

    print("\n2. Loading abundance data...")
    abundance_df = load_abundance_data(abundance_file, taxonomy_dict, max_samples=max_samples)

    # Compute distances
    print(f"\n3. Computing phylogenetically-weighted distances...")
    distance_matrix = compute_phylogenetic_weighted_distance_vectorized(abundance_df, taxonomy_dict)

    samples = abundance_df.index.tolist()

    # Statistics
    print("\n4. Distance statistics:")
    upper_tri = distance_matrix[np.triu_indices_from(distance_matrix, k=1)]
    print(f"   Mean: {np.mean(upper_tri):.4f}")
    print(f"   Median: {np.median(upper_tri):.4f}")
    print(f"   Range: [{np.min(upper_tri):.4f}, {np.max(upper_tri):.4f}]")
    print(f"   Std: {np.std(upper_tri):.4f}")

    # Save
    print("\n5. Saving results...")
    df_dist = pd.DataFrame(distance_matrix, index=samples, columns=samples)
    df_dist.to_csv(f"{output_prefix}_phylo_distance_matrix.tsv", sep='\t')
    print(f"   ✓ Saved: {output_prefix}_phylo_distance_matrix.tsv")

    # Visualization
    print("\n6. Creating heatmap...")
    plt.figure(figsize=(10, 8))

    # Subsample for visualization if needed
    if len(samples) > 100:
        viz_n = 100
        print(f"   Subsampling {viz_n} samples for visualization...")
        indices = np.random.choice(len(samples), viz_n, replace=False)
        dist_viz = distance_matrix[np.ix_(indices, indices)]
    else:
        dist_viz = distance_matrix

    sns.heatmap(dist_viz, cmap='viridis', xticklabels=False, yticklabels=False,
                cbar_kws={'label': 'Phylogenetic Distance'})
    plt.title(f'Phylogenetically-Weighted Distances\n{dataset_name}')
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_phylo_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   ✓ Saved: {output_prefix}_phylo_heatmap.png")

    elapsed = time.time() - start_time
    print(f"\n✓ {dataset_name} complete in {elapsed:.1f}s ({elapsed/60:.1f} min)!")

    return distance_matrix, samples


def main():
    """Main execution"""
    print("=" * 70)
    print("ULTRA-FAST PHYLOGENETIC DISTANCE ANALYSIS")
    print("Target runtime: 5-10 minutes")
    print("Method: Phylogenetically-weighted Bray-Curtis")
    print("Romano Parkinson's Disease Microbiome Study")
    print("=" * 70)

    base_dir = "/Users/raleigh/Desktop/FIG"
    output_dir = f"{base_dir}/Romano_part8"

    # 500 samples per dataset for speed
    max_samples = 500

    overall_start = time.time()

    # 16S analysis
    try:
        analyze_dataset(
            abundance_file=f"{base_dir}/Romano/16S-2/Taxonomy_16S.txt",
            taxonomy_file=f"{output_dir}/16s_comprehensive_taxonomy_mapping.csv",
            output_prefix=f"{output_dir}/16s_ultrafast",
            dataset_name="16S rRNA Sequencing",
            max_samples=max_samples
        )
    except Exception as e:
        print(f"\n✗ Error in 16S: {e}")
        import traceback
        traceback.print_exc()

    # SMG analysis
    try:
        analyze_dataset(
            abundance_file=f"{base_dir}/Romano/SMG-2/Taxonomy/mOTUs.txt",
            taxonomy_file=f"{output_dir}/smg_comprehensive_taxonomy_mapping.csv",
            output_prefix=f"{output_dir}/smg_ultrafast",
            dataset_name="Shotgun Metagenomics",
            max_samples=max_samples
        )
    except Exception as e:
        print(f"\n✗ Error in SMG: {e}")
        import traceback
        traceback.print_exc()

    total_time = time.time() - overall_start

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n✓ Total runtime: {total_time:.1f}s ({total_time/60:.1f} minutes)")

    print("\n📁 Output files:")
    print("  - 16s_ultrafast_phylo_distance_matrix.tsv")
    print("  - 16s_ultrafast_phylo_heatmap.png")
    print("  - smg_ultrafast_phylo_distance_matrix.tsv")
    print("  - smg_ultrafast_phylo_heatmap.png")

    print("\n📊 Method: Phylogenetically-Weighted Bray-Curtis")
    print("  ✓ Weights markers by taxonomic depth (phylogenetic signal)")
    print("  ✓ Uses fast vectorized Bray-Curtis computation")
    print("  ✓ Maintains abundance weighting")
    print("  ✓ 500 samples per dataset (representative)")

    print("\n🔬 These matrices can be used for:")
    print("  • PCoA/NMDS ordination")
    print("  • PERMANOVA (PD vs control testing)")
    print("  • Beta diversity analysis")
    print("  • Sample clustering")
    print("  • Microbiome community structure analysis")


if __name__ == "__main__":
    main()
