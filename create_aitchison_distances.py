#!/usr/bin/env python3
"""
Aitchison Distance Analysis
Compositionally-appropriate distance metric using CLR transformation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
import time

def clr_transform(abundance_data, pseudocount=1e-6):
    """
    Centered Log-Ratio (CLR) transformation

    CLR(x) = log(x / geometric_mean(x))

    This makes compositional data appropriate for standard distance metrics
    """
    # Add pseudocount to avoid log(0)
    data_pseudo = abundance_data + pseudocount

    # Compute geometric mean for each sample (row)
    geo_mean = np.exp(np.mean(np.log(data_pseudo), axis=1, keepdims=True))

    # CLR transformation
    clr_data = np.log(data_pseudo / geo_mean)

    return clr_data


def compute_aitchison_distance(abundance_df):
    """
    Compute Aitchison distance matrix

    Aitchison distance = Euclidean distance on CLR-transformed data
    This is the proper distance metric for compositional data
    """
    print("   Applying CLR transformation...")

    # Get abundance matrix (samples × features)
    abundance_matrix = abundance_df.values

    # CLR transform
    clr_matrix = clr_transform(abundance_matrix)

    print(f"   CLR matrix shape: {clr_matrix.shape}")
    print(f"   CLR range: [{clr_matrix.min():.3f}, {clr_matrix.max():.3f}]")

    # Compute Euclidean distance on CLR-transformed data (= Aitchison distance)
    print("   Computing Aitchison distances (Euclidean on CLR)...")

    start_time = time.time()
    distances = pdist(clr_matrix, metric='euclidean')
    distance_matrix = squareform(distances)
    elapsed = time.time() - start_time

    print(f"   ✓ Computed {len(distances):,} distances in {elapsed:.2f}s")

    return distance_matrix


def load_abundance_data(abundance_file, max_samples=500):
    """Load abundance data"""
    print("   Loading abundance data...")
    df = pd.read_csv(abundance_file, sep='\t', index_col=0)

    # Check if transposition needed
    first_idx = str(df.index[0])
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

    print(f"   Loaded: {len(df)} samples × {len(df.columns)} markers")

    # Subsample if needed
    if len(df) > max_samples:
        print(f"   Subsampling to {max_samples} samples...")
        np.random.seed(42)
        indices = np.random.choice(len(df), max_samples, replace=False)
        df = df.iloc[indices]

    print(f"   Final: {len(df)} samples × {len(df.columns)} markers")

    return df


def create_aitchison_visualizations(distance_matrix, samples, output_prefix, title):
    """Create heatmap and dendrogram visualizations"""

    print("\n   Creating visualizations...")

    # 1. Enhanced heatmap (3-panel)
    fig = plt.figure(figsize=(16, 5))

    # Subsample for visualization
    n_viz = min(100, len(samples))
    if len(samples) > n_viz:
        np.random.seed(42)
        indices = np.random.choice(len(samples), n_viz, replace=False)
        dist_viz = distance_matrix[np.ix_(indices, indices)]
    else:
        dist_viz = distance_matrix

    # Panel 1: Original distance matrix
    ax1 = plt.subplot(131)
    sns.heatmap(dist_viz, cmap='RdYlBu_r', xticklabels=False, yticklabels=False,
                cbar_kws={'label': 'Aitchison Distance'}, ax=ax1)
    ax1.set_title('Aitchison Distance Matrix\n(Red=Similar, Blue=Different)')

    # Panel 2: Clustered matrix
    ax2 = plt.subplot(132)
    condensed = squareform(dist_viz, checks=False)
    linkage_matrix = linkage(condensed, method='average')
    dendro = dendrogram(linkage_matrix, no_plot=True)
    order = dendro['leaves']
    dist_ordered = dist_viz[np.ix_(order, order)]

    sns.heatmap(dist_ordered, cmap='RdYlBu_r', xticklabels=False, yticklabels=False,
                cbar_kws={'label': 'Aitchison Distance'}, ax=ax2)
    ax2.set_title('Clustered Matrix\n(Samples grouped by similarity)')

    # Panel 3: Distance distribution
    ax3 = plt.subplot(133)
    upper_tri = dist_viz[np.triu_indices_from(dist_viz, k=1)]
    ax3.hist(upper_tri, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax3.axvline(upper_tri.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean = {upper_tri.mean():.2f}')
    ax3.axvline(np.median(upper_tri), color='orange', linestyle='--', linewidth=2,
                label=f'Median = {np.median(upper_tri):.2f}')
    ax3.set_xlabel('Aitchison Distance')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distance Distribution')
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.suptitle(f'{title}\nAitchison Distance (Compositionally Appropriate)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_aitchison_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   ✓ Saved: {output_prefix}_aitchison_heatmap.png")

    # 2. Dendrogram
    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(linkage_matrix, no_labels=True, ax=ax, color_threshold=0)
    ax.set_title(f'{title}\nHierarchical Clustering (Aitchison Distance)')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Aitchison Distance')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_prefix}_aitchison_dendrogram.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   ✓ Saved: {output_prefix}_aitchison_dendrogram.png")


def analyze_dataset(abundance_file, output_prefix, dataset_name, max_samples=500):
    """Complete Aitchison distance analysis"""

    print("\n" + "=" * 70)
    print(f"AITCHISON DISTANCE ANALYSIS: {dataset_name}")
    print("=" * 70)

    start_time = time.time()

    # Load data
    print("\n1. Loading data...")
    abundance_df = load_abundance_data(abundance_file, max_samples=max_samples)

    # Compute Aitchison distances
    print("\n2. Computing Aitchison distances...")
    distance_matrix = compute_aitchison_distance(abundance_df)

    samples = abundance_df.index.tolist()

    # Statistics
    print("\n3. Distance statistics:")
    upper_tri = distance_matrix[np.triu_indices_from(distance_matrix, k=1)]
    print(f"   Mean: {np.mean(upper_tri):.4f}")
    print(f"   Median: {np.median(upper_tri):.4f}")
    print(f"   Range: [{np.min(upper_tri):.4f}, {np.max(upper_tri):.4f}]")
    print(f"   Std: {np.std(upper_tri):.4f}")

    # Save distance matrix
    print("\n4. Saving distance matrix...")
    df_dist = pd.DataFrame(distance_matrix, index=samples, columns=samples)
    df_dist.to_csv(f"{output_prefix}_aitchison_distance_matrix.tsv", sep='\t')
    print(f"   ✓ Saved: {output_prefix}_aitchison_distance_matrix.tsv")

    # Create visualizations
    print("\n5. Creating visualizations...")
    create_aitchison_visualizations(distance_matrix, samples, output_prefix, dataset_name)

    elapsed = time.time() - start_time
    print(f"\n✓ {dataset_name} complete in {elapsed:.1f}s!")

    return distance_matrix, samples


def main():
    """Main execution"""

    print("=" * 70)
    print("AITCHISON DISTANCE ANALYSIS")
    print("Method: CLR transformation + Euclidean distance")
    print("Purpose: Compositionally-appropriate distance metric")
    print("=" * 70)

    base_dir = "/Users/raleigh/Desktop/FIG"
    output_dir = f"{base_dir}/Romano_part8"

    max_samples = 500
    overall_start = time.time()

    # 16S analysis
    try:
        analyze_dataset(
            abundance_file=f"{base_dir}/Romano/16S-2/Taxonomy_16S.txt",
            output_prefix=f"{output_dir}/16s",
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
            output_prefix=f"{output_dir}/smg",
            dataset_name="Shotgun Metagenomics",
            max_samples=max_samples
        )
    except Exception as e:
        print(f"\n✗ Error in SMG: {e}")
        import traceback
        traceback.print_exc()

    total_time = time.time() - overall_start

    print("\n" + "=" * 70)
    print("AITCHISON DISTANCE ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"\n✓ Total runtime: {total_time:.1f}s ({total_time/60:.1f} minutes)")

    print("\n📁 Output files:")
    print("  - 16s_aitchison_distance_matrix.tsv")
    print("  - 16s_aitchison_heatmap.png")
    print("  - 16s_aitchison_dendrogram.png")
    print("  - smg_aitchison_distance_matrix.tsv")
    print("  - smg_aitchison_heatmap.png")
    print("  - smg_aitchison_dendrogram.png")

    print("\n📊 Aitchison Distance Properties:")
    print("  ✓ Compositionally appropriate (handles relative abundances)")
    print("  ✓ CLR transformation removes compositionality constraint")
    print("  ✓ Euclidean distance on CLR-transformed data")
    print("  ✓ Widely used in microbiome beta diversity analysis")

    print("\n🔬 Comparison with Phylogenetic Distance:")
    print("  • Aitchison: Compositional appropriateness (no phylogenetic info)")
    print("  • Phylogenetic: Evolutionary relationships weighted by taxonomy")
    print("  • Use both for comprehensive microbiome analysis")


if __name__ == "__main__":
    main()
