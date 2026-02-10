#!/usr/bin/env python3
"""
Create improved heatmaps with better color scaling and clustering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

def create_enhanced_heatmap(distance_file, output_file, title):
    """Create enhanced heatmap with clustering"""

    print(f"\nCreating enhanced heatmap: {title}")

    # Load distance matrix
    df = pd.read_csv(distance_file, sep='\t', index_col=0)
    dist_matrix = df.values

    print(f"  Matrix shape: {dist_matrix.shape}")
    print(f"  Distance range: [{dist_matrix.min():.4f}, {dist_matrix.max():.4f}]")

    # Subsample to 100 for better visualization
    n_viz = min(100, len(dist_matrix))
    if len(dist_matrix) > n_viz:
        print(f"  Subsampling to {n_viz} samples for visualization...")
        np.random.seed(42)
        indices = np.random.choice(len(dist_matrix), n_viz, replace=False)
        dist_matrix_viz = dist_matrix[np.ix_(indices, indices)]
    else:
        dist_matrix_viz = dist_matrix

    # Create figure with multiple panels
    fig = plt.figure(figsize=(16, 5))

    # Panel 1: Regular heatmap with better color scale
    ax1 = plt.subplot(131)

    # Use better colormap and scale
    sns.heatmap(dist_matrix_viz,
                cmap='RdYlBu_r',  # Red (close) to Blue (far)
                xticklabels=False,
                yticklabels=False,
                cbar_kws={'label': 'Phylogenetic Distance'},
                vmin=0,
                vmax=1,
                ax=ax1)
    ax1.set_title('Distance Matrix\n(Red=Similar, Blue=Different)')

    # Panel 2: Clustered heatmap
    ax2 = plt.subplot(132)

    # Perform hierarchical clustering
    # Convert to condensed form for linkage
    condensed = squareform(dist_matrix_viz, checks=False)
    linkage_matrix = linkage(condensed, method='average')

    # Get clustering order
    dendro = dendrogram(linkage_matrix, no_plot=True)
    order = dendro['leaves']

    # Reorder matrix
    dist_matrix_ordered = dist_matrix_viz[np.ix_(order, order)]

    sns.heatmap(dist_matrix_ordered,
                cmap='RdYlBu_r',
                xticklabels=False,
                yticklabels=False,
                cbar_kws={'label': 'Phylogenetic Distance'},
                vmin=0,
                vmax=1,
                ax=ax2)
    ax2.set_title('Clustered Matrix\n(Samples grouped by similarity)')

    # Panel 3: Distance distribution
    ax3 = plt.subplot(133)

    # Get upper triangle (exclude diagonal)
    upper_tri = dist_matrix_viz[np.triu_indices_from(dist_matrix_viz, k=1)]

    ax3.hist(upper_tri, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax3.axvline(upper_tri.mean(), color='red', linestyle='--', linewidth=2,
                label=f'Mean = {upper_tri.mean():.3f}')
    ax3.axvline(np.median(upper_tri), color='orange', linestyle='--', linewidth=2,
                label=f'Median = {np.median(upper_tri):.3f}')
    ax3.set_xlabel('Phylogenetic Distance')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distance Distribution')
    ax3.legend()
    ax3.grid(alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {output_file}")

    # Also create a dendrogram
    dendro_file = output_file.replace('_heatmap.png', '_dendrogram.png')

    fig, ax = plt.subplots(figsize=(12, 6))
    dendrogram(linkage_matrix, no_labels=True, ax=ax, color_threshold=0)
    ax.set_title(f'{title}\nHierarchical Clustering Dendrogram')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Distance')
    plt.tight_layout()
    plt.savefig(dendro_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {dendro_file}")


def main():
    """Create enhanced visualizations"""

    print("=" * 70)
    print("CREATING ENHANCED PHYLOGENETIC DISTANCE VISUALIZATIONS")
    print("=" * 70)

    # 16S dataset
    create_enhanced_heatmap(
        distance_file='16s_ultrafast_phylo_distance_matrix.tsv',
        output_file='16s_phylo_enhanced_heatmap.png',
        title='16S rRNA - Phylogenetic Distances'
    )

    # SMG dataset
    create_enhanced_heatmap(
        distance_file='smg_ultrafast_phylo_distance_matrix.tsv',
        output_file='smg_phylo_enhanced_heatmap.png',
        title='Shotgun Metagenomics - Phylogenetic Distances'
    )

    print("\n" + "=" * 70)
    print("ENHANCED VISUALIZATIONS COMPLETE!")
    print("=" * 70)
    print("\n✓ Output files:")
    print("  - 16s_phylo_enhanced_heatmap.png (3-panel view)")
    print("  - 16s_phylo_dendrogram.png (clustering tree)")
    print("  - smg_phylo_enhanced_heatmap.png (3-panel view)")
    print("  - smg_phylo_dendrogram.png (clustering tree)")
    print("\nEach heatmap shows:")
    print("  • Original distance matrix with better colors")
    print("  • Clustered matrix (samples grouped by similarity)")
    print("  • Distance distribution histogram")


if __name__ == "__main__":
    main()
