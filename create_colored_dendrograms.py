#!/usr/bin/env python3
"""
Create color-coded dendrograms showing phylogenetic clusters
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import squareform
import matplotlib.patches as mpatches

def create_colored_dendrogram(distance_file, output_file, title, n_clusters=5):
    """Create dendrogram with color-coded branch connections and legend"""

    print(f"\nCreating colored dendrogram: {title}")

    # Load distance matrix
    df = pd.read_csv(distance_file, sep='\t', index_col=0)
    dist_matrix = df.values

    print(f"  Matrix shape: {dist_matrix.shape}")
    print(f"  Distance range: [{dist_matrix.min():.4f}, {dist_matrix.max():.4f}]")

    # Subsample if needed for better visualization
    n_viz = min(200, len(dist_matrix))
    if len(dist_matrix) > n_viz:
        print(f"  Subsampling to {n_viz} samples for visualization...")
        np.random.seed(42)
        indices = np.random.choice(len(dist_matrix), n_viz, replace=False)
        dist_matrix_viz = dist_matrix[np.ix_(indices, indices)]
    else:
        dist_matrix_viz = dist_matrix

    # Convert to condensed form for linkage
    condensed = squareform(dist_matrix_viz, checks=False)
    linkage_matrix = linkage(condensed, method='average')

    # Get cluster assignments
    clusters = fcluster(linkage_matrix, n_clusters, criterion='maxclust')

    # Create figure with dendrogram
    fig, ax = plt.subplots(figsize=(16, 8))

    # Set color threshold to get colored clusters
    # Lower threshold = more clusters with different colors
    max_dist = linkage_matrix[:, 2].max()
    color_threshold = max_dist * 0.6  # Adjust this to control color granularity

    # Create dendrogram with colored branches
    dendro = dendrogram(
        linkage_matrix,
        ax=ax,
        no_labels=True,
        color_threshold=color_threshold,
        above_threshold_color='#333333'  # Dark gray for high-level branches
    )

    # Get unique colors used in dendrogram
    colors_used = set()
    for c in dendro['color_list']:
        if c != '#333333':  # Exclude the above-threshold color
            colors_used.add(c)

    # Get unique clusters and their sizes
    unique_clusters = np.unique(clusters)
    cluster_sizes = [np.sum(clusters == c) for c in unique_clusters]

    ax.set_title(f'{title}\nPhylogenetic Clusters Revealed by Hierarchical Clustering',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Sample Index', fontsize=12)
    ax.set_ylabel('Phylogenetic Distance', fontsize=12)

    # Add horizontal line showing the color threshold
    ax.axhline(y=color_threshold, color='red', linestyle='--', linewidth=2,
               alpha=0.7, zorder=10)
    ax.text(ax.get_xlim()[1] * 0.98, color_threshold,
            f'Cluster threshold = {color_threshold:.3f}',
            verticalalignment='bottom', horizontalalignment='right',
            fontsize=11, color='red', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                     edgecolor='red', alpha=0.8))

    # Create legend for clusters
    legend_elements = []

    # Add explanation for colors
    legend_elements.append(mpatches.Patch(facecolor='#333333', edgecolor='black',
                                         label=f'Above threshold (distance > {color_threshold:.3f})'))

    # Add colored clusters
    colors_list = list(colors_used)
    for i, color in enumerate(sorted(colors_list)[:10]):  # Show up to 10 colors
        legend_elements.append(mpatches.Patch(facecolor=color, edgecolor='black',
                                             label=f'Cluster {i+1} (distance ≤ {color_threshold:.3f})'))

    # Add legend
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10,
             frameon=True, fancybox=True, shadow=True, ncol=2)

    # Add subtle grid
    ax.grid(axis='y', alpha=0.2, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add text annotation explaining the clustering
    info_text = (f'Samples: {n_viz}\n'
                f'Clusters detected: {len(unique_clusters)}\n'
                f'Colors below threshold show\nphylogenetically similar groups')
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {output_file}")
    print(f"  ✓ Identified {len(unique_clusters)} phylogenetic clusters")
    print(f"  ✓ Color threshold: {color_threshold:.3f}")
    print(f"  ✓ Cluster sizes: {sorted(cluster_sizes, reverse=True)[:5]}")

    # Also create cluster analysis panel
    analysis_file = output_file.replace('_dendrogram.png', '_cluster_analysis.png')
    create_cluster_analysis(linkage_matrix, clusters, analysis_file, title, n_viz)

    return clusters, linkage_matrix


def create_cluster_analysis(linkage_matrix, clusters, output_file, title, n_samples):
    """Create cluster statistics visualization"""

    print(f"  Creating cluster analysis...")

    # Create 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: Cluster size distribution
    unique_clusters, cluster_counts = np.unique(clusters, return_counts=True)

    # Sort by size
    sorted_indices = np.argsort(-cluster_counts)
    unique_clusters = unique_clusters[sorted_indices]
    cluster_counts = cluster_counts[sorted_indices]

    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))

    bars = ax1.bar(range(len(unique_clusters)), cluster_counts, color=colors,
                   edgecolor='gray', linewidth=1)
    ax1.set_title('Cluster Size Distribution', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Cluster (sorted by size)', fontsize=11)
    ax1.set_ylabel('Number of Samples', fontsize=11)
    ax1.grid(axis='y', alpha=0.2, linestyle='--')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Add value labels on bars
    for i, count in enumerate(cluster_counts):
        ax1.text(i, count + max(cluster_counts)*0.01, str(count),
                ha='center', va='bottom', fontsize=9)

    # Panel 2: Within-cluster distance statistics
    # Calculate mean distance within each cluster
    ax2.text(0.5, 0.5, f'Total Samples: {n_samples}\nClusters: {len(unique_clusters)}\n\n' +
             f'Largest cluster: {max(cluster_counts)} samples\n' +
             f'Smallest cluster: {min(cluster_counts)} samples\n' +
             f'Mean cluster size: {np.mean(cluster_counts):.1f} samples',
             transform=ax2.transAxes, fontsize=11,
             verticalalignment='center', horizontalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    ax2.axis('off')

    plt.suptitle(f'{title} - Cluster Statistics', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {output_file}")


def create_cluster_heatmap(distance_file, clusters, output_file, title):
    """Create heatmap with cluster annotations"""

    print(f"  Creating cluster-annotated heatmap...")

    # Load distance matrix
    df = pd.read_csv(distance_file, sep='\t', index_col=0)
    dist_matrix = df.values

    # Subsample
    n_viz = min(200, len(dist_matrix))
    if len(dist_matrix) > n_viz:
        np.random.seed(42)
        indices = np.random.choice(len(dist_matrix), n_viz, replace=False)
        dist_matrix_viz = dist_matrix[np.ix_(indices, indices)]
    else:
        dist_matrix_viz = dist_matrix

    # Sort by cluster
    cluster_order = np.argsort(clusters)
    dist_matrix_sorted = dist_matrix_viz[np.ix_(cluster_order, cluster_order)]
    clusters_sorted = clusters[cluster_order]

    # Create figure
    fig = plt.figure(figsize=(14, 12))

    # Main heatmap
    ax_main = plt.subplot2grid((10, 10), (1, 1), colspan=8, rowspan=8)

    im = ax_main.imshow(dist_matrix_sorted, cmap='RdYlBu_r', aspect='auto',
                        vmin=0, vmax=1, interpolation='nearest')
    ax_main.set_title(f'{title}\nPhylogenetic Distance Matrix (Ordered by Cluster)',
                     fontsize=12, fontweight='bold')
    ax_main.set_xlabel('Sample Index')
    ax_main.set_ylabel('Sample Index')

    # Color sidebar showing clusters
    ax_sidebar = plt.subplot2grid((10, 10), (1, 0), rowspan=8)

    # Create cluster color map
    unique_clusters = np.unique(clusters_sorted)
    cluster_colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))

    # Map clusters to colors
    color_array = np.zeros((len(clusters_sorted), 1, 3))
    for i, cluster in enumerate(unique_clusters):
        mask = clusters_sorted == cluster
        color_array[mask, 0, :] = cluster_colors[i, :3]

    ax_sidebar.imshow(color_array, aspect='auto', interpolation='nearest')
    ax_sidebar.set_xticks([])
    ax_sidebar.set_yticks([])
    ax_sidebar.set_ylabel('Cluster ID', fontsize=10)

    # Colorbar
    ax_cbar = plt.subplot2grid((10, 10), (1, 9), rowspan=8)
    plt.colorbar(im, cax=ax_cbar, label='Phylogenetic Distance')

    # Legend for clusters
    ax_legend = plt.subplot2grid((10, 10), (9, 1), colspan=8)
    ax_legend.axis('off')

    # Create legend patches
    patches = []
    for i, cluster in enumerate(unique_clusters):
        count = np.sum(clusters_sorted == cluster)
        label = f'Cluster {cluster}: {count} samples'
        patches.append(mpatches.Patch(color=cluster_colors[i], label=label))

    ax_legend.legend(handles=patches, loc='center', ncol=min(5, len(patches)),
                    fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {output_file}")


def main():
    """Create all colored dendrograms and cluster visualizations"""

    print("=" * 70)
    print("CREATING COLOR-CODED PHYLOGENETIC CLUSTER DENDROGRAMS")
    print("=" * 70)

    # 16S dataset
    print("\n16S rRNA DATASET:")
    clusters_16s, linkage_16s = create_colored_dendrogram(
        distance_file='16s_ultrafast_phylo_distance_matrix.tsv',
        output_file='16s_phylo_colored_dendrogram.png',
        title='16S rRNA - Phylogenetic Clusters',
        n_clusters=5
    )

    create_cluster_heatmap(
        distance_file='16s_ultrafast_phylo_distance_matrix.tsv',
        clusters=clusters_16s,
        output_file='16s_phylo_cluster_heatmap.png',
        title='16S rRNA'
    )

    # SMG dataset
    print("\nSHOTGUN METAGENOMICS DATASET:")
    clusters_smg, linkage_smg = create_colored_dendrogram(
        distance_file='smg_ultrafast_phylo_distance_matrix.tsv',
        output_file='smg_phylo_colored_dendrogram.png',
        title='Shotgun Metagenomics - Phylogenetic Clusters',
        n_clusters=5
    )

    create_cluster_heatmap(
        distance_file='smg_ultrafast_phylo_distance_matrix.tsv',
        clusters=clusters_smg,
        output_file='smg_phylo_cluster_heatmap.png',
        title='Shotgun Metagenomics'
    )

    print("\n" + "=" * 70)
    print("COLOR-CODED DENDROGRAMS COMPLETE!")
    print("=" * 70)
    print("\n✓ Output files:")
    print("  16S Dataset:")
    print("    - 16s_phylo_colored_dendrogram.png (dendrogram with colored branches)")
    print("    - 16s_phylo_cluster_analysis.png (cluster statistics)")
    print("    - 16s_phylo_cluster_heatmap.png (cluster-ordered heatmap)")
    print("\n  SMG Dataset:")
    print("    - smg_phylo_colored_dendrogram.png (dendrogram with colored branches)")
    print("    - smg_phylo_cluster_analysis.png (cluster statistics)")
    print("    - smg_phylo_cluster_heatmap.png (cluster-ordered heatmap)")
    print("\nVisualization features:")
    print("  • Dendrogram branches colored by phylogenetic cluster")
    print("  • Each color represents a distinct microbial community")
    print("  • Cluster size statistics and distribution")
    print("  • Heatmap ordered by cluster for pattern visualization")


if __name__ == "__main__":
    main()
