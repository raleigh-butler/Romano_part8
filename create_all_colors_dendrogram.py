#!/usr/bin/env python3
"""
Create dendrograms with ALL dendrogram colors mapped to taxonomic labels
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
import matplotlib.patches as mpatches
import csv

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


def load_abundance_data(abundance_file, taxonomy_dict):
    """Load and prepare abundance data"""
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
        df = df.T

    # Filter to markers with taxonomy
    valid_markers = [m for m in df.columns if m in taxonomy_dict]
    df_filtered = df[valid_markers]

    return df_filtered


def get_cluster_taxonomic_profile(abundance_df, taxonomy_dict, cluster_samples, top_n=2):
    """
    Identify the characteristic taxa for samples in this cluster
    Returns the most abundant/distinctive families and genera
    """
    # Get abundance data for samples in this cluster
    cluster_data = abundance_df.loc[cluster_samples]

    # Calculate mean abundance for each marker in this cluster
    mean_abundance = cluster_data.mean(axis=0)

    # Get top markers by abundance
    top_markers = mean_abundance.nlargest(top_n * 3).index.tolist()

    # Extract family and genus info
    families = {}
    genera = {}

    for marker in top_markers:
        if marker in taxonomy_dict:
            tax = taxonomy_dict[marker]
            family = tax.get('family', 'Unknown')
            genus = tax.get('genus', 'Unknown')

            if family != 'Unknown':
                families[family] = families.get(family, 0) + mean_abundance[marker]
            if genus != 'Unknown':
                genera[genus] = genera.get(genus, 0) + mean_abundance[marker]

    # Get top families and genera
    top_families = sorted(families.items(), key=lambda x: x[1], reverse=True)[:top_n]
    top_genera = sorted(genera.items(), key=lambda x: x[1], reverse=True)[:top_n]

    # Format the label
    if top_families:
        primary_family = top_families[0][0]
        if top_genera:
            primary_genus = top_genera[0][0]
            if primary_genus != 'Unknown':
                label = f"{primary_family}/{primary_genus}"
            else:
                label = f"Family: {primary_family}"
        else:
            label = f"Family: {primary_family}"
    elif top_genera:
        primary_genus = top_genera[0][0]
        label = f"Genus: {primary_genus}"
    else:
        label = "Mixed taxa"

    return label, top_families, top_genera


def create_taxonomically_labeled_dendrogram(distance_file, abundance_file, taxonomy_file,
                                            output_file, title):
    """Create dendrogram with ALL colors mapped to taxonomic labels"""

    print(f"\nCreating taxonomically-labeled dendrogram: {title}")

    # Load taxonomy
    print("  Loading taxonomy mapping...")
    taxonomy_dict = load_taxonomy_mapping(taxonomy_file)
    print(f"  Loaded {len(taxonomy_dict)} taxonomic mappings")

    # Load abundance data
    print("  Loading abundance data...")
    abundance_df = load_abundance_data(abundance_file, taxonomy_dict)
    print(f"  Loaded {len(abundance_df)} samples × {len(abundance_df.columns)} markers")

    # Load distance matrix
    print("  Loading distance matrix...")
    df_dist = pd.read_csv(distance_file, sep='\t', index_col=0)
    dist_matrix = df_dist.values

    # Match samples
    distance_samples = df_dist.index.tolist()
    abundance_samples = abundance_df.index.tolist()
    common_samples = [s for s in distance_samples if s in abundance_samples]

    print(f"  Common samples: {len(common_samples)}")

    # Filter distance matrix to common samples
    sample_indices = [distance_samples.index(s) for s in common_samples]
    dist_matrix_filtered = dist_matrix[np.ix_(sample_indices, sample_indices)]
    abundance_df_filtered = abundance_df.loc[common_samples]

    # Subsample for visualization
    n_viz = min(200, len(common_samples))
    if len(common_samples) > n_viz:
        print(f"  Subsampling to {n_viz} samples for visualization...")
        np.random.seed(42)
        indices = np.random.choice(len(common_samples), n_viz, replace=False)
        dist_matrix_viz = dist_matrix_filtered[np.ix_(indices, indices)]
        viz_samples = [common_samples[i] for i in indices]
        abundance_df_viz = abundance_df_filtered.iloc[indices]
    else:
        dist_matrix_viz = dist_matrix_filtered
        viz_samples = common_samples
        abundance_df_viz = abundance_df_filtered

    # Clustering
    print("  Performing hierarchical clustering...")
    condensed = squareform(dist_matrix_viz, checks=False)
    linkage_matrix = linkage(condensed, method='average')

    max_dist = linkage_matrix[:, 2].max()
    color_threshold = max_dist * 0.6

    # Create figure
    fig, ax = plt.subplots(figsize=(18, 9))

    # Create dendrogram
    dendro = dendrogram(
        linkage_matrix,
        ax=ax,
        no_labels=True,
        color_threshold=color_threshold,
        above_threshold_color='#333333'
    )

    # Get ALL colors from leaf colors
    leaf_order = dendro['leaves']
    leaf_colors = dendro['leaves_color_list']

    # Map colors to samples
    print("\n  Mapping colors to samples...")
    color_to_sample_indices = {}
    for leaf_idx, color in zip(leaf_order, leaf_colors):
        if color not in color_to_sample_indices:
            color_to_sample_indices[color] = []
        color_to_sample_indices[color].append(leaf_idx)

    print(f"  Found {len(color_to_sample_indices)} unique colors in dendrogram")

    # Get taxonomic profile for each color
    print("\n  Identifying taxonomic profiles for each color...")
    color_labels = {}

    for color, sample_indices in color_to_sample_indices.items():
        # Get sample names for this color
        cluster_sample_names = [viz_samples[i] for i in sample_indices]

        # Skip if above-threshold color
        if color == '#333333':
            continue

        # Get taxonomic profile
        label, families, genera = get_cluster_taxonomic_profile(
            abundance_df_viz, taxonomy_dict, cluster_sample_names, top_n=2
        )

        color_labels[color] = {
            'label': label,
            'size': len(cluster_sample_names),
            'families': families,
            'genera': genera
        }

        print(f"    Color {color}: {label} (n={len(cluster_sample_names)})")

    # Create title and labels
    ax.set_title(f'{title}\nPhylogenetic Clusters with Taxonomic Profiles',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Sample Index', fontsize=12)
    ax.set_ylabel('Phylogenetic Distance', fontsize=12)

    # Create legend with ALL colors
    legend_elements = []

    # Sort by cluster size
    sorted_colors = sorted(color_labels.items(),
                          key=lambda x: x[1]['size'],
                          reverse=True)

    for color, info in sorted_colors:
        label_text = f"{info['label']} (n={info['size']})"

        legend_elements.append(mpatches.Patch(
            facecolor=color, edgecolor='black',
            label=label_text
        ))

    # Add legend with appropriate number of columns
    ncols = 1 if len(legend_elements) <= 10 else 2
    ax.legend(handles=legend_elements, loc='upper left', fontsize=8,
             frameon=True, fancybox=True, shadow=True, ncol=ncols,
             title='Phylogenetic Clusters', title_fontsize=9)

    # Grid
    ax.grid(axis='y', alpha=0.2, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n  ✓ Saved: {output_file}")

    # Create detailed report
    report_file = output_file.replace('.png', '_detailed_report.txt')
    with open(report_file, 'w') as f:
        f.write(f"{title}\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total Samples: {n_viz}\n")
        f.write(f"Unique Colors/Clusters: {len(color_labels)}\n\n")

        for color, info in sorted(color_labels.items(),
                                 key=lambda x: x[1]['size'],
                                 reverse=True):
            f.write(f"\nColor: {color}\n")
            f.write(f"  Label: {info['label']}\n")
            f.write(f"  Sample count: {info['size']}\n")
            f.write(f"  Top families:\n")
            for family, abundance in info['families'][:3]:
                f.write(f"    - {family}: {abundance:.4f}\n")
            f.write(f"  Top genera:\n")
            for genus, abundance in info['genera'][:3]:
                f.write(f"    - {genus}: {abundance:.4f}\n")

    print(f"  ✓ Saved: {report_file}")

    return color_labels


def main():
    """Create taxonomically-labeled dendrograms with ALL colors"""

    print("=" * 70)
    print("CREATING COMPLETE TAXONOMICALLY-LABELED PHYLOGENETIC DENDROGRAMS")
    print("(ALL DENDROGRAM COLORS MAPPED TO TAXONOMY)")
    print("=" * 70)

    base_dir = "/Users/raleigh/Desktop/FIG"
    output_dir = f"{base_dir}/Romano_part8"

    # 16S dataset
    print("\n16S rRNA DATASET:")
    create_taxonomically_labeled_dendrogram(
        distance_file=f'{output_dir}/16s_ultrafast_phylo_distance_matrix.tsv',
        abundance_file=f'{base_dir}/Romano/16S-2/Taxonomy_16S.txt',
        taxonomy_file=f'{output_dir}/16s_comprehensive_taxonomy_mapping.csv',
        output_file=f'{output_dir}/16s_phylo_complete_taxonomic_dendrogram.png',
        title='16S rRNA - Phylogenetic Clusters'
    )

    # SMG dataset
    print("\nSHOTGUN METAGENOMICS DATASET:")
    create_taxonomically_labeled_dendrogram(
        distance_file=f'{output_dir}/smg_ultrafast_phylo_distance_matrix.tsv',
        abundance_file=f'{base_dir}/Romano/SMG-2/Taxonomy/mOTUs.txt',
        taxonomy_file=f'{output_dir}/smg_comprehensive_taxonomy_mapping.csv',
        output_file=f'{output_dir}/smg_phylo_complete_taxonomic_dendrogram.png',
        title='Shotgun Metagenomics - Phylogenetic Clusters'
    )

    print("\n" + "=" * 70)
    print("COMPLETE TAXONOMICALLY-LABELED DENDROGRAMS DONE!")
    print("=" * 70)
    print("\n✓ Output files:")
    print("  16S Dataset:")
    print("    - 16s_phylo_complete_taxonomic_dendrogram.png")
    print("    - 16s_phylo_complete_taxonomic_dendrogram_detailed_report.txt")
    print("\n  SMG Dataset:")
    print("    - smg_phylo_complete_taxonomic_dendrogram.png")
    print("    - smg_phylo_complete_taxonomic_dendrogram_detailed_report.txt")
    print("\nFeatures:")
    print("  • ALL colored branches are labeled in the legend")
    print("  • Each color mapped to its dominant taxonomic family/genus")
    print("  • No missing colors or taxonomic information")
    print("  • Detailed reports with full taxonomic breakdown")


if __name__ == "__main__":
    main()
