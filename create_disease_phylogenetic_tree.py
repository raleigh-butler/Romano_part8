#!/usr/bin/env python3
"""
Create phylogenetic tree of bacterial markers colored by PD vs HC association

Shows if Parkinson's disease-associated microbiome changes cluster phylogenetically
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import csv
from scipy.stats import mannwhitneyu
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
import matplotlib.patches as mpatches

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


def load_metadata(metadata_file):
    """Load metadata and extract PD status"""
    metadata = {}
    with open(metadata_file, 'r') as f:
        # Skip header
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 5:
                sample_id = parts[1]
                pd_status = parts[4]
                if pd_status in ['PD', 'HC']:
                    metadata[sample_id] = 1 if pd_status == 'PD' else 0
    return metadata


def load_abundance_data(abundance_file, metadata_dict, taxonomy_dict):
    """Load and prepare abundance data with PD labels"""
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
        print("   Transposing data...")
        df = df.T

    # Filter to samples with metadata
    common_samples = [s for s in df.index if s in metadata_dict]
    df_filtered = df.loc[common_samples]

    # Filter to markers with taxonomy
    valid_markers = [m for m in df_filtered.columns if m in taxonomy_dict]
    df_filtered = df_filtered[valid_markers]

    # Add PD labels
    pd_labels = [metadata_dict[s] for s in df_filtered.index]

    print(f"   Loaded: {len(df_filtered)} samples × {len(valid_markers)} markers")
    print(f"   PD samples: {sum(pd_labels)}, HC samples: {len(pd_labels) - sum(pd_labels)}")

    return df_filtered, pd_labels


def find_disease_associated_markers(abundance_df, pd_labels, p_threshold=0.01):
    """
    Find markers significantly associated with PD vs HC
    Returns markers with their effect sizes and p-values
    """
    print("\n   Testing markers for PD vs HC association...")

    pd_samples = [i for i, label in enumerate(pd_labels) if label == 1]
    hc_samples = [i for i, label in enumerate(pd_labels) if label == 0]

    marker_results = {}

    for marker in abundance_df.columns:
        pd_values = abundance_df.iloc[pd_samples][marker].values
        hc_values = abundance_df.iloc[hc_samples][marker].values

        # Mann-Whitney U test
        try:
            stat, p_value = mannwhitneyu(pd_values, hc_values, alternative='two-sided')

            # Effect size (mean difference)
            pd_mean = np.mean(pd_values)
            hc_mean = np.mean(hc_values)
            effect_size = pd_mean - hc_mean
            fold_change = pd_mean / hc_mean if hc_mean > 0 else 0

            marker_results[marker] = {
                'p_value': p_value,
                'effect_size': effect_size,
                'fold_change': fold_change,
                'pd_mean': pd_mean,
                'hc_mean': hc_mean,
                'direction': 'PD_elevated' if effect_size > 0 else 'HC_elevated'
            }
        except:
            continue

    # Filter to significant markers
    significant_markers = {m: r for m, r in marker_results.items()
                          if r['p_value'] < p_threshold}

    print(f"   Found {len(significant_markers)} significant markers (p < {p_threshold})")

    pd_elevated = sum(1 for r in significant_markers.values() if r['direction'] == 'PD_elevated')
    hc_elevated = len(significant_markers) - pd_elevated

    print(f"   - PD-elevated: {pd_elevated}")
    print(f"   - HC-elevated: {hc_elevated}")

    return significant_markers


def compute_taxonomic_distance(tax1, tax2):
    """
    Compute phylogenetic distance between two taxonomic lineages
    Distance = number of taxonomic ranks where they differ
    """
    ranks = ['kingdom', 'phylum', 'class', 'order', 'family', 'genus']

    distance = 0
    for rank in ranks:
        val1 = tax1.get(rank, 'Unknown')
        val2 = tax2.get(rank, 'Unknown')

        if val1 != val2 or val1 == 'Unknown':
            distance += 1

    return distance


def build_taxonomic_tree(markers, taxonomy_dict):
    """
    Build phylogenetic tree of markers based on taxonomic distances
    """
    print("\n   Building phylogenetic tree of markers...")

    # Create distance matrix
    n = len(markers)
    dist_matrix = np.zeros((n, n))

    for i, marker1 in enumerate(markers):
        for j, marker2 in enumerate(markers):
            if i < j:
                tax1 = taxonomy_dict.get(marker1, {})
                tax2 = taxonomy_dict.get(marker2, {})
                dist = compute_taxonomic_distance(tax1, tax2)
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist

    # Perform hierarchical clustering
    condensed = squareform(dist_matrix, checks=False)
    linkage_matrix = linkage(condensed, method='average')

    print(f"   Built tree for {len(markers)} markers")

    return linkage_matrix, dist_matrix


def create_disease_phylogenetic_tree(linkage_matrix, markers, marker_results,
                                     taxonomy_dict, output_file, title):
    """
    Create phylogenetic tree colored by PD vs HC association
    """
    print("\n   Creating colored phylogenetic tree...")

    # Create figure
    fig, ax = plt.subplots(figsize=(16, 12))

    # Map markers to colors based on PD/HC association
    marker_colors = {}
    for marker in markers:
        result = marker_results[marker]
        if result['direction'] == 'PD_elevated':
            marker_colors[marker] = 'red'
        else:
            marker_colors[marker] = 'blue'

    # Create custom color function for dendrogram
    # We need to color based on leaf assignment
    link_cols = {}

    # Get the order that dendrogram will use
    from scipy.cluster.hierarchy import to_tree
    tree = to_tree(linkage_matrix)

    # Function to assign colors to branches based on their leaves
    def get_branch_color(node, marker_colors_dict, markers_list):
        """Get color for a branch based on its leaf nodes"""
        if node.is_leaf():
            marker = markers_list[node.id]
            return marker_colors_dict[marker]
        else:
            # Get colors of child branches
            left_color = get_branch_color(node.left, marker_colors_dict, markers_list)
            right_color = get_branch_color(node.right, marker_colors_dict, markers_list)

            # If both children are the same color, use that color
            if left_color == right_color:
                return left_color
            else:
                # Mixed, use gray
                return 'gray'

    # Assign colors to each link
    def assign_link_colors(node, link_cols_dict, marker_colors_dict, markers_list):
        if not node.is_leaf():
            color = get_branch_color(node, marker_colors_dict, markers_list)
            link_cols_dict[node.id] = color
            assign_link_colors(node.left, link_cols_dict, marker_colors_dict, markers_list)
            assign_link_colors(node.right, link_cols_dict, marker_colors_dict, markers_list)

    assign_link_colors(tree, link_cols, marker_colors, markers)

    # Convert link colors to the format dendrogram expects
    def link_color_func(k):
        return link_cols.get(k, 'gray')

    # Create dendrogram with colored branches
    dendro = dendrogram(
        linkage_matrix,
        ax=ax,
        labels=markers,
        leaf_font_size=6,
        orientation='right',
        link_color_func=link_color_func
    )

    # Get leaf order
    leaf_order = dendro['leaves']
    ordered_markers = [markers[i] for i in leaf_order]

    # Add taxonomic labels at branch points where same-colored clades converge
    def find_common_taxonomy(marker_list, taxonomy_dict):
        """Find the most specific common taxonomic level for a group of markers"""
        if not marker_list:
            return None, None

        # Get taxonomies for all markers
        taxonomies = [taxonomy_dict.get(m, {}) for m in marker_list if m in taxonomy_dict]

        if not taxonomies or len(taxonomies) < len(marker_list) * 0.5:
            return None, None

        # Check each taxonomic rank from specific to general
        for rank in ['genus', 'family', 'order', 'class', 'phylum']:
            values = [t.get(rank, 'Unknown') for t in taxonomies]
            # Remove Unknown values
            values = [v for v in values if v != 'Unknown']

            if values and len(values) >= 2:  # At least 2 markers must have this rank defined
                # Check if all have the same value
                unique_values = set(values)
                # More permissive: just need majority (40% threshold)
                threshold = 0.4
                if len(unique_values) == 1 and len(values) >= max(2, len(marker_list) * threshold):
                    return rank, values[0]

        # If no consensus found, try to return the most common value at the highest available rank
        for rank in ['phylum', 'class', 'order', 'family', 'genus']:
            values = [t.get(rank, 'Unknown') for t in taxonomies]
            values = [v for v in values if v != 'Unknown']
            if values and len(values) >= 2:
                # Return the most common value
                from collections import Counter
                most_common = Counter(values).most_common(1)
                if most_common:
                    return rank, most_common[0][0]

        return None, None

    def annotate_branches(node, link_cols_dict, markers_list, taxonomy_dict, ax, dendro_dict, labeled_taxa=None):
        """Recursively annotate branches with taxonomic labels"""
        if labeled_taxa is None:
            labeled_taxa = set()

        if not node.is_leaf():
            # Get the color of this branch
            node_color = link_cols_dict.get(node.id, 'gray')

            # Only annotate colored branches (not gray)
            if node_color in ['red', 'blue']:
                # Get all leaf descendants
                descendants = []
                def get_leaves(n):
                    if n.is_leaf():
                        descendants.append(markers_list[n.id])
                    else:
                        get_leaves(n.left)
                        get_leaves(n.right)

                get_leaves(node)

                # Find common taxonomy
                rank, taxon = find_common_taxonomy(descendants, taxonomy_dict)

                # Create a unique key for this taxonomic label to avoid duplicates
                label_key = f"{rank}:{taxon}" if rank and taxon else None

                if rank and taxon and len(descendants) >= 2 and label_key not in labeled_taxa:  # Label clades with 2+ members
                    labeled_taxa.add(label_key)
                    # Find the position of this node in the dendrogram
                    # Use the linkage matrix to get coordinates
                    icoord = dendro_dict['icoord']
                    dcoord = dendro_dict['dcoord']

                    # Find this branch in the dendrogram coordinates
                    # The node distance is stored in the linkage matrix
                    node_dist = node.dist

                    # Get the y-position (average of descendant leaves)
                    leaf_ids = [leaf for leaf in descendants]
                    leaf_positions = [ordered_markers.index(leaf) * 10 + 10 for leaf in leaf_ids if leaf in ordered_markers]

                    if leaf_positions:
                        y_pos = np.mean(leaf_positions)
                        x_pos = node_dist

                        # Add label
                        label_text = f"{rank.capitalize()}: {taxon}"
                        ax.text(x_pos, y_pos, label_text,
                               fontsize=8, color=node_color,
                               bbox=dict(boxstyle='round,pad=0.3',
                                       facecolor='white',
                                       edgecolor=node_color,
                                       alpha=0.8),
                               verticalalignment='center',
                               fontweight='bold')

            # Recurse on children
            annotate_branches(node.left, link_cols_dict, markers_list, taxonomy_dict, ax, dendro_dict, labeled_taxa)
            annotate_branches(node.right, link_cols_dict, markers_list, taxonomy_dict, ax, dendro_dict, labeled_taxa)

    # Add branch annotations - track labeled taxa to avoid duplicates
    labeled_taxa = set()
    annotate_branches(tree, link_cols, markers, taxonomy_dict, ax, dendro, labeled_taxa)

    # Add taxonomy labels on the right
    y_positions = np.arange(10, len(ordered_markers) * 10 + 10, 10)

    for i, (marker, y_pos) in enumerate(zip(ordered_markers, y_positions)):
        result = marker_results[marker]

        # Get taxonomy for label
        tax = taxonomy_dict.get(marker, {})
        family = tax.get('family', 'Unknown')
        genus = tax.get('genus', 'Unknown')

        if genus != 'Unknown':
            label = genus
        elif family != 'Unknown':
            label = family
        else:
            label = marker[:20]

        # Color by direction
        if result['direction'] == 'PD_elevated':
            color = 'red'
            symbol = '↑'
        else:
            color = 'blue'
            symbol = '↓'

        # Add colored text label
        ax.text(ax.get_xlim()[1] * 1.02, y_pos, f"{symbol} {label}",
               fontsize=7, color=color, va='center', fontweight='bold')

    ax.set_title(f'{title}\nPhylogenetic Tree of Disease-Associated Bacteria',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('Phylogenetic Distance\n(Based on Taxonomic Hierarchy)', fontsize=12)
    ax.set_ylabel('Bacterial Markers', fontsize=12)

    # Create legend
    legend_elements = [
        mpatches.Patch(facecolor='red', edgecolor='black',
                      label=f'↑ PD-elevated (higher in Parkinson\'s patients)'),
        mpatches.Patch(facecolor='blue', edgecolor='black',
                      label=f'↓ HC-elevated (higher in healthy controls)')
    ]

    ax.legend(handles=legend_elements, loc='lower right', fontsize=10,
             frameon=True, fancybox=True, shadow=True)

    # Add info box - positioned to the right side to avoid overlap
    pd_count = sum(1 for r in marker_results.values() if r['direction'] == 'PD_elevated')
    hc_count = len(marker_results) - pd_count

    info_text = (f'Total significant markers: {len(marker_results)}\n'
                f'PD-elevated: {pd_count}\n'
                f'HC-elevated: {hc_count}\n\n'
                f'Clustered branches show\nphylogenetically related bacteria')

    ax.text(0.98, 0.98, info_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, edgecolor='black'))

    ax.grid(axis='x', alpha=0.2, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"   ✓ Saved: {output_file}")


def analyze_phylogenetic_clustering(markers, marker_results, taxonomy_dict):
    """
    Analyze if PD-associated bacteria cluster phylogenetically
    """
    print("\n   Analyzing phylogenetic clustering patterns...")

    # Group by taxonomic family
    family_direction = {}

    for marker in markers:
        tax = taxonomy_dict.get(marker, {})
        family = tax.get('family', 'Unknown')
        direction = marker_results[marker]['direction']

        if family not in family_direction:
            family_direction[family] = {'PD': 0, 'HC': 0}

        if direction == 'PD_elevated':
            family_direction[family]['PD'] += 1
        else:
            family_direction[family]['HC'] += 1

    # Find families with clustering pattern
    print("\n   Family-level clustering:")
    for family, counts in sorted(family_direction.items(),
                                 key=lambda x: x[1]['PD'] + x[1]['HC'],
                                 reverse=True)[:10]:
        total = counts['PD'] + counts['HC']
        if total > 1:
            print(f"     {family}: {counts['PD']} PD-elevated, {counts['HC']} HC-elevated")

    return family_direction


def main():
    """Main execution"""

    print("=" * 70)
    print("DISEASE-ASSOCIATED PHYLOGENETIC TREE ANALYSIS")
    print("Phylogenetic clustering of PD vs HC-associated bacteria")
    print("=" * 70)

    base_dir = "/Users/raleigh/Desktop/FIG"
    output_dir = f"{base_dir}/Romano_part8"

    # 16S dataset
    print("\n16S rRNA DATASET:")
    print("-" * 70)

    # Load data
    print("\n1. Loading taxonomy...")
    taxonomy_dict = load_taxonomy_mapping(f'{output_dir}/16s_comprehensive_taxonomy_mapping.csv')
    print(f"   {len(taxonomy_dict)} taxonomic mappings")

    print("\n2. Loading metadata...")
    metadata_dict = load_metadata(f'{base_dir}/Romano/Metadata/metadata.16S.txt')
    print(f"   {len(metadata_dict)} samples with PD/HC labels")

    print("\n3. Loading abundance data...")
    abundance_df, pd_labels = load_abundance_data(
        f'{base_dir}/Romano/16S-2/Taxonomy_16S.txt',
        metadata_dict,
        taxonomy_dict
    )

    # Find disease-associated markers
    print("\n4. Identifying disease-associated markers...")
    marker_results = find_disease_associated_markers(abundance_df, pd_labels, p_threshold=0.01)

    if len(marker_results) > 0:
        # Build phylogenetic tree
        markers = list(marker_results.keys())

        print("\n5. Building phylogenetic tree...")
        linkage_matrix, dist_matrix = build_taxonomic_tree(markers, taxonomy_dict)

        # Create visualization
        print("\n6. Creating tree visualization...")
        create_disease_phylogenetic_tree(
            linkage_matrix, markers, marker_results, taxonomy_dict,
            f'{output_dir}/16s_disease_phylogenetic_tree.png',
            '16S rRNA'
        )

        # Analyze clustering
        print("\n7. Analyzing phylogenetic clustering...")
        family_clustering = analyze_phylogenetic_clustering(markers, marker_results, taxonomy_dict)

    # SMG dataset
    print("\n\nSHOTGUN METAGENOMICS DATASET:")
    print("-" * 70)

    # Load data
    print("\n1. Loading taxonomy...")
    taxonomy_dict_smg = load_taxonomy_mapping(f'{output_dir}/smg_comprehensive_taxonomy_mapping.csv')
    print(f"   {len(taxonomy_dict_smg)} taxonomic mappings")

    print("\n2. Loading metadata...")
    metadata_dict_smg = load_metadata(f'{base_dir}/Romano/Metadata/metadata.smg.txt')
    print(f"   {len(metadata_dict_smg)} samples with PD/HC labels")

    print("\n3. Loading abundance data...")
    abundance_df_smg, pd_labels_smg = load_abundance_data(
        f'{base_dir}/Romano/SMG-2/Taxonomy/mOTUs.txt',
        metadata_dict_smg,
        taxonomy_dict_smg
    )

    # Find disease-associated markers
    print("\n4. Identifying disease-associated markers...")
    marker_results_smg = find_disease_associated_markers(abundance_df_smg, pd_labels_smg, p_threshold=0.01)

    if len(marker_results_smg) > 0:
        # Build phylogenetic tree
        markers_smg = list(marker_results_smg.keys())

        print("\n5. Building phylogenetic tree...")
        linkage_matrix_smg, dist_matrix_smg = build_taxonomic_tree(markers_smg, taxonomy_dict_smg)

        # Create visualization
        print("\n6. Creating tree visualization...")
        create_disease_phylogenetic_tree(
            linkage_matrix_smg, markers_smg, marker_results_smg, taxonomy_dict_smg,
            f'{output_dir}/smg_disease_phylogenetic_tree.png',
            'Shotgun Metagenomics'
        )

        # Analyze clustering
        print("\n7. Analyzing phylogenetic clustering...")
        family_clustering_smg = analyze_phylogenetic_clustering(markers_smg, marker_results_smg, taxonomy_dict_smg)

    print("\n" + "=" * 70)
    print("DISEASE-ASSOCIATED PHYLOGENETIC TREE ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\n✓ Output files:")
    print("  - 16s_disease_phylogenetic_tree.png")
    print("  - smg_disease_phylogenetic_tree.png")
    print("\nInterpretation:")
    print("  • Red markers (↑) are elevated in Parkinson's disease patients")
    print("  • Blue markers (↓) are elevated in healthy controls")
    print("  • Clustered branches show phylogenetically related bacteria")
    print("  • If red/blue clusters together = disease affects specific clades")
    print("  • If red/blue scattered = disease affects diverse phylogenetic groups")


if __name__ == "__main__":
    main()
