#!/usr/bin/env python3
"""
Weighted UniFrac Distance Analysis
Romano Parkinson's Disease Microbiome Study

Calculates phylogenetic distances between samples using Weighted UniFrac metric.
Uses the complete taxonomic hierarchy extracted from NCBI to build phylogenetic trees.

Weighted UniFrac: Abundance-weighted phylogenetic distance that considers:
- Evolutionary relationships between bacteria (from taxonomy)
- Relative abundances of each bacterial lineage
- Unique vs. shared branch lengths in the phylogenetic tree
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, dendrogram
from ete3 import Tree
import csv
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

def load_taxonomy_mapping(mapping_file):
    """
    Load taxonomy mapping file

    Returns:
        dict: marker_name -> taxonomy_info
    """
    taxonomy = {}
    with open(mapping_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            marker = row['Original_Name']
            taxonomy[marker] = {
                'clean_name': row['Clean_Name'],
                'taxid': row['NCBI_TaxID'],
                'kingdom': row['Kingdom'],
                'phylum': row['Phylum'],
                'class': row['Class'],
                'order': row['Order'],
                'family': row['Family'],
                'genus': row['Genus'],
                'species': row['Species'],
                'lineage': row['Full_Lineage'],
                'status': row['Status']
            }
    return taxonomy


def build_phylogenetic_tree_from_taxonomy(taxonomy_dict, markers_in_data):
    """
    Build a simple phylogenetic tree from taxonomic hierarchy
    Uses nested taxonomic ranks to create tree structure

    Args:
        taxonomy_dict: Dict of marker -> taxonomy info
        markers_in_data: List of markers present in abundance data

    Returns:
        Tree: ETE3 tree object, dict: marker -> leaf node mapping, dict: safe_name -> original_name
    """
    # Build hierarchical structure
    tree_structure = {}
    marker_to_leaf = {}
    safe_to_original = {}  # Map safe names back to original

    def make_safe_name(name):
        """Make name safe for Newick format"""
        # Replace problematic characters
        safe = name.replace(' ', '_')
        safe = safe.replace(':', '_')
        safe = safe.replace('[', '_')
        safe = safe.replace(']', '_')
        safe = safe.replace('(', '_')
        safe = safe.replace(')', '_')
        safe = safe.replace(',', '_')
        safe = safe.replace(';', '_')
        safe = safe.replace("'", '_')
        safe = safe.replace('"', '_')
        return safe

    for marker in markers_in_data:
        if marker not in taxonomy_dict:
            continue

        tax_info = taxonomy_dict[marker]
        if tax_info['status'] != 'Found':
            continue

        # Build path from root to leaf
        path = []
        for rank in ['kingdom', 'phylum', 'class', 'order', 'family', 'genus']:
            value = tax_info[rank]
            if value and value != 'Unknown':
                safe_value = make_safe_name(value)
                path.append(f"{rank[0].upper()}__{safe_value}")

        # Add marker as leaf with safe name
        safe_marker = make_safe_name(marker)
        path.append(safe_marker)
        safe_to_original[safe_marker] = marker

        # Build nested dict structure
        current = tree_structure
        for node in path:
            if node not in current:
                current[node] = {}
            current = current[node]

    # Convert to Newick format
    def dict_to_newick(d, name="root"):
        if not d:  # Leaf node
            return name
        children = [dict_to_newick(v, k) for k, v in d.items()]
        return f"({','.join(children)}){name}"

    newick = dict_to_newick(tree_structure) + ";"
    tree = Tree(newick, format=1)

    # Map ORIGINAL markers to leaf nodes (using safe names)
    for leaf in tree.iter_leaves():
        safe_name = leaf.name
        if safe_name in safe_to_original:
            original_marker = safe_to_original[safe_name]
            marker_to_leaf[original_marker] = leaf

    # Set branch lengths (uniform for now, could be improved with actual phylogenetic distances)
    for node in tree.traverse():
        if not node.is_root():
            node.dist = 1.0

    return tree, marker_to_leaf


def precompute_branch_abundances(tree, marker_to_leaf, abundance_df):
    """
    Precompute branch abundances for all samples at once
    This is much faster than computing per-pair

    Returns:
        np.ndarray: branch_abundances[sample_idx, node_idx]
    """
    n_samples = abundance_df.shape[0]
    nodes = list(tree.traverse())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    n_nodes = len(nodes)

    # Initialize abundance matrix
    branch_abundances = np.zeros((n_samples, n_nodes))

    # Assign leaf abundances for all samples
    for marker, leaf in marker_to_leaf.items():
        if marker in abundance_df.columns:
            leaf_idx = node_to_idx[leaf]
            branch_abundances[:, leaf_idx] = abundance_df[marker].values

    # Propagate up the tree (postorder)
    for node in tree.traverse("postorder"):
        if not node.is_leaf():
            node_idx = node_to_idx[node]
            for child in node.children:
                child_idx = node_to_idx[child]
                branch_abundances[:, node_idx] += branch_abundances[:, child_idx]

    return branch_abundances, nodes, node_to_idx


def calculate_weighted_unifrac_fast(branch_abundances_i, branch_abundances_j, nodes):
    """
    Fast Weighted UniFrac using precomputed branch abundances

    Args:
        branch_abundances_i: Precomputed branch abundances for sample i
        branch_abundances_j: Precomputed branch abundances for sample j
        nodes: List of tree nodes

    Returns:
        float: Weighted UniFrac distance
    """
    numerator = 0.0
    denominator = 0.0

    for idx, node in enumerate(nodes):
        if node.is_root():
            continue

        branch_length = node.dist
        abundance_i = branch_abundances_i[idx]
        abundance_j = branch_abundances_j[idx]

        numerator += branch_length * abs(abundance_i - abundance_j)
        denominator += branch_length * (abundance_i + abundance_j)

    if denominator == 0:
        return 0.0

    return numerator / denominator


def load_abundance_data(abundance_file, taxonomy_dict):
    """
    Load abundance data and filter to markers with taxonomy

    Args:
        abundance_file: Path to abundance data (samples × markers)
        taxonomy_dict: Dict of marker -> taxonomy info

    Returns:
        pd.DataFrame: Abundance matrix (samples × markers)
        list: Sample names
        list: Marker names
    """
    # Read abundance file
    df = pd.read_csv(abundance_file, sep='\t', index_col=0)

    # Check orientation: first column should be samples, first row should be markers
    # If first column values are in taxonomy_dict, we need to transpose
    first_col_name = df.index[0]
    if first_col_name in taxonomy_dict:
        print("   Detected markers in rows, transposing...")
        df = df.T

    # Filter to markers with taxonomy
    valid_markers = [m for m in df.columns
                     if m in taxonomy_dict and taxonomy_dict[m]['status'] == 'Found']

    df_filtered = df[valid_markers]

    print(f"Loaded {df_filtered.shape[0]} samples × {df_filtered.shape[1]} markers")
    print(f"Filtered to {len(valid_markers)} markers with valid taxonomy")

    return df_filtered, df_filtered.index.tolist(), valid_markers


def compute_unifrac_distance_matrix(abundance_df, tree, marker_to_leaf):
    """
    Compute pairwise Weighted UniFrac distances for all samples (OPTIMIZED)

    Args:
        abundance_df: DataFrame of abundances (samples × markers)
        tree: Phylogenetic tree
        marker_to_leaf: Dict mapping markers to leaf nodes

    Returns:
        np.ndarray: Distance matrix (samples × samples)
    """
    n_samples = abundance_df.shape[0]

    print(f"Computing Weighted UniFrac distances for {n_samples} samples...")

    # Precompute branch abundances for all samples (major optimization)
    print("  Step 1: Precomputing branch abundances for all samples...")
    branch_abundances, nodes, node_to_idx = precompute_branch_abundances(
        tree, marker_to_leaf, abundance_df
    )
    print(f"  Precomputed {branch_abundances.shape[0]} samples × {branch_abundances.shape[1]} branches")

    # Compute pairwise distances using precomputed values
    print("  Step 2: Computing pairwise distances...")
    distance_matrix = np.zeros((n_samples, n_samples))

    # Vectorized computation where possible
    import time
    start_time = time.time()

    for i in range(n_samples):
        if (i + 1) % 100 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            remaining = (n_samples - i - 1) / rate if rate > 0 else 0
            print(f"  Processed {i + 1}/{n_samples} samples ({rate:.1f} samples/sec, ~{remaining:.0f}s remaining)...")

        for j in range(i + 1, n_samples):
            distance = calculate_weighted_unifrac_fast(
                branch_abundances[i], branch_abundances[j], nodes
            )
            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance

    elapsed = time.time() - start_time
    print(f"Distance matrix computed in {elapsed:.1f}s: {distance_matrix.shape}")

    return distance_matrix


def save_distance_matrix(distance_matrix, sample_names, output_file):
    """Save distance matrix to file"""
    df = pd.DataFrame(distance_matrix, index=sample_names, columns=sample_names)
    df.to_csv(output_file, sep='\t')
    print(f"Distance matrix saved to: {output_file}")


def create_distance_heatmap(distance_matrix, sample_names, output_file, title):
    """Create heatmap visualization of distance matrix"""
    plt.figure(figsize=(12, 10))

    # Subsample if too many samples
    if len(sample_names) > 100:
        print(f"  Subsampling {len(sample_names)} samples to 100 for visualization...")
        indices = np.random.choice(len(sample_names), 100, replace=False)
        distance_matrix_sub = distance_matrix[np.ix_(indices, indices)]
        sample_names_sub = [sample_names[i] for i in indices]
    else:
        distance_matrix_sub = distance_matrix
        sample_names_sub = sample_names

    sns.heatmap(distance_matrix_sub,
                xticklabels=False, yticklabels=False,
                cmap='viridis', cbar_kws={'label': 'Weighted UniFrac Distance'})

    plt.title(title)
    plt.xlabel('Samples')
    plt.ylabel('Samples')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Heatmap saved to: {output_file}")


def analyze_dataset(abundance_file, taxonomy_file, output_prefix, dataset_name):
    """
    Complete Weighted UniFrac analysis for one dataset

    Args:
        abundance_file: Path to abundance data
        taxonomy_file: Path to taxonomy mapping
        output_prefix: Prefix for output files
        dataset_name: Name of dataset (for titles)
    """
    print("\n" + "=" * 70)
    print(f"WEIGHTED UNIFRAC ANALYSIS: {dataset_name}")
    print("=" * 70)

    # Load taxonomy
    print("\n1. Loading taxonomy mapping...")
    taxonomy_dict = load_taxonomy_mapping(taxonomy_file)
    print(f"   Loaded taxonomy for {len(taxonomy_dict)} markers")
    found = sum(1 for t in taxonomy_dict.values() if t['status'] == 'Found')
    print(f"   {found} markers have valid NCBI taxonomy ({found/len(taxonomy_dict)*100:.1f}%)")

    # Load abundance data
    print("\n2. Loading abundance data...")
    abundance_df, sample_names, markers = load_abundance_data(abundance_file, taxonomy_dict)

    # Build phylogenetic tree
    print("\n3. Building phylogenetic tree from taxonomy...")
    tree, marker_to_leaf = build_phylogenetic_tree_from_taxonomy(taxonomy_dict, markers)
    print(f"   Tree built with {len(marker_to_leaf)} leaves")
    print(f"   Tree depth: {tree.get_distance(tree.get_farthest_leaf()[0]):.1f}")

    # Compute distance matrix
    print("\n4. Computing Weighted UniFrac distance matrix...")
    distance_matrix = compute_unifrac_distance_matrix(abundance_df, tree, marker_to_leaf)

    # Calculate summary statistics
    print("\n5. Distance matrix statistics:")
    non_zero_distances = distance_matrix[np.triu_indices_from(distance_matrix, k=1)]
    print(f"   Mean distance: {np.mean(non_zero_distances):.4f}")
    print(f"   Median distance: {np.median(non_zero_distances):.4f}")
    print(f"   Min distance: {np.min(non_zero_distances):.4f}")
    print(f"   Max distance: {np.max(non_zero_distances):.4f}")
    print(f"   Std distance: {np.std(non_zero_distances):.4f}")

    # Save results
    print("\n6. Saving results...")
    save_distance_matrix(distance_matrix, sample_names,
                        f"{output_prefix}_unifrac_distance_matrix.tsv")

    create_distance_heatmap(distance_matrix, sample_names,
                           f"{output_prefix}_unifrac_heatmap.png",
                           f"Weighted UniFrac Distances - {dataset_name}")

    print(f"\n✓ {dataset_name} analysis complete!")

    return distance_matrix, sample_names


def main():
    """Main execution function"""
    print("=" * 70)
    print("WEIGHTED UNIFRAC PHYLOGENETIC DISTANCE ANALYSIS")
    print("Romano Parkinson's Disease Microbiome Study")
    print("=" * 70)

    base_dir = "/Users/raleigh/Desktop/FIG"
    output_dir = f"{base_dir}/Romano_part8"

    # Analyze 16S dataset
    try:
        analyze_dataset(
            abundance_file=f"{base_dir}/Romano/16S-2/Taxonomy_16S.txt",
            taxonomy_file=f"{output_dir}/16s_comprehensive_taxonomy_mapping.csv",
            output_prefix=f"{output_dir}/16s",
            dataset_name="16S rRNA Sequencing"
        )
    except Exception as e:
        print(f"\n✗ Error analyzing 16S dataset: {e}")
        import traceback
        traceback.print_exc()

    # Analyze SMG dataset
    try:
        analyze_dataset(
            abundance_file=f"{base_dir}/Romano/SMG-2/Taxonomy/mOTUs.txt",
            taxonomy_file=f"{output_dir}/smg_comprehensive_taxonomy_mapping.csv",
            output_prefix=f"{output_dir}/smg",
            dataset_name="Shotgun Metagenomics"
        )
    except Exception as e:
        print(f"\n✗ Error analyzing SMG dataset: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 70)
    print("WEIGHTED UNIFRAC ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\nOutput files generated:")
    print("  - 16s_unifrac_distance_matrix.tsv")
    print("  - 16s_unifrac_heatmap.png")
    print("  - smg_unifrac_distance_matrix.tsv")
    print("  - smg_unifrac_heatmap.png")
    print("\nThese distance matrices can be used for:")
    print("  - PCoA/NMDS ordination")
    print("  - PERMANOVA (testing PD vs control differences)")
    print("  - Hierarchical clustering")
    print("  - Beta diversity analysis")


if __name__ == "__main__":
    main()
