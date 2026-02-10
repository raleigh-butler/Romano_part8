#!/usr/bin/env python3
"""
FAST VERSION - Weighted UniFrac with Optional Subsampling
Option to analyze subset of samples first, then full dataset if needed
"""

# Copy full script with subsample option
import sys
sys.path.insert(0, '/Users/raleigh/Desktop/FIG/Romano_part8')

# Import from main script
exec(open('weighted_unifrac_analysis.py').read())

# Override main with fast version
def main_fast():
    """Main with subsample option"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--subsample', type=int, default=None,
                       help='Subsample N samples per dataset for faster analysis')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for subsampling')
    args = parser.parse_args()

    print("=" * 70)
    print("WEIGHTED UNIFRAC PHYLOGENETIC DISTANCE ANALYSIS")
    if args.subsample:
        print(f"FAST MODE: Subsampling {args.subsample} samples per dataset")
    print("Romano Parkinson's Disease Microbiome Study")
    print("=" * 70)

    base_dir = "/Users/raleigh/Desktop/FIG"
    output_dir = f"{base_dir}/Romano_part8"

    subsample = args.subsample

    # Analyze 16S dataset
    try:
        print(f"\nAnalyzing 16S dataset (subsample={subsample})...")
        analyze_dataset_with_subsample(
            abundance_file=f"{base_dir}/Romano/16S-2/Taxonomy_16S.txt",
            taxonomy_file=f"{output_dir}/16s_comprehensive_taxonomy_mapping.csv",
            output_prefix=f"{output_dir}/16s{'_subset' if subsample else ''}",
            dataset_name="16S rRNA Sequencing",
            subsample_n=subsample,
            random_seed=args.seed
        )
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

    # Analyze SMG dataset
    try:
        print(f"\nAnalyzing SMG dataset (subsample={subsample})...")
        analyze_dataset_with_subsample(
            abundance_file=f"{base_dir}/Romano/SMG-2/Taxonomy/mOTUs.txt",
            taxonomy_file=f"{output_dir}/smg_comprehensive_taxonomy_mapping.csv",
            output_prefix=f"{output_dir}/smg{'_subset' if subsample else ''}",
            dataset_name="Shotgun Metagenomics",
            subsample_n=subsample,
            random_seed=args.seed
        )
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)


def analyze_dataset_with_subsample(abundance_file, taxonomy_file, output_prefix,
                                   dataset_name, subsample_n=None, random_seed=42):
    """Analysis with optional subsampling"""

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

    # Subsample if requested
    if subsample_n and subsample_n < len(sample_names):
        print(f"\n   Subsampling {subsample_n} of {len(sample_names)} samples (seed={random_seed})...")
        np.random.seed(random_seed)
        indices = np.random.choice(len(sample_names), subsample_n, replace=False)
        abundance_df = abundance_df.iloc[indices]
        sample_names = [sample_names[i] for i in indices]
        print(f"   Subsampled to {len(sample_names)} samples")

    # Build phylogenetic tree
    print("\n3. Building phylogenetic tree from taxonomy...")
    tree, marker_to_leaf = build_phylogenetic_tree_from_taxonomy(taxonomy_dict, markers)
    print(f"   Tree built with {len(marker_to_leaf)} leaves")

    # Compute distance matrix
    print("\n4. Computing Weighted UniFrac distance matrix...")
    distance_matrix = compute_unifrac_distance_matrix(abundance_df, tree, marker_to_leaf)

    # Statistics
    print("\n5. Distance matrix statistics:")
    non_zero_distances = distance_matrix[np.triu_indices_from(distance_matrix, k=1)]
    print(f"   Mean distance: {np.mean(non_zero_distances):.4f}")
    print(f"   Median distance: {np.median(non_zero_distances):.4f}")
    print(f"   Min distance: {np.min(non_zero_distances):.4f}")
    print(f"   Max distance: {np.max(non_zero_distances):.4f}")

    # Save results
    print("\n6. Saving results...")
    save_distance_matrix(distance_matrix, sample_names,
                        f"{output_prefix}_unifrac_distance_matrix.tsv")
    create_distance_heatmap(distance_matrix, sample_names,
                           f"{output_prefix}_unifrac_heatmap.png",
                           f"Weighted UniFrac - {dataset_name}")

    print(f"\n✓ {dataset_name} analysis complete!")
    return distance_matrix, sample_names


if __name__ == "__main__":
    main_fast()
