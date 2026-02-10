#!/usr/bin/env python3
"""
UMAP visualization of samples based on Jaccard distance of microbial occurrence
Creates visualizations for both 16S and SMG data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import pairwise_distances
import umap
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(file_path):
    """Load data and prepare occurrence matrix"""
    df = pd.read_csv(file_path, sep='\t')

    # Separate metadata from marker columns
    meta_cols = ['Sample_ID', 'Study', 'PD_flag']
    if 'Study_2' in df.columns:
        meta_cols = ['Sample_ID', 'Study_2', 'PD_flag']

    metadata = df[meta_cols].copy()
    marker_cols = [col for col in df.columns if col not in meta_cols]

    # Create occurrence matrix (presence/absence)
    marker_data = df[marker_cols]
    occurrence_matrix = (marker_data > 0).astype(int)

    print(f"Loaded {file_path}")
    print(f"  Samples: {len(df)}")
    print(f"  Markers: {len(marker_cols)}")
    print(f"  PD samples: {sum(metadata['PD_flag'] == 1)}")
    print(f"  Control samples: {sum(metadata['PD_flag'] == 0)}")

    return occurrence_matrix, metadata

def calculate_jaccard_distances(occurrence_matrix):
    """Calculate pairwise Jaccard distances between samples"""
    # Jaccard distance = 1 - Jaccard similarity
    # sklearn's 'jaccard' metric computes Jaccard distance directly
    # Convert DataFrame to numpy array
    print(f"  Calculating {len(occurrence_matrix)}x{len(occurrence_matrix)} distance matrix...")
    print(f"  This may take a few minutes for large datasets...")

    # Use n_jobs=-1 for parallel computation
    distances = pairwise_distances(occurrence_matrix.values, metric='jaccard', n_jobs=-1)

    print(f"\nJaccard distance statistics:")
    print(f"  Mean: {distances[np.triu_indices_from(distances, k=1)].mean():.4f}")
    print(f"  Min: {distances[distances > 0].min():.4f}")
    print(f"  Max: {distances.max():.4f}")

    return distances

def perform_umap(distances, n_neighbors=15, min_dist=0.1, random_state=42):
    """Perform UMAP dimensionality reduction on distance matrix"""
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        metric='precomputed',
        random_state=random_state
    )

    embedding = reducer.fit_transform(distances)
    print(f"\nUMAP completed with n_neighbors={n_neighbors}, min_dist={min_dist}")

    return embedding

def plot_umap(embedding, metadata, title, output_file):
    """Create UMAP visualization"""
    fig, ax = plt.subplots(figsize=(12, 10))

    # Define colors
    colors = {0: '#3498db', 1: '#e74c3c'}  # Blue for control, Red for PD
    labels = {0: 'Control', 1: 'PD'}

    # Plot each group
    for pd_flag in [0, 1]:
        mask = metadata['PD_flag'] == pd_flag
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=colors[pd_flag],
            label=labels[pd_flag],
            alpha=0.6,
            s=100,
            edgecolors='black',
            linewidth=0.5
        )

    ax.set_xlabel('UMAP 1', fontsize=14)
    ax.set_ylabel('UMAP 2', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='best', frameon=True, shadow=True)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()

def plot_umap_by_study(embedding, metadata, title, output_file):
    """Create UMAP visualization colored by study"""
    fig, ax = plt.subplots(figsize=(12, 10))

    # Get study column name
    study_col = 'Study_2' if 'Study_2' in metadata.columns else 'Study'

    # Create color palette for studies
    studies = metadata[study_col].unique()
    palette = sns.color_palette('tab10', len(studies))
    color_map = dict(zip(studies, palette))

    # Plot by study
    for study in studies:
        mask = metadata[study_col] == study
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            c=[color_map[study]],
            label=study,
            alpha=0.6,
            s=100,
            edgecolors='black',
            linewidth=0.5
        )

    ax.set_xlabel('UMAP 1', fontsize=14)
    ax.set_ylabel('UMAP 2', fontsize=14)
    ax.set_title(f"{title} (by Study)", fontsize=16, fontweight='bold')
    ax.legend(fontsize=10, loc='best', frameon=True, shadow=True, ncol=2)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()

def process_dataset(file_path, marker_type, output_prefix):
    """Process a single dataset: load, calculate distances, UMAP, visualize"""
    print(f"\n{'='*60}")
    print(f"Processing {marker_type} data")
    print(f"{'='*60}")

    # Load data
    occurrence_matrix, metadata = load_and_prepare_data(file_path)

    # Calculate Jaccard distances
    distances = calculate_jaccard_distances(occurrence_matrix)

    # Perform UMAP
    embedding = perform_umap(distances)

    # Create visualizations
    plot_umap(
        embedding,
        metadata,
        f"UMAP: {marker_type} Markers (Jaccard Distance)",
        f"{output_prefix}_umap_by_pd.png"
    )

    # Removed study-based plot - only showing PD/HC status

    # Save embedding coordinates
    embedding_df = pd.DataFrame({
        'Sample_ID': metadata['Sample_ID'].values,
        'UMAP1': embedding[:, 0],
        'UMAP2': embedding[:, 1],
        'PD_flag': metadata['PD_flag'].values,
        'Study': metadata['Study_2'].values if 'Study_2' in metadata.columns else metadata['Study'].values
    })
    embedding_df.to_csv(f"{output_prefix}_umap_coordinates.tsv", sep='\t', index=False)
    print(f"Saved: {output_prefix}_umap_coordinates.tsv")

def main():
    # Define data paths
    data_dir = "Data"

    # Process 16S data
    files_16s = [
        f"{data_dir}/romano_2025_16s_comprehensive_part1_NO_WEIS.tsv",
        f"{data_dir}/romano_2025_16s_comprehensive_part2_NO_WEIS.tsv"
    ]

    print("\nLoading and combining 16S datasets...")
    df_16s_list = []
    for f in files_16s:
        df = pd.read_csv(f, sep='\t')
        df_16s_list.append(df)

    # Combine 16S parts
    df_16s = pd.concat(df_16s_list, axis=0, ignore_index=True)
    df_16s.to_csv("Data/romano_2025_16s_combined_NO_WEIS.tsv", sep='\t', index=False)

    process_dataset(
        "Data/romano_2025_16s_combined_NO_WEIS.tsv",
        "16S (Genus-level)",
        "16s_markers"
    )

    # Process SMG data
    files_smg = [
        f"{data_dir}/romano_2025_smg_comprehensive_part{i}_top_performers.tsv"
        for i in range(1, 6)
    ]

    print("\n\nLoading and combining SMG datasets...")
    df_smg_list = []
    for f in files_smg:
        df = pd.read_csv(f, sep='\t')
        df_smg_list.append(df)

    # Combine SMG parts
    df_smg = pd.concat(df_smg_list, axis=0, ignore_index=True)
    df_smg.to_csv("Data/romano_2025_smg_combined_top_performers.tsv", sep='\t', index=False)

    process_dataset(
        "Data/romano_2025_smg_combined_top_performers.tsv",
        "SMG (Species-level mOTU)",
        "smg_markers"
    )

    print("\n" + "="*60)
    print("All processing complete!")
    print("="*60)

if __name__ == "__main__":
    main()
