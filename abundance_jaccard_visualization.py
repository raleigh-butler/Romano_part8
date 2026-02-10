#!/usr/bin/env python3
"""
3D Interactive UMAP visualization using Abundance Jaccard distance
Creates plots for both 16S and SMG data colored by PD/HC status
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
import umap
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(file_path):
    """Load data and prepare normalized abundance matrix"""
    df = pd.read_csv(file_path, sep='\t')

    # Separate metadata from marker columns
    meta_cols = ['Sample_ID', 'Study', 'PD_flag']
    if 'Study_2' in df.columns:
        meta_cols = ['Sample_ID', 'Study_2', 'PD_flag']

    metadata = df[meta_cols].copy()
    marker_cols = [col for col in df.columns if col not in meta_cols]

    # Get marker abundance data
    marker_data = df[marker_cols]

    # Normalize by total abundance per sample (relative abundance)
    normalized = marker_data.div(marker_data.sum(axis=1), axis=0)
    normalized = normalized.fillna(0)

    print(f"Loaded {file_path}")
    print(f"  Samples: {len(df)}")
    print(f"  Markers: {len(marker_cols)}")
    print(f"  PD samples: {sum(metadata['PD_flag'] == 1)}")
    print(f"  HC samples: {sum(metadata['PD_flag'] == 0)}")

    return normalized, metadata

def calculate_abundance_jaccard_distances(abundance_matrix):
    """
    Calculate pairwise Abundance Jaccard distances efficiently
    Uses chunked processing to balance speed and memory
    Distance = 1 - (sum of minimums / sum of maximums)
    """
    print(f"  Calculating {len(abundance_matrix)}x{len(abundance_matrix)} distance matrix...")
    print(f"  Using optimized chunked processing...")

    X = abundance_matrix.values.astype(np.float32)  # Use float32 to save memory
    n_samples = X.shape[0]

    distances = np.zeros((n_samples, n_samples), dtype=np.float32)

    # Process in chunks - balance memory and speed
    chunk_size = 500
    n_chunks = (n_samples + chunk_size - 1) // chunk_size

    import time
    start_time = time.time()

    for i in range(n_chunks):
        i_start = i * chunk_size
        i_end = min((i + 1) * chunk_size, n_samples)
        chunk_i = X[i_start:i_end]

        for j in range(i, n_chunks):
            j_start = j * chunk_size
            j_end = min((j + 1) * chunk_size, n_samples)
            chunk_j = X[j_start:j_end]

            # Broadcast: (chunk_i_size, 1, n_features) vs (1, chunk_j_size, n_features)
            mins = np.minimum(chunk_i[:, np.newaxis, :], chunk_j[np.newaxis, :, :])
            maxs = np.maximum(chunk_i[:, np.newaxis, :], chunk_j[np.newaxis, :, :])

            U = np.sum(mins, axis=2)
            V = np.sum(maxs, axis=2)

            # Handle division by zero
            with np.errstate(divide='ignore', invalid='ignore'):
                similarity = U / V
                similarity[V == 0] = 0

            chunk_distances = 1.0 - similarity

            # Store results (symmetric)
            distances[i_start:i_end, j_start:j_end] = chunk_distances
            if i != j:
                distances[j_start:j_end, i_start:i_end] = chunk_distances.T

        # Progress update
        elapsed = time.time() - start_time
        progress = ((i + 1) / n_chunks) * 100
        print(f"    Progress: {progress:.1f}% ({i+1}/{n_chunks} chunks, {elapsed:.1f}s elapsed)")

    total_time = time.time() - start_time
    print(f"  Completed in {total_time:.1f} seconds")

    print(f"\nAbundance Jaccard distance statistics:")
    print(f"  Mean: {distances[np.triu_indices_from(distances, k=1)].mean():.4f}")
    print(f"  Min: {distances[distances > 0].min():.4f}")
    print(f"  Max: {distances.max():.4f}")

    return distances

def perform_umap_3d(distances, n_neighbors=15, min_dist=0.1, random_state=42):
    """Perform 3D UMAP dimensionality reduction"""
    print(f"\n  Running 3D UMAP with n_neighbors={n_neighbors}, min_dist={min_dist}...")

    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=3,
        metric='precomputed',
        random_state=random_state
    )

    embedding = reducer.fit_transform(distances)
    print(f"  3D UMAP completed")

    return embedding

def create_3d_plot_by_pd(embedding, metadata, title, output_file):
    """Create 3D plot colored by PD status"""
    fig = go.Figure()

    # Plot by PD status
    for pd_flag in [0, 1]:
        mask = metadata['PD_flag'] == pd_flag
        label = 'PD' if pd_flag == 1 else 'HC'
        color = '#e74c3c' if pd_flag == 1 else '#3498db'

        study_col = 'Study_2' if 'Study_2' in metadata.columns else 'Study'

        fig.add_trace(
            go.Scatter3d(
                x=embedding[mask, 0],
                y=embedding[mask, 1],
                z=embedding[mask, 2],
                mode='markers',
                name=label,
                marker=dict(
                    size=4,
                    color=color,
                    opacity=0.7,
                    line=dict(width=0.5, color='white')
                ),
                text=[f"Sample: {sid}<br>Study: {study}<br>Status: {label}"
                      for sid, study in zip(
                          metadata[mask]['Sample_ID'],
                          metadata[mask][study_col]
                      )],
                hovertemplate='%{text}<extra></extra>'
            )
        )

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>Colored by PD Status - Abundance Jaccard Distance</sub>",
            x=0.5,
            xanchor='center',
            font=dict(size=24, family='Arial Black')
        ),
        showlegend=True,
        width=1400,
        height=900,
        scene=dict(
            xaxis_title='UMAP 1',
            yaxis_title='UMAP 2',
            zaxis_title='UMAP 3',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            ),
            xaxis=dict(backgroundcolor="rgb(230, 230,230)"),
            yaxis=dict(backgroundcolor="rgb(230, 230,230)"),
            zaxis=dict(backgroundcolor="rgb(230, 230,230)")
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            font=dict(size=14),
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='black',
            borderwidth=2
        )
    )

    # Save to HTML
    fig.write_html(output_file)
    print(f"Saved: {output_file}")

def process_dataset(file_path, marker_type, output_prefix):
    """Process a single dataset: load, calculate distances, 3D UMAP, visualize"""
    print(f"\n{'='*70}")
    print(f"Processing {marker_type} data with Abundance Jaccard")
    print(f"{'='*70}")

    # Load data
    abundance_matrix, metadata = load_and_prepare_data(file_path)

    # Calculate Abundance Jaccard distances
    distances = calculate_abundance_jaccard_distances(abundance_matrix)

    # Perform 3D UMAP
    embedding = perform_umap_3d(distances)

    # Create visualization
    create_3d_plot_by_pd(
        embedding,
        metadata,
        f"3D UMAP: {marker_type} Markers",
        f"{output_prefix}_abundance_jaccard_3d.html"
    )

    # Save 3D embedding coordinates
    study_col = 'Study_2' if 'Study_2' in metadata.columns else 'Study'
    embedding_df = pd.DataFrame({
        'Sample_ID': metadata['Sample_ID'].values,
        'UMAP1': embedding[:, 0],
        'UMAP2': embedding[:, 1],
        'UMAP3': embedding[:, 2],
        'PD_flag': metadata['PD_flag'].values,
        'Study': metadata[study_col].values
    })
    embedding_df.to_csv(f"{output_prefix}_abundance_jaccard_coordinates.tsv", sep='\t', index=False)
    print(f"Saved: {output_prefix}_abundance_jaccard_coordinates.tsv")

def main():
    # Process 16S data
    process_dataset(
        "Data/romano_2025_16s_combined_NO_WEIS.tsv",
        "16S (Genus-level)",
        "16s_markers"
    )

    # Process SMG data
    process_dataset(
        "Data/romano_2025_smg_combined_top_performers.tsv",
        "SMG (Species-level mOTU)",
        "smg_markers"
    )

    print("\n" + "="*70)
    print("Abundance Jaccard visualization complete!")
    print("="*70)
    print("\nGenerated files:")
    print("  3D Interactive HTML (Abundance Jaccard):")
    print("    - 16s_markers_abundance_jaccard_3d.html")
    print("    - smg_markers_abundance_jaccard_3d.html")
    print("  Coordinates:")
    print("    - 16s_markers_abundance_jaccard_coordinates.tsv")
    print("    - smg_markers_abundance_jaccard_coordinates.tsv")

if __name__ == "__main__":
    main()
