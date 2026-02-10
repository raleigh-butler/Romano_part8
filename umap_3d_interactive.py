#!/usr/bin/env python3
"""
3D Interactive UMAP visualization using Plotly
Creates interactive HTML visualizations for both 16S and SMG data
"""

import pandas as pd
import numpy as np
from sklearn.metrics import pairwise_distances
import umap
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
    print(f"  Calculating {len(occurrence_matrix)}x{len(occurrence_matrix)} distance matrix...")
    distances = pairwise_distances(occurrence_matrix.values, metric='jaccard', n_jobs=-1)

    print(f"\nJaccard distance statistics:")
    print(f"  Mean: {distances[np.triu_indices_from(distances, k=1)].mean():.4f}")
    print(f"  Min: {distances[distances > 0].min():.4f}")
    print(f"  Max: {distances.max():.4f}")

    return distances

def perform_umap_3d(distances, n_neighbors=15, min_dist=0.1, random_state=42):
    """Perform 3D UMAP dimensionality reduction"""
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=3,  # 3D!
        metric='precomputed',
        random_state=random_state
    )

    embedding = reducer.fit_transform(distances)
    print(f"\n3D UMAP completed with n_neighbors={n_neighbors}, min_dist={min_dist}")

    return embedding

def create_3d_interactive_plot(embedding, metadata, title, output_file):
    """Create interactive 3D scatter plot with Plotly"""

    # Get study column name
    study_col = 'Study_2' if 'Study_2' in metadata.columns else 'Study'

    # Create figure with subplots (two plots side by side)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Colored by PD Status', 'Colored by Study'),
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        horizontal_spacing=0.1
    )

    # Plot 1: Color by PD status
    for pd_flag in [0, 1]:
        mask = metadata['PD_flag'] == pd_flag
        label = 'PD' if pd_flag == 1 else 'Control'
        color = '#e74c3c' if pd_flag == 1 else '#3498db'

        fig.add_trace(
            go.Scatter3d(
                x=embedding[mask, 0],
                y=embedding[mask, 1],
                z=embedding[mask, 2],
                mode='markers',
                name=label,
                marker=dict(
                    size=3,
                    color=color,
                    opacity=0.6,
                    line=dict(width=0.5, color='white')
                ),
                text=[f"Sample: {sid}<br>Study: {study}<br>Status: {label}"
                      for sid, study in zip(
                          metadata[mask]['Sample_ID'],
                          metadata[mask][study_col]
                      )],
                hovertemplate='%{text}<extra></extra>'
            ),
            row=1, col=1
        )

    # Plot 2: Color by study
    studies = metadata[study_col].unique()
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
              '#1abc9c', '#e67e22', '#34495e', '#95a5a6', '#d35400',
              '#c0392b', '#2980b9', '#27ae60', '#f1c40f', '#8e44ad']

    for i, study in enumerate(studies):
        mask = metadata[study_col] == study
        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter3d(
                x=embedding[mask, 0],
                y=embedding[mask, 1],
                z=embedding[mask, 2],
                mode='markers',
                name=study,
                marker=dict(
                    size=3,
                    color=color,
                    opacity=0.6,
                    line=dict(width=0.5, color='white')
                ),
                text=[f"Sample: {sid}<br>Study: {study}<br>Status: {'PD' if pd == 1 else 'Control'}"
                      for sid, pd in zip(
                          metadata[mask]['Sample_ID'],
                          metadata[mask]['PD_flag']
                      )],
                hovertemplate='%{text}<extra></extra>'
            ),
            row=1, col=2
        )

    # Update layout
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor='center',
            font=dict(size=20, family='Arial Black')
        ),
        showlegend=True,
        width=1800,
        height=800,
        scene=dict(
            xaxis_title='UMAP 1',
            yaxis_title='UMAP 2',
            zaxis_title='UMAP 3',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        scene2=dict(
            xaxis_title='UMAP 1',
            yaxis_title='UMAP 2',
            zaxis_title='UMAP 3',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            font=dict(size=10)
        )
    )

    # Save to HTML
    fig.write_html(output_file)
    print(f"Saved interactive 3D plot: {output_file}")

def process_dataset(file_path, marker_type, output_prefix):
    """Process a single dataset: load, calculate distances, 3D UMAP, visualize"""
    print(f"\n{'='*60}")
    print(f"Processing {marker_type} data")
    print(f"{'='*60}")

    # Load data
    occurrence_matrix, metadata = load_and_prepare_data(file_path)

    # Calculate Jaccard distances
    distances = calculate_jaccard_distances(occurrence_matrix)

    # Perform 3D UMAP
    embedding = perform_umap_3d(distances)

    # Create interactive 3D visualization
    create_3d_interactive_plot(
        embedding,
        metadata,
        f"3D UMAP: {marker_type} Markers (Jaccard Distance)",
        f"{output_prefix}_umap_3d_interactive.html"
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
    embedding_df.to_csv(f"{output_prefix}_umap_3d_coordinates.tsv", sep='\t', index=False)
    print(f"Saved: {output_prefix}_umap_3d_coordinates.tsv")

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

    print("\n" + "="*60)
    print("All 3D processing complete!")
    print("="*60)
    print("\nOpen the HTML files in your browser to interact with the 3D plots!")
    print("  - 16s_markers_umap_3d_interactive.html")
    print("  - smg_markers_umap_3d_interactive.html")

if __name__ == "__main__":
    main()
