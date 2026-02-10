#!/usr/bin/env python3
"""
3D Interactive UMAP visualization using Plotly - Split version
Creates separate HTML files for PD status and Study coloring
"""

import pandas as pd
import numpy as np
from sklearn.metrics import pairwise_distances
import umap
import plotly.graph_objects as go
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
            text=f"{title}<br><sub>Colored by PD Status</sub>",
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

def create_3d_plot_by_study(embedding, metadata, title, output_file):
    """Create 3D plot colored by study"""
    fig = go.Figure()

    # Get study column name
    study_col = 'Study_2' if 'Study_2' in metadata.columns else 'Study'

    # Plot by study
    studies = sorted(metadata[study_col].unique())
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6',
              '#1abc9c', '#e67e22', '#34495e', '#95a5a6', '#d35400',
              '#c0392b', '#2980b9', '#27ae60', '#f1c40f', '#8e44ad',
              '#16a085', '#d98880', '#85c1e2', '#82e0aa', '#f8c471']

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
                    size=4,
                    color=color,
                    opacity=0.7,
                    line=dict(width=0.5, color='white')
                ),
                text=[f"Sample: {sid}<br>Study: {study}<br>Status: {'PD' if pd == 1 else 'HC'}"
                      for sid, pd in zip(
                          metadata[mask]['Sample_ID'],
                          metadata[mask]['PD_flag']
                      )],
                hovertemplate='%{text}<extra></extra>'
            )
        )

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>Colored by Study</sub>",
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
            font=dict(size=11),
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
    print(f"\n{'='*60}")
    print(f"Processing {marker_type} data")
    print(f"{'='*60}")

    # Load data
    occurrence_matrix, metadata = load_and_prepare_data(file_path)

    # Calculate Jaccard distances
    distances = calculate_jaccard_distances(occurrence_matrix)

    # Perform 3D UMAP
    embedding = perform_umap_3d(distances)

    # Create separate visualizations
    create_3d_plot_by_pd(
        embedding,
        metadata,
        f"3D UMAP: {marker_type} Markers",
        f"{output_prefix}_umap_3d_by_pd.html"
    )

    # Removed study-based plot - only showing PD/HC status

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
    print("\nGenerated files:")
    print("  By PD Status:")
    print("    - 16s_markers_umap_3d_by_pd.html")
    print("    - smg_markers_umap_3d_by_pd.html")
    print("  By Study:")
    print("    - 16s_markers_umap_3d_by_study.html")
    print("    - smg_markers_umap_3d_by_study.html")

if __name__ == "__main__":
    main()
