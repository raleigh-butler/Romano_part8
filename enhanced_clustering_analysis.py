#!/usr/bin/env python3
"""
Enhanced clustering analysis with multiple strategies to reveal PD/HC differences
"""

import pandas as pd
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap
from sklearn.manifold import TSNE
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(file_path):
    """Load data and prepare matrices"""
    df = pd.read_csv(file_path, sep='\t')

    meta_cols = ['Sample_ID', 'Study', 'PD_flag']
    if 'Study_2' in df.columns:
        meta_cols = ['Sample_ID', 'Study_2', 'PD_flag']

    metadata = df[meta_cols].copy()
    marker_cols = [col for col in df.columns if col not in meta_cols]
    marker_data = df[marker_cols]

    print(f"Loaded {file_path}")
    print(f"  Samples: {len(df)}")
    print(f"  Markers: {len(marker_cols)}")
    print(f"  PD: {sum(metadata['PD_flag'] == 1)}, HC: {sum(metadata['PD_flag'] == 0)}")

    return marker_data, metadata

def strategy_1_presence_absence(marker_data, metadata):
    """Strategy 1: Binary presence/absence with Jaccard distance"""
    print("\n=== Strategy 1: Binary Presence/Absence (Jaccard) ===")
    occurrence = (marker_data > 0).astype(int)
    distances = pairwise_distances(occurrence.values, metric='jaccard', n_jobs=-1)
    return distances

def strategy_2_abundance_euclidean(marker_data, metadata):
    """Strategy 2: Normalized abundance with Euclidean distance"""
    print("\n=== Strategy 2: Normalized Abundance (Euclidean) ===")
    # Normalize by total abundance per sample
    normalized = marker_data.div(marker_data.sum(axis=1), axis=0)
    normalized = normalized.fillna(0)

    # Log transform to reduce skew
    log_norm = np.log1p(normalized * 1000)  # Scale up then log

    distances = pairwise_distances(log_norm.values, metric='euclidean', n_jobs=-1)
    return distances

def strategy_3_differential_markers(marker_data, metadata):
    """Strategy 3: Focus on differentially abundant markers"""
    print("\n=== Strategy 3: Differential Markers Only ===")

    # Calculate mean abundance per group
    pd_mask = metadata['PD_flag'] == 1
    hc_mask = metadata['PD_flag'] == 0

    pd_mean = marker_data[pd_mask].mean()
    hc_mean = marker_data[hc_mask].mean()

    # Calculate fold change
    fold_change = np.abs(pd_mean - hc_mean) / (hc_mean + 1e-10)

    # Select top differential markers (top 20%)
    threshold = fold_change.quantile(0.80)
    diff_markers = fold_change[fold_change >= threshold].index

    print(f"  Selected {len(diff_markers)} differential markers (top 20%)")

    # Use only differential markers
    marker_subset = marker_data[diff_markers]
    occurrence = (marker_subset > 0).astype(int)
    distances = pairwise_distances(occurrence.values, metric='jaccard', n_jobs=-1)

    return distances

def strategy_4_weighted_distance(marker_data, metadata):
    """Strategy 4: Weight markers by their discriminative power"""
    print("\n=== Strategy 4: Weighted by Discriminative Power ===")

    # Calculate prevalence difference between groups
    pd_mask = metadata['PD_flag'] == 1
    hc_mask = metadata['PD_flag'] == 0

    pd_prev = (marker_data[pd_mask] > 0).mean()
    hc_prev = (marker_data[hc_mask] > 0).mean()

    # Weight by absolute prevalence difference
    weights = np.abs(pd_prev - hc_prev)

    # Apply weights to presence/absence matrix
    occurrence = (marker_data > 0).astype(float)
    weighted = occurrence.multiply(weights, axis=1)

    distances = pairwise_distances(weighted.values, metric='euclidean', n_jobs=-1)
    return distances

def strategy_5_pca_preprocessing(marker_data, metadata):
    """Strategy 5: PCA to capture main variation"""
    print("\n=== Strategy 5: PCA-preprocessed (top components) ===")

    # Normalize and log transform
    normalized = marker_data.div(marker_data.sum(axis=1), axis=0)
    normalized = normalized.fillna(0)
    log_norm = np.log1p(normalized * 1000)

    # Standardize
    scaler = StandardScaler()
    scaled = scaler.fit_transform(log_norm)

    # PCA - keep components explaining 80% variance
    pca = PCA(n_components=0.80, random_state=42)
    pca_features = pca.fit_transform(scaled)

    print(f"  Using {pca_features.shape[1]} PCA components (80% variance)")

    distances = pairwise_distances(pca_features, metric='euclidean', n_jobs=-1)
    return distances

def create_comparison_plot_3d(strategies_embeddings, metadata, title, output_file):
    """Create subplot comparing all strategies"""

    n_strategies = len(strategies_embeddings)
    titles = list(strategies_embeddings.keys())

    # Create subplots
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=titles,
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}, {'type': 'scatter3d'}],
               [{'type': 'scatter3d'}, {'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        vertical_spacing=0.1,
        horizontal_spacing=0.05
    )

    positions = [(1,1), (1,2), (1,3), (2,1), (2,2), (2,3)]

    for idx, (strategy_name, embedding) in enumerate(strategies_embeddings.items()):
        row, col = positions[idx]

        # Add traces for each strategy
        for pd_flag in [0, 1]:
            mask = metadata['PD_flag'] == pd_flag
            label = 'PD' if pd_flag == 1 else 'HC'
            color = '#e74c3c' if pd_flag == 1 else '#3498db'

            fig.add_trace(
                go.Scatter3d(
                    x=embedding[mask, 0],
                    y=embedding[mask, 1],
                    z=embedding[mask, 2],
                    mode='markers',
                    name=label,
                    legendgroup=label,
                    showlegend=(idx == 0),  # Only show legend once
                    marker=dict(
                        size=2,
                        color=color,
                        opacity=0.6
                    ),
                    hovertemplate=f'{label}<extra></extra>'
                ),
                row=row, col=col
            )

    # Update layout
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center', font=dict(size=20)),
        height=1200,
        width=1800,
        showlegend=True,
        legend=dict(x=0.85, y=0.95, font=dict(size=12))
    )

    # Update all 3D scenes
    for i in range(1, 7):
        scene_name = f'scene{i}' if i > 1 else 'scene'
        fig.update_layout(**{
            scene_name: dict(
                xaxis=dict(title='', showticklabels=False),
                yaxis=dict(title='', showticklabels=False),
                zaxis=dict(title='', showticklabels=False),
                camera=dict(eye=dict(x=1.3, y=1.3, z=1.3))
            )
        })

    fig.write_html(output_file)
    print(f"\nSaved comparison plot: {output_file}")

def process_all_strategies(file_path, marker_type, output_prefix):
    """Run all strategies and create comparison"""
    print(f"\n{'='*70}")
    print(f"Processing {marker_type} - Multiple Strategies")
    print(f"{'='*70}")

    # Load data
    marker_data, metadata = load_and_prepare_data(file_path)

    # Run all strategies
    strategies = {
        'Binary + Jaccard': strategy_1_presence_absence(marker_data, metadata),
        'Normalized + Euclidean': strategy_2_abundance_euclidean(marker_data, metadata),
        'Differential Markers': strategy_3_differential_markers(marker_data, metadata),
        'Weighted Distance': strategy_4_weighted_distance(marker_data, metadata),
        'PCA Preprocessed': strategy_5_pca_preprocessing(marker_data, metadata)
    }

    # Add one more: Bray-Curtis on relative abundance
    print("\n=== Strategy 6: Bray-Curtis Dissimilarity ===")
    normalized = marker_data.div(marker_data.sum(axis=1), axis=0)
    normalized = normalized.fillna(0)
    bray_dist = pairwise_distances(normalized.values, metric='braycurtis', n_jobs=-1)
    # Replace any NaN/inf with max distance
    bray_dist = np.nan_to_num(bray_dist, nan=1.0, posinf=1.0, neginf=0.0)
    strategies['Bray-Curtis'] = bray_dist

    # Apply UMAP to each strategy
    print("\n" + "="*70)
    print("Applying UMAP to all strategies...")
    print("="*70)

    embeddings = {}
    for strategy_name, distances in strategies.items():
        print(f"\nUMAP on {strategy_name}...")
        reducer = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=3,
            metric='precomputed',
            random_state=42
        )
        embeddings[strategy_name] = reducer.fit_transform(distances)

    # Create comparison visualization
    create_comparison_plot_3d(
        embeddings,
        metadata,
        f"Strategy Comparison: {marker_type}",
        f"{output_prefix}_strategy_comparison_3d.html"
    )

    # Also save the best performing strategy individually
    print(f"\nGenerating enhanced individual plots...")

    # Strategy 3 (differential markers) often works best
    best_strategy = 'Differential Markers'
    best_embedding = embeddings[best_strategy]

    fig = go.Figure()
    for pd_flag in [0, 1]:
        mask = metadata['PD_flag'] == pd_flag
        label = 'PD' if pd_flag == 1 else 'HC'
        color = '#e74c3c' if pd_flag == 1 else '#3498db'

        fig.add_trace(
            go.Scatter3d(
                x=best_embedding[mask, 0],
                y=best_embedding[mask, 1],
                z=best_embedding[mask, 2],
                mode='markers',
                name=label,
                marker=dict(size=4, color=color, opacity=0.7, line=dict(width=0.5, color='white')),
                hovertemplate=f'{label}<extra></extra>'
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Enhanced UMAP: {marker_type}<br><sub>Using {best_strategy}</sub>",
            x=0.5, xanchor='center', font=dict(size=24)
        ),
        width=1400, height=900,
        scene=dict(
            xaxis_title='UMAP 1', yaxis_title='UMAP 2', zaxis_title='UMAP 3',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        )
    )

    fig.write_html(f"{output_prefix}_enhanced_differential.html")
    print(f"Saved: {output_prefix}_enhanced_differential.html")

def main():
    # Process both datasets
    process_all_strategies(
        "Data/romano_2025_16s_combined_NO_WEIS.tsv",
        "16S (Genus-level)",
        "16s_markers"
    )

    process_all_strategies(
        "Data/romano_2025_smg_combined_top_performers.tsv",
        "SMG (Species-level mOTU)",
        "smg_markers"
    )

    print("\n" + "="*70)
    print("Complete! Review the strategy comparison plots to see which")
    print("approach best separates PD from HC samples in your data.")
    print("="*70)

if __name__ == "__main__":
    main()
