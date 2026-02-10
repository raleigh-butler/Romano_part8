#!/usr/bin/env python3
"""
Create gradient red-blue visualizations for Hellinger clustering results
Red = PD-enriched, Blue = HC-enriched, Purple = Mixed
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import warnings
warnings.filterwarnings('ignore')

def get_pd_color(pd_pct):
    """
    Convert PD percentage to red-blue gradient color.
    0% PD (100% HC) = Blue (#3498db)
    50% PD = Purple
    100% PD = Red (#e74c3c)
    """
    # Normalize to 0-1 range
    ratio = pd_pct / 100.0

    # Blue RGB: (52, 152, 219)
    # Red RGB: (231, 76, 60)

    r = int(52 + (231 - 52) * ratio)
    g = int(152 + (76 - 152) * ratio)
    b = int(219 + (60 - 219) * ratio)

    return f'rgb({r},{g},{b})'

def create_gradient_dendrogram(linkage_file, assignments_file, output_file, title):
    """
    Create dendrogram with samples colored by PD percentage gradient.
    """
    print(f"\nCreating gradient dendrogram: {output_file}")

    # Load cluster assignments
    assignments = pd.read_csv(assignments_file, sep='\t')

    # Calculate PD percentage per sample (individual: 0 or 100)
    assignments['PD_pct'] = assignments['PD_flag'] * 100
    assignments['Color'] = assignments['PD_pct'].apply(get_pd_color)

    # Load linkage matrix from numpy file (we'll need to save it first)
    # For now, we'll recreate the dendrogram visualization differently

    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import pdist, squareform

    # We need to recalculate - let's just load the assignments and create a simpler viz
    # Actually, let's create a sample-level visualization instead

    print(f"  Skipping dendrogram (requires recalculation)")
    print(f"  Creating cluster-based visualizations instead")

def create_gradient_umap(umap_file, assignments_file, enrichment_file,
                        output_file, title):
    """
    Create 3D UMAP with gradient coloring by PD enrichment.
    """
    print(f"\nCreating gradient UMAP: {output_file}")

    # Load data
    # For UMAP, we need the actual coordinates - let's load from cluster assignments
    # and recalculate UMAP, or we can modify the existing visualization

    # Load assignments
    assignments = pd.read_csv(assignments_file, sep='\t')
    enrichment = pd.read_csv(enrichment_file, sep='\t')

    # Map cluster PD percentages to each sample
    cluster_pd_pct = enrichment.set_index('Cluster')['PD_pct'].to_dict()
    assignments['Cluster_PD_pct'] = assignments['Cluster'].map(cluster_pd_pct)
    assignments['Color'] = assignments['Cluster_PD_pct'].apply(get_pd_color)

    print(f"  Loaded {len(assignments)} samples")
    print(f"  Clusters range from {enrichment['PD_pct'].min():.1f}% to {enrichment['PD_pct'].max():.1f}% PD")

def create_gradient_cluster_umap(abundance_matrix, metadata, cluster_labels,
                                 enrichment_df, output_file, title):
    """
    Create 3D UMAP with samples colored by their cluster's PD enrichment (gradient).
    """
    print(f"\nCreating gradient UMAP: {output_file}")

    import umap

    # Perform UMAP
    reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=15, min_dist=0.1)
    embedding = reducer.fit_transform(abundance_matrix)

    # Map cluster PD percentages
    cluster_pd_pct = enrichment_df.set_index('Cluster')['PD_pct'].to_dict()

    # Create figure
    fig = go.Figure()

    # Add trace for each cluster
    for _, row in enrichment_df.iterrows():
        cluster_id = row['Cluster']
        mask = cluster_labels == cluster_id

        pd_pct = row['PD_pct']
        color = get_pd_color(pd_pct)

        # Create hover text
        hover_texts = []
        for sid, pd_flag in zip(metadata[mask]['Sample_ID'], metadata[mask]['PD_flag']):
            status = 'PD' if pd_flag == 1 else 'HC'
            hover_texts.append(
                f"Sample: {sid}<br>"
                f"Cluster: {cluster_id}<br>"
                f"Status: {status}<br>"
                f"Cluster PD%: {pd_pct:.1f}%"
            )

        fig.add_trace(go.Scatter3d(
            x=embedding[mask, 0],
            y=embedding[mask, 1],
            z=embedding[mask, 2],
            mode='markers',
            name=f'C{cluster_id} ({pd_pct:.0f}% PD)',
            marker=dict(
                size=4,
                color=color,
                opacity=0.8,
                line=dict(width=0.5, color='white')
            ),
            text=hover_texts,
            hovertemplate='%{text}<extra></extra>'
        ))

    # Add gradient colorbar as reference
    # Create invisible scatter for colorbar
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(
            size=0,
            color=[0, 50, 100],
            colorscale=[[0, 'rgb(52,152,219)'], [0.5, 'rgb(141,114,139)'], [1, 'rgb(231,76,60)']],
            showscale=True,
            colorbar=dict(
                title="PD %",
                tickvals=[0, 25, 50, 75, 100],
                ticktext=['0% (HC)', '25%', '50%', '75%', '100% (PD)'],
                len=0.5,
                x=1.15
            )
        ),
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor='center',
            font=dict(size=20, family='Arial Black')
        ),
        scene=dict(
            xaxis_title='UMAP 1',
            yaxis_title='UMAP 2',
            zaxis_title='UMAP 3',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        width=1500,
        height=900,
        showlegend=True,
        legend=dict(
            font=dict(size=9),
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )

    fig.write_html(output_file)
    print(f"  Saved: {output_file}")

def create_gradient_heatmap(abundance_matrix, metadata, cluster_labels,
                           marker_cols, enrichment_df, output_file, title, top_n=50):
    """
    Create heatmap with clusters sorted by PD enrichment.
    """
    print(f"\nCreating gradient heatmap: {output_file}")

    # Sort enrichment by PD percentage
    enrichment_sorted = enrichment_df.sort_values('PD_pct', ascending=False)

    optimal_k = len(enrichment_df)

    # Calculate mean abundance per cluster for each marker
    cluster_profiles = []
    cluster_colors = []
    cluster_annotations = []

    for _, row in enrichment_sorted.iterrows():
        cluster_id = row['Cluster']
        mask = cluster_labels == cluster_id
        mean_abundance = abundance_matrix[mask].mean(axis=0)
        cluster_profiles.append(mean_abundance)

        pd_pct = row['PD_pct']
        cluster_colors.append(get_pd_color(pd_pct))

        cluster_annotations.append(
            f"C{cluster_id}: {pd_pct:.0f}% PD (n={row['Size']})"
        )

    cluster_profiles = np.array(cluster_profiles)

    # Find top discriminative markers
    marker_variance = cluster_profiles.var(axis=0)
    top_marker_indices = np.argsort(marker_variance)[-top_n:][::-1]

    # Extract top markers
    top_marker_names = [marker_cols[i] for i in top_marker_indices]
    top_profiles = cluster_profiles[:, top_marker_indices]

    # Create heatmap
    fig = go.Figure()

    # Main heatmap
    fig.add_trace(go.Heatmap(
        z=top_profiles,
        x=top_marker_names,
        y=cluster_annotations,
        colorscale='YlOrRd',
        showscale=True,
        hovertemplate='Cluster: %{y}<br>Marker: %{x}<br>Mean Abundance: %{z:.4f}<extra></extra>',
        colorbar=dict(title="Abundance", x=1.15)
    ))

    # Add colored sidebar for PD enrichment
    sidebar_data = np.array([[i] for i in range(len(cluster_annotations))])

    fig.add_trace(go.Heatmap(
        z=sidebar_data,
        x=['PD%'],
        y=cluster_annotations,
        colorscale=[[0, 'rgb(52,152,219)'], [0.5, 'rgb(141,114,139)'], [1, 'rgb(231,76,60)']],
        showscale=False,
        hovertemplate='%{y}<extra></extra>',
        xaxis='x2'
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center', font=dict(size=20)),
        xaxis=dict(
            title='Top Discriminative Markers',
            tickangle=-45,
            tickfont=dict(size=8),
            domain=[0, 0.92]
        ),
        xaxis2=dict(
            title='',
            domain=[0.94, 0.98],
            showticklabels=False
        ),
        yaxis=dict(title='Clusters (sorted by PD %)'),
        width=1700,
        height=600
    )

    fig.write_html(output_file)
    print(f"  Saved: {output_file}")

def load_and_process_dataset(assignments_file, enrichment_file, data_files,
                             data_type, output_prefix):
    """
    Load clustering results and create gradient visualizations.
    """
    print(f"\n{'#'*70}")
    print(f"# CREATING GRADIENT VISUALIZATIONS: {data_type.upper()}")
    print(f"{'#'*70}")

    # Load assignments and enrichment
    assignments = pd.read_csv(assignments_file, sep='\t')
    enrichment = pd.read_csv(enrichment_file, sep='\t')

    print(f"\nLoaded:")
    print(f"  Assignments: {len(assignments)} samples")
    print(f"  Clusters: {len(enrichment)} clusters")
    print(f"  PD% range: {enrichment['PD_pct'].min():.1f}% - {enrichment['PD_pct'].max():.1f}%")

    # Load and merge original data files (same as in clustering analysis)
    print(f"\nMerging {len(data_files)} data files...")
    dfs = []
    for file_path in data_files:
        df = pd.read_csv(file_path, sep='\t')
        dfs.append(df)

    # Merge files
    merged = dfs[0].copy()
    for i, df in enumerate(dfs[1:], 2):
        meta_cols = ['Sample_ID', 'Study_2', 'PD_flag', 'Study']
        marker_cols = [col for col in df.columns if col not in meta_cols]
        merged = merged.merge(df[['Sample_ID'] + marker_cols], on='Sample_ID', how='inner', validate='1:1')

    # Prepare abundance matrix
    meta_cols = ['Sample_ID', 'PD_flag']
    if 'Study_2' in merged.columns:
        meta_cols.append('Study_2')
    if 'Study' in merged.columns:
        meta_cols.append('Study')

    metadata = merged[meta_cols].copy()
    marker_cols = [col for col in merged.columns if col not in meta_cols]
    abundance_matrix = merged[marker_cols].values

    # Normalize to relative abundance
    row_sums = abundance_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    abundance_matrix = abundance_matrix / row_sums

    # Match sample order with assignments
    sample_to_cluster = dict(zip(assignments['Sample_ID'], assignments['Cluster']))
    cluster_labels = metadata['Sample_ID'].map(sample_to_cluster).values

    print(f"  Final shape: {merged.shape}")
    print(f"  Abundance matrix: {abundance_matrix.shape}")

    # Create gradient visualizations
    create_gradient_cluster_umap(
        abundance_matrix, metadata, cluster_labels, enrichment,
        f"{output_prefix}_gradient_umap_3d.html",
        f"3D UMAP - Gradient by PD Enrichment: {data_type}"
    )

    create_gradient_heatmap(
        abundance_matrix, metadata, cluster_labels, marker_cols, enrichment,
        f"{output_prefix}_gradient_heatmap.html",
        f"Cluster Heatmap - Sorted by PD Enrichment: {data_type}"
    )

def main():
    """
    Create gradient visualizations for both datasets.
    """
    print("\n" + "="*70)
    print("GRADIENT RED-BLUE VISUALIZATION GENERATOR")
    print("Red = PD-enriched | Blue = HC-enriched | Purple = Mixed")
    print("="*70)

    # Process 16S data
    load_and_process_dataset(
        assignments_file="16s_hellinger_cluster_assignments.tsv",
        enrichment_file="16s_hellinger_cluster_enrichment.tsv",
        data_files=[
            "Data/romano_2025_16s_comprehensive_part1_NO_WEIS.tsv",
            "Data/romano_2025_16s_comprehensive_part2_NO_WEIS.tsv"
        ],
        data_type="16S (Genus-level)",
        output_prefix="16s_hellinger"
    )

    # Process SMG data
    load_and_process_dataset(
        assignments_file="smg_hellinger_cluster_assignments.tsv",
        enrichment_file="smg_hellinger_cluster_enrichment.tsv",
        data_files=[
            "Data/romano_2025_smg_comprehensive_part1_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part2_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part3_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part4_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part5_top_performers.tsv"
        ],
        data_type="SMG (Species-level mOTU)",
        output_prefix="smg_hellinger"
    )

    print("\n" + "="*70)
    print("GRADIENT VISUALIZATIONS COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  - 16s_hellinger_gradient_umap_3d.html")
    print("  - 16s_hellinger_gradient_heatmap.html")
    print("  - smg_hellinger_gradient_umap_3d.html")
    print("  - smg_hellinger_gradient_heatmap.html")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
