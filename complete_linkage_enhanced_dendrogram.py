#!/usr/bin/env python3
"""
Create enhanced dendrograms for COMPLETE linkage only
With detailed cluster legend showing %PD and cluster size
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, optimal_leaf_ordering, cut_tree
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

def hellinger_distance(u, v):
    """Calculate Hellinger distance between two probability distributions."""
    return np.sqrt(np.sum((np.sqrt(u) - np.sqrt(v)) ** 2)) / np.sqrt(2)

def merge_data_files(file_paths):
    """Merge multiple TSV files."""
    dfs = []
    for file_path in file_paths:
        df = pd.read_csv(file_path, sep='\t')
        dfs.append(df)

    merged = dfs[0].copy()
    for df in dfs[1:]:
        meta_cols = ['Sample_ID', 'Study_2', 'PD_flag', 'Study']
        marker_cols = [col for col in df.columns if col not in meta_cols]
        merged = merged.merge(df[['Sample_ID'] + marker_cols], on='Sample_ID', how='inner', validate='1:1')

    return merged

def prepare_abundance_matrix(merged_df):
    """Extract and prepare relative abundance matrix."""
    meta_cols = ['Sample_ID', 'PD_flag']
    if 'Study_2' in merged_df.columns:
        meta_cols.append('Study_2')
    if 'Study' in merged_df.columns:
        meta_cols.append('Study')

    metadata = merged_df[meta_cols].copy()
    marker_cols = [col for col in merged_df.columns if col not in meta_cols]
    abundance_matrix = merged_df[marker_cols].values

    # Normalize
    row_sums = abundance_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    abundance_matrix = abundance_matrix / row_sums

    return abundance_matrix, metadata, marker_cols

def get_cluster_colors(n_clusters):
    """Get distinct colors for clusters."""
    colors = [
        '#e6194B', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
        '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabed4',
        '#469990', '#dcbeff', '#9A6324', '#fffac8', '#800000',
        '#aaffc3', '#808000', '#ffd8b1', '#000075', '#a9a9a9'
    ]
    return colors[:n_clusters]

def create_enhanced_dendrogram(linkage_matrix, distances_matrix, metadata,
                               output_file, title, k=10):
    """
    Create dendrogram with colored branches AND detailed cluster legend.
    """
    print(f"\n  Creating enhanced dendrogram: {output_file}")

    # Apply optimal leaf ordering
    print(f"    Applying Optimal Leaf Ordering...")
    olo_linkage = optimal_leaf_ordering(linkage_matrix, distances_matrix)

    # Get cluster assignments
    cluster_labels = cut_tree(olo_linkage, n_clusters=k).flatten()

    # Calculate cluster statistics
    cluster_stats = []
    for cluster_id in range(k):
        mask = cluster_labels == cluster_id
        if mask.sum() == 0:
            continue

        size = mask.sum()
        pd_count = metadata[mask]['PD_flag'].sum()
        hc_count = size - pd_count
        pd_pct = (pd_count / size) * 100

        cluster_stats.append({
            'cluster_id': cluster_id,
            'size': size,
            'pd_count': pd_count,
            'hc_count': hc_count,
            'pd_pct': pd_pct
        })

    # Sort by PD percentage (descending) for consistent ordering
    cluster_stats = sorted(cluster_stats, key=lambda x: x['pd_pct'], reverse=True)

    # Create dendrogram structure
    dend = dendrogram(olo_linkage, no_plot=True, color_threshold=0)

    # Get leaves order
    leaves = dend['leaves']

    # Map leaves to clusters
    leaf_to_cluster = {i: cluster_labels[i] for i in range(len(cluster_labels))}

    # Get cluster colors
    cluster_colors = get_cluster_colors(k)

    fig = go.Figure()

    # Extract coordinates
    icoord = np.array(dend['icoord'])
    dcoord = np.array(dend['dcoord'])

    # For each branch segment, determine its color based on leaves
    for i in range(len(icoord)):
        x_coords = icoord[i]
        y_coords = dcoord[i]

        # Find which leaves are under this branch
        left_x = x_coords[0]
        right_x = x_coords[3]

        # Map x-coordinates to leaf indices
        left_leaf_idx = int((left_x - 5) / 10)
        right_leaf_idx = int((right_x - 5) / 10)

        # Determine cluster color
        if (left_leaf_idx < len(leaves) and right_leaf_idx < len(leaves) and
            left_leaf_idx >= 0 and right_leaf_idx >= 0):
            left_cluster = leaf_to_cluster.get(leaves[left_leaf_idx], -1)
            right_cluster = leaf_to_cluster.get(leaves[right_leaf_idx], -1)

            if left_cluster == right_cluster and left_cluster != -1:
                branch_color = cluster_colors[left_cluster % len(cluster_colors)]
                line_width = 2
            else:
                branch_color = 'rgb(150, 150, 150)'
                line_width = 1.5
        else:
            branch_color = 'rgb(150, 150, 150)'
            line_width = 1.5

        # Plot this branch
        fig.add_trace(go.Scatter(
            x=x_coords,
            y=y_coords,
            mode='lines',
            line=dict(color=branch_color, width=line_width),
            showlegend=False,
            hoverinfo='skip'
        ))

    # Add colored leaf markers for PD status
    leaf_positions = np.arange(5, len(leaves) * 10 + 5, 10)
    pd_flags = metadata.iloc[leaves]['PD_flag'].values
    colors_pd = ['#e74c3c' if pd == 1 else '#3498db' for pd in pd_flags]

    fig.add_trace(go.Scatter(
        x=leaf_positions,
        y=[0] * len(leaves),
        mode='markers',
        marker=dict(
            size=6,
            color=colors_pd,
            line=dict(width=0.3, color='white'),
            symbol='square',
            opacity=1.0
        ),
        showlegend=False,
        hovertext=[f"Sample: {metadata.iloc[leaf]['Sample_ID']}<br>"
                   f"Status: {'PD' if metadata.iloc[leaf]['PD_flag'] == 1 else 'HC'}<br>"
                   f"Cluster: {leaf_to_cluster.get(leaves[leaf], 'N/A')}"
                   for leaf in range(len(leaves))],
        hoverinfo='text'
    ))

    # Calculate overall PD/HC statistics
    n_pd = sum(metadata['PD_flag'] == 1)
    n_hc = sum(metadata['PD_flag'] == 0)
    total = len(metadata)

    # Add legend for PD/HC status (at bottom)
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(size=16, color='#e74c3c', symbol='square'),
        name=f'PD (n={n_pd}, {n_pd/total*100:.1f}%)',
        showlegend=True,
        legendgroup='status'
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(size=16, color='#3498db', symbol='square'),
        name=f'HC (n={n_hc}, {n_hc/total*100:.1f}%)',
        showlegend=True,
        legendgroup='status'
    ))

    # Add separator
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='lines',
        line=dict(color='rgba(0,0,0,0)', width=0),
        name='<b>━━━━━━━━━━━━</b>',
        showlegend=True,
        legendgroup='separator'
    ))

    # Add cluster legend (ordered by PD percentage)
    for idx, stats in enumerate(cluster_stats):
        cluster_id = stats['cluster_id']
        size = stats['size']
        pd_pct = stats['pd_pct']

        # Determine enrichment status
        if pd_pct > 70:
            enrich = "PD-enriched"
        elif pd_pct < 30:
            enrich = "HC-enriched"
        else:
            enrich = "Mixed"

        color = cluster_colors[cluster_id % len(cluster_colors)]

        fig.add_trace(go.Scatter(
            x=[None], y=[None],
            mode='lines',
            line=dict(color=color, width=4),
            name=f'C{cluster_id}: {pd_pct:.1f}% PD, n={size} ({enrich})',
            showlegend=True,
            legendgroup='clusters'
        ))

    # Add mixed/inter-cluster branches at the end
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='lines',
        line=dict(color='rgb(150, 150, 150)', width=3),
        name='Mixed/Inter-cluster',
        showlegend=True,
        legendgroup='clusters'
    ))

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>Complete Linkage with Cluster Details | Bottom markers show individual PD/HC status</sub>",
            x=0.5,
            xanchor='center',
            font=dict(size=18, family='Arial Black')
        ),
        xaxis=dict(
            showticklabels=False,
            title='Samples (Optimally Ordered)',
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            title='Distance (Complete Linkage)',
            showgrid=True,
            gridcolor='lightgray',
            zeroline=True
        ),
        width=1800,
        height=900,
        showlegend=True,
        legend=dict(
            x=1.01,
            y=1.0,
            xanchor='left',
            yanchor='top',
            bgcolor='rgba(255, 255, 255, 0.95)',
            bordercolor='black',
            borderwidth=2,
            font=dict(size=11),
            itemsizing='constant'
        ),
        hovermode='closest',
        plot_bgcolor='white',
        paper_bgcolor='white'
    )

    fig.write_html(output_file)
    print(f"    Saved: {output_file}")

def process_complete_linkage(data_files, data_type, output_prefix, k=10):
    """Process complete linkage with enhanced visualization."""
    print(f"\n{'='*60}")
    print(f"Processing COMPLETE linkage - {data_type}")
    print(f"{'='*60}")

    # Merge and prepare data
    merged_df = merge_data_files(data_files)
    abundance_matrix, metadata, marker_cols = prepare_abundance_matrix(merged_df)

    print(f"  Samples: {len(metadata)} | Markers: {len(marker_cols)}")
    print(f"  PD: {sum(metadata['PD_flag'] == 1)} | HC: {sum(metadata['PD_flag'] == 0)}")

    # Calculate distances
    print(f"  Calculating Hellinger distances...")
    distances_condensed = pdist(abundance_matrix, metric=hellinger_distance)
    distances_matrix = squareform(distances_condensed)

    # Perform clustering
    print(f"  Computing complete linkage...")
    linkage_matrix = linkage(distances_condensed, method='complete')

    # Create enhanced dendrogram
    create_enhanced_dendrogram(
        linkage_matrix,
        distances_matrix,
        metadata,
        f"{output_prefix}_complete_ENHANCED_dendrogram.html",
        f"{data_type} - Complete Linkage",
        k=k
    )

def main():
    """Main analysis pipeline."""
    print("\n" + "="*70)
    print("ENHANCED COMPLETE LINKAGE DENDROGRAMS")
    print("With detailed cluster legends showing %PD and sizes")
    print("="*70)

    # 16S data files
    files_16s = [
        "Data/romano_2025_16s_comprehensive_part1_NO_WEIS.tsv",
        "Data/romano_2025_16s_comprehensive_part2_NO_WEIS.tsv"
    ]

    # SMG data files
    files_smg = [
        "Data/romano_2025_smg_comprehensive_part1_top_performers.tsv",
        "Data/romano_2025_smg_comprehensive_part2_top_performers.tsv",
        "Data/romano_2025_smg_comprehensive_part3_top_performers.tsv",
        "Data/romano_2025_smg_comprehensive_part4_top_performers.tsv",
        "Data/romano_2025_smg_comprehensive_part5_top_performers.tsv"
    ]

    # Process complete linkage with K=10
    process_complete_linkage(files_16s, "16S (Genus-level)", "16s_linkage", k=10)
    process_complete_linkage(files_smg, "SMG (Species-level mOTU)", "smg_linkage", k=10)

    print("\n" + "="*70)
    print("ENHANCED COMPLETE LINKAGE DENDROGRAMS COMPLETE!")
    print("="*70)
    print("\nGenerated files (2 total):")
    print("  - 16s_linkage_complete_ENHANCED_dendrogram.html")
    print("  - smg_linkage_complete_ENHANCED_dendrogram.html")
    print("\nNote: Legends show clusters sorted by PD% (most PD-enriched first)")
    print("      Each cluster entry shows: Cluster ID, %PD, size, enrichment type")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
