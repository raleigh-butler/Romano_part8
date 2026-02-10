#!/usr/bin/env python3
"""
Create dendrograms with colored branches based on cluster membership
Plus colored leaf markers for PD/HC status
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

def create_colored_dendrogram(linkage_matrix, distances_matrix, metadata,
                             output_file, title, method_name, k=10):
    """
    Create dendrogram with colored branches AND colored leaf markers.
    """
    print(f"\n  Creating colored dendrogram: {output_file}")

    # Apply optimal leaf ordering
    print(f"    Applying Optimal Leaf Ordering...")
    olo_linkage = optimal_leaf_ordering(linkage_matrix, distances_matrix)

    # Get cluster assignments
    cluster_labels = cut_tree(olo_linkage, n_clusters=k).flatten()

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
        # Get the x-coordinates of this branch
        x_coords = icoord[i]
        y_coords = dcoord[i]

        # Find which leaves are under this branch
        # The bottom two points of each branch connect to leaves or other branches
        left_x = x_coords[0]
        right_x = x_coords[3]

        # Map x-coordinates to leaf indices (every 10 units = 1 leaf)
        left_leaf_idx = int((left_x - 5) / 10)
        right_leaf_idx = int((right_x - 5) / 10)

        # Determine cluster - if both leaves in same cluster, use that color
        # Otherwise use gray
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

    # Add colored leaf markers for PD status (on top of branches)
    leaf_positions = np.arange(5, len(leaves) * 10 + 5, 10)
    pd_flags = metadata.iloc[leaves]['PD_flag'].values

    # PD/HC colors
    colors_pd = ['#e74c3c' if pd == 1 else '#3498db' for pd in pd_flags]

    # Add PD/HC markers at bottom - VISIBLE SIZE with thin border
    fig.add_trace(go.Scatter(
        x=leaf_positions,
        y=[0] * len(leaves),
        mode='markers',
        marker=dict(
            size=6,
            color=colors_pd,
            line=dict(width=0.3, color='white'),  # Thin white outline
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

    # Calculate statistics
    n_pd = sum(metadata['PD_flag'] == 1)
    n_hc = sum(metadata['PD_flag'] == 0)
    total = len(metadata)

    # Add legend for PD/HC
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(size=16, color='#e74c3c', symbol='square'),
        name=f'PD (n={n_pd}, {n_pd/total*100:.1f}%)',
        showlegend=True
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(size=16, color='#3498db', symbol='square'),
        name=f'HC (n={n_hc}, {n_hc/total*100:.1f}%)',
        showlegend=True
    ))

    # Add cluster color legend
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='lines',
        line=dict(color='rgb(150, 150, 150)', width=3),
        name='Mixed/Inter-cluster branches',
        showlegend=True
    ))

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>Branches colored by cluster | Bottom markers show PD/HC status</sub>",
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
            title=f'Distance ({method_name.capitalize()} Linkage)',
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
            font=dict(size=12)
        ),
        hovermode='closest',
        plot_bgcolor='white',
        paper_bgcolor='white'
    )

    fig.write_html(output_file)
    print(f"    Saved: {output_file}")

def process_linkage_method(data_files, method_name, data_type, output_prefix, k=10):
    """Process one linkage method with colored branches."""
    print(f"\n{'='*60}")
    print(f"Processing {method_name.upper()} linkage - {data_type}")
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
    print(f"  Computing {method_name} linkage...")
    linkage_matrix = linkage(distances_condensed, method=method_name)

    # Create colored dendrogram
    create_colored_dendrogram(
        linkage_matrix,
        distances_matrix,
        metadata,
        f"{output_prefix}_{method_name}_colored_branches_dendrogram.html",
        f"{data_type} - {method_name.capitalize()} Linkage",
        method_name,
        k=k
    )

def main():
    """Main analysis pipeline."""
    print("\n" + "="*70)
    print("COLORED BRANCH DENDROGRAM GENERATOR")
    print("Branches colored by cluster | Leaves colored by PD/HC")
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

    # Process Average linkage (best performer) with K=10
    print("\n" + "#"*70)
    print("# AVERAGE LINKAGE (Best Performer)")
    print("#"*70)

    process_linkage_method(files_16s, "average", "16S (Genus-level)", "16s_linkage", k=10)
    process_linkage_method(files_smg, "average", "SMG (Species-level mOTU)", "smg_linkage", k=10)

    # Process other methods
    print("\n" + "#"*70)
    print("# OTHER LINKAGE METHODS")
    print("#"*70)

    for method in ['ward', 'complete', 'single']:
        process_linkage_method(files_16s, method, "16S (Genus-level)", "16s_linkage", k=10)
        process_linkage_method(files_smg, method, "SMG (Species-level mOTU)", "smg_linkage", k=10)

    print("\n" + "="*70)
    print("COLORED BRANCH DENDROGRAMS COMPLETE!")
    print("="*70)
    print("\nGenerated files (8 total):")
    print("\n16S Analysis:")
    print("  - 16s_linkage_average_colored_branches_dendrogram.html ⭐ BEST")
    print("  - 16s_linkage_ward_colored_branches_dendrogram.html")
    print("  - 16s_linkage_complete_colored_branches_dendrogram.html")
    print("  - 16s_linkage_single_colored_branches_dendrogram.html")
    print("\nSMG Analysis:")
    print("  - smg_linkage_average_colored_branches_dendrogram.html ⭐ BEST")
    print("  - smg_linkage_ward_colored_branches_dendrogram.html")
    print("  - smg_linkage_complete_colored_branches_dendrogram.html")
    print("  - smg_linkage_single_colored_branches_dendrogram.html")
    print("\nNote: Branches are colored by cluster membership")
    print("      Bottom squares show individual PD (red) / HC (blue) status")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
