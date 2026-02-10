#!/usr/bin/env python3
"""
Create dendrograms with Optimal Leaf Ordering (OLO)
OLO reorders leaves to minimize distance between adjacent leaves
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage, dendrogram, optimal_leaf_ordering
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

def create_olo_dendrogram(linkage_matrix, distances_matrix, metadata,
                          output_file, title, method_name):
    """
    Create interactive dendrogram with Optimal Leaf Ordering.
    """
    print(f"\n  Creating OLO dendrogram: {output_file}")

    # Apply optimal leaf ordering
    print(f"    Applying Optimal Leaf Ordering...")
    olo_linkage = optimal_leaf_ordering(linkage_matrix, distances_matrix)

    # Create dendrogram with OLO
    dend = dendrogram(olo_linkage, no_plot=True)

    # Extract coordinates
    icoord = np.array(dend['icoord'])
    dcoord = np.array(dend['dcoord'])
    leaves = dend['leaves']

    fig = go.Figure()

    # Plot dendrogram lines
    for i in range(len(icoord)):
        fig.add_trace(go.Scatter(
            x=icoord[i],
            y=dcoord[i],
            mode='lines',
            line=dict(color='rgb(100, 100, 100)', width=1.5),
            showlegend=False,
            hoverinfo='skip'
        ))

    # Add colored markers at bottom for PD status
    leaf_positions = np.arange(5, len(leaves) * 10 + 5, 10)

    # Get PD flags in leaf order
    pd_flags = metadata.iloc[leaves]['PD_flag'].values

    # Create colors for PD/HC
    colors_pd = ['#e74c3c' if pd == 1 else '#3498db' for pd in pd_flags]

    # Add PD/HC markers - LARGER and more visible
    fig.add_trace(go.Scatter(
        x=leaf_positions,
        y=[0] * len(leaves),
        mode='markers',
        marker=dict(
            size=8,  # Increased from 4 to 8
            color=colors_pd,
            line=dict(width=1, color='black'),  # Black border for better visibility
            symbol='square',
            opacity=1.0  # Full opacity
        ),
        showlegend=False,
        hovertext=[f"Sample: {metadata.iloc[leaf]['Sample_ID']}<br>"
                   f"Status: {'PD' if metadata.iloc[leaf]['PD_flag'] == 1 else 'HC'}"
                   for leaf in leaves],
        hoverinfo='text'
    ))

    # Calculate PD/HC statistics
    n_pd = sum(metadata['PD_flag'] == 1)
    n_hc = sum(metadata['PD_flag'] == 0)
    total = len(metadata)

    # Add legend manually - LARGER markers
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(
            size=20,  # Larger legend markers
            color='#e74c3c',
            symbol='square',
            line=dict(width=2, color='black')
        ),
        name=f'PD (n={n_pd}, {n_pd/total*100:.1f}%)',
        showlegend=True
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode='markers',
        marker=dict(
            size=20,  # Larger legend markers
            color='#3498db',
            symbol='square',
            line=dict(width=2, color='black')
        ),
        name=f'HC (n={n_hc}, {n_hc/total*100:.1f}%)',
        showlegend=True
    ))

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>Optimal Leaf Ordering Applied</sub>",
            x=0.5,
            xanchor='center',
            font=dict(size=20, family='Arial Black')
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
        width=1600,
        height=800,
        showlegend=True,
        legend=dict(
            x=1.0,
            y=1.0,
            xanchor='right',
            yanchor='top',
            bgcolor='rgba(255, 255, 255, 0.95)',
            bordercolor='black',
            borderwidth=2,
            font=dict(size=14, family='Arial Black')  # Larger, bolder font
        ),
        hovermode='closest',
        plot_bgcolor='white',
        paper_bgcolor='white'
    )

    fig.write_html(output_file)
    print(f"    Saved: {output_file}")

def process_linkage_method(data_files, method_name, data_type, output_prefix):
    """Process one linkage method with OLO."""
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
    from scipy.spatial.distance import squareform
    distances_matrix = squareform(distances_condensed)

    # Perform clustering
    print(f"  Computing {method_name} linkage...")
    linkage_matrix = linkage(distances_condensed, method=method_name)

    # Create OLO dendrogram
    create_olo_dendrogram(
        linkage_matrix,
        distances_matrix,
        metadata,
        f"{output_prefix}_{method_name}_olo_dendrogram.html",
        f"{data_type} - {method_name.capitalize()} Linkage",
        method_name
    )

def main():
    """Main analysis pipeline."""
    print("\n" + "="*70)
    print("OPTIMAL LEAF ORDERING (OLO) DENDROGRAM GENERATOR")
    print("Creating dendrograms with optimally ordered leaves")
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

    # Process all linkage methods for 16S
    print("\n" + "#"*70)
    print("# 16S DATASET (GENUS-LEVEL)")
    print("#"*70)

    for method in ['average', 'ward', 'complete', 'single']:
        process_linkage_method(
            files_16s,
            method,
            "16S (Genus-level)",
            "16s_linkage"
        )

    # Process all linkage methods for SMG
    print("\n" + "#"*70)
    print("# SMG DATASET (SPECIES-LEVEL MOTU)")
    print("#"*70)

    for method in ['average', 'ward', 'complete', 'single']:
        process_linkage_method(
            files_smg,
            method,
            "SMG (Species-level mOTU)",
            "smg_linkage"
        )

    print("\n" + "="*70)
    print("OLO DENDROGRAMS COMPLETE!")
    print("="*70)
    print("\nGenerated files (8 total):")
    print("\n16S Analysis:")
    print("  - 16s_linkage_average_olo_dendrogram.html ⭐ BEST")
    print("  - 16s_linkage_ward_olo_dendrogram.html")
    print("  - 16s_linkage_complete_olo_dendrogram.html")
    print("  - 16s_linkage_single_olo_dendrogram.html")
    print("\nSMG Analysis:")
    print("  - smg_linkage_average_olo_dendrogram.html ⭐ BEST")
    print("  - smg_linkage_ward_olo_dendrogram.html")
    print("  - smg_linkage_complete_olo_dendrogram.html")
    print("  - smg_linkage_single_olo_dendrogram.html")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
