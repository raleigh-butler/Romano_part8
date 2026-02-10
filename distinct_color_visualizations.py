#!/usr/bin/env python3
"""
Create distinct color visualizations for linkage clustering results
Uses distinct colors for each cluster, sorted by PD enrichment
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import umap
import warnings
warnings.filterwarnings('ignore')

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

def create_distinct_color_umap(abundance_matrix, metadata, enrichment_file,
                               cluster_labels, output_file, title):
    """
    Create 3D UMAP with distinct colors for each cluster, sorted by PD enrichment.
    """
    print(f"\nCreating distinct color UMAP: {output_file}")

    # Load enrichment data
    enrichment_df = pd.read_csv(enrichment_file, sep='\t')

    # Sort by PD percentage (most PD-enriched first)
    enrichment_df = enrichment_df.sort_values('PD_pct', ascending=False).reset_index(drop=True)

    # Perform UMAP
    print(f"  Running UMAP on {len(abundance_matrix)} samples...")
    reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=15, min_dist=0.1)
    embedding = reducer.fit_transform(abundance_matrix)

    # Use distinct color palette with high contrast
    # Qualitative color schemes that are highly distinguishable
    colors_palette = [
        '#e6194B',  # Red
        '#3cb44b',  # Green
        '#ffe119',  # Yellow
        '#4363d8',  # Blue
        '#f58231',  # Orange
        '#911eb4',  # Purple
        '#42d4f4',  # Cyan
        '#f032e6',  # Magenta
        '#bfef45',  # Lime
        '#fabed4',  # Pink
        '#469990',  # Teal
        '#dcbeff',  # Lavender
        '#9A6324',  # Brown
        '#fffac8',  # Beige
        '#800000',  # Maroon
        '#aaffc3',  # Mint
        '#808000',  # Olive
        '#ffd8b1',  # Apricot
        '#000075',  # Navy
        '#a9a9a9',  # Grey
    ]

    fig = go.Figure()

    # Add trace for each cluster in PD-enrichment order
    for idx, (_, row) in enumerate(enrichment_df.iterrows()):
        cluster_id = row['Cluster']
        mask = cluster_labels == cluster_id

        if mask.sum() == 0:
            continue

        pd_pct = row['PD_pct']
        size = row['Size']
        color = colors_palette[idx % len(colors_palette)]

        # Determine enrichment label
        if pd_pct > 70:
            enrich_label = "PD"
        elif row['HC_pct'] > 70:
            enrich_label = "HC"
        else:
            enrich_label = "Mixed"

        hover_texts = []
        for sid, pd_flag in zip(metadata[mask]['Sample_ID'], metadata[mask]['PD_flag']):
            status = 'PD' if pd_flag == 1 else 'HC'
            hover_texts.append(
                f"Sample: {sid}<br>"
                f"Cluster: {cluster_id}<br>"
                f"Individual: {status}<br>"
                f"Cluster Type: {enrich_label}<br>"
                f"Cluster PD%: {pd_pct:.1f}%<br>"
                f"Cluster Size: {size}"
            )

        fig.add_trace(go.Scatter3d(
            x=embedding[mask, 0],
            y=embedding[mask, 1],
            z=embedding[mask, 2],
            mode='markers',
            name=f'C{cluster_id} ({enrich_label}, {pd_pct:.0f}% PD, n={size})',
            marker=dict(
                size=5,
                color=color,
                opacity=0.8,
                line=dict(width=0.8, color='white')
            ),
            text=hover_texts,
            hovertemplate='%{text}<extra></extra>'
        ))

    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor='center',
            font=dict(size=22, family='Arial Black')
        ),
        scene=dict(
            xaxis_title='UMAP 1',
            yaxis_title='UMAP 2',
            zaxis_title='UMAP 3',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5)),
            bgcolor='rgb(240, 240, 240)'
        ),
        width=1600,
        height=1000,
        showlegend=True,
        legend=dict(
            font=dict(size=10),
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255, 255, 255, 0.9)",
            bordercolor="Black",
            borderwidth=1
        ),
        paper_bgcolor='white'
    )

    fig.write_html(output_file)
    print(f"  Saved: {output_file}")

def hellinger_distance(u, v):
    """Calculate Hellinger distance between two probability distributions."""
    return np.sqrt(np.sum((np.sqrt(u) - np.sqrt(v)) ** 2)) / np.sqrt(2)

def process_linkage_method(data_files, enrichment_file, method_name,
                           data_type, output_prefix):
    """Process one linkage method."""
    from scipy.spatial.distance import pdist
    from scipy.cluster.hierarchy import linkage, cut_tree

    print(f"\n{'='*60}")
    print(f"Processing {method_name.upper()} linkage - {data_type}")
    print(f"{'='*60}")

    # Merge and prepare data
    merged_df = merge_data_files(data_files)
    abundance_matrix, metadata, marker_cols = prepare_abundance_matrix(merged_df)

    # Recalculate clustering to get cluster labels
    print(f"  Recalculating {method_name} clustering...")
    distances_condensed = pdist(abundance_matrix, metric=hellinger_distance)
    linkage_matrix = linkage(distances_condensed, method=method_name)

    # Get K from enrichment file
    enrichment_df = pd.read_csv(enrichment_file, sep='\t')
    k = len(enrichment_df)
    cluster_labels = cut_tree(linkage_matrix, n_clusters=k).flatten()

    print(f"  K={k} clusters")

    # Create visualization
    create_distinct_color_umap(
        abundance_matrix, metadata, enrichment_file, cluster_labels,
        f"{output_prefix}_{method_name}_distinct_colors_umap_3d.html",
        f"3D UMAP: {method_name.capitalize()} Linkage - {data_type} (Distinct Colors by Cluster)"
    )

def main():
    """Main analysis pipeline."""
    print("\n" + "="*70)
    print("DISTINCT COLOR VISUALIZATION GENERATOR")
    print("Creating highly distinguishable cluster colors")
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

    # Process Average linkage (best performer) for both datasets
    print("\n" + "#"*70)
    print("# PRIORITY: AVERAGE LINKAGE (Best Performer)")
    print("#"*70)

    process_linkage_method(
        files_16s,
        "16s_linkage_average_enrichment.tsv",
        "average",
        "16S (Genus-level)",
        "16s_linkage"
    )

    process_linkage_method(
        files_smg,
        "smg_linkage_average_enrichment.tsv",
        "average",
        "SMG (Species-level mOTU)",
        "smg_linkage"
    )

    # Also process other linkage methods for comparison
    print("\n" + "#"*70)
    print("# OTHER LINKAGE METHODS (For Comparison)")
    print("#"*70)

    for method in ['ward', 'complete', 'single']:
        process_linkage_method(
            files_16s,
            f"16s_linkage_{method}_enrichment.tsv",
            method,
            "16S (Genus-level)",
            "16s_linkage"
        )

        process_linkage_method(
            files_smg,
            f"smg_linkage_{method}_enrichment.tsv",
            method,
            "SMG (Species-level mOTU)",
            "smg_linkage"
        )

    print("\n" + "="*70)
    print("DISTINCT COLOR VISUALIZATIONS COMPLETE!")
    print("="*70)
    print("\nGenerated files (8 total):")
    print("\n16S Analysis:")
    print("  - 16s_linkage_average_distinct_colors_umap_3d.html ⭐ BEST")
    print("  - 16s_linkage_ward_distinct_colors_umap_3d.html")
    print("  - 16s_linkage_complete_distinct_colors_umap_3d.html")
    print("  - 16s_linkage_single_distinct_colors_umap_3d.html")
    print("\nSMG Analysis:")
    print("  - smg_linkage_average_distinct_colors_umap_3d.html ⭐ BEST")
    print("  - smg_linkage_ward_distinct_colors_umap_3d.html")
    print("  - smg_linkage_complete_distinct_colors_umap_3d.html")
    print("  - smg_linkage_single_distinct_colors_umap_3d.html")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
