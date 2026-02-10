#!/usr/bin/env python3
"""
Linkage Method Comparison Analysis
Compares Ward, Average, Complete, and Single linkage methods
for hierarchical clustering using Hellinger distance.
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree, cophenet
from scipy.stats import fisher_exact
from sklearn.metrics import silhouette_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import umap
import warnings
warnings.filterwarnings('ignore')

def hellinger_distance(u, v):
    """Calculate Hellinger distance between two probability distributions."""
    return np.sqrt(np.sum((np.sqrt(u) - np.sqrt(v)) ** 2)) / np.sqrt(2)

def get_pd_color(pd_pct):
    """Convert PD percentage to red-blue gradient color."""
    ratio = pd_pct / 100.0
    r = int(52 + (231 - 52) * ratio)
    g = int(152 + (76 - 152) * ratio)
    b = int(219 + (60 - 219) * ratio)
    return f'rgb({r},{g},{b})'

def merge_data_files(file_paths, data_type):
    """Merge multiple TSV files that share Sample_ID, Study_2, and PD_flag columns."""
    print(f"\nMerging {len(file_paths)} {data_type} files...")

    dfs = []
    for file_path in file_paths:
        df = pd.read_csv(file_path, sep='\t')
        dfs.append(df)

    merged = dfs[0].copy()
    for i, df in enumerate(dfs[1:], 2):
        meta_cols = ['Sample_ID', 'Study_2', 'PD_flag', 'Study']
        marker_cols = [col for col in df.columns if col not in meta_cols]
        merged = merged.merge(df[['Sample_ID'] + marker_cols], on='Sample_ID', how='inner', validate='1:1')

    print(f"  Final shape: {merged.shape}")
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

    # Normalize to relative abundance
    row_sums = abundance_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    abundance_matrix = abundance_matrix / row_sums

    return abundance_matrix, metadata, marker_cols

def calculate_hellinger_distances(abundance_matrix):
    """Calculate pairwise Hellinger distances between all samples."""
    print(f"  Calculating Hellinger distances...")
    distances_condensed = pdist(abundance_matrix, metric=hellinger_distance)
    distances = squareform(distances_condensed)
    return distances, distances_condensed

def analyze_pd_enrichment(metadata, cluster_labels, n_clusters):
    """Analyze PD enrichment in each cluster using Fisher's exact test."""
    results = []

    for cluster_id in range(n_clusters):
        cluster_mask = cluster_labels == cluster_id
        cluster_size = cluster_mask.sum()

        pd_in_cluster = ((metadata['PD_flag'] == 1) & cluster_mask).sum()
        hc_in_cluster = ((metadata['PD_flag'] == 0) & cluster_mask).sum()
        pd_outside = ((metadata['PD_flag'] == 1) & ~cluster_mask).sum()
        hc_outside = ((metadata['PD_flag'] == 0) & ~cluster_mask).sum()

        # Fisher's exact test
        contingency_table = [[pd_in_cluster, hc_in_cluster], [pd_outside, hc_outside]]
        odds_ratio, p_value = fisher_exact(contingency_table)

        pd_pct = (pd_in_cluster / cluster_size * 100) if cluster_size > 0 else 0
        hc_pct = (hc_in_cluster / cluster_size * 100) if cluster_size > 0 else 0

        if pd_pct > 70:
            enrichment = "PD-enriched"
        elif hc_pct > 70:
            enrichment = "HC-enriched"
        else:
            enrichment = "Mixed"

        results.append({
            'Cluster': cluster_id,
            'Size': cluster_size,
            'PD_count': pd_in_cluster,
            'HC_count': hc_in_cluster,
            'PD_pct': pd_pct,
            'HC_pct': hc_pct,
            'Enrichment': enrichment,
            'OddsRatio': odds_ratio,
            'P_value': p_value
        })

    return pd.DataFrame(results)

def evaluate_linkage_method(linkage_matrix, distances, distances_condensed,
                            metadata, method_name, optimal_k=10):
    """Evaluate a single linkage method."""
    print(f"\n  Evaluating {method_name} linkage (K={optimal_k})...")

    # Cophenetic correlation
    coph_corr, _ = cophenet(linkage_matrix, distances_condensed)

    # Get cluster labels
    cluster_labels = cut_tree(linkage_matrix, n_clusters=optimal_k).flatten()

    # Silhouette score
    sil_score = silhouette_score(distances, cluster_labels, metric='precomputed')

    # PD enrichment analysis
    enrichment_df = analyze_pd_enrichment(metadata, cluster_labels, optimal_k)

    # Count enriched clusters
    n_enriched = len(enrichment_df[enrichment_df['Enrichment'] != 'Mixed'])
    n_pd_enriched = len(enrichment_df[enrichment_df['Enrichment'] == 'PD-enriched'])
    n_hc_enriched = len(enrichment_df[enrichment_df['Enrichment'] == 'HC-enriched'])

    # Cluster size statistics
    sizes = enrichment_df['Size'].values

    results = {
        'Method': method_name,
        'Cophenetic': coph_corr,
        'Silhouette': sil_score,
        'N_Enriched': n_enriched,
        'N_PD_Enriched': n_pd_enriched,
        'N_HC_Enriched': n_hc_enriched,
        'Min_Size': sizes.min(),
        'Max_Size': sizes.max(),
        'Mean_Size': sizes.mean(),
        'Std_Size': sizes.std()
    }

    print(f"    Cophenetic: {coph_corr:.3f} | Silhouette: {sil_score:.3f} | "
          f"Enriched: {n_enriched} (PD:{n_pd_enriched}, HC:{n_hc_enriched})")

    return results, enrichment_df, cluster_labels

def create_comparison_umap(abundance_matrix, metadata, linkage_results,
                          enrichment_dfs, cluster_labels_dict, output_file, title):
    """Create 4-panel UMAP comparing all linkage methods."""
    print(f"\n  Creating comparison UMAP: {output_file}")

    # Perform UMAP once
    reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=15, min_dist=0.1)
    embedding = reducer.fit_transform(abundance_matrix)

    # Create 2x2 subplot
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=['Ward Linkage', 'Average Linkage', 'Complete Linkage', 'Single Linkage'],
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}],
               [{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
        vertical_spacing=0.1,
        horizontal_spacing=0.05
    )

    methods = ['ward', 'average', 'complete', 'single']
    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]

    for method, (row, col) in zip(methods, positions):
        cluster_labels = cluster_labels_dict[method]
        enrichment_df = enrichment_dfs[method]

        # Add trace for each cluster
        for _, cluster_row in enrichment_df.iterrows():
            cluster_id = cluster_row['Cluster']
            mask = cluster_labels == cluster_id

            pd_pct = cluster_row['PD_pct']
            color = get_pd_color(pd_pct)

            fig.add_trace(
                go.Scatter3d(
                    x=embedding[mask, 0],
                    y=embedding[mask, 1],
                    z=embedding[mask, 2],
                    mode='markers',
                    name=f'C{cluster_id}',
                    marker=dict(size=3, color=color, opacity=0.7),
                    text=[f"C{cluster_id}: {pd_pct:.0f}% PD" for _ in range(mask.sum())],
                    hovertemplate='%{text}<extra></extra>',
                    showlegend=False
                ),
                row=row, col=col
            )

    # Update layout
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center', font=dict(size=20)),
        width=1600,
        height=1200,
        showlegend=False
    )

    # Update all scene axes
    scene_updates = dict(
        xaxis_title='UMAP 1',
        yaxis_title='UMAP 2',
        zaxis_title='UMAP 3',
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
    )
    fig.update_layout(
        scene=scene_updates,
        scene2=scene_updates,
        scene3=scene_updates,
        scene4=scene_updates
    )

    fig.write_html(output_file)
    print(f"    Saved: {output_file}")

def create_individual_gradient_umaps(abundance_matrix, metadata, enrichment_dfs,
                                    cluster_labels_dict, output_prefix):
    """Create individual gradient UMAP for each linkage method."""
    print(f"\n  Creating individual gradient UMAPs...")

    # Perform UMAP once
    reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=15, min_dist=0.1)
    embedding = reducer.fit_transform(abundance_matrix)

    for method in ['ward', 'average', 'complete', 'single']:
        cluster_labels = cluster_labels_dict[method]
        enrichment_df = enrichment_dfs[method]

        fig = go.Figure()

        # Add trace for each cluster
        for _, row in enrichment_df.iterrows():
            cluster_id = row['Cluster']
            mask = cluster_labels == cluster_id
            pd_pct = row['PD_pct']
            color = get_pd_color(pd_pct)

            hover_texts = []
            for sid, pd_flag in zip(metadata[mask]['Sample_ID'], metadata[mask]['PD_flag']):
                status = 'PD' if pd_flag == 1 else 'HC'
                hover_texts.append(
                    f"Sample: {sid}<br>Cluster: {cluster_id}<br>"
                    f"Status: {status}<br>Cluster PD%: {pd_pct:.1f}%"
                )

            fig.add_trace(go.Scatter3d(
                x=embedding[mask, 0],
                y=embedding[mask, 1],
                z=embedding[mask, 2],
                mode='markers',
                name=f'C{cluster_id} ({pd_pct:.0f}% PD)',
                marker=dict(size=4, color=color, opacity=0.8, line=dict(width=0.5, color='white')),
                text=hover_texts,
                hovertemplate='%{text}<extra></extra>'
            ))

        # Add colorbar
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
                text=f"3D UMAP - {method.capitalize()} Linkage (Gradient by PD %)",
                x=0.5,
                xanchor='center',
                font=dict(size=20)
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
            legend=dict(font=dict(size=9), yanchor="top", y=0.99, xanchor="left", x=0.01)
        )

        output_file = f"{output_prefix}_{method}_gradient_umap_3d.html"
        fig.write_html(output_file)
        print(f"    Saved: {output_file}")

def process_dataset(file_paths, data_type, output_prefix, optimal_k=10):
    """Process dataset with all linkage methods."""
    print(f"\n{'#'*70}")
    print(f"# LINKAGE COMPARISON: {data_type.upper()}")
    print(f"{'#'*70}")

    # Merge and prepare data
    merged_df = merge_data_files(file_paths, data_type)
    abundance_matrix, metadata, marker_cols = prepare_abundance_matrix(merged_df)
    distances, distances_condensed = calculate_hellinger_distances(abundance_matrix)

    print(f"\n  Samples: {len(metadata)} | Markers: {len(marker_cols)}")
    print(f"  PD: {sum(metadata['PD_flag'] == 1)} | HC: {sum(metadata['PD_flag'] == 0)}")

    # Test all linkage methods
    methods = ['ward', 'average', 'complete', 'single']
    linkage_results = []
    enrichment_dfs = {}
    cluster_labels_dict = {}
    linkage_matrices = {}

    print(f"\n  Testing linkage methods with K={optimal_k}...")

    for method in methods:
        print(f"\n  Computing {method} linkage...")
        linkage_matrix = linkage(distances_condensed, method=method)
        linkage_matrices[method] = linkage_matrix

        results, enrichment_df, cluster_labels = evaluate_linkage_method(
            linkage_matrix, distances, distances_condensed, metadata, method, optimal_k
        )

        linkage_results.append(results)
        enrichment_dfs[method] = enrichment_df
        cluster_labels_dict[method] = cluster_labels

        # Save enrichment results
        enrichment_df.to_csv(f"{output_prefix}_{method}_enrichment.tsv", sep='\t', index=False)

    # Create comparison summary
    comparison_df = pd.DataFrame(linkage_results)
    comparison_df.to_csv(f"{output_prefix}_linkage_comparison.tsv", sep='\t', index=False)

    print(f"\n{'='*60}")
    print("LINKAGE METHOD COMPARISON SUMMARY:")
    print(f"{'='*60}")
    print(comparison_df.to_string(index=False))

    # Create visualizations
    create_comparison_umap(
        abundance_matrix, metadata, linkage_results, enrichment_dfs,
        cluster_labels_dict,
        f"{output_prefix}_linkage_comparison_4panel.html",
        f"Linkage Method Comparison: {data_type}"
    )

    create_individual_gradient_umaps(
        abundance_matrix, metadata, enrichment_dfs, cluster_labels_dict,
        output_prefix
    )

    return comparison_df

def main():
    """Main analysis pipeline."""
    print("\n" + "="*70)
    print("LINKAGE METHOD COMPARISON ANALYSIS")
    print("Testing: Ward, Average, Complete, Single")
    print("="*70)

    # Process 16S data
    comparison_16s = process_dataset(
        file_paths=[
            "Data/romano_2025_16s_comprehensive_part1_NO_WEIS.tsv",
            "Data/romano_2025_16s_comprehensive_part2_NO_WEIS.tsv"
        ],
        data_type="16S (Genus-level)",
        output_prefix="16s_linkage",
        optimal_k=10  # Use consistent K for comparison
    )

    # Process SMG data
    comparison_smg = process_dataset(
        file_paths=[
            "Data/romano_2025_smg_comprehensive_part1_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part2_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part3_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part4_top_performers.tsv",
            "Data/romano_2025_smg_comprehensive_part5_top_performers.tsv"
        ],
        data_type="SMG (Species-level mOTU)",
        output_prefix="smg_linkage",
        optimal_k=10  # Use consistent K for comparison
    )

    print("\n" + "="*70)
    print("LINKAGE COMPARISON COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("\n16S Analysis:")
    print("  - 16s_linkage_comparison.tsv (summary table)")
    print("  - 16s_linkage_comparison_4panel.html (side-by-side comparison)")
    print("  - 16s_linkage_ward_gradient_umap_3d.html")
    print("  - 16s_linkage_average_gradient_umap_3d.html")
    print("  - 16s_linkage_complete_gradient_umap_3d.html")
    print("  - 16s_linkage_single_gradient_umap_3d.html")
    print("  - 16s_linkage_[method]_enrichment.tsv (4 files)")
    print("\nSMG Analysis:")
    print("  - smg_linkage_comparison.tsv")
    print("  - smg_linkage_comparison_4panel.html")
    print("  - smg_linkage_[method]_gradient_umap_3d.html (4 files)")
    print("  - smg_linkage_[method]_enrichment.tsv (4 files)")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
