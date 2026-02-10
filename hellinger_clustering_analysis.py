#!/usr/bin/env python3
"""
Hellinger Distance + Agglomerative Clustering Analysis
Analyzes microbiome data using Hellinger distance on relative abundances
with Ward linkage hierarchical clustering to identify PD/HC enriched clusters.
"""

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree, cophenet
from scipy.stats import fisher_exact
from sklearn.metrics import silhouette_score, silhouette_samples
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import umap
import warnings
warnings.filterwarnings('ignore')

def hellinger_distance(u, v):
    """
    Calculate Hellinger distance between two probability distributions.
    Hellinger distance = sqrt(sum((sqrt(p_i) - sqrt(q_i))^2) / sqrt(2))
    """
    return np.sqrt(np.sum((np.sqrt(u) - np.sqrt(v)) ** 2)) / np.sqrt(2)

def merge_data_files(file_paths, data_type):
    """
    Merge multiple TSV files that share Sample_ID, Study_2, and PD_flag columns.
    """
    print(f"\n{'='*60}")
    print(f"Merging {len(file_paths)} {data_type} files")
    print(f"{'='*60}")

    dfs = []
    for i, file_path in enumerate(file_paths, 1):
        print(f"  Loading file {i}/{len(file_paths)}: {file_path}")
        df = pd.read_csv(file_path, sep='\t')
        print(f"    Shape: {df.shape}")
        dfs.append(df)

    # Start with first dataframe (has Sample_ID, Study_2, PD_flag)
    merged = dfs[0].copy()

    # Merge subsequent dataframes, keeping only marker columns
    for i, df in enumerate(dfs[1:], 2):
        # Get marker columns (everything except metadata)
        meta_cols = ['Sample_ID', 'Study_2', 'PD_flag', 'Study']
        marker_cols = [col for col in df.columns if col not in meta_cols]

        # Merge on Sample_ID
        merged = merged.merge(
            df[['Sample_ID'] + marker_cols],
            on='Sample_ID',
            how='inner',
            validate='1:1'
        )
        print(f"  After merging file {i}: {merged.shape}")

    print(f"\nFinal merged shape: {merged.shape}")
    print(f"  Samples: {len(merged)}")
    print(f"  Total markers: {merged.shape[1] - 3}")  # Subtract metadata columns
    print(f"  PD samples: {sum(merged['PD_flag'] == 1)}")
    print(f"  HC samples: {sum(merged['PD_flag'] == 0)}")

    return merged

def prepare_abundance_matrix(merged_df):
    """
    Extract and prepare relative abundance matrix.
    """
    # Separate metadata from marker columns (handle both Study and Study_2)
    meta_cols = ['Sample_ID', 'PD_flag']
    if 'Study_2' in merged_df.columns:
        meta_cols.append('Study_2')
    if 'Study' in merged_df.columns:
        meta_cols.append('Study')

    metadata = merged_df[meta_cols].copy()
    marker_cols = [col for col in merged_df.columns if col not in meta_cols]
    abundance_matrix = merged_df[marker_cols].values

    # Ensure each row sums to 1 (normalize to relative abundance)
    row_sums = abundance_matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # Avoid division by zero
    abundance_matrix = abundance_matrix / row_sums

    print(f"\nAbundance matrix prepared:")
    print(f"  Shape: {abundance_matrix.shape}")
    print(f"  Sum check (should be ~1.0): {abundance_matrix.sum(axis=1).mean():.6f}")
    print(f"  Sparsity: {(abundance_matrix == 0).sum() / abundance_matrix.size * 100:.2f}% zeros")

    return abundance_matrix, metadata, marker_cols

def calculate_hellinger_distances(abundance_matrix):
    """
    Calculate pairwise Hellinger distances between all samples.
    """
    print(f"\nCalculating Hellinger distances...")
    print(f"  Matrix size: {len(abundance_matrix)} x {len(abundance_matrix)}")

    # Use scipy's pdist with custom metric
    distances_condensed = pdist(abundance_matrix, metric=hellinger_distance)
    distances = squareform(distances_condensed)

    print(f"\nHellinger distance statistics:")
    print(f"  Mean: {distances_condensed.mean():.4f}")
    print(f"  Std:  {distances_condensed.std():.4f}")
    print(f"  Min:  {distances_condensed.min():.4f}")
    print(f"  Max:  {distances_condensed.max():.4f}")

    return distances, distances_condensed

def perform_hierarchical_clustering(distances_condensed):
    """
    Perform Ward linkage hierarchical clustering.
    """
    print(f"\nPerforming Ward linkage hierarchical clustering...")
    linkage_matrix = linkage(distances_condensed, method='ward')

    # Calculate cophenetic correlation (how well dendrogram preserves distances)
    from scipy.cluster.hierarchy import cophenet
    coph_corr, _ = cophenet(linkage_matrix, distances_condensed)
    print(f"  Cophenetic correlation: {coph_corr:.4f}")
    print(f"    (measures how well dendrogram preserves original distances)")
    print(f"    (>0.8 is good, >0.9 is excellent)")

    return linkage_matrix

def evaluate_cluster_quality(distances, cluster_labels, n_clusters):
    """
    Calculate silhouette score for cluster quality.
    """
    if n_clusters < 2 or n_clusters >= len(cluster_labels):
        return None

    score = silhouette_score(distances, cluster_labels, metric='precomputed')
    return score

def analyze_pd_enrichment(metadata, cluster_labels, n_clusters):
    """
    Analyze PD enrichment in each cluster using Fisher's exact test.
    """
    results = []

    for cluster_id in range(n_clusters):
        cluster_mask = cluster_labels == cluster_id
        cluster_size = cluster_mask.sum()

        pd_in_cluster = ((metadata['PD_flag'] == 1) & cluster_mask).sum()
        hc_in_cluster = ((metadata['PD_flag'] == 0) & cluster_mask).sum()
        pd_outside = ((metadata['PD_flag'] == 1) & ~cluster_mask).sum()
        hc_outside = ((metadata['PD_flag'] == 0) & ~cluster_mask).sum()

        # Fisher's exact test
        contingency_table = [[pd_in_cluster, hc_in_cluster],
                            [pd_outside, hc_outside]]
        odds_ratio, p_value = fisher_exact(contingency_table)

        # Calculate percentages
        pd_pct = (pd_in_cluster / cluster_size * 100) if cluster_size > 0 else 0
        hc_pct = (hc_in_cluster / cluster_size * 100) if cluster_size > 0 else 0

        # Determine enrichment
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

def find_optimal_clusters(linkage_matrix, distances, metadata, min_k=5, max_k=15):
    """
    Test different numbers of clusters and find optimal based on multiple criteria.
    """
    print(f"\nEvaluating cluster numbers from {min_k} to {max_k}...")

    results = []
    for k in range(min_k, max_k + 1):
        cluster_labels = cut_tree(linkage_matrix, n_clusters=k).flatten()

        # Silhouette score
        sil_score = evaluate_cluster_quality(distances, cluster_labels, k)

        # PD enrichment analysis
        enrichment_df = analyze_pd_enrichment(metadata, cluster_labels, k)

        # Count enriched clusters (>70% PD or >70% HC)
        n_enriched = len(enrichment_df[enrichment_df['Enrichment'] != 'Mixed'])

        # Average cluster size variability (coefficient of variation)
        cluster_sizes = enrichment_df['Size'].values
        size_cv = cluster_sizes.std() / cluster_sizes.mean() if cluster_sizes.mean() > 0 else 0

        results.append({
            'K': k,
            'Silhouette': sil_score,
            'N_Enriched': n_enriched,
            'Size_CV': size_cv,
            'Min_Size': cluster_sizes.min(),
            'Max_Size': cluster_sizes.max()
        })

        print(f"  K={k:2d}: Silhouette={sil_score:.3f}, Enriched={n_enriched:2d}, "
              f"Size range=[{cluster_sizes.min()}-{cluster_sizes.max()}]")

    results_df = pd.DataFrame(results)

    # Choose optimal K (highest silhouette with good enrichment)
    # Prioritize silhouette but also consider enriched clusters
    results_df['Score'] = results_df['Silhouette'] + (results_df['N_Enriched'] / max_k) * 0.2
    optimal_k = results_df.loc[results_df['Score'].idxmax(), 'K']

    print(f"\n  Recommended K: {optimal_k}")

    return results_df, int(optimal_k)

def create_dendrogram_plot(linkage_matrix, metadata, output_file, title):
    """
    Create interactive dendrogram with PD status coloring.
    """
    print(f"\nCreating dendrogram: {output_file}")

    # Create dendrogram
    fig = go.Figure()

    # Calculate dendrogram
    dend = dendrogram(linkage_matrix, no_plot=True)

    # Extract coordinates
    icoord = np.array(dend['icoord'])
    dcoord = np.array(dend['dcoord'])

    # Plot dendrogram lines
    for i in range(len(icoord)):
        fig.add_trace(go.Scatter(
            x=icoord[i],
            y=dcoord[i],
            mode='lines',
            line=dict(color='gray', width=1),
            showlegend=False,
            hoverinfo='skip'
        ))

    # Add colored markers at bottom for PD status
    leaves = dend['leaves']
    leaf_positions = np.arange(5, len(leaves) * 10 + 5, 10)

    # Color by PD status
    pd_flags = metadata.iloc[leaves]['PD_flag'].values
    colors = ['#e74c3c' if pd == 1 else '#3498db' for pd in pd_flags]

    fig.add_trace(go.Scatter(
        x=leaf_positions,
        y=[0] * len(leaves),
        mode='markers',
        marker=dict(size=3, color=colors, line=dict(width=0)),
        showlegend=False,
        hovertext=[f"Sample: {metadata.iloc[leaf]['Sample_ID']}<br>"
                   f"Status: {'PD' if metadata.iloc[leaf]['PD_flag'] == 1 else 'HC'}"
                   for leaf in leaves],
        hoverinfo='text'
    ))

    # Add legend manually
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
                             marker=dict(size=10, color='#e74c3c'),
                             name='PD', showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
                             marker=dict(size=10, color='#3498db'),
                             name='HC', showlegend=True))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center', font=dict(size=20)),
        xaxis=dict(showticklabels=False, title='Samples'),
        yaxis=dict(title='Distance (Ward)', showgrid=True),
        width=1400,
        height=700,
        showlegend=True,
        hovermode='closest'
    )

    fig.write_html(output_file)
    print(f"  Saved: {output_file}")

def create_cluster_umap_plot(abundance_matrix, metadata, cluster_labels,
                             optimal_k, output_file, title):
    """
    Create 3D UMAP with cluster coloring.
    """
    print(f"\nCreating 3D UMAP with clusters: {output_file}")

    # Perform UMAP
    reducer = umap.UMAP(n_components=3, random_state=42, n_neighbors=15, min_dist=0.1)
    embedding = reducer.fit_transform(abundance_matrix)

    # Create plot
    fig = go.Figure()

    # Color palette for clusters
    colors = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel

    for cluster_id in range(optimal_k):
        mask = cluster_labels == cluster_id
        cluster_size = mask.sum()
        pd_count = ((metadata['PD_flag'] == 1) & mask).sum()
        hc_count = ((metadata['PD_flag'] == 0) & mask).sum()
        pd_pct = pd_count / cluster_size * 100 if cluster_size > 0 else 0

        fig.add_trace(go.Scatter3d(
            x=embedding[mask, 0],
            y=embedding[mask, 1],
            z=embedding[mask, 2],
            mode='markers',
            name=f'C{cluster_id} (n={cluster_size}, {pd_pct:.0f}% PD)',
            marker=dict(
                size=4,
                color=colors[cluster_id % len(colors)],
                opacity=0.7,
                line=dict(width=0.5, color='white')
            ),
            text=[f"Sample: {sid}<br>Cluster: {cluster_id}<br>Status: {'PD' if pd == 1 else 'HC'}"
                  for sid, pd in zip(metadata[mask]['Sample_ID'], metadata[mask]['PD_flag'])],
            hovertemplate='%{text}<extra></extra>'
        ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center', font=dict(size=20)),
        scene=dict(
            xaxis_title='UMAP 1',
            yaxis_title='UMAP 2',
            zaxis_title='UMAP 3',
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        width=1400,
        height=900,
        showlegend=True,
        legend=dict(font=dict(size=9))
    )

    fig.write_html(output_file)
    print(f"  Saved: {output_file}")

def create_cluster_heatmap(abundance_matrix, metadata, cluster_labels,
                           marker_cols, optimal_k, output_file, title, top_n=50):
    """
    Create heatmap showing top discriminative markers per cluster.
    """
    print(f"\nCreating cluster heatmap: {output_file}")

    # Calculate mean abundance per cluster for each marker
    cluster_profiles = []
    for cluster_id in range(optimal_k):
        mask = cluster_labels == cluster_id
        mean_abundance = abundance_matrix[mask].mean(axis=0)
        cluster_profiles.append(mean_abundance)

    cluster_profiles = np.array(cluster_profiles)  # shape: (n_clusters, n_markers)

    # Find top discriminative markers (highest variance across clusters)
    marker_variance = cluster_profiles.var(axis=0)
    top_marker_indices = np.argsort(marker_variance)[-top_n:][::-1]

    # Extract top markers
    top_marker_names = [marker_cols[i] for i in top_marker_indices]
    top_profiles = cluster_profiles[:, top_marker_indices]

    # Create annotations for clusters (PD/HC info)
    cluster_annotations = []
    for cluster_id in range(optimal_k):
        mask = cluster_labels == cluster_id
        pd_count = ((metadata['PD_flag'] == 1) & mask).sum()
        hc_count = ((metadata['PD_flag'] == 0) & mask).sum()
        total = mask.sum()
        pd_pct = pd_count / total * 100 if total > 0 else 0
        cluster_annotations.append(f"C{cluster_id} (n={total}, {pd_pct:.0f}% PD)")

    # Create heatmap
    fig = go.Figure(data=go.Heatmap(
        z=top_profiles,
        x=top_marker_names,
        y=cluster_annotations,
        colorscale='YlOrRd',
        showscale=True,
        hovertemplate='Cluster: %{y}<br>Marker: %{x}<br>Mean Abundance: %{z:.4f}<extra></extra>'
    ))

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor='center', font=dict(size=20)),
        xaxis=dict(title='Top Discriminative Markers', tickangle=-45, tickfont=dict(size=8)),
        yaxis=dict(title='Clusters'),
        width=1600,
        height=600
    )

    fig.write_html(output_file)
    print(f"  Saved: {output_file}")

def process_dataset(file_paths, data_type, output_prefix):
    """
    Complete analysis pipeline for one dataset.
    """
    print(f"\n{'#'*70}")
    print(f"# PROCESSING {data_type.upper()} DATASET")
    print(f"{'#'*70}")

    # 1. Merge files
    merged_df = merge_data_files(file_paths, data_type)

    # 2. Prepare abundance matrix
    abundance_matrix, metadata, marker_cols = prepare_abundance_matrix(merged_df)

    # 3. Calculate Hellinger distances
    distances, distances_condensed = calculate_hellinger_distances(abundance_matrix)

    # 4. Hierarchical clustering
    linkage_matrix = perform_hierarchical_clustering(distances_condensed)

    # 5. Find optimal number of clusters
    cluster_eval_df, optimal_k = find_optimal_clusters(
        linkage_matrix, distances, metadata, min_k=5, max_k=15
    )
    cluster_eval_df.to_csv(f"{output_prefix}_cluster_evaluation.tsv", sep='\t', index=False)
    print(f"\n  Saved: {output_prefix}_cluster_evaluation.tsv")

    # 6. Get final cluster assignments
    cluster_labels = cut_tree(linkage_matrix, n_clusters=optimal_k).flatten()

    # 7. Analyze PD enrichment
    enrichment_df = analyze_pd_enrichment(metadata, cluster_labels, optimal_k)
    enrichment_df.to_csv(f"{output_prefix}_cluster_enrichment.tsv", sep='\t', index=False)
    print(f"  Saved: {output_prefix}_cluster_enrichment.tsv")

    print(f"\n{'='*60}")
    print(f"CLUSTER ENRICHMENT SUMMARY (K={optimal_k}):")
    print(f"{'='*60}")
    for _, row in enrichment_df.iterrows():
        print(f"  Cluster {row['Cluster']}: {row['Size']:4d} samples | "
              f"PD={row['PD_count']:3d} ({row['PD_pct']:5.1f}%) | "
              f"HC={row['HC_count']:3d} ({row['HC_pct']:5.1f}%) | "
              f"{row['Enrichment']:12s} | p={row['P_value']:.2e}")

    # 8. Save cluster assignments
    cluster_assignments = metadata.copy()
    cluster_assignments['Cluster'] = cluster_labels
    cluster_assignments.to_csv(f"{output_prefix}_cluster_assignments.tsv", sep='\t', index=False)
    print(f"\n  Saved: {output_prefix}_cluster_assignments.tsv")

    # 9. Create visualizations
    create_dendrogram_plot(
        linkage_matrix, metadata,
        f"{output_prefix}_dendrogram.html",
        f"Hierarchical Clustering Dendrogram: {data_type}"
    )

    create_cluster_umap_plot(
        abundance_matrix, metadata, cluster_labels, optimal_k,
        f"{output_prefix}_clusters_umap_3d.html",
        f"3D UMAP with Clusters (K={optimal_k}): {data_type}"
    )

    create_cluster_heatmap(
        abundance_matrix, metadata, cluster_labels, marker_cols, optimal_k,
        f"{output_prefix}_cluster_heatmap.html",
        f"Top 50 Discriminative Markers by Cluster: {data_type}"
    )

    return enrichment_df

def main():
    """
    Main analysis pipeline.
    """
    print("\n" + "="*70)
    print("HELLINGER DISTANCE + WARD LINKAGE CLUSTERING ANALYSIS")
    print("="*70)

    # Process 16S data (2 parts)
    enrichment_16s = process_dataset(
        file_paths=[
            "Data/romano_2025_16s_comprehensive_part1_NO_WEIS.tsv",
            "Data/romano_2025_16s_comprehensive_part2_NO_WEIS.tsv"
        ],
        data_type="16S (Genus-level)",
        output_prefix="16s_hellinger"
    )

    # Process SMG data (5 parts)
    enrichment_smg = process_dataset(
        file_paths=[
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
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("\n16S Analysis:")
    print("  - 16s_hellinger_cluster_evaluation.tsv")
    print("  - 16s_hellinger_cluster_enrichment.tsv")
    print("  - 16s_hellinger_cluster_assignments.tsv")
    print("  - 16s_hellinger_dendrogram.html")
    print("  - 16s_hellinger_clusters_umap_3d.html")
    print("  - 16s_hellinger_cluster_heatmap.html")
    print("\nSMG Analysis:")
    print("  - smg_hellinger_cluster_evaluation.tsv")
    print("  - smg_hellinger_cluster_enrichment.tsv")
    print("  - smg_hellinger_cluster_assignments.tsv")
    print("  - smg_hellinger_dendrogram.html")
    print("  - smg_hellinger_clusters_umap_3d.html")
    print("  - smg_hellinger_cluster_heatmap.html")
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
