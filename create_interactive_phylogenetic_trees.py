#!/usr/bin/env python3
"""
Create interactive HTML phylogenetic trees with zoom and dataset switching
"""

import pandas as pd
import numpy as np
import csv
from scipy.stats import mannwhitneyu
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff

def load_taxonomy_mapping(mapping_file):
    """Load taxonomy mapping"""
    taxonomy = {}
    with open(mapping_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['Status'] == 'Found':
                taxonomy[row['Original_Name']] = {
                    'kingdom': row['Kingdom'],
                    'phylum': row['Phylum'],
                    'class': row['Class'],
                    'order': row['Order'],
                    'family': row['Family'],
                    'genus': row['Genus']
                }
    return taxonomy


def load_metadata(metadata_file):
    """Load metadata and extract PD status"""
    metadata = {}
    with open(metadata_file, 'r') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 5:
                sample_id = parts[1]
                pd_status = parts[4]
                if pd_status in ['PD', 'HC']:
                    metadata[sample_id] = 1 if pd_status == 'PD' else 0
    return metadata


def load_abundance_data(abundance_file, metadata_dict, taxonomy_dict):
    """Load and prepare abundance data with PD labels"""
    df = pd.read_csv(abundance_file, sep='\t', index_col=0)

    first_idx = str(df.index[0])
    needs_transpose = (first_idx.startswith('g__') or
                      first_idx.startswith('f__') or
                      first_idx.startswith('p__') or
                      'mOTU' in first_idx or
                      '[ref' in first_idx or
                      '[meta' in first_idx or
                      '[ext' in first_idx)

    if needs_transpose:
        df = df.T

    common_samples = [s for s in df.index if s in metadata_dict]
    df_filtered = df.loc[common_samples]

    valid_markers = [m for m in df_filtered.columns if m in taxonomy_dict]
    df_filtered = df_filtered[valid_markers]

    pd_labels = [metadata_dict[s] for s in df_filtered.index]

    return df_filtered, pd_labels


def find_disease_associated_markers(abundance_df, pd_labels, p_threshold=0.01):
    """Find markers significantly associated with PD vs HC"""
    pd_samples = [i for i, label in enumerate(pd_labels) if label == 1]
    hc_samples = [i for i, label in enumerate(pd_labels) if label == 0]

    marker_results = {}

    for marker in abundance_df.columns:
        pd_values = abundance_df.iloc[pd_samples][marker].values
        hc_values = abundance_df.iloc[hc_samples][marker].values

        try:
            stat, p_value = mannwhitneyu(pd_values, hc_values, alternative='two-sided')

            pd_mean = np.mean(pd_values)
            hc_mean = np.mean(hc_values)
            effect_size = pd_mean - hc_mean
            fold_change = pd_mean / hc_mean if hc_mean > 0 else 0

            marker_results[marker] = {
                'p_value': p_value,
                'effect_size': effect_size,
                'fold_change': fold_change,
                'pd_mean': pd_mean,
                'hc_mean': hc_mean,
                'direction': 'PD_elevated' if effect_size > 0 else 'HC_elevated'
            }
        except:
            continue

    significant_markers = {m: r for m, r in marker_results.items()
                          if r['p_value'] < p_threshold}

    return significant_markers


def compute_taxonomic_distance(tax1, tax2):
    """Compute phylogenetic distance between two taxonomic lineages"""
    ranks = ['kingdom', 'phylum', 'class', 'order', 'family', 'genus']

    distance = 0
    for rank in ranks:
        val1 = tax1.get(rank, 'Unknown')
        val2 = tax2.get(rank, 'Unknown')

        if val1 != val2 or val1 == 'Unknown':
            distance += 1

    return distance


def build_taxonomic_tree(markers, taxonomy_dict):
    """Build phylogenetic tree of markers based on taxonomic distances"""
    n = len(markers)
    dist_matrix = np.zeros((n, n))

    for i, marker1 in enumerate(markers):
        for j, marker2 in enumerate(markers):
            if i < j:
                tax1 = taxonomy_dict.get(marker1, {})
                tax2 = taxonomy_dict.get(marker2, {})
                dist = compute_taxonomic_distance(tax1, tax2)
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist

    condensed = squareform(dist_matrix, checks=False)
    linkage_matrix = linkage(condensed, method='average')

    return linkage_matrix, dist_matrix


def create_interactive_tree(linkage_matrix, markers, marker_results, taxonomy_dict, title):
    """Create interactive plotly dendrogram"""

    # Get marker labels with taxonomy
    labels = []
    colors = []
    for marker in markers:
        result = marker_results[marker]
        tax = taxonomy_dict.get(marker, {})
        genus = tax.get('genus', 'Unknown')
        family = tax.get('family', 'Unknown')

        if genus != 'Unknown':
            label = genus
        elif family != 'Unknown':
            label = family
        else:
            label = marker[:20]

        # Add direction indicator
        if result['direction'] == 'PD_elevated':
            label = f"↑ {label}"
            colors.append('red')
        else:
            label = f"↓ {label}"
            colors.append('blue')

        labels.append(label)

    # Plotly's create_dendrogram expects distance matrix, not linkage
    # We need to use the X matrix
    # For now, let's use the linkage_matrix directly with scipy's dendrogram approach

    from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram

    # Create a basic dendrogram structure using right orientation
    dendro_data = scipy_dendrogram(linkage_matrix, labels=labels, orientation='right', no_plot=True)

    # Create plotly figure manually
    icoord = np.array(dendro_data['icoord'])
    dcoord = np.array(dendro_data['dcoord'])

    # Create traces for the dendrogram lines
    traces = []
    for i in range(len(icoord)):
        # For right orientation: x coords are the horizontal positions, y coords are distances
        trace = go.Scatter(
            x=icoord[i],
            y=dcoord[i],
            mode='lines',
            line=dict(color='gray', width=1.5),
            hoverinfo='skip',
            showlegend=False
        )
        traces.append(trace)

    # Create the figure
    fig = go.Figure(data=traces)

    # Add text labels at leaf positions
    leaf_labels = dendro_data['ivl']
    leaf_positions = [5 + i * 10 for i in range(len(leaf_labels))]

    for pos, label in zip(leaf_positions, leaf_labels):
        # Determine color
        if label.startswith('↑'):
            color = 'red'
        else:
            color = 'blue'

        fig.add_annotation(
            x=pos,
            y=0,
            text=label,
            showarrow=False,
            yanchor='top',
            font=dict(size=7, color=color),
            textangle=0,
            yshift=-5
        )

    # Update layout for better interactivity
    fig.update_layout(
        title=dict(
            text=f'{title}<br>Phylogenetic Tree of Disease-Associated Bacteria',
            font=dict(size=16)
        ),
        xaxis=dict(
            title='Sample Index (Bacterial Markers)',
            showticklabels=False,
            range=[-10, max(leaf_positions) + 10]
        ),
        yaxis=dict(
            title='Phylogenetic Distance',
            side='left'
        ),
        width=1600,
        height=900,
        hovermode='closest',
        plot_bgcolor='white',
        margin=dict(l=100, r=50, t=100, b=200)
    )

    return fig


def create_combined_html(fig_16s, fig_smg, output_file):
    """Create HTML file with both trees and switching buttons"""

    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Interactive Phylogenetic Trees - PD vs HC</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1500px;
            margin: 0 auto;
            background-color: white;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            text-align: center;
            color: #333;
        }}
        .button-container {{
            text-align: center;
            margin: 20px 0;
        }}
        .dataset-button {{
            padding: 15px 30px;
            margin: 0 10px;
            font-size: 16px;
            font-weight: bold;
            border: 2px solid #4CAF50;
            background-color: white;
            color: #4CAF50;
            cursor: pointer;
            border-radius: 5px;
            transition: all 0.3s;
        }}
        .dataset-button:hover {{
            background-color: #4CAF50;
            color: white;
        }}
        .dataset-button.active {{
            background-color: #4CAF50;
            color: white;
        }}
        .tree-container {{
            display: none;
        }}
        .tree-container.active {{
            display: block;
        }}
        .legend {{
            margin: 20px 0;
            padding: 15px;
            background-color: #f9f9f9;
            border-left: 4px solid #4CAF50;
        }}
        .legend-item {{
            display: inline-block;
            margin: 0 20px;
        }}
        .legend-color {{
            display: inline-block;
            width: 20px;
            height: 20px;
            margin-right: 5px;
            vertical-align: middle;
        }}
        .instructions {{
            background-color: #e7f3fe;
            border-left: 4px solid #2196F3;
            padding: 15px;
            margin: 20px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Interactive Phylogenetic Trees of Disease-Associated Bacteria</h1>

        <div class="instructions">
            <strong>How to use:</strong>
            <ul>
                <li>Click buttons below to switch between 16S rRNA and Shotgun Metagenomics datasets</li>
                <li>Scroll to zoom in/out on the tree</li>
                <li>Click and drag to pan around</li>
                <li>Hover over elements for details</li>
                <li>Double-click to reset view</li>
            </ul>
        </div>

        <div class="legend">
            <strong>Legend:</strong>
            <div class="legend-item">
                <span class="legend-color" style="background-color: red;"></span>
                <span>↑ PD-elevated (higher in Parkinson's patients)</span>
            </div>
            <div class="legend-item">
                <span class="legend-color" style="background-color: blue;"></span>
                <span>↓ HC-elevated (higher in healthy controls)</span>
            </div>
        </div>

        <div class="button-container">
            <button class="dataset-button active" onclick="showTree('16s')">16S rRNA Dataset</button>
            <button class="dataset-button" onclick="showTree('smg')">Shotgun Metagenomics Dataset</button>
        </div>

        <div id="tree-16s" class="tree-container active"></div>
        <div id="tree-smg" class="tree-container"></div>
    </div>

    <script>
        // Embed the plotly figures
        var fig_16s = {fig_16s.to_json()};
        var fig_smg = {fig_smg.to_json()};

        // Plot the figures
        Plotly.newPlot('tree-16s', fig_16s.data, fig_16s.layout, {{responsive: true}});
        Plotly.newPlot('tree-smg', fig_smg.data, fig_smg.layout, {{responsive: true}});

        function showTree(dataset) {{
            // Hide all trees
            document.querySelectorAll('.tree-container').forEach(el => {{
                el.classList.remove('active');
            }});

            // Remove active class from all buttons
            document.querySelectorAll('.dataset-button').forEach(btn => {{
                btn.classList.remove('active');
            }});

            // Show selected tree and activate button
            if (dataset === '16s') {{
                document.getElementById('tree-16s').classList.add('active');
                document.querySelectorAll('.dataset-button')[0].classList.add('active');
            }} else {{
                document.getElementById('tree-smg').classList.add('active');
                document.querySelectorAll('.dataset-button')[1].classList.add('active');
            }}
        }}
    </script>
</body>
</html>
"""

    with open(output_file, 'w') as f:
        f.write(html_content)


def main():
    """Main execution"""

    print("=" * 70)
    print("CREATING INTERACTIVE PHYLOGENETIC TREES")
    print("=" * 70)

    base_dir = "/Users/raleigh/Desktop/FIG"
    output_dir = f"{base_dir}/Romano_part8"

    # Process 16S dataset
    print("\n16S rRNA DATASET:")
    print("-" * 70)

    print("Loading taxonomy...")
    taxonomy_dict_16s = load_taxonomy_mapping(f'{output_dir}/16s_comprehensive_taxonomy_mapping.csv')

    print("Loading metadata...")
    metadata_dict_16s = load_metadata(f'{base_dir}/Romano/Metadata/metadata.16S.txt')

    print("Loading abundance data...")
    abundance_df_16s, pd_labels_16s = load_abundance_data(
        f'{base_dir}/Romano/16S-2/Taxonomy_16S.txt',
        metadata_dict_16s,
        taxonomy_dict_16s
    )

    print("Finding disease-associated markers...")
    marker_results_16s = find_disease_associated_markers(abundance_df_16s, pd_labels_16s, p_threshold=0.01)
    print(f"Found {len(marker_results_16s)} significant markers")

    print("Building phylogenetic tree...")
    markers_16s = list(marker_results_16s.keys())
    linkage_matrix_16s, _ = build_taxonomic_tree(markers_16s, taxonomy_dict_16s)

    print("Creating interactive visualization...")
    fig_16s = create_interactive_tree(linkage_matrix_16s, markers_16s, marker_results_16s,
                                      taxonomy_dict_16s, '16S rRNA')

    # Process SMG dataset
    print("\n\nSHOTGUN METAGENOMICS DATASET:")
    print("-" * 70)

    print("Loading taxonomy...")
    taxonomy_dict_smg = load_taxonomy_mapping(f'{output_dir}/smg_comprehensive_taxonomy_mapping.csv')

    print("Loading metadata...")
    metadata_dict_smg = load_metadata(f'{base_dir}/Romano/Metadata/metadata.smg.txt')

    print("Loading abundance data...")
    abundance_df_smg, pd_labels_smg = load_abundance_data(
        f'{base_dir}/Romano/SMG-2/Taxonomy/mOTUs.txt',
        metadata_dict_smg,
        taxonomy_dict_smg
    )

    print("Finding disease-associated markers...")
    marker_results_smg = find_disease_associated_markers(abundance_df_smg, pd_labels_smg, p_threshold=0.01)
    print(f"Found {len(marker_results_smg)} significant markers")

    print("Building phylogenetic tree...")
    markers_smg = list(marker_results_smg.keys())
    linkage_matrix_smg, _ = build_taxonomic_tree(markers_smg, taxonomy_dict_smg)

    print("Creating interactive visualization...")
    fig_smg = create_interactive_tree(linkage_matrix_smg, markers_smg, marker_results_smg,
                                      taxonomy_dict_smg, 'Shotgun Metagenomics')

    # Create combined HTML file
    print("\n\nCreating combined HTML file...")
    output_file = f'{output_dir}/interactive_phylogenetic_trees.html'
    create_combined_html(fig_16s, fig_smg, output_file)

    print("\n" + "=" * 70)
    print("INTERACTIVE PHYLOGENETIC TREES COMPLETE!")
    print("=" * 70)
    print(f"\n✓ Output file: {output_file}")
    print("\nFeatures:")
    print("  • Switch between 16S and SMG datasets with buttons")
    print("  • Zoom in/out by scrolling")
    print("  • Pan by clicking and dragging")
    print("  • Hover for details")
    print("  • Red = PD-elevated, Blue = HC-elevated")
    print("\nOpen the HTML file in your web browser to explore!")


if __name__ == "__main__":
    main()
