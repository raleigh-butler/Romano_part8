#!/usr/bin/env python3
"""
Interactive visualization of marker prevalence and PD association across all SMG markers
Creates interactive scatterplot with hover details using plotly
"""

import numpy as np
from scipy.stats import mannwhitneyu
import plotly.graph_objects as go
from plotly.subplots import make_subplots

print("="*80)
print("MARKER PREVALENCE AND PD ASSOCIATION ANALYSIS (INTERACTIVE)")
print("="*80)

# Load all 5 parts
parts = ['part1', 'part2', 'part3', 'part4', 'part5']
all_abundances = []
marker_names = []
pd_flags = []

print("\nLoading all 5 split files...")

for part_name in parts:
    filename = f"romano_2025_smg_comprehensive_{part_name}_top_performers.tsv"
    print(f"  Loading {filename}...")

    with open(filename, 'r') as f:
        lines = f.readlines()

    header = lines[0].strip().split('\t')
    markers_in_part = header[3:]  # Skip Sample_ID, Study, PD_flag
    marker_names.extend(markers_in_part)

    # Parse data
    part_abundances = []
    for line in lines[1:]:
        fields = line.strip().split('\t')
        if len(fields) < len(header):
            continue

        # Only store PD flags from first part
        if part_name == 'part1':
            pd_flags.append(int(fields[2]))

        # Get marker abundances
        abundances = [float(x) if x else 0.0 for x in fields[3:]]
        part_abundances.append(abundances)

    part_abundances = np.array(part_abundances)
    all_abundances.append(part_abundances)

# Merge all parts horizontally
abundance_merged = np.concatenate(all_abundances, axis=1)  # Shape: (samples, markers)
pd_flags = np.array(pd_flags)

n_samples = abundance_merged.shape[0]
n_markers = abundance_merged.shape[1]

print(f"\nMerged: {n_samples} samples × {n_markers} markers")
print(f"PD samples: {np.sum(pd_flags == 1)}")
print(f"HC samples: {np.sum(pd_flags == 0)}")

# Calculate marker statistics
print("\nCalculating marker statistics...")

pd_mask = pd_flags == 1
hc_mask = pd_flags == 0

marker_stats = []

for i in range(n_markers):
    marker_abundances = abundance_merged[:, i]

    # Prevalence (% of samples where marker is present)
    prevalence = np.sum(marker_abundances > 0) / n_samples * 100

    # PD vs HC abundances
    pd_values = marker_abundances[pd_mask]
    hc_values = marker_abundances[hc_mask]

    # Mean abundances
    mean_pd = np.mean(pd_values)
    mean_hc = np.mean(hc_values)

    # Fold change (PD / HC)
    fold_change = mean_pd / (mean_hc + 1e-10)
    log2_fold_change = np.log2(fold_change)

    # Statistical test
    try:
        stat, pval = mannwhitneyu(pd_values, hc_values, alternative='two-sided')
        # Effect size (rank-biserial correlation)
        U = stat
        n_pd = np.sum(pd_mask)
        n_hc = np.sum(hc_mask)
        effect_size = 1 - (2*U) / (n_pd * n_hc)
    except:
        pval = 1.0
        effect_size = 0.0

    marker_stats.append({
        'name': marker_names[i],
        'prevalence': prevalence,
        'fold_change': fold_change,
        'log2_fc': log2_fold_change,
        'effect_size': effect_size,
        'pval': pval,
        'mean_pd': mean_pd,
        'mean_hc': mean_hc
    })

    if (i + 1) % 1000 == 0:
        print(f"  Processed {i+1}/{n_markers} markers...")

print(f"✓ Calculated statistics for {n_markers} markers")

# Create interactive visualization
print("\n" + "="*80)
print("CREATING INTERACTIVE VISUALIZATION")
print("="*80)

# Extract data
prevalence = np.array([m['prevalence'] for m in marker_stats])
log2_fc = np.array([m['log2_fc'] for m in marker_stats])
pvals = np.array([m['pval'] for m in marker_stats])
names = [m['name'] for m in marker_stats]
fold_changes = [m['fold_change'] for m in marker_stats]
effect_sizes = [m['effect_size'] for m in marker_stats]

# Create hover text
hover_text = []
for i, m in enumerate(marker_stats):
    text = (f"<b>{m['name']}</b><br>"
            f"Prevalence: {m['prevalence']:.1f}%<br>"
            f"Fold Change: {m['fold_change']:.2f}x<br>"
            f"Log2 FC: {m['log2_fc']:.3f}<br>"
            f"Effect Size: {m['effect_size']:+.3f}<br>"
            f"P-value: {m['pval']:.2e}<br>"
            f"Mean PD: {m['mean_pd']:.4f}<br>"
            f"Mean HC: {m['mean_hc']:.4f}")
    hover_text.append(text)

# Create separate traces for each significance level (more contrasting colors)
sig_levels = [
    (pvals < 0.001, '#FF0000', 'p < 0.001 (highly significant)'),      # Bright red
    ((pvals >= 0.001) & (pvals < 0.01), '#FF8C00', 'p < 0.01 (significant)'),  # Dark orange
    ((pvals >= 0.01) & (pvals < 0.05), '#FFD700', 'p < 0.05 (marginal)'),      # Gold
    (pvals >= 0.05, '#808080', 'p ≥ 0.05 (not significant)')           # Gray
]

fig = go.Figure()

for mask, color, label in sig_levels:
    fig.add_trace(go.Scatter(
        x=prevalence[mask],
        y=log2_fc[mask],
        mode='markers',
        marker=dict(
            size=6,
            color=color,
            opacity=0.7,
            line=dict(width=0)
        ),
        name=label,
        text=[hover_text[i] for i in range(len(hover_text)) if mask[i]],
        hovertemplate='%{text}<extra></extra>'
    ))

# Add reference lines
fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1, opacity=0.5)
fig.add_vline(x=np.median(prevalence), line_dash="dash", line_color="black", line_width=1, opacity=0.3)

# Layout
fig.update_layout(
    title=dict(
        text=f'SMG Marker Associations with Parkinson\'s Disease<br>' +
             f'<sub>{n_markers} markers across {n_samples} samples (Top Performers)</sub>',
        x=0.5,
        xanchor='center',
        font=dict(size=18)
    ),
    xaxis_title='Marker Prevalence (% of samples)',
    yaxis_title='Log₂ Fold Change (PD vs HC)',
    xaxis=dict(
        gridcolor='lightgray',
        gridwidth=0.5,
        zeroline=True
    ),
    yaxis=dict(
        gridcolor='lightgray',
        gridwidth=0.5,
        zeroline=True
    ),
    hovermode='closest',
    width=1400,
    height=900,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=-0.15,
        xanchor="center",
        x=0.5,
        font=dict(size=12)
    ),
    plot_bgcolor='white',
    paper_bgcolor='white'
)

# Add quadrant annotations
annotations = [
    dict(x=0.98, y=0.98, xref='paper', yref='paper',
         text='High prevalence<br>PD-elevated',
         showarrow=False, xanchor='right', yanchor='top',
         bgcolor='#FFE6E6', bordercolor='#FF0000', borderwidth=1, borderpad=5,
         font=dict(size=11)),
    dict(x=0.98, y=0.02, xref='paper', yref='paper',
         text='High prevalence<br>HC-elevated',
         showarrow=False, xanchor='right', yanchor='bottom',
         bgcolor='#E6E6FF', bordercolor='#0000FF', borderwidth=1, borderpad=5,
         font=dict(size=11)),
    dict(x=0.02, y=0.02, xref='paper', yref='paper',
         text='Low prevalence<br>HC-elevated',
         showarrow=False, xanchor='left', yanchor='bottom',
         bgcolor='#F0F0FF', bordercolor='#0000FF', borderwidth=1, borderpad=5,
         font=dict(size=11)),
    dict(x=0.02, y=0.98, xref='paper', yref='paper',
         text='Low prevalence<br>PD-elevated',
         showarrow=False, xanchor='left', yanchor='top',
         bgcolor='#FFF0F0', bordercolor='#FF0000', borderwidth=1, borderpad=5,
         font=dict(size=11)),
    dict(x=0.02, y=0.5, xref='paper', yref='paper',
         text=f'Markers: {n_markers}<br>Samples: {n_samples}<br>PD: {np.sum(pd_mask)}, HC: {np.sum(hc_mask)}',
         showarrow=False, xanchor='left', yanchor='middle',
         bgcolor='wheat', bordercolor='black', borderwidth=1, borderpad=5,
         font=dict(size=11))
]

fig.update_layout(annotations=annotations)

# Save interactive HTML
output_file = 'smg_marker_prevalence_pd_association_interactive.html'
fig.write_html(output_file)
print(f"✓ Saved: {output_file}")

# Summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

print(f"\nPrevalence statistics:")
print(f"  Mean: {np.mean(prevalence):.1f}%")
print(f"  Median: {np.median(prevalence):.1f}%")
print(f"  Range: {np.min(prevalence):.1f}% - {np.max(prevalence):.1f}%")

# Count significant markers
sig_markers = [m for m in marker_stats if m['pval'] < 0.05]
sig_pd = [m for m in sig_markers if m['log2_fc'] > 0]
sig_hc = [m for m in sig_markers if m['log2_fc'] < 0]

print(f"\nSignificant markers (p<0.05):")
print(f"  Total: {len(sig_markers)} ({len(sig_markers)/n_markers*100:.1f}%)")
print(f"  PD-elevated: {len(sig_pd)}")
print(f"  HC-elevated: {len(sig_hc)}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOpen {output_file} in a web browser to explore the interactive plot")
