#!/usr/bin/env python3
"""
Interactive visualization with color-coding for both significance AND direction
Red shades = PD-elevated, Blue shades = HC-elevated, intensity = significance
"""

import numpy as np
from scipy.stats import mannwhitneyu
import plotly.graph_objects as go

print("="*80)
print("FULL MARKER ANALYSIS - COLOR-CODED BY DIRECTION AND SIGNIFICANCE")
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
print("CREATING INTERACTIVE VISUALIZATION - FULL COLOR-CODED")
print("="*80)

# Extract data
prevalence = np.array([m['prevalence'] for m in marker_stats])
log2_fc = np.array([m['log2_fc'] for m in marker_stats])
pvals = np.array([m['pval'] for m in marker_stats])
names = [m['name'] for m in marker_stats]

# Create hover text
hover_text = []
for m in marker_stats:
    if m['log2_fc'] >= 0:  # PD-elevated
        text = (f"<b>{m['name']}</b><br>"
                f"<b>PD-ELEVATED</b><br>"
                f"Prevalence: {m['prevalence']:.1f}%<br>"
                f"PD/HC Ratio: {m['fold_change']:.2f}x<br>"
                f"Increase in PD: {(m['fold_change']-1)*100:.1f}%<br>"
                f"Log2 FC: {m['log2_fc']:.3f}<br>"
                f"Effect Size: {m['effect_size']:+.3f}<br>"
                f"P-value: {m['pval']:.2e}<br>"
                f"Mean PD: {m['mean_pd']:.4f}<br>"
                f"Mean HC: {m['mean_hc']:.4f}")
    else:  # HC-elevated
        hc_pd_ratio = 1.0 / m['fold_change']
        reduction = (1 - m['fold_change']) * 100
        text = (f"<b>{m['name']}</b><br>"
                f"<b>HC-ELEVATED (Protective)</b><br>"
                f"Prevalence: {m['prevalence']:.1f}%<br>"
                f"HC/PD Ratio: {hc_pd_ratio:.2f}x<br>"
                f"Reduction in PD: {reduction:.1f}%<br>"
                f"Log2 FC: {m['log2_fc']:.3f}<br>"
                f"Effect Size: {m['effect_size']:+.3f}<br>"
                f"P-value: {m['pval']:.2e}<br>"
                f"Mean HC: {m['mean_hc']:.4f}<br>"
                f"Mean PD: {m['mean_pd']:.4f}")
    hover_text.append(text)

# Define color scheme: Red shades for PD, Blue shades for HC, intensity by significance
categories = [
    # PD-elevated (positive log2_fc)
    ((log2_fc >= 0) & (pvals < 0.001), '#CC0000', 'PD-elevated: p < 0.001 ***'),
    ((log2_fc >= 0) & (pvals >= 0.001) & (pvals < 0.01), '#FF4444', 'PD-elevated: p < 0.01 **'),
    ((log2_fc >= 0) & (pvals >= 0.01) & (pvals < 0.05), '#FF9999', 'PD-elevated: p < 0.05 *'),
    ((log2_fc >= 0) & (pvals >= 0.05), '#FFCCCC', 'PD-elevated: not significant'),

    # HC-elevated (negative log2_fc)
    ((log2_fc < 0) & (pvals < 0.001), '#0000CC', 'HC-elevated: p < 0.001 ***'),
    ((log2_fc < 0) & (pvals >= 0.001) & (pvals < 0.01), '#4444FF', 'HC-elevated: p < 0.01 **'),
    ((log2_fc < 0) & (pvals >= 0.01) & (pvals < 0.05), '#9999FF', 'HC-elevated: p < 0.05 *'),
    ((log2_fc < 0) & (pvals >= 0.05), '#CCCCFF', 'HC-elevated: not significant'),
]

fig = go.Figure()

for mask, color, label in categories:
    # Determine marker size based on significance (larger = more significant)
    if 'p < 0.001' in label:
        marker_size = 8
    elif 'p < 0.01' in label:
        marker_size = 7
    elif 'p < 0.05' in label:
        marker_size = 6
    else:
        marker_size = 4

    fig.add_trace(go.Scatter(
        x=prevalence[mask],
        y=log2_fc[mask],
        mode='markers',
        marker=dict(
            size=marker_size,
            color=color,
            opacity=0.7,
            line=dict(width=0)
        ),
        name=label,
        text=[hover_text[i] for i in range(len(hover_text)) if mask[i]],
        hovertemplate='%{text}<extra></extra>'
    ))

# Add reference lines
fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=2, opacity=0.7)
fig.add_vline(x=np.median(prevalence), line_dash="dash", line_color="black", line_width=1, opacity=0.3)

# Layout
fig.update_layout(
    title=dict(
        text=f'SMG Marker Associations with Parkinson\'s Disease<br>' +
             f'<sub>{n_markers} markers across {n_samples} samples - Color-coded by Direction and Significance</sub>',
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
    height=1000,
    legend=dict(
        orientation="v",
        yanchor="middle",
        y=0.5,
        xanchor="left",
        x=1.01,
        font=dict(size=10)
    ),
    plot_bgcolor='white',
    paper_bgcolor='white'
)

# Add quadrant annotations
annotations = [
    dict(x=0.98, y=0.98, xref='paper', yref='paper',
         text='<b>High prevalence</b><br><b>PD-elevated</b>',
         showarrow=False, xanchor='right', yanchor='top',
         bgcolor='#FFE6E6', bordercolor='#CC0000', borderwidth=2, borderpad=8,
         font=dict(size=12, color='#8B0000')),
    dict(x=0.98, y=0.02, xref='paper', yref='paper',
         text='<b>High prevalence</b><br><b>HC-elevated</b><br>(Protective)',
         showarrow=False, xanchor='right', yanchor='bottom',
         bgcolor='#E6E6FF', bordercolor='#0000CC', borderwidth=2, borderpad=8,
         font=dict(size=12, color='#00008B')),
    dict(x=0.02, y=0.5, xref='paper', yref='paper',
         text=f'<b>Total Markers: {n_markers}</b><br>Samples: {n_samples}<br>PD: {np.sum(pd_mask)} | HC: {np.sum(hc_mask)}',
         showarrow=False, xanchor='left', yanchor='middle',
         bgcolor='wheat', bordercolor='black', borderwidth=1, borderpad=5,
         font=dict(size=11))
]

fig.update_layout(annotations=annotations)

# Save interactive HTML
output_file = 'smg_marker_full_directional_significance.html'
fig.write_html(output_file)
print(f"✓ Saved: {output_file}")

# Summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS - DIRECTIONAL AND SIGNIFICANCE")
print("="*80)

pd_elevated = [m for m in marker_stats if m['log2_fc'] > 0]
hc_elevated = [m for m in marker_stats if m['log2_fc'] < 0]

print(f"\n<b>PD-elevated markers:</b> {len(pd_elevated)} ({len(pd_elevated)/n_markers*100:.1f}%)")
pd_sig_001 = len([m for m in pd_elevated if m['pval'] < 0.001])
pd_sig_01 = len([m for m in pd_elevated if m['pval'] >= 0.001 and m['pval'] < 0.01])
pd_sig_05 = len([m for m in pd_elevated if m['pval'] >= 0.01 and m['pval'] < 0.05])
pd_not_sig = len([m for m in pd_elevated if m['pval'] >= 0.05])

print(f"  p < 0.001: {pd_sig_001}")
print(f"  p < 0.01:  {pd_sig_01}")
print(f"  p < 0.05:  {pd_sig_05}")
print(f"  Not sig:   {pd_not_sig}")

print(f"\n<b>HC-elevated markers:</b> {len(hc_elevated)} ({len(hc_elevated)/n_markers*100:.1f}%)")
hc_sig_001 = len([m for m in hc_elevated if m['pval'] < 0.001])
hc_sig_01 = len([m for m in hc_elevated if m['pval'] >= 0.001 and m['pval'] < 0.01])
hc_sig_05 = len([m for m in hc_elevated if m['pval'] >= 0.01 and m['pval'] < 0.05])
hc_not_sig = len([m for m in hc_elevated if m['pval'] >= 0.05])

print(f"  p < 0.001: {hc_sig_001}")
print(f"  p < 0.01:  {hc_sig_01}")
print(f"  p < 0.05:  {hc_sig_05}")
print(f"  Not sig:   {hc_not_sig}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOpen {output_file} in a web browser")
print(f"\nColor legend:")
print(f"  Dark Red = Highly significant PD-elevated")
print(f"  Light Red = Less significant/not significant PD-elevated")
print(f"  Dark Blue = Highly significant HC-elevated (protective)")
print(f"  Light Blue = Less significant/not significant HC-elevated")
