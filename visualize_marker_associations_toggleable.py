#!/usr/bin/env python3
"""
Interactive visualization with toggleable views:
1. Default: Color by direction and significance (red/blue shades)
2. Alternative: Color by prevalence difference magnitude (red-purple-blue gradient)
"""

import numpy as np
from scipy.stats import mannwhitneyu
import plotly.graph_objects as go

print("="*80)
print("GROUP-SPECIFIC PREVALENCE - TOGGLEABLE VIEWS")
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
n_pd = np.sum(pd_mask)
n_hc = np.sum(hc_mask)

marker_stats = []

for i in range(n_markers):
    marker_abundances = abundance_merged[:, i]

    # Overall prevalence
    prevalence_all = np.sum(marker_abundances > 0) / n_samples * 100

    # Group-specific prevalence
    prevalence_pd = np.sum(marker_abundances[pd_mask] > 0) / n_pd * 100
    prevalence_hc = np.sum(marker_abundances[hc_mask] > 0) / n_hc * 100

    # Prevalence difference (PD - HC) - absolute
    prevalence_diff = prevalence_pd - prevalence_hc

    # Prevalence ratio (relative) - log2(PD/HC)
    # Add small constant to avoid division by zero
    prevalence_ratio = np.log2((prevalence_pd + 0.1) / (prevalence_hc + 0.1))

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
        effect_size = 1 - (2*U) / (n_pd * n_hc)
    except:
        pval = 1.0
        effect_size = 0.0

    marker_stats.append({
        'name': marker_names[i],
        'prevalence_all': prevalence_all,
        'prevalence_pd': prevalence_pd,
        'prevalence_hc': prevalence_hc,
        'prevalence_diff': prevalence_diff,
        'prevalence_ratio': prevalence_ratio,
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
print("CREATING TOGGLEABLE VISUALIZATION")
print("="*80)

# Extract data - use group-specific prevalence for x-axis
prevalence_x = []
log2_fc = []
pvals = []
prevalence_diffs = []
prevalence_ratios = []

for m in marker_stats:
    # Use PD prevalence for PD-elevated markers, HC prevalence for HC-elevated markers
    if m['log2_fc'] >= 0:
        prevalence_x.append(m['prevalence_pd'])
    else:
        prevalence_x.append(m['prevalence_hc'])

    log2_fc.append(m['log2_fc'])
    pvals.append(m['pval'])
    prevalence_diffs.append(m['prevalence_diff'])
    prevalence_ratios.append(m['prevalence_ratio'])

prevalence_x = np.array(prevalence_x)
log2_fc = np.array(log2_fc)
pvals = np.array(pvals)
prevalence_diffs = np.array(prevalence_diffs)
prevalence_ratios = np.array(prevalence_ratios)

# Create hover text
hover_text = []
for m in marker_stats:
    # Calculate fold change for prevalence
    if m['prevalence_hc'] > 0:
        prev_fold = m['prevalence_pd'] / m['prevalence_hc']
    else:
        prev_fold = float('inf') if m['prevalence_pd'] > 0 else 1.0

    diff_text = f"Prevalence diff: {m['prevalence_diff']:+.1f}% (PD-HC)"
    ratio_text = f"Prevalence ratio: {prev_fold:.2f}x (PD/HC)"

    if m['log2_fc'] >= 0:  # PD-elevated
        text = (f"<b>{m['name']}</b><br>"
                f"<b>PD-ELEVATED</b><br>"
                f"Prevalence in PD: {m['prevalence_pd']:.1f}%<br>"
                f"Prevalence in HC: {m['prevalence_hc']:.1f}%<br>"
                f"{diff_text}<br>"
                f"{ratio_text}<br>"
                f"Overall prevalence: {m['prevalence_all']:.1f}%<br>"
                f"Abundance PD/HC: {m['fold_change']:.2f}x<br>"
                f"Log2 FC: {m['log2_fc']:.3f}<br>"
                f"Effect Size: {m['effect_size']:+.3f}<br>"
                f"P-value: {m['pval']:.2e}")
    else:  # HC-elevated
        hc_pd_ratio = 1.0 / m['fold_change']
        reduction = (1 - m['fold_change']) * 100
        text = (f"<b>{m['name']}</b><br>"
                f"<b>HC-ELEVATED (Protective)</b><br>"
                f"Prevalence in HC: {m['prevalence_hc']:.1f}%<br>"
                f"Prevalence in PD: {m['prevalence_pd']:.1f}%<br>"
                f"{diff_text}<br>"
                f"{ratio_text}<br>"
                f"Overall prevalence: {m['prevalence_all']:.1f}%<br>"
                f"Abundance HC/PD: {hc_pd_ratio:.2f}x<br>"
                f"Log2 FC: {m['log2_fc']:.3f}<br>"
                f"Effect Size: {m['effect_size']:+.3f}<br>"
                f"P-value: {m['pval']:.2e}")
    hover_text.append(text)

# Create figure with both views
fig = go.Figure()

# VIEW 1: Direction and significance (default)
# Define color scheme for significance view
categories_sig = [
    # PD-elevated (positive log2_fc)
    ((log2_fc >= 0) & (pvals < 0.001), '#CC0000', 'PD-elevated: p < 0.001 ***', 8),
    ((log2_fc >= 0) & (pvals >= 0.001) & (pvals < 0.01), '#FF4444', 'PD-elevated: p < 0.01 **', 7),
    ((log2_fc >= 0) & (pvals >= 0.01) & (pvals < 0.05), '#FF9999', 'PD-elevated: p < 0.05 *', 6),
    ((log2_fc >= 0) & (pvals >= 0.05), '#FFCCCC', 'PD-elevated: not significant', 4),

    # HC-elevated (negative log2_fc)
    ((log2_fc < 0) & (pvals < 0.001), '#0000CC', 'HC-elevated: p < 0.001 ***', 8),
    ((log2_fc < 0) & (pvals >= 0.001) & (pvals < 0.01), '#4444FF', 'HC-elevated: p < 0.01 **', 7),
    ((log2_fc < 0) & (pvals >= 0.01) & (pvals < 0.05), '#9999FF', 'HC-elevated: p < 0.05 *', 6),
    ((log2_fc < 0) & (pvals >= 0.05), '#CCCCFF', 'HC-elevated: not significant', 4),
]

for mask, color, label, marker_size in categories_sig:
    fig.add_trace(go.Scatter(
        x=prevalence_x[mask],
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
        hovertemplate='%{text}<extra></extra>',
        visible=True  # Default view
    ))

# VIEW 2: Prevalence ratio gradient (relative difference)
# Use log2(PD/HC) for prevalence, similar to abundance fold change
# This accounts for relative scale - 5% to 10% is more dramatic than 50% to 55%
fig.add_trace(go.Scatter(
    x=prevalence_x,
    y=log2_fc,
    mode='markers',
    marker=dict(
        size=6,
        color=prevalence_ratios,
        colorscale=[
            [0.0, '#0000CC'],   # Dark Blue (large HC advantage)
            [0.25, '#6666FF'],  # Light Blue
            [0.5, '#CCCCCC'],   # Gray (neutral, equal prevalence)
            [0.75, '#FF6666'],  # Light Red
            [1.0, '#CC0000']    # Dark Red (large PD advantage)
        ],
        cmin=-3,  # 8x more in HC (2^-3 = 0.125)
        cmax=3,   # 8x more in PD (2^3 = 8)
        colorbar=dict(
            title="Prevalence<br>Ratio<br>Log₂(PD/HC)",
            tickvals=[-3, -2, -1, 0, 1, 2, 3],
            ticktext=['8x HC', '4x HC', '2x HC', 'Equal', '2x PD', '4x PD', '8x PD']
        ),
        opacity=0.7,
        line=dict(width=0)
    ),
    name='Prevalence Ratio',
    text=hover_text,
    hovertemplate='%{text}<extra></extra>',
    visible=False  # Hidden by default
))

# Add toggle buttons
fig.update_layout(
    updatemenus=[
        dict(
            type="buttons",
            direction="left",
            buttons=[
                dict(
                    args=[{"visible": [True, True, True, True, True, True, True, True, False]}],
                    label="Direction & Significance",
                    method="update"
                ),
                dict(
                    args=[{"visible": [False, False, False, False, False, False, False, False, True]}],
                    label="Prevalence Ratio (Relative)",
                    method="update"
                ),
            ],
            pad={"r": 10, "t": 10},
            showactive=True,
            x=0.0,
            xanchor="left",
            y=1.15,
            yanchor="top",
            bgcolor="lightgray",
            bordercolor="black",
            borderwidth=1
        ),
    ]
)

# Add reference lines
fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=2, opacity=0.7)
fig.add_vline(x=np.median(prevalence_x), line_dash="dash", line_color="black", line_width=1, opacity=0.3)

# Layout
fig.update_layout(
    title=dict(
        text=f'SMG Marker Associations - Group-Specific Prevalence (Toggleable Views)<br>' +
             f'<sub>{n_markers} markers: Red=% in PD (n={n_pd}), Blue=% in HC (n={n_hc})</sub>',
        x=0.5,
        xanchor='center',
        font=dict(size=18)
    ),
    xaxis_title='Marker Prevalence in Relevant Group (% of PD samples for PD-elevated, % of HC samples for HC-elevated)',
    yaxis_title='Log₂ Fold Change (PD vs HC)',
    xaxis=dict(
        gridcolor='lightgray',
        gridwidth=0.5,
        zeroline=True,
        range=[-2, 102]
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

# Add annotations
annotations = [
    dict(x=0.98, y=0.98, xref='paper', yref='paper',
         text='<b>High PD prevalence</b><br><b>PD-elevated</b>',
         showarrow=False, xanchor='right', yanchor='top',
         bgcolor='#FFE6E6', bordercolor='#CC0000', borderwidth=2, borderpad=8,
         font=dict(size=12, color='#8B0000')),
    dict(x=0.98, y=0.02, xref='paper', yref='paper',
         text='<b>High HC prevalence</b><br><b>HC-elevated</b>',
         showarrow=False, xanchor='right', yanchor='bottom',
         bgcolor='#E6E6FF', bordercolor='#0000CC', borderwidth=2, borderpad=8,
         font=dict(size=12, color='#00008B')),
    dict(x=0.02, y=0.5, xref='paper', yref='paper',
         text=f'<b>Toggle views above</b><br><br>Total: {n_markers}<br>PD: {n_pd} | HC: {n_hc}',
         showarrow=False, xanchor='left', yanchor='middle',
         bgcolor='wheat', bordercolor='black', borderwidth=1, borderpad=5,
         font=dict(size=11))
]

fig.update_layout(annotations=annotations)

# Save interactive HTML
output_file = 'smg_marker_toggleable_views.html'
fig.write_html(output_file)
print(f"✓ Saved: {output_file}")

# Summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

print(f"\nPrevalence statistics:")
print(f"  Absolute difference (PD - HC):")
print(f"    Mean: {np.mean(prevalence_diffs):.1f}%")
print(f"    Range: {np.min(prevalence_diffs):.1f}% to {np.max(prevalence_diffs):.1f}%")
print(f"  Relative ratio log2(PD/HC):")
print(f"    Mean: {np.mean(prevalence_ratios):.2f}")
print(f"    Range: {np.min(prevalence_ratios):.2f} to {np.max(prevalence_ratios):.2f}")

# Top markers by prevalence ratio (relative)
print(f"\nTop 10 markers with highest PD prevalence advantage (by relative ratio):")
sorted_by_ratio = sorted(marker_stats, key=lambda x: x['prevalence_ratio'], reverse=True)[:10]
for i, m in enumerate(sorted_by_ratio):
    sig = "***" if m['pval'] < 0.001 else "**" if m['pval'] < 0.01 else "*" if m['pval'] < 0.05 else ""
    prev_fc = m['prevalence_pd'] / (m['prevalence_hc'] + 0.1)
    print(f"{i+1:2d}. {m['name'][:50]:50s} Ratio={prev_fc:.2f}x (PD:{m['prevalence_pd']:.1f}% HC:{m['prevalence_hc']:.1f}%) {sig}")

print(f"\nTop 10 markers with highest HC prevalence advantage (by relative ratio):")
sorted_by_ratio_hc = sorted(marker_stats, key=lambda x: x['prevalence_ratio'])[:10]
for i, m in enumerate(sorted_by_ratio_hc):
    sig = "***" if m['pval'] < 0.001 else "**" if m['pval'] < 0.01 else "*" if m['pval'] < 0.05 else ""
    prev_fc = m['prevalence_hc'] / (m['prevalence_pd'] + 0.1)
    print(f"{i+1:2d}. {m['name'][:50]:50s} Ratio={prev_fc:.2f}x (HC:{m['prevalence_hc']:.1f}% PD:{m['prevalence_pd']:.1f}%) {sig}")

# Save comprehensive TSV with all metrics
print("\n" + "="*80)
print("SAVING COMPREHENSIVE TSV")
print("="*80)

tsv_output_file = 'smg_marker_comprehensive_metrics.tsv'
with open(tsv_output_file, 'w') as f:
    # Header
    f.write("Marker_Name\t")
    f.write("Prevalence_Overall\t")
    f.write("Prevalence_PD\t")
    f.write("Prevalence_HC\t")
    f.write("Prevalence_Diff_Absolute\t")
    f.write("Prevalence_Ratio_Log2\t")
    f.write("Prevalence_Ratio_Fold\t")
    f.write("Abundance_Mean_PD\t")
    f.write("Abundance_Mean_HC\t")
    f.write("Abundance_Fold_Change\t")
    f.write("Abundance_Log2_FC\t")
    f.write("Effect_Size\t")
    f.write("P_Value\t")
    f.write("Significance\n")

    # Data rows
    for m in marker_stats:
        # Calculate prevalence fold change (not log)
        prev_fold = (m['prevalence_pd'] + 0.1) / (m['prevalence_hc'] + 0.1)

        # Determine significance level
        if m['pval'] < 0.001:
            sig = "***"
        elif m['pval'] < 0.01:
            sig = "**"
        elif m['pval'] < 0.05:
            sig = "*"
        else:
            sig = "ns"

        f.write(f"{m['name']}\t")
        f.write(f"{m['prevalence_all']:.2f}\t")
        f.write(f"{m['prevalence_pd']:.2f}\t")
        f.write(f"{m['prevalence_hc']:.2f}\t")
        f.write(f"{m['prevalence_diff']:.2f}\t")
        f.write(f"{m['prevalence_ratio']:.4f}\t")
        f.write(f"{prev_fold:.4f}\t")
        f.write(f"{m['mean_pd']:.6f}\t")
        f.write(f"{m['mean_hc']:.6f}\t")
        f.write(f"{m['fold_change']:.4f}\t")
        f.write(f"{m['log2_fc']:.4f}\t")
        f.write(f"{m['effect_size']:.4f}\t")
        f.write(f"{m['pval']:.2e}\t")
        f.write(f"{sig}\n")

print(f"✓ Saved: {tsv_output_file}")
print(f"  Contains {len(marker_stats)} markers with all metrics")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOpen {output_file} in a web browser")
print(f"\nClick toggle buttons to switch between:")
print(f"  1. Direction & Significance (default)")
print(f"  2. Prevalence Ratio - Relative difference (accounts for scale)")
print(f"\nPrevalence Ratio view explanation:")
print(f"  - Uses log2(PD/HC) for prevalence")
print(f"  - Accounts for relative scale: 5%→10% (2x) shows more strongly than 50%→55% (1.1x)")
print(f"  - Red = more common in PD, Blue = more common in HC, Gray = similar")
