#!/usr/bin/env python3
"""
Interactive visualization with group-specific prevalence
X-axis shows prevalence within the relevant group:
  - PD-elevated markers: % of PD samples with this marker
  - HC-elevated markers: % of HC samples with this marker
"""

import numpy as np
from scipy.stats import mannwhitneyu
import plotly.graph_objects as go

print("="*80)
print("GROUP-SPECIFIC PREVALENCE ANALYSIS")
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
print("CREATING INTERACTIVE VISUALIZATION - GROUP-SPECIFIC PREVALENCE")
print("="*80)

# Extract data - use group-specific prevalence for x-axis
prevalence_x = []
log2_fc = []
pvals = []
names = []

for m in marker_stats:
    # Use PD prevalence for PD-elevated markers, HC prevalence for HC-elevated markers
    if m['log2_fc'] >= 0:
        prevalence_x.append(m['prevalence_pd'])  # PD-elevated: show % of PD samples
    else:
        prevalence_x.append(m['prevalence_hc'])  # HC-elevated: show % of HC samples

    log2_fc.append(m['log2_fc'])
    pvals.append(m['pval'])
    names.append(m['name'])

prevalence_x = np.array(prevalence_x)
log2_fc = np.array(log2_fc)
pvals = np.array(pvals)

# Create hover text
hover_text = []
for m in marker_stats:
    if m['log2_fc'] >= 0:  # PD-elevated
        text = (f"<b>{m['name']}</b><br>"
                f"<b>PD-ELEVATED</b><br>"
                f"Prevalence in PD: {m['prevalence_pd']:.1f}%<br>"
                f"Prevalence in HC: {m['prevalence_hc']:.1f}%<br>"
                f"Overall prevalence: {m['prevalence_all']:.1f}%<br>"
                f"PD/HC Ratio: {m['fold_change']:.2f}x<br>"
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
                f"Prevalence in HC: {m['prevalence_hc']:.1f}%<br>"
                f"Prevalence in PD: {m['prevalence_pd']:.1f}%<br>"
                f"Overall prevalence: {m['prevalence_all']:.1f}%<br>"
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
    # Determine marker size based on significance
    if 'p < 0.001' in label:
        marker_size = 8
    elif 'p < 0.01' in label:
        marker_size = 7
    elif 'p < 0.05' in label:
        marker_size = 6
    else:
        marker_size = 4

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
        hovertemplate='%{text}<extra></extra>'
    ))

# Add reference lines
fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=2, opacity=0.7)
fig.add_vline(x=np.median(prevalence_x), line_dash="dash", line_color="black", line_width=1, opacity=0.3)

# Layout
fig.update_layout(
    title=dict(
        text=f'SMG Marker Associations - Group-Specific Prevalence<br>' +
             f'<sub>{n_markers} markers: Red=% in PD samples (n={n_pd}), Blue=% in HC samples (n={n_hc})</sub>',
        x=0.5,
        xanchor='center',
        font=dict(size=18)
    ),
    xaxis_title='Marker Prevalence in Relevant Group (% of PD samples for red, % of HC samples for blue)',
    yaxis_title='Log₂ Fold Change (PD vs HC)',
    xaxis=dict(
        gridcolor='lightgray',
        gridwidth=0.5,
        zeroline=True,
        range=[-2, 102]  # 0-100% with small buffer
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
         text='<b>High PD prevalence</b><br><b>PD-elevated</b><br>(common in PD)',
         showarrow=False, xanchor='right', yanchor='top',
         bgcolor='#FFE6E6', bordercolor='#CC0000', borderwidth=2, borderpad=8,
         font=dict(size=12, color='#8B0000')),
    dict(x=0.98, y=0.02, xref='paper', yref='paper',
         text='<b>High HC prevalence</b><br><b>HC-elevated</b><br>(common protective)',
         showarrow=False, xanchor='right', yanchor='bottom',
         bgcolor='#E6E6FF', bordercolor='#0000CC', borderwidth=2, borderpad=8,
         font=dict(size=12, color='#00008B')),
    dict(x=0.02, y=0.5, xref='paper', yref='paper',
         text=f'<b>Total: {n_markers} markers</b><br>PD samples: {n_pd}<br>HC samples: {n_hc}<br><br><i>X-axis shows % within<br>relevant group</i>',
         showarrow=False, xanchor='left', yanchor='middle',
         bgcolor='wheat', bordercolor='black', borderwidth=1, borderpad=5,
         font=dict(size=10))
]

fig.update_layout(annotations=annotations)

# Save interactive HTML
output_file = 'smg_marker_group_specific_prevalence.html'
fig.write_html(output_file)
print(f"✓ Saved: {output_file}")

# Summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS - GROUP-SPECIFIC PREVALENCE")
print("="*80)

pd_elevated = [m for m in marker_stats if m['log2_fc'] > 0]
hc_elevated = [m for m in marker_stats if m['log2_fc'] < 0]

print(f"\nPD-elevated markers: {len(pd_elevated)} ({len(pd_elevated)/n_markers*100:.1f}%)")
print(f"  Mean prevalence in PD samples: {np.mean([m['prevalence_pd'] for m in pd_elevated]):.1f}%")
print(f"  Mean prevalence in HC samples: {np.mean([m['prevalence_hc'] for m in pd_elevated]):.1f}%")

print(f"\nHC-elevated markers: {len(hc_elevated)} ({len(hc_elevated)/n_markers*100:.1f}%)")
print(f"  Mean prevalence in HC samples: {np.mean([m['prevalence_hc'] for m in hc_elevated]):.1f}%")
print(f"  Mean prevalence in PD samples: {np.mean([m['prevalence_pd'] for m in hc_elevated]):.1f}%")

# Top markers by group prevalence
print(f"\n" + "="*80)
print("TOP MARKERS BY GROUP-SPECIFIC PREVALENCE")
print("="*80)

print(f"\nTop 15 PD-elevated markers (by prevalence in PD samples):")
pd_by_prev = sorted([m for m in pd_elevated if m['pval'] < 0.05],
                     key=lambda x: x['prevalence_pd'], reverse=True)[:15]
for i, m in enumerate(pd_by_prev):
    sig = "***" if m['pval'] < 0.001 else "**" if m['pval'] < 0.01 else "*"
    print(f"{i+1:2d}. {m['name'][:50]:50s} PD:{m['prevalence_pd']:5.1f}% HC:{m['prevalence_hc']:5.1f}% FC={m['fold_change']:.2f}x {sig}")

print(f"\nTop 15 HC-elevated markers (by prevalence in HC samples):")
hc_by_prev = sorted([m for m in hc_elevated if m['pval'] < 0.05],
                     key=lambda x: x['prevalence_hc'], reverse=True)[:15]
for i, m in enumerate(hc_by_prev):
    sig = "***" if m['pval'] < 0.001 else "**" if m['pval'] < 0.01 else "*"
    hc_pd_ratio = 1.0 / m['fold_change']
    print(f"{i+1:2d}. {m['name'][:50]:50s} HC:{m['prevalence_hc']:5.1f}% PD:{m['prevalence_pd']:5.1f}% HC/PD={hc_pd_ratio:.2f}x {sig}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOpen {output_file} in a web browser")
print(f"\nInterpretation:")
print(f"  - Red markers (above y=0): X-axis = % of PD samples with this marker")
print(f"  - Blue markers (below y=0): X-axis = % of HC samples with this marker")
print(f"  - High prevalence + strong signal = most clinically relevant markers")
