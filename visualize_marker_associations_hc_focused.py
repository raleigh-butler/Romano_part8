#!/usr/bin/env python3
"""
Interactive visualization focused on HC-elevated markers (protective/beneficial bacteria)
Shows only markers that are more abundant in healthy controls than in PD patients
"""

import numpy as np
from scipy.stats import mannwhitneyu
import plotly.graph_objects as go

print("="*80)
print("HC-ELEVATED MARKER ANALYSIS (PROTECTIVE BACTERIA)")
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

# Filter to HC-elevated markers only (log2_fc < 0)
hc_markers = [m for m in marker_stats if m['log2_fc'] < 0]
print(f"\n✓ Found {len(hc_markers)} HC-elevated markers (out of {n_markers} total)")

# Create interactive visualization
print("\n" + "="*80)
print("CREATING INTERACTIVE VISUALIZATION - HC-ELEVATED MARKERS ONLY")
print("="*80)

# Extract data for HC-elevated markers only
prevalence = np.array([m['prevalence'] for m in hc_markers])
log2_fc = np.array([m['log2_fc'] for m in hc_markers])
pvals = np.array([m['pval'] for m in hc_markers])
names = [m['name'] for m in hc_markers]
fold_changes = [m['fold_change'] for m in hc_markers]
effect_sizes = [m['effect_size'] for m in hc_markers]

# Create hover text
hover_text = []
for m in hc_markers:
    # Show HC/PD ratio instead of PD/HC for clarity
    hc_pd_ratio = 1.0 / m['fold_change']
    text = (f"<b>{m['name']}</b><br>"
            f"Prevalence: {m['prevalence']:.1f}%<br>"
            f"HC/PD Ratio: {hc_pd_ratio:.2f}x (healthier)<br>"
            f"Reduction in PD: {(1-m['fold_change'])*100:.1f}%<br>"
            f"Log2 FC: {m['log2_fc']:.3f}<br>"
            f"Effect Size: {m['effect_size']:+.3f}<br>"
            f"P-value: {m['pval']:.2e}<br>"
            f"Mean HC: {m['mean_hc']:.4f}<br>"
            f"Mean PD: {m['mean_pd']:.4f}")
    hover_text.append(text)

# Create separate traces for each significance level (more contrasting colors)
sig_levels = [
    (pvals < 0.001, '#0000FF', 'p < 0.001 (highly significant)'),      # Bright blue
    ((pvals >= 0.001) & (pvals < 0.01), '#4169E1', 'p < 0.01 (significant)'),  # Royal blue
    ((pvals >= 0.01) & (pvals < 0.05), '#87CEEB', 'p < 0.05 (marginal)'),      # Sky blue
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
        text=f'HC-Elevated Markers (Protective/Beneficial Bacteria)<br>' +
             f'<sub>{len(hc_markers)} markers more abundant in healthy controls (out of {n_markers} total)</sub>',
        x=0.5,
        xanchor='center',
        font=dict(size=18)
    ),
    xaxis_title='Marker Prevalence (% of samples)',
    yaxis_title='Log₂ Fold Change (PD vs HC) - More negative = More protective',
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

# Add quadrant annotations (only HC side)
annotations = [
    dict(x=0.98, y=0.02, xref='paper', yref='paper',
         text='High prevalence<br><b>Strongly protective</b>',
         showarrow=False, xanchor='right', yanchor='bottom',
         bgcolor='#CCE5FF', bordercolor='#0000FF', borderwidth=2, borderpad=8,
         font=dict(size=12, color='#000080')),
    dict(x=0.02, y=0.02, xref='paper', yref='paper',
         text='Low prevalence<br>HC-elevated',
         showarrow=False, xanchor='left', yanchor='bottom',
         bgcolor='#F0F0FF', bordercolor='#0000FF', borderwidth=1, borderpad=5,
         font=dict(size=11)),
    dict(x=0.02, y=0.98, xref='paper', yref='paper',
         text=f'<b>HC-Elevated Markers: {len(hc_markers)}</b><br>Samples: {n_samples}<br>PD: {np.sum(pd_mask)}, HC: {np.sum(hc_mask)}',
         showarrow=False, xanchor='left', yanchor='top',
         bgcolor='wheat', bordercolor='black', borderwidth=1, borderpad=5,
         font=dict(size=11))
]

fig.update_layout(annotations=annotations)

# Save interactive HTML
output_file = 'smg_marker_hc_elevated_interactive.html'
fig.write_html(output_file)
print(f"✓ Saved: {output_file}")

# Summary statistics for HC-elevated markers
print("\n" + "="*80)
print("SUMMARY STATISTICS - HC-ELEVATED MARKERS")
print("="*80)

print(f"\nTotal HC-elevated markers: {len(hc_markers)} ({len(hc_markers)/n_markers*100:.1f}% of all markers)")

# Count significant HC markers
sig_hc_markers = [m for m in hc_markers if m['pval'] < 0.05]
print(f"\nSignificant HC-elevated markers (p<0.05): {len(sig_hc_markers)} ({len(sig_hc_markers)/len(hc_markers)*100:.1f}%)")

# Top HC-elevated markers
print(f"\nTop 20 HC-elevated markers (most protective, by effect size):")
hc_sorted = sorted(hc_markers, key=lambda x: abs(x['effect_size']), reverse=True)[:20]
for i, m in enumerate(hc_sorted):
    hc_pd_ratio = 1.0 / m['fold_change']
    reduction = (1 - m['fold_change']) * 100
    sig = "***" if m['pval'] < 0.001 else "**" if m['pval'] < 0.01 else "*" if m['pval'] < 0.05 else ""
    print(f"{i+1:2d}. {m['name'][:55]:55s} Prev={m['prevalence']:5.1f}% HC/PD={hc_pd_ratio:.2f}x (-{reduction:.0f}% in PD) ES={m['effect_size']:+.3f} {sig}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print(f"\nOpen {output_file} in a web browser to explore HC-elevated (protective) markers")
