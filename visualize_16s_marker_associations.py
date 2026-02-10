#!/usr/bin/env python3
"""
Visualize marker prevalence and PD association across all 16S markers
Creates scatterplot showing frequency vs disease association
"""

import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt

print("="*80)
print("16S MARKER PREVALENCE AND PD ASSOCIATION ANALYSIS")
print("="*80)

# Load both parts
parts = ['part1', 'part2']
all_abundances = []
marker_names = []
pd_flags = []
sample_ids_part2 = set()

print("\nLoading 16S NO_WEIS files...")

# First pass: get sample IDs from part2 (smaller set)
filename2 = "romano_2025_16s_comprehensive_part2_NO_WEIS.tsv"
print(f"  Reading sample IDs from {filename2}...")
with open(filename2, 'r') as f:
    lines = f.readlines()
for line in lines[1:]:
    fields = line.strip().split('\t')
    if len(fields) > 0:
        sample_ids_part2.add(fields[0])

print(f"  Part2 has {len(sample_ids_part2)} samples")

# Second pass: load data from both parts, filtering part1 to match part2 samples
for part_name in parts:
    filename = f"romano_2025_16s_comprehensive_{part_name}_NO_WEIS.tsv"
    print(f"  Loading {filename}...")

    with open(filename, 'r') as f:
        lines = f.readlines()

    header = lines[0].strip().split('\t')
    markers_in_part = header[3:]  # Skip Sample_ID, Study_2, PD_flag
    marker_names.extend(markers_in_part)

    # Parse data
    part_abundances = []
    for line in lines[1:]:
        fields = line.strip().split('\t')
        if len(fields) < len(header):
            continue

        sample_id = fields[0]

        # For part1, only include samples that are in part2
        if part_name == 'part1' and sample_id not in sample_ids_part2:
            continue

        # Only store PD flags from first part (after filtering)
        if part_name == 'part1':
            pd_flags.append(int(fields[2]))

        # Get marker abundances
        abundances = [float(x) if x else 0.0 for x in fields[3:]]
        part_abundances.append(abundances)

    part_abundances = np.array(part_abundances)
    all_abundances.append(part_abundances)
    print(f"    Loaded {part_abundances.shape[0]} samples × {part_abundances.shape[1]} markers")

# Merge both parts horizontally (stacking markers)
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

    if (i + 1) % 100 == 0:
        print(f"  Processed {i+1}/{n_markers} markers...")

print(f"✓ Calculated statistics for {n_markers} markers")

# Create visualization
print("\n" + "="*80)
print("CREATING VISUALIZATION")
print("="*80)

fig, ax = plt.subplots(figsize=(14, 10))

# Extract data
prevalence = [m['prevalence'] for m in marker_stats]
log2_fc = [m['log2_fc'] for m in marker_stats]
pvals = [m['pval'] for m in marker_stats]

# Color by significance
colors = []
for pval in pvals:
    if pval < 0.001:
        colors.append('#d62728')  # Red - highly significant
    elif pval < 0.01:
        colors.append('#ff7f0e')  # Orange - significant
    elif pval < 0.05:
        colors.append('#bcbd22')  # Yellow - marginally significant
    else:
        colors.append('#7f7f7f')  # Gray - not significant

# Scatter plot
scatter = ax.scatter(prevalence, log2_fc, c=colors, alpha=0.6, s=20, edgecolors='none')

# Add horizontal line at y=0 (no change)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)

# Add vertical line at median prevalence
median_prev = np.median(prevalence)
ax.axvline(x=median_prev, color='black', linestyle='--', linewidth=1, alpha=0.3)

# Labels
ax.set_xlabel('Marker Prevalence (% of samples)', fontsize=13, fontweight='bold')
ax.set_ylabel('Log₂ Fold Change (PD vs HC)', fontsize=13, fontweight='bold')
ax.set_title('16S Marker Associations with Parkinson\'s Disease\n' +
            f'{n_markers} markers across {n_samples} samples (NO WEIS)',
            fontsize=14, fontweight='bold', pad=15)

# Add text annotations
ax.text(0.02, 0.98, f'Markers: {n_markers}\nSamples: {n_samples}\nPD: {np.sum(pd_mask)}, HC: {np.sum(hc_mask)}',
       transform=ax.transAxes, fontsize=10, verticalalignment='top',
       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Add quadrant labels
ax.text(0.98, 0.98, 'High prevalence\nPD-elevated',
       transform=ax.transAxes, fontsize=10, ha='right', va='top',
       bbox=dict(boxstyle='round', facecolor='#ffcccc', alpha=0.5))

ax.text(0.98, 0.02, 'High prevalence\nHC-elevated',
       transform=ax.transAxes, fontsize=10, ha='right', va='bottom',
       bbox=dict(boxstyle='round', facecolor='#ccccff', alpha=0.5))

ax.text(0.02, 0.02, 'Low prevalence\nHC-elevated',
       transform=ax.transAxes, fontsize=10, ha='left', va='bottom',
       bbox=dict(boxstyle='round', facecolor='#e6e6ff', alpha=0.5))

ax.text(0.02, 0.5, 'Low prevalence\nPD-elevated',
       transform=ax.transAxes, fontsize=10, ha='left', va='center',
       bbox=dict(boxstyle='round', facecolor='#ffe6e6', alpha=0.5))

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#d62728', label='p < 0.001 (highly significant)'),
    Patch(facecolor='#ff7f0e', label='p < 0.01 (significant)'),
    Patch(facecolor='#bcbd22', label='p < 0.05 (marginal)'),
    Patch(facecolor='#7f7f7f', label='p ≥ 0.05 (not significant)')
]
ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.08),
         ncol=2, fontsize=10, frameon=True)

ax.grid(alpha=0.3, linestyle=':')

plt.tight_layout()
plt.savefig('16s_marker_prevalence_pd_association.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 16s_marker_prevalence_pd_association.png")

# Summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

# Prevalence stats
print(f"\nPrevalence statistics:")
print(f"  Mean: {np.mean(prevalence):.1f}%")
print(f"  Median: {np.median(prevalence):.1f}%")
print(f"  Range: {np.min(prevalence):.1f}% - {np.max(prevalence):.1f}%")

# Count markers in quadrants
high_prev_threshold = np.median(prevalence)
pd_elevated = [m for m in marker_stats if m['log2_fc'] > 0]
hc_elevated = [m for m in marker_stats if m['log2_fc'] < 0]

print(f"\nPD vs HC association:")
print(f"  PD-elevated markers: {len(pd_elevated)} ({len(pd_elevated)/n_markers*100:.1f}%)")
print(f"  HC-elevated markers: {len(hc_elevated)} ({len(hc_elevated)/n_markers*100:.1f}%)")

# Significant markers
sig_markers = [m for m in marker_stats if m['pval'] < 0.05]
sig_pd = [m for m in sig_markers if m['log2_fc'] > 0]
sig_hc = [m for m in sig_markers if m['log2_fc'] < 0]

print(f"\nSignificant markers (p<0.05):")
print(f"  Total: {len(sig_markers)} ({len(sig_markers)/n_markers*100:.1f}%)")
print(f"  PD-elevated: {len(sig_pd)}")
print(f"  HC-elevated: {len(sig_hc)}")

# Top markers
print(f"\nTop 10 PD-elevated markers (by effect size):")
pd_elevated_sorted = sorted([m for m in marker_stats if m['log2_fc'] > 0],
                           key=lambda x: abs(x['effect_size']), reverse=True)[:10]
for i, m in enumerate(pd_elevated_sorted):
    print(f"{i+1:2d}. {m['name'][:60]:60s} Prev={m['prevalence']:5.1f}% FC={m['fold_change']:.2f}x ES={m['effect_size']:+.3f}")

print(f"\nTop 10 HC-elevated markers (by effect size):")
hc_elevated_sorted = sorted([m for m in marker_stats if m['log2_fc'] < 0],
                           key=lambda x: abs(x['effect_size']), reverse=True)[:10]
for i, m in enumerate(hc_elevated_sorted):
    print(f"{i+1:2d}. {m['name'][:60]:60s} Prev={m['prevalence']:5.1f}% FC={m['fold_change']:.2f}x ES={m['effect_size']:+.3f}")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
