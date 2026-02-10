#!/usr/bin/env python3
"""
Count markers per sample from split SMG comprehensive dataset (top performers)
Reads all 5 parts, merges them, counts non-zero markers per sample.
"""

import numpy as np

print("="*80)
print("COUNTING MARKERS PER SAMPLE - SMG TOP PERFORMERS")
print("="*80)

# Load all 5 parts
parts = ['part1', 'part2', 'part3', 'part4', 'part5']
all_abundances = []
samples = []
studies = []
pd_flags = []

print("\nLoading all 5 split files...")

for part_name in parts:
    filename = f"romano_2025_smg_comprehensive_{part_name}_top_performers.tsv"
    print(f"\nLoading {filename}...")

    with open(filename, 'r') as f:
        lines = f.readlines()

    header = lines[0].strip().split('\t')
    markers_in_part = header[3:]  # Skip Sample_ID, Study, PD_flag

    print(f"  {len(markers_in_part)} markers in this part")

    # Parse data
    part_abundances = []
    for line in lines[1:]:
        fields = line.strip().split('\t')
        if len(fields) < len(header):
            continue

        # Only store metadata from first part
        if part_name == 'part1':
            samples.append(fields[0])
            studies.append(fields[1])
            pd_flags.append(int(fields[2]))

        # Get marker abundances
        abundances = [float(x) if x else 0.0 for x in fields[3:]]
        part_abundances.append(abundances)

    part_abundances = np.array(part_abundances)
    all_abundances.append(part_abundances)

    print(f"  Loaded {len(part_abundances)} samples")

# Merge all parts horizontally (concatenate markers)
print("\nMerging all parts...")
abundance_merged = np.concatenate(all_abundances, axis=1)

n_samples = abundance_merged.shape[0]
total_markers = abundance_merged.shape[1]

print(f"Merged: {n_samples} samples × {total_markers} markers")

# Count markers per sample
print("\nCounting markers (non-zero abundances) per sample...")
marker_counts = np.sum(abundance_merged > 0, axis=1)

print(f"Marker counts calculated for {len(marker_counts)} samples")
print(f"  Min markers: {np.min(marker_counts)}")
print(f"  Max markers: {np.max(marker_counts)}")
print(f"  Mean markers: {np.mean(marker_counts):.1f}")
print(f"  Median markers: {np.median(marker_counts):.1f}")

# Calculate by group
pd_mask = np.array(pd_flags) == 1
hc_mask = np.array(pd_flags) == 0

pd_counts = marker_counts[pd_mask]
hc_counts = marker_counts[hc_mask]

print(f"\nPD samples (n={len(pd_counts)}):")
print(f"  Mean markers: {np.mean(pd_counts):.1f}")
print(f"  Median markers: {np.median(pd_counts):.1f}")

print(f"\nHC samples (n={len(hc_counts)}):")
print(f"  Mean markers: {np.mean(hc_counts):.1f}")
print(f"  Median markers: {np.median(hc_counts):.1f}")

# Calculate by study
print("\n" + "="*80)
print("MARKER COUNTS BY STUDY")
print("="*80)

unique_studies = sorted(set(studies))
for study in unique_studies:
    study_mask = np.array([s == study for s in studies])
    study_pd_mask = study_mask & pd_mask
    study_hc_mask = study_mask & hc_mask

    study_counts = marker_counts[study_mask]
    study_pd_counts = marker_counts[study_pd_mask]
    study_hc_counts = marker_counts[study_hc_mask]

    print(f"\n{study}:")
    print(f"  Total samples: {len(study_counts)}")
    print(f"  Mean markers: {np.mean(study_counts):.1f}")
    print(f"  PD mean: {np.mean(study_pd_counts):.1f} (n={len(study_pd_counts)})")
    print(f"  HC mean: {np.mean(study_hc_counts):.1f} (n={len(study_hc_counts)})")

# Save to TSV
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

output_file = 'marker_counts_per_sample_smg_top_performers.tsv'
with open(output_file, 'w') as f:
    # Header
    f.write("Sample_ID\tStudy\tPD_flag\tMarker_Count\n")

    # Data
    for i in range(len(samples)):
        f.write(f"{samples[i]}\t{studies[i]}\t{pd_flags[i]}\t{marker_counts[i]}\n")

print(f"✓ Saved: {output_file}")

print("\n" + "="*80)
print("MARKER COUNTING COMPLETE")
print("="*80)
print(f"\nOutput: {output_file}")
print(f"  {len(samples)} samples")
print(f"  Each sample counted against {total_markers} total markers")
print(f"  Mean markers per sample: {np.mean(marker_counts):.1f}")
