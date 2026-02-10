#!/usr/bin/env python3
"""
Format SMG mOTUs data and split into 5 parts - TOP PERFORMERS ONLY
Filters to only include samples from top-performing SMG studies
Each output will have Sample_ID, Study, PD_flag, plus markers for that range
"""

import numpy as np

print("="*80)
print("SMG DATA FORMATTING - TOP PERFORMERS - SPLIT INTO 5 PARTS")
print("="*80)

# Define top-performing studies
TOP_PERFORMERS = ['Qian_2020', 'Wallen_2022', 'Mao_2021', 'Jo_2022', 'Boktor_1_2023', 'Boktor_2_2023']
print(f"\nTop-performing studies: {', '.join(TOP_PERFORMERS)}")

# Load metadata
print("\n1. Loading metadata...")
metadata_path = "../Romano_original_data/Metadata/metadata.smg.txt"

with open(metadata_path, 'r') as f:
    lines = f.readlines()

metadata = {}
for line in lines[1:]:
    fields = line.strip().split('\t')
    if len(fields) < 5:
        continue

    # Format: row_number, SampleID, Age, Sex, PD, Study
    sample_id = fields[1]  # SampleID is in second column
    pd_status = fields[4]  # PD status is in 5th column
    study = fields[5]      # Study is in 6th column

    # Only include top-performing studies
    if study not in TOP_PERFORMERS:
        continue

    if pd_status == 'PD':
        pd_flag = 1
    elif pd_status == 'HC':
        pd_flag = 0
    else:
        continue  # Skip unknown status

    metadata[sample_id] = {
        'PD_flag': pd_flag,
        'Study': study
    }

print(f"Loaded metadata with {len(metadata)} samples from top-performing studies")
n_pd = sum(1 for v in metadata.values() if v['PD_flag'] == 1)
n_hc = sum(1 for v in metadata.values() if v['PD_flag'] == 0)
print(f"PD cases: {n_pd}")
print(f"Controls: {n_hc}")

# Print breakdown by study
print("\nSamples by study:")
study_counts = {}
for sample_info in metadata.values():
    study = sample_info['Study']
    if study not in study_counts:
        study_counts[study] = {'PD': 0, 'HC': 0}
    if sample_info['PD_flag'] == 1:
        study_counts[study]['PD'] += 1
    else:
        study_counts[study]['HC'] += 1

for study in TOP_PERFORMERS:
    if study in study_counts:
        pd_count = study_counts[study]['PD']
        hc_count = study_counts[study]['HC']
        print(f"  {study:20s}: {pd_count:3d} PD, {hc_count:3d} HC")

# Load SMG taxonomy data
print("\n2. Loading SMG taxonomy data...")
taxonomy_path = "../Romano_original_data/SMG-2/Taxonomy/mOTUs.txt"

with open(taxonomy_path, 'r') as f:
    lines = f.readlines()

# Parse header (sample IDs)
sample_ids = lines[0].strip().split('\t')
print(f"Samples in data: {len(sample_ids)}")

# Parse marker rows
markers = []
marker_data = []

for line in lines[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(sample_ids):
        continue

    marker_name = fields[0]
    abundances = [float(x) if x else 0.0 for x in fields[1:]]

    markers.append(marker_name)
    marker_data.append(abundances)

print(f"Markers (rows): {len(markers)}")

# Convert to numpy array
marker_data = np.array(marker_data)  # Shape: (markers, samples)
print(f"Data shape: {marker_data.shape}")

# Find common samples between data and metadata (filtered to top performers)
common_samples = []
common_sample_indices = []

for i, sample_id in enumerate(sample_ids):
    if sample_id in metadata:
        common_samples.append(sample_id)
        common_sample_indices.append(i)

print(f"\n3. Found {len(common_samples)} common samples from top-performing studies")

# Subset data to common samples
marker_data_subset = marker_data[:, common_sample_indices]  # Shape: (markers, common_samples)

# Clean marker names
print("\n4. Cleaning marker names...")
cleaned_markers = []
for marker in markers:
    cleaned = marker.replace(' ', '_').replace('[', '').replace(']', '').replace('/', '_').replace(',', '_')
    cleaned_markers.append(cleaned)

# Define splits (999 columns = 3 metadata + 996 markers)
total_markers = len(cleaned_markers)
print(f"\nTotal markers: {total_markers}")

splits = [
    (0, 995, "part1"),      # 996 markers
    (996, 1991, "part2"),   # 996 markers
    (1992, 2987, "part3"),  # 996 markers
    (2988, 3983, "part4"),  # 996 markers
    (3984, total_markers-1, "part5")  # Remaining markers
]

# Create each split
print("\n5. Creating split files (top performers only)...")

for start_idx, end_idx, part_name in splits:
    # Adjust end_idx if it exceeds total
    actual_end = min(end_idx + 1, total_markers)

    print(f"\n{part_name}: markers {start_idx+1} to {min(end_idx+1, total_markers)}")

    output_file = f"romano_2025_smg_comprehensive_{part_name}_top_performers.tsv"

    with open(output_file, 'w') as f:
        # Write header
        header_cols = ['Sample_ID', 'Study', 'PD_flag']
        marker_cols = cleaned_markers[start_idx:actual_end]
        header_cols.extend(marker_cols)
        f.write('\t'.join(header_cols) + '\n')

        # Write data rows (one per sample)
        for i, sample_id in enumerate(common_samples):
            row_data = [
                f"Sample_{i+1}",
                metadata[sample_id]['Study'],
                str(metadata[sample_id]['PD_flag'])
            ]

            # Add marker values for this sample
            for marker_idx in range(start_idx, actual_end):
                value = marker_data_subset[marker_idx, i]
                row_data.append(str(value))

            f.write('\t'.join(row_data) + '\n')

    n_markers = actual_end - start_idx
    n_cols = 3 + n_markers
    print(f"  Shape: {len(common_samples)} samples × {n_cols} columns")
    print(f"  Columns: 3 metadata + {n_markers} markers")
    print(f"  ✓ Saved: {output_file}")

print("\n" + "="*80)
print("SMG DATA FORMATTING COMPLETE (TOP PERFORMERS)")
print("="*80)
print("\nCreated 5 files:")
for start_idx, end_idx, part_name in splits:
    actual_end = min(end_idx + 1, total_markers)
    n_markers = actual_end - start_idx
    print(f"  romano_2025_smg_comprehensive_{part_name}_top_performers.tsv ({n_markers} markers)")
