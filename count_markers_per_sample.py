#!/usr/bin/env python3
import pandas as pd
import sys

def count_markers_per_sample(input_file, output_file):
    """Count number of non-zero markers per sample"""
    print(f"Reading {input_file}...")
    df = pd.read_csv(input_file, sep='\t')

    # Get sample info columns
    sample_id = df['Sample_ID']
    study = df['Study_2']
    pd_flag = df['PD_flag']

    # Get marker columns (all columns after the first 3)
    marker_columns = df.columns[3:]
    marker_data = df[marker_columns]

    # Count non-zero markers per sample
    marker_counts = (marker_data > 0).sum(axis=1)

    # Create output dataframe
    result = pd.DataFrame({
        'Sample_ID': sample_id,
        'Study': study,
        'PD_flag': pd_flag,
        'Marker_Count': marker_counts
    })

    print(f"Writing results to {output_file}...")
    result.to_csv(output_file, sep='\t', index=False)

    # Print summary statistics
    print(f"\nSummary Statistics:")
    print(f"Total samples: {len(result)}")
    print(f"Mean markers per sample: {marker_counts.mean():.2f}")
    print(f"Median markers per sample: {marker_counts.median():.2f}")
    print(f"Min markers: {marker_counts.min()}")
    print(f"Max markers: {marker_counts.max()}")
    print(f"\nMarkers per study:")
    print(result.groupby('Study')['Marker_Count'].agg(['count', 'mean', 'min', 'max']))

if __name__ == "__main__":
    # Process both NO_WEIS files
    print("=" * 60)
    print("Processing Part 1 NO_WEIS")
    print("=" * 60)
    count_markers_per_sample(
        '/Users/raleigh/Desktop/FIG/Romano_part8/romano_2025_16s_comprehensive_part1_NO_WEIS.tsv',
        '/Users/raleigh/Desktop/FIG/Romano_part8/marker_counts_per_sample_part1_NO_WEIS.tsv'
    )

    print("\n" + "=" * 60)
    print("Processing Part 2 NO_WEIS")
    print("=" * 60)
    count_markers_per_sample(
        '/Users/raleigh/Desktop/FIG/Romano_part8/romano_2025_16s_comprehensive_part2_NO_WEIS.tsv',
        '/Users/raleigh/Desktop/FIG/Romano_part8/marker_counts_per_sample_part2_NO_WEIS.tsv'
    )

    print("\nDone!")
