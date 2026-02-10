#!/usr/bin/env python3
"""
Comprehensive Taxonomy Enrichment Tool
Uses ETE toolkit to find complete taxonomic hierarchy for all bacterial markers
in 16S and SMG datasets from the Romano Parkinson's disease microbiome study.

Processes:
1. 16S data: Genus-level markers (g__GenusName format)
2. SMG data: Species/strain-level markers (mOTU format with species names)

Outputs separate taxonomy mapping files for 16S and SMG datasets.
"""

import csv
import re
from ete3 import NCBITaxa
from collections import defaultdict

# Initialize NCBI taxonomy database
print("Initializing NCBI taxonomy database...")
ncbi = NCBITaxa()
# Update database if needed (uncomment if first run or want latest data)
# ncbi.update_taxonomy_database()

def clean_marker_name(marker, data_type="16s"):
    """
    Extract clean bacterial name from marker string

    Args:
        marker: Raw marker name from dataset
        data_type: "16s" or "smg"

    Returns:
        tuple: (original_name, clean_name, search_name)
    """
    original = marker.strip()

    if data_type == "16s":
        # 16S format: g__GenusName or similar
        # Remove prefix like g__, f__, etc.
        if original.startswith('g__'):
            clean = original[3:]  # Remove g__ prefix
            search = clean
        else:
            # Handle unusual formats
            clean = re.sub(r'^[a-z]__', '', original)
            search = clean

    else:  # SMG
        # SMG format: "Genus species [ref_mOTU_v3_XXXXX]" or "Genus sp."
        # Extract genus and species if available
        # Remove mOTU reference brackets
        clean = re.sub(r'\s*\[.*?\]\s*', '', original)
        clean = clean.strip()
        search = clean

        # For "Genus sp." format, try just genus
        if clean.endswith(' sp.'):
            search = clean.replace(' sp.', '').strip()

    return original, clean, search


def search_ncbi_taxonomy(search_name, original_name=""):
    """
    Search NCBI taxonomy database and return complete lineage

    Args:
        search_name: Name to search in NCBI
        original_name: Original marker name for reference

    Returns:
        dict: Complete taxonomy information or error status
    """
    result = {
        'Original_Name': original_name,
        'Clean_Name': search_name,
        'NCBI_TaxID': '',
        'Kingdom': 'Unknown',
        'Phylum': 'Unknown',
        'Class': 'Unknown',
        'Order': 'Unknown',
        'Family': 'Unknown',
        'Genus': 'Unknown',
        'Species': 'Unknown',
        'Full_Lineage': 'Unknown',
        'Status': 'Not found in NCBI'
    }

    try:
        # Search for taxon ID
        name_dict = ncbi.get_name_translator([search_name])

        if not name_dict:
            # Try alternative search strategies
            # 1. Try genus only if it's a species name
            if ' ' in search_name:
                genus_only = search_name.split()[0]
                name_dict = ncbi.get_name_translator([genus_only])
                if name_dict:
                    search_name = genus_only

            # 2. Try removing subspecies/strain info
            if not name_dict and '/' in search_name:
                base_name = search_name.split('/')[0].strip()
                name_dict = ncbi.get_name_translator([base_name])
                if name_dict:
                    search_name = base_name

        if not name_dict:
            return result

        taxid = name_dict[search_name][0]
        result['NCBI_TaxID'] = taxid
        result['Status'] = 'Found'

        # Get complete lineage
        lineage = ncbi.get_lineage(taxid)
        lineage_names = ncbi.get_taxid_translator(lineage)

        # Get ranks for each taxid in lineage
        ranks = ncbi.get_rank(lineage)

        # Build lineage string and extract key ranks
        lineage_parts = []
        for tid in lineage:
            rank = ranks.get(tid, 'no rank')
            name = lineage_names.get(tid, 'Unknown')

            # Store by rank
            if rank == 'kingdom' or rank == 'superkingdom':
                result['Kingdom'] = name
                lineage_parts.append(f"K__{name}")
            elif rank == 'phylum':
                result['Phylum'] = name
                lineage_parts.append(f"P__{name}")
            elif rank == 'class':
                result['Class'] = name
                lineage_parts.append(f"C__{name}")
            elif rank == 'order':
                result['Order'] = name
                lineage_parts.append(f"O__{name}")
            elif rank == 'family':
                result['Family'] = name
                lineage_parts.append(f"F__{name}")
            elif rank == 'genus':
                result['Genus'] = name
                lineage_parts.append(f"G__{name}")
            elif rank == 'species':
                result['Species'] = name
                lineage_parts.append(f"S__{name}")

        result['Full_Lineage'] = ';'.join(lineage_parts)

    except Exception as e:
        result['Status'] = f'Error: {str(e)}'

    return result


def process_16s_data(input_file, output_file):
    """
    Process 16S data file and create comprehensive taxonomy mapping

    Args:
        input_file: Path to 16S taxonomy file (Taxonomy_16S.txt)
        output_file: Path to output CSV file
    """
    print(f"\n=== Processing 16S Data ===")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")

    # Read markers from first column
    markers = []
    with open(input_file, 'r') as f:
        for line in f:
            marker = line.split('\t')[0].strip()
            if marker and not marker.startswith('#'):
                markers.append(marker)

    # Remove header/sample IDs (they don't start with g__)
    markers = [m for m in markers[1:] if m.startswith('g__') or re.match(r'^[a-z]__', m)]

    print(f"Found {len(markers)} unique markers")

    # Process each marker
    results = []
    processed = set()  # Track processed to avoid duplicates

    for i, marker in enumerate(markers, 1):
        if marker in processed:
            continue
        processed.add(marker)

        if i % 10 == 0:
            print(f"  Processing marker {i}/{len(markers)}: {marker[:50]}...")

        original, clean, search = clean_marker_name(marker, "16s")
        taxonomy_info = search_ncbi_taxonomy(search, original)
        results.append(taxonomy_info)

    # Write results
    write_taxonomy_csv(results, output_file)

    # Print summary
    found = sum(1 for r in results if r['Status'] == 'Found')
    print(f"\nResults: {found}/{len(results)} markers successfully matched ({found/len(results)*100:.1f}%)")


def process_smg_data(input_file, output_file):
    """
    Process SMG mOTU data file and create comprehensive taxonomy mapping

    Args:
        input_file: Path to SMG mOTU file (mOTUs.txt)
        output_file: Path to output CSV file
    """
    print(f"\n=== Processing SMG Data ===")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")

    # Read markers from first column
    markers = []
    with open(input_file, 'r') as f:
        for line in f:
            marker = line.split('\t')[0].strip()
            if marker and not marker.startswith('#'):
                markers.append(marker)

    # Remove header (CO.01 or similar)
    markers = markers[1:]

    print(f"Found {len(markers)} unique markers")

    # Process each marker
    results = []
    processed = set()

    for i, marker in enumerate(markers, 1):
        if marker in processed:
            continue
        processed.add(marker)

        if i % 20 == 0:
            print(f"  Processing marker {i}/{len(markers)}: {marker[:60]}...")

        original, clean, search = clean_marker_name(marker, "smg")
        taxonomy_info = search_ncbi_taxonomy(search, original)
        results.append(taxonomy_info)

    # Write results
    write_taxonomy_csv(results, output_file)

    # Print summary
    found = sum(1 for r in results if r['Status'] == 'Found')
    print(f"\nResults: {found}/{len(results)} markers successfully matched ({found/len(results)*100:.1f}%)")


def write_taxonomy_csv(results, output_file):
    """Write taxonomy results to CSV file"""
    fieldnames = ['Original_Name', 'Clean_Name', 'NCBI_TaxID',
                  'Kingdom', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species',
                  'Full_Lineage', 'Status']

    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Taxonomy mapping saved to: {output_file}")


def main():
    """Main execution function"""
    print("=" * 70)
    print("COMPREHENSIVE TAXONOMY ENRICHMENT")
    print("Romano Parkinson's Disease Microbiome Study")
    print("=" * 70)

    # Define input and output paths
    base_dir = "/Users/raleigh/Desktop/FIG/Romano"
    output_dir = "/Users/raleigh/Desktop/FIG/Romano_part8"

    # Process 16S data
    try:
        process_16s_data(
            input_file=f"{base_dir}/16S-2/Taxonomy_16S.txt",
            output_file=f"{output_dir}/16s_comprehensive_taxonomy_mapping.csv"
        )
    except Exception as e:
        print(f"Error processing 16S data: {e}")

    # Process SMG data
    try:
        process_smg_data(
            input_file=f"{base_dir}/SMG-2/Taxonomy/mOTUs.txt",
            output_file=f"{output_dir}/smg_comprehensive_taxonomy_mapping.csv"
        )
    except Exception as e:
        print(f"Error processing SMG data: {e}")

    print("\n" + "=" * 70)
    print("TAXONOMY ENRICHMENT COMPLETE!")
    print("=" * 70)
    print("\nOutput files:")
    print(f"  - {output_dir}/16s_comprehensive_taxonomy_mapping.csv")
    print(f"  - {output_dir}/smg_comprehensive_taxonomy_mapping.csv")
    print("\nEach file contains:")
    print("  - Original marker names from datasets")
    print("  - Complete taxonomic hierarchy (Kingdom -> Species)")
    print("  - NCBI Taxonomy IDs")
    print("  - Full lineage paths")
    print("  - Match status for each marker")


if __name__ == "__main__":
    main()
