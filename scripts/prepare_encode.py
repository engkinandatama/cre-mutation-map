"""
Download and prepare ENCODE DNase-seq data for regulatory variant prediction.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from pyfaidx import Fasta
import gzip
import urllib.request
from tqdm import tqdm


def download_file(url: str, output_path: str):
    """Download file with progress bar."""
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, output_path)
    print(f"Saved to {output_path}")


def download_encode_peaks(cell_line: str = "K562", output_dir: str = "data/raw"):
    """
    Download DNase-seq peaks from ENCODE for a given cell line.

    Args:
        cell_line: Cell line (K562, GM12878, etc.)
        output_dir: Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ENCODE file IDs for DNase-seq peaks
    # These are publicly accessible narrowPeak files
    encode_files = {
        "K562": "ENCFF396BZQ",  # Example accession
        "GM12878": "ENCFF503GCK"  # Example accession
    }

    if cell_line not in encode_files:
        raise ValueError(f"Cell line {cell_line} not supported. Choose from: {list(encode_files.keys())}")

    file_id = encode_files[cell_line]
    url = f"https://www.encodeproject.org/files/{file_id}/@@download/{file_id}.bed.gz"

    output_file = output_dir / f"{cell_line}_peaks.bed.gz"

    try:
        download_file(url, str(output_file))
        return output_file
    except Exception as e:
        print(f"Error downloading: {e}")
        print("\nAlternative: Download manually from ENCODE portal:")
        print(f"1. Go to https://www.encodeproject.org/")
        print(f"2. Search: 'DNase-seq {cell_line} peaks'")
        print(f"3. Download BED narrowPeak file")
        print(f"4. Save to {output_file}")
        return None


def extract_sequences_from_peaks(
    bed_file: str,
    fasta_file: str,
    output_file: str,
    seq_length: int = 200,
    max_samples: int = 50000
):
    """
    Extract DNA sequences from genomic coordinates in BED file.

    Args:
        bed_file: Path to BED file (can be gzipped)
        fasta_file: Path to reference genome FASTA
        output_file: Output CSV file
        seq_length: Length of sequences to extract
        max_samples: Maximum number of sequences (for memory efficiency)
    """
    print(f"Loading BED file: {bed_file}")

    # Load BED file (narrowPeak format has 10 columns)
    if str(bed_file).endswith('.gz'):
        df = pd.read_csv(bed_file, sep='\t', compression='gzip',
                         names=['chrom', 'start', 'end', 'name', 'score',
                                'strand', 'signalValue', 'pValue', 'qValue', 'peak'],
                         usecols=[0, 1, 2, 6])  # chrom, start, end, signalValue
    else:
        df = pd.read_csv(bed_file, sep='\t',
                         names=['chrom', 'start', 'end', 'name', 'score',
                                'strand', 'signalValue', 'pValue', 'qValue', 'peak'],
                         usecols=[0, 1, 2, 6])

    print(f"Loaded {len(df)} peaks")

    # Sort by signal value and take top peaks
    df = df.sort_values('signalValue', ascending=False).head(max_samples)

    print(f"Loading reference genome: {fasta_file}")
    genome = Fasta(fasta_file)

    sequences = []
    signals = []

    print("Extracting sequences...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        # Center the sequence at the peak
        center = (row['start'] + row['end']) // 2
        start = max(0, center - (seq_length // 2))
        end = start + seq_length

        # Extract sequence
        try:
            chrom = row['chrom']
            if chrom not in genome.keys():
                continue

            seq = str(genome[chrom][start:end]).upper()

            # Filter out sequences with N's or wrong length
            if len(seq) == seq_length and 'N' not in seq:
                sequences.append(seq)
                signals.append(row['signalValue'])

        except (KeyError, ValueError) as e:
            continue

    # Create DataFrame with label=1 (active)
    df_out = pd.DataFrame({
        'sequence': sequences,
        'label': 1,
        'activity': signals  # Signal value as activity score
    })

    df_out.to_csv(output_file, index=False)
    print(f"Saved {len(df_out)} active sequences to {output_file}")

    return df_out


def generate_negative_samples(
    fasta_file: str,
    n_samples: int,
    seq_length: int = 200,
    chromosomes: list = None
):
    """
    Generate random genomic sequences as negative samples.

    Args:
        fasta_file: Path to reference genome FASTA
        n_samples: Number of negative samples to generate
        seq_length: Length of sequences
        chromosomes: List of chromosomes to sample from
    """
    print(f"Loading reference genome: {fasta_file}")
    genome = Fasta(fasta_file)

    if chromosomes is None:
        # Use main chromosomes only
        chromosomes = [f'chr{i}' for i in range(1, 23)] + ['chrX', 'chrY']

    sequences = []

    print(f"Generating {n_samples} random sequences...")
    for _ in tqdm(range(n_samples * 2)):  # Generate extra in case some fail
        if len(sequences) >= n_samples:
            break

        # Random chromosome
        chrom = np.random.choice(chromosomes)
        if chrom not in genome.keys():
            continue

        # Random position
        chrom_len = len(genome[chrom])
        start = np.random.randint(0, chrom_len - seq_length)
        end = start + seq_length

        try:
            seq = str(genome[chrom][start:end]).upper()

            # Filter out sequences with N's
            if len(seq) == seq_length and 'N' not in seq:
                sequences.append(seq)
        except (KeyError, ValueError):
            continue

    df_out = pd.DataFrame({
        'sequence': sequences[:n_samples],
        'label': 0,
        'activity': 0.0  # No activity for random regions
    })

    return df_out


def prepare_encode_dataset(
    cell_line: str = "K562",
    seq_length: int = 200,
    n_active: int = 30000,
    n_inactive: int = 30000,
    output_file: str = "data/raw/encode_data.csv"
):
    """
    Full pipeline: download peaks, extract sequences, generate negatives.

    Args:
        cell_line: ENCODE cell line
        seq_length: Sequence length
        n_active: Number of active (peak) sequences
        n_inactive: Number of inactive (random) sequences
        output_file: Final output CSV
    """
    # 1. Download peaks (if needed)
    bed_file = Path(f"data/raw/{cell_line}_peaks.bed.gz")
    if not bed_file.exists():
        print(f"Downloading {cell_line} DNase-seq peaks...")
        downloaded = download_encode_peaks(cell_line)
        if downloaded is None:
            print("Download failed. Please download manually.")
            return

    # 2. Extract active sequences
    fasta_file = "data/raw/hg38.fa"
    if not Path(fasta_file).exists():
        print(f"Error: {fasta_file} not found!")
        print("Please download hg38 reference genome first.")
        return

    active_file = "data/raw/encode_active.csv"
    df_active = extract_sequences_from_peaks(
        bed_file, fasta_file, active_file,
        seq_length=seq_length, max_samples=n_active
    )

    # 3. Generate negative samples
    print("\nGenerating negative (random) samples...")
    df_inactive = generate_negative_samples(
        fasta_file, n_samples=n_inactive, seq_length=seq_length
    )

    inactive_file = "data/raw/encode_inactive.csv"
    df_inactive.to_csv(inactive_file, index=False)
    print(f"Saved {len(df_inactive)} inactive sequences to {inactive_file}")

    # 4. Combine
    df_combined = pd.concat([df_active, df_inactive], ignore_index=True)
    df_combined = df_combined.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

    df_combined.to_csv(output_file, index=False)
    print(f"\nFinal dataset: {len(df_combined)} sequences")
    print(f"Active: {(df_combined['label'] == 1).sum()}")
    print(f"Inactive: {(df_combined['label'] == 0).sum()}")
    print(f"Saved to {output_file}")


if __name__ == "__main__":
    # Run full pipeline
    prepare_encode_dataset(
        cell_line="K562",
        n_active=30000,
        n_inactive=30000,
        output_file="data/raw/encode_k562.csv"
    )
