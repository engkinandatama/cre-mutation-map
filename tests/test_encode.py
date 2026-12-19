"""Tests for ENCODE data preparation script."""

import pytest
import pandas as pd
from pathlib import Path
from pyfaidx import Fasta
from scripts.prepare_encode import extract_sequences_from_peaks

@pytest.fixture
def dummy_files(tmp_path):
    """Create dummy BED and FASTA files."""
    # Dummy FASTA
    fasta_path = tmp_path / "test.fa"
    with open(fasta_path, "w") as f:
        f.write(">chr1\nATGC" * 100 + "\n")

    # Create index for pyfaidx
    Fasta(str(fasta_path))

    # Dummy BED
    bed_path = tmp_path / "test.bed"
    with open(bed_path, "w") as f:
        f.write("chr1\t10\t210\tpeak1\t100\t.\t0.5\t-1\t-1\t0\n")
        f.write("chr1\t50\t250\tpeak2\t50\t.\t0.2\t-1\t-1\t0\n")

    return bed_path, fasta_path

def test_extract_sequences(dummy_files):
    """Test sequence extraction from peaks."""
    bed_file, fasta_file = dummy_files
    output_file = bed_file.parent / "test_active.csv"

    extract_sequences_from_peaks(
        str(bed_file),
        str(fasta_file),
        str(output_file),
        seq_length=200
    )

    assert output_file.exists()
    df = pd.read_csv(output_file)
    assert len(df) == 2
    assert 'sequence' in df.columns
    assert len(df['sequence'][0]) == 200
