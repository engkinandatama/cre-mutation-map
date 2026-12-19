"""Tests for data preprocessing and dataset classes."""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data.preprocess import MPRADataProcessor, get_label_distribution


class TestMPRADataProcessor:
    """Tests for MPRADataProcessor class."""

    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample data for testing."""
        # Create enough samples for meaningful split (at least 20)
        sequences = ['ATGC' * 50, 'GCTA' * 50, 'AAAA' * 50, 'TTTT' * 50,
                     'CGCG' * 50, 'TATA' * 50, 'GCGC' * 50, 'ATAT' * 50,
                     'AGAG' * 50, 'CTCT' * 50] * 2
        labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 2
        activity = [5.0, 0.1, 3.2, 0.5, 4.1, 0.2, 3.8, 0.3, 4.5, 0.4] * 2

        df = pd.DataFrame({
            'sequence': sequences,
            'label': labels,
            'activity': activity
        })
        data_path = tmp_path / "test_data.csv"
        df.to_csv(data_path, index=False)
        return str(data_path)

    def test_load_raw_data(self, sample_data):
        """Test loading raw data."""
        processor = MPRADataProcessor(sample_data, subset=10)
        df = processor.load_raw_data()
        assert len(df) == 10
        assert 'sequence' in df.columns

    def test_clean_data(self, sample_data):
        """Test data cleaning."""
        processor = MPRADataProcessor(sample_data)
        df = processor.load_raw_data()
        cleaned = processor.clean_data(df)
        assert len(cleaned) == 20
        assert cleaned['sequence'].str.isupper().all()

    def test_split_data(self, sample_data):
        """Test data splitting."""
        processor = MPRADataProcessor(sample_data)
        df = processor.load_raw_data()
        df = processor.clean_data(df)
        train, val, test = processor.split_data(df)
        assert len(train) + len(val) + len(test) == len(df)

    def test_subset_parameter(self, sample_data):
        """Test subset selection."""
        processor = MPRADataProcessor(sample_data, subset=5)
        df = processor.load_raw_data()
        assert len(df) == 5

    def test_process_full_pipeline(self, sample_data, tmp_path):
        """Test full processing pipeline."""
        processor = MPRADataProcessor(sample_data, subset=15)
        output_dir = tmp_path / "processed"
        train, val, test = processor.process(str(output_dir))

        assert (output_dir / "train.csv").exists()
        assert (output_dir / "val.csv").exists()
        assert (output_dir / "test.csv").exists()


class TestLabelDistribution:
    """Tests for label distribution function."""

    def test_label_distribution(self):
        """Test label distribution calculation."""
        df = pd.DataFrame({'label': [1, 1, 0, 0, 0]})
        dist = get_label_distribution(df)
        assert dist[1] == pytest.approx(0.4)
        assert dist[0] == pytest.approx(0.6)

    def test_missing_label_column(self):
        """Test with missing label column."""
        df = pd.DataFrame({'other': [1, 2, 3]})
        dist = get_label_distribution(df)
        assert dist == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
