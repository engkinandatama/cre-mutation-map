"""Tests for baseline model."""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models.baseline import KmerBaseline


class TestKmerBaseline:
    """Tests for KmerBaseline class."""

    @pytest.fixture
    def sample_sequences(self):
        """Sample sequences for testing."""
        return [
            "ATGCATGCATGC",
            "GCTAGCTAGCTA",
            "AAAAAAAAGGGG",
            "CCCCCCCCTTTT"
        ]

    @pytest.fixture
    def sample_labels(self):
        """Sample labels for testing."""
        return np.array([1, 1, 0, 0])

    def test_kmer_generation(self):
        """Test all k-mers are generated."""
        model = KmerBaseline(k=2)
        assert len(model.kmers) == 16  # 4^2

    def test_feature_extraction(self, sample_sequences):
        """Test k-mer feature extraction."""
        model = KmerBaseline(k=3)
        features = model.extract_features(sample_sequences)
        assert features.shape[0] == len(sample_sequences)
        assert features.shape[1] == 64  # 4^3
        assert np.allclose(features.sum(axis=1), 1.0, atol=0.01)  # Normalized

    def test_fit_and_predict(self, sample_sequences, sample_labels):
        """Test training and prediction."""
        model = KmerBaseline(k=3)
        model.fit(sample_sequences, sample_labels)
        predictions = model.predict(sample_sequences)
        assert len(predictions) == len(sample_sequences)
        assert all(p in [0, 1] for p in predictions)

    def test_predict_proba(self, sample_sequences, sample_labels):
        """Test probability prediction."""
        model = KmerBaseline(k=3)
        model.fit(sample_sequences, sample_labels)
        probs = model.predict_proba(sample_sequences)
        assert len(probs) == len(sample_sequences)
        assert all(0 <= p <= 1 for p in probs)

    def test_evaluate(self, sample_sequences, sample_labels):
        """Test evaluation metrics."""
        model = KmerBaseline(k=3)
        model.fit(sample_sequences, sample_labels)
        metrics = model.evaluate(sample_sequences, sample_labels)

        assert 'recall' in metrics
        assert 'precision' in metrics
        assert 'f1' in metrics
        assert 'roc_auc' in metrics
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1'] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
