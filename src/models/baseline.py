"""
Baseline model for regulatory variant effect prediction.
Uses k-mer frequency features and Logistic Regression.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from typing import Tuple, List
from itertools import product

class KmerBaseline:
    """
    Baseline model using k-mer frequency as features.
    Example: For k=3, 'ATGC' -> 'ATG':1, 'TGC':1
    """

    def __init__(self, k: int = 6, max_iter: int = 1000, random_state: int = 42):
        self.k = k
        self.model = LogisticRegression(max_iter=max_iter, random_state=random_state)
        self.kmers = self._generate_all_kmers()

    def _generate_all_kmers(self) -> List[str]:
        """Generate all possible k-mers for the given k."""
        bases = ['A', 'C', 'G', 'T']
        return [''.join(p) for p in product(bases, repeat=self.k)]

    def extract_features(self, sequences: List[str]) -> np.ndarray:
        """
        Convert DNA sequences to k-mer frequency vectors.

        Args:
            sequences: List of DNA sequences
        Returns:
            Array of shape (n_samples, 4^k)
        """
        features = []
        for seq in sequences:
            counts = {kmer: 0 for kmer in self.kmers}
            # Slide window of size k
            for i in range(len(seq) - self.k + 1):
                kmer = seq[i:i+self.k].upper()
                if kmer in counts:
                    counts[kmer] += 1

            # Normalize by sequence length
            total_kmers = len(seq) - self.k + 1
            if total_kmers > 0:
                freqs = [counts[kmer] / total_kmers for kmer in self.kmers]
            else:
                freqs = [0.0] * len(self.kmers)

            features.append(freqs)

        return np.array(features)

    def fit(self, X: List[str], y: np.ndarray):
        """Train the logistic regression model."""
        X_features = self.extract_features(X)
        self.model.fit(X_features, y)

    def predict(self, X: List[str]) -> np.ndarray:
        """Predict binary labels."""
        X_features = self.extract_features(X)
        return self.model.predict(X_features)

    def predict_proba(self, X: List[str]) -> np.ndarray:
        """Predict probabilities for the positive class."""
        X_features = self.extract_features(X)
        return self.model.predict_proba(X_features)[:, 1]

    def evaluate(self, X: List[str], y_true: np.ndarray) -> dict:
        """Evaluate model performance."""
        y_pred = self.predict(X)
        y_prob = self.predict_proba(X)

        return {
            'recall': recall_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_prob)
        }


if __name__ == "__main__":
    # Simple test
    sequences = ["ATGCATGCATGC", "GCATGCATGCAT", "AAAAAAAAAAAA", "TTTTTTTTTTTT"]
    labels = np.array([1, 1, 0, 0])

    baseline = KmerBaseline(k=3)
    baseline.fit(sequences, labels)

    test_seqs = ["ATGCATGCATGC", "TTTTTTTTTTTT"]
    print(f"Predictions: {baseline.predict(test_seqs)}")
    print(f"Probabilities: {baseline.predict_proba(test_seqs)}")
