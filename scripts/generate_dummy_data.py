"""
Generate dummy MPRA dataset for pipeline testing.
Format mimics real MPRA data structure.
"""

import pandas as pd
import numpy as np
from pathlib import Path

def generate_dummy_mpra_data(
    n_samples: int = 1000,
    seq_length: int = 200,
    active_ratio: float = 0.3,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate dummy MPRA dataset.

    Args:
        n_samples: Number of sequences to generate
        seq_length: Length of each DNA sequence
        active_ratio: Proportion of active enhancers
        random_seed: Random seed for reproducibility

    Returns:
        DataFrame with columns: sequence, label, activity
    """
    np.random.seed(random_seed)

    bases = ['A', 'C', 'G', 'T']

    # Generate random sequences
    sequences = [
        ''.join(np.random.choice(bases, seq_length))
        for _ in range(n_samples)
    ]

    # Generate labels (imbalanced: ~30% active)
    labels = np.random.binomial(1, active_ratio, n_samples)

    # Generate activity scores
    # Active sequences have higher activity
    activity = np.where(
        labels == 1,
        np.random.exponential(2.0, n_samples),  # Active: higher activity
        np.random.exponential(0.3, n_samples)   # Inactive: lower activity
    )

    # Create DataFrame
    df = pd.DataFrame({
        'sequence': sequences,
        'label': labels,
        'activity': activity
    })

    return df


if __name__ == "__main__":
    # Generate dummy data
    output_path = Path("data/raw/mpra.csv")

    print("Generating dummy MPRA dataset...")
    df = generate_dummy_mpra_data(n_samples=5000, seq_length=200)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} samples to {output_path}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts())
    print(f"\nActivity statistics:")
    print(df['activity'].describe())
