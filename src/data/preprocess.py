"""
Data preprocessing utilities for CRE Mutation Map project.
Handles MPRA dataset loading, cleaning, and splitting.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split


class MPRADataProcessor:
    """Process MPRA dataset with support for subset selection."""

    def __init__(
        self,
        data_path: str,
        subset: int = 0,
        train_split: float = 0.7,
        val_split: float = 0.15,
        test_split: float = 0.15,
        random_seed: int = 42
    ):
        """
        Initialize data processor.

        Args:
            data_path: Path to raw MPRA data file
            subset: Number of samples to use (0 = use all)
            train_split: Proportion for training set
            val_split: Proportion for validation set
            test_split: Proportion for test set
            random_seed: Random seed for reproducibility
        """
        self.data_path = Path(data_path)
        self.subset = subset
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        self.random_seed = random_seed

        # Validate splits sum to 1.0
        total = train_split + val_split + test_split
        if not np.isclose(total, 1.0):
            raise ValueError(f"Splits must sum to 1.0, got {total}")

    def load_raw_data(self) -> pd.DataFrame:
        """Load raw MPRA data from file."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        # Adjust based on actual MPRA file format
        # This is a placeholder - update when we have the real data
        df = pd.read_csv(self.data_path)

        # Apply subset if specified
        if self.subset > 0:
            df = df.head(self.subset)
            print(f"Using subset of {len(df)} samples")
        else:
            print(f"Using full dataset: {len(df)} samples")

        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and validate MPRA data.

        Expected columns (adjust based on actual data):
        - sequence: DNA sequence
        - activity: Regulatory activity score
        - label: Binary label (active/inactive)
        """
        # Remove missing values
        df = df.dropna()

        # Validate sequence format (only ACGT)
        valid_bases = set('ACGT')
        df = df[df['sequence'].apply(
            lambda seq: set(seq.upper()).issubset(valid_bases)
        )]

        # Convert sequences to uppercase
        df['sequence'] = df['sequence'].str.upper()

        print(f"After cleaning: {len(df)} samples")
        return df

    def split_data(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        Uses stratified split to maintain label distribution when possible.
        """
        # Check if stratification is possible
        stratify_col = None
        if 'label' in df.columns:
            # Need at least 2 samples per class for stratification
            label_counts = df['label'].value_counts()
            if label_counts.min() >= 2 and len(df) >= 6:
                stratify_col = df['label']

        # First split: train vs (val + test)
        train_df, temp_df = train_test_split(
            df,
            test_size=(self.val_split + self.test_split),
            random_state=self.random_seed,
            stratify=stratify_col
        )

        # Check stratification for second split
        stratify_col_2 = None
        if 'label' in temp_df.columns:
            label_counts = temp_df['label'].value_counts()
            if label_counts.min() >= 2 and len(temp_df) >= 4:
                stratify_col_2 = temp_df['label']

        # Second split: val vs test
        val_ratio = self.val_split / (self.val_split + self.test_split)
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_ratio),
            random_state=self.random_seed,
            stratify=stratify_col_2
        )

        print(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        return train_df, val_df, test_df

    def process(
        self,
        output_dir: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run full preprocessing pipeline.

        Returns:
            train_df, val_df, test_df
        """
        print("Loading raw data...")
        df = self.load_raw_data()

        print("Cleaning data...")
        df = self.clean_data(df)

        print("Splitting data...")
        train_df, val_df, test_df = self.split_data(df)

        # Save processed data if output dir specified
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            train_df.to_csv(output_path / 'train.csv', index=False)
            val_df.to_csv(output_path / 'val.csv', index=False)
            test_df.to_csv(output_path / 'test.csv', index=False)
            print(f"Saved processed data to {output_path}")

        return train_df, val_df, test_df


def get_label_distribution(df: pd.DataFrame) -> dict:
    """Get distribution of labels in dataset."""
    if 'label' not in df.columns:
        return {}

    dist = df['label'].value_counts(normalize=True).to_dict()
    return dist


if __name__ == "__main__":
    # Example usage
    processor = MPRADataProcessor(
        data_path="data/raw/mpra.csv",
        subset=1000,  # Use small subset for testing
        random_seed=42
    )

    train_df, val_df, test_df = processor.process(
        output_dir="data/processed"
    )

    print("\nLabel distribution:")
    print("Train:", get_label_distribution(train_df))
    print("Val:", get_label_distribution(val_df))
    print("Test:", get_label_distribution(test_df))
