"""
PyTorch Dataset class for MPRA sequences.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
from typing import Optional
from transformers import AutoTokenizer


class MPRADataset(Dataset):
    """PyTorch Dataset for MPRA sequences."""

    def __init__(
        self,
        data: pd.DataFrame,
        tokenizer_name: str = "Zhihan1996/DNABERT-2-117M",
        max_length: int = 512,
        label_column: str = "label"
    ):
        """
        Initialize dataset.

        Args:
            data: DataFrame with 'sequence' and label columns
            tokenizer_name: Hugging Face model name for tokenizer
            max_length: Maximum sequence length
            label_column: Name of the label column
        """
        self.data = data.reset_index(drop=True)
        self.max_length = max_length
        self.label_column = label_column

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            trust_remote_code=True
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        """
        Get a single item.

        Returns:
            dict with keys: input_ids, attention_mask, labels
        """
        row = self.data.iloc[idx]
        sequence = row['sequence']

        # Tokenize sequence
        encoding = self.tokenizer(
            sequence,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Get label
        label = torch.tensor(row[self.label_column], dtype=torch.long)

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': label
        }


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 2,
    tokenizer_name: str = "Zhihan1996/DNABERT-2-117M",
    max_length: int = 512,
    num_workers: int = 0
):
    """
    Create DataLoaders for train, val, and test sets.

    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader

    train_dataset = MPRADataset(train_df, tokenizer_name, max_length)
    val_dataset = MPRADataset(val_df, tokenizer_name, max_length)
    test_dataset = MPRADataset(test_df, tokenizer_name, max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Example usage
    import pandas as pd

    # Create dummy data
    dummy_df = pd.DataFrame({
        'sequence': ['ACGTACGT' * 10, 'TGCATGCA' * 10, 'GGCCGGCC' * 10],
        'label': [1, 0, 1]
    })

    dataset = MPRADataset(dummy_df)
    print(f"Dataset size: {len(dataset)}")
    print(f"Sample item keys: {dataset[0].keys()}")
