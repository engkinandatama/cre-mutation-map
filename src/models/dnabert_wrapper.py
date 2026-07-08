"""
DNABERT-2 wrapper for regulatory variant effect prediction.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

class DNABERTVariantPredictor(nn.Module):
    """
    Wrapper around DNABERT-2 for binary classification of DNA sequences.
    """

    def __init__(
        self,
        model_name: str = "Zhihan1996/DNABERT-2-117M",
        num_labels: int = 1,
        dropout: float = 0.1
    ):
        super(DNABERTVariantPredictor, self).__init__()

        # Load pre-trained DNABERT-2
        self.config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        self.dnabert = AutoModel.from_pretrained(model_name, trust_remote_code=True)

        # Classification head
        # DNABERT-2 output is typically [batch_size, seq_len, hidden_size]
        # We use the [CLS] token (first token) for classification
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        """
        Forward pass.

        Args:
            input_ids: Token IDs of the sequence
            attention_mask: Attention mask for the tokenizer
        Returns:
            Logits for classification
        """
        # Get hidden states from DNABERT-2
        outputs = self.dnabert(input_ids=input_ids, attention_mask=attention_mask)

        # Use the first token's hidden state ([CLS])
        # shape: [batch_size, hidden_size]
        last_hidden_state = outputs.last_hidden_state[:, 0, :]

        # Classification
        x = self.dropout(last_hidden_state)
        logits = self.classifier(x)

        return logits
