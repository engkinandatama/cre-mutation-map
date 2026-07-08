"""
Test Nucleotide Transformer fine-tuning with LoRA.
"""

import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.model_selection import train_test_split

class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length=512):
        self.sequences = sequences
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.sequences[idx],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

def test_training():
    print("=" * 60)
    print("Nucleotide Transformer LoRA Test Run")
    print("=" * 60)

    # 1. Check CUDA
    print(f"\nCUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # 2. Load data (small subset)
    print("\nLoading data...")
    df = pd.read_csv("data/raw/encode_k562.csv")
    df = df.head(100)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")

    # 3. Load tokenizer
    print("\nLoading Nucleotide Transformer tokenizer...")
    model_name = "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 4. Create datasets
    train_dataset = SimpleDataset(
        train_df['sequence'].tolist(),
        train_df['label'].tolist(),
        tokenizer,
        max_length=200  # Match our sequence length
    )
    test_dataset = SimpleDataset(
        test_df['sequence'].tolist(),
        test_df['label'].tolist(),
        tokenizer,
        max_length=200
    )

    # 5. Load model for sequence classification
    print("\nLoading Nucleotide Transformer...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,  # Binary classification
        trust_remote_code=True
    )

    print(f"Base model loaded. Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # 6. Apply LoRA
    print("\nApplying LoRA...")
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["query", "value"],  # Standard attention modules
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.SEQ_CLS
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    print(f"After LoRA. Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # 7. Training arguments
    training_args = TrainingArguments(
        output_dir="./results/test_nt",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=3e-4,
        logging_steps=5,
        save_strategy="no",
        fp16=True,
        report_to="none"
    )

    # 8. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )

    # 9. Train
    print("\nStarting training...")
    print("This will take ~5-10 minutes...")
    trainer.train()

    print("\n" + "=" * 60)
    print("Test run completed successfully!")
    print(f"Peak VRAM usage: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("=" * 60)

if __name__ == "__main__":
    test_training()
