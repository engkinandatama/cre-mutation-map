"""
Simple test script for DNABERT-2 fine-tuning with QLoRA.
Tests with very small subset to verify GPU memory and setup.
"""

import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModel,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
from sklearn.model_selection import train_test_split
import torch.nn as nn

# Simple wrapper for classification
class DNABERTClassifier(nn.Module):
    def __init__(self, dnabert_model, hidden_size=768):
        super().__init__()
        self.dnabert = dnabert_model
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.dnabert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(logits.squeeze(), labels.float())

        return {"loss": loss, "logits": logits}

# Simple Dataset
class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, sequences, labels, tokenizer, max_length=200):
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
    print("=" * 50)
    print("DNABERT-2 QLoRA Test Run")
    print("=" * 50)

    # 1. Check CUDA
    print(f"\nCUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # 2. Load data (very small subset)
    print("\nLoading data...")
    df = pd.read_csv("data/raw/encode_k562.csv")
    df = df.head(100)  # Only 100 samples for test

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")

    # 3. Load tokenizer
    print("\nLoading tokenizer...")
    model_name = "Zhihan1996/DNABERT-2-117M"
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # 4. Create datasets
    train_dataset = SimpleDataset(
        train_df['sequence'].tolist(),
        train_df['label'].tolist(),
        tokenizer
    )
    test_dataset = SimpleDataset(
        test_df['sequence'].tolist(),
        test_df['label'].tolist(),
        tokenizer
    )

    # 5. Load model with 4-bit quantization
    print("\nLoading DNABERT-2 with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    # Load configuration first to fix pad_token_id
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    config.pad_token_id = tokenizer.pad_token_id

    base_model = AutoModel.from_pretrained(
        model_name,
        config=config,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )

    print(f"Base model loaded. Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # 6. Prepare for k-bit training
    base_model = prepare_model_for_kbit_training(base_model)

    # 7. Wrap with classifier
    model = DNABERTClassifier(base_model)

    # 8. Apply LoRA
    print("\nApplying LoRA...")
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["query", "value"],
        lora_dropout=0.1,
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION
    )

    model.dnabert = get_peft_model(model.dnabert, peft_config)
    model.dnabert.print_trainable_parameters()

    # 9. Training arguments (very light)
    training_args = TrainingArguments(
        output_dir="./results/test_run",
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=3e-4,
        logging_steps=5,
        save_strategy="no",
        fp16=True,
        report_to="none"
    )

    # 10. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )

    # 11. Train
    print("\nStarting training...")
    print("This will take ~5-10 minutes...")
    trainer.train()

    print("\n" + "=" * 50)
    print("Test run completed successfully!")
    print(f"Peak VRAM usage: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("=" * 50)

if __name__ == "__main__":
    test_training()
