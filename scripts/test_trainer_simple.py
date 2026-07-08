"""
Simplified DNABERT-2 fine-tuning with LoRA (without quantization).
"""

import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModel,
    Trainer,
    TrainingArguments
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.model_selection import train_test_split
import torch.nn as nn

class DNABERTClassifier(nn.Module):
    def __init__(self, dnabert_model, hidden_size=768):
        super().__init__()
        self.dnabert = dnabert_model
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.dnabert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            loss = loss_fct(logits.squeeze(), labels.float())

        return {"loss": loss, "logits": logits}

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
    # Disable torch compile to avoid meta device issues with DNABERT-2 custom code
    torch._dynamo.config.suppress_errors = True
    torch.set_default_dtype(torch.float32)

    print("=" * 50)
    print("DNABERT-2 LoRA Test Run (No Quantization)")
    print("=" * 50)

    # 1. Check CUDA
    print(f"\nCUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # 2. Load data (very small subset)
    print("\nLoading data...")
    df = pd.read_csv("data/raw/encode_k562.csv")
    df = df.head(100)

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

    # 5. Load model (NO quantization)
    print("\nLoading DNABERT-2...")

    # Load config and fix pad_token_id issue
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)

    # Set pad_token_id explicitly (DNABERT-2 custom code requires this)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token or '[PAD]'
    config.pad_token_id = tokenizer.pad_token_id

    base_model = AutoModel.from_pretrained(
        model_name,
        config=config,
        trust_remote_code=True
    ).to("cuda")

    print(f"Base model loaded. Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # 6. Wrap with classifier
    model = DNABERTClassifier(base_model)
    model = model.to("cuda")

    # 7. Apply LoRA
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

    print(f"After LoRA. Memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # 8. Training arguments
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

    # 9. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset
    )

    # 10. Train
    print("\nStarting training...")
    print("This will take ~5-10 minutes...")
    trainer.train()

    print("\n" + "=" * 50)
    print("Test run completed successfully!")
    print(f"Peak VRAM usage: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print("=" * 50)

if __name__ == "__main__":
    test_training()
