"""
Trainer for fine-tuning DNABERT-2 with QLoRA.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    prepare_model_for_kbit_training
)
from transformers import BitsAndBytesConfig
from src.data.dataset import MPRADataset, create_dataloaders
from src.models.dnabert_wrapper import DNABERTVariantPredictor
from src.utils.config import load_config

def train():
    # 1. Load Config
    cfg = load_config()

    print(f"Starting training with config: {cfg.training.batch_size} batch size")

    # 2. Load Data
    # For now, use dummy data generated earlier
    df = pd.read_csv("data/raw/mpra.csv")

    # Apply subset for local testing if configured
    if cfg.dataset.subset > 0:
        df = df.head(cfg.dataset.subset)

    # Split data (simplified for example, use preprocess.py in production)
    from sklearn.model_selection import train_test_split
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # 3. Tokenizer & Dataset
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name, trust_remote_code=True)

    train_dataset = MPRADataset(train_df, cfg.model.name, cfg.model.max_length)
    test_dataset = MPRADataset(test_df, cfg.model.name, cfg.model.max_length)

    # 4. Model Setup with QLoRA
    # Quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    # Initialize model with quantization
    model = DNABERTVariantPredictor(model_name=cfg.model.name)

    # We need to apply quantization to the inner dnabert model
    # In a real scenario, we'd use AutoModel.from_pretrained with quantization_config
    # For this wrapper, we'll wrap the dnabert part:
    model.dnabert = AutoModel.from_pretrained(
        cfg.model.name,
        quantization_config=bnb_config,
        trust_remote_code=True,
        device_map="auto"
    )

    # Prepare for k-bit training
    model.dnabert = prepare_model_for_kbit_training(model.dnabert)

    # LoRA Config
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS, # Sequence Classification
        r=cfg.qlora.r,
        lora_alpha=cfg.qlora.lora_alpha,
        lora_dropout=cfg.qlora.lora_dropout,
        target_modules=["query", "value"] # Specific to DNABERT/BERT
    )

    # Apply PEFT
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir="./results/checkpoints",
        num_train_epochs=cfg.training.epochs,
        per_device_train_batch_size=cfg.training.batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        weight_decay=0.01,
        logging_dir="./results/logs",
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=True, # Mix precision for speed
        report_to="none" # Set to "mlflow" later
    )

    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer)
    )

    # Start Training
    print("Beginning training...")
    trainer.train()

    # Save final model
    trainer.save_model("./results/final_model")
    print("Model saved to ./results/final_model")

if __name__ == "__main__":
    train()
