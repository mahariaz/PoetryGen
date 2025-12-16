"""
Training module for fine-tuning GPT-2 on Urdu poetry.
"""

import os
import torch
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from typing import List


class PoetryTrainer:
    """Trainer class for fine-tuning GPT-2 on Urdu poetry."""
    
    def __init__(
        self,
        model_name: str = "gpt2",
        output_dir: str = "./models/urdu_poetry_gpt2",
        max_length: int = 512
    ):
        """
        Initialize the trainer.
        
        Args:
            model_name: Hugging Face model name (default: gpt2)
            output_dir: Directory to save the fine-tuned model
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.output_dir = output_dir
        self.max_length = max_length
        
        print(f"Loading model: {model_name}")
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Resize model embeddings if needed
        self.model.resize_token_embeddings(len(self.tokenizer))
        
        # Set model to training mode
        self.model.train()
    
    def prepare_dataset(self, texts: List[str]) -> Dataset:
        """
        Prepare dataset from text chunks.
        
        Args:
            texts: List of text chunks
            
        Returns:
            Hugging Face Dataset
        """
        def tokenize_function(examples):
            # Tokenize the texts
            tokenized = self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
            return {
                "input_ids": tokenized["input_ids"].squeeze(),
                "attention_mask": tokenized["attention_mask"].squeeze()
            }
        
        # Create dataset
        dataset = Dataset.from_dict({"text": texts})
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"]
        )
        
        return tokenized_dataset
    
    def train(
        self,
        texts: List[str],
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 5e-5,
        save_steps: int = 500,
        logging_steps: int = 100
    ):
        """
        Train the model on the provided texts.
        
        Args:
            texts: List of training text chunks
            num_epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            save_steps: Steps between model saves
            logging_steps: Steps between logging
        """
        print(f"Preparing dataset from {len(texts)} text chunks...")
        dataset = self.prepare_dataset(texts)
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False  # GPT-2 is autoregressive, not masked LM
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            overwrite_output_dir=True,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            save_steps=save_steps,
            logging_steps=logging_steps,
            save_total_limit=3,
            prediction_loss_only=True,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            warmup_steps=100,
            fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=dataset,
        )
        
        print("Starting training...")
        trainer.train()
        
        # Save the final model
        print(f"Saving model to {self.output_dir}...")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        
        print("Training completed!")
        return self.output_dir

