"""
Poetry generation module using fine-tuned GPT-2.
"""

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import Optional


class PoetryGenerator:
    """Generator class for creating new Urdu poetry."""
    
    def __init__(self, model_path: str = "./models/urdu_poetry_gpt2"):
        """
        Initialize the generator.
        
        Args:
            model_path: Path to the fine-tuned model
        """
        self.model_path = model_path
        print(f"Loading model from {model_path}...")
        
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_path)
        self.model = GPT2LMHeadModel.from_pretrained(model_path)
        self.model.eval()  # Set to evaluation mode
        
        # Move to GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        print(f"Model loaded on {self.device}")
    
    def generate(
        self,
        prompt: Optional[str] = None,
        max_length: int = 200,
        num_return_sequences: int = 1,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.2,
        do_sample: bool = True
    ) -> list:
        """
        Generate poetry.
        
        Args:
            prompt: Starting prompt (optional)
            max_length: Maximum length of generated text
            num_return_sequences: Number of sequences to generate
            temperature: Sampling temperature (higher = more creative)
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            repetition_penalty: Penalty for repetition
            do_sample: Whether to use sampling
            
        Returns:
            List of generated poetry strings
        """
        if prompt is None:
            # Use a common Urdu poetry starter
            prompt = "گلوں میں رنگ بھرے"
        
        # Tokenize the prompt
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_length=max_length,
                num_return_sequences=num_return_sequences,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # Decode the generated text
        generated_poems = []
        for output in outputs:
            generated_text = self.tokenizer.decode(output, skip_special_tokens=True)
            # Remove the prompt from the beginning if it was included
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()
            generated_poems.append(generated_text)
        
        return generated_poems
    
    def generate_multiple_poems(
        self,
        num_poems: int = 5,
        prompts: Optional[list] = None,
        **kwargs
    ) -> list:
        """
        Generate multiple poems.
        
        Args:
            num_poems: Number of poems to generate
            prompts: Optional list of prompts (if None, uses default)
            **kwargs: Additional arguments for generate()
            
        Returns:
            List of generated poems
        """
        all_poems = []
        
        if prompts is None:
            prompts = [None] * num_poems
        
        for prompt in prompts[:num_poems]:
            poems = self.generate(prompt=prompt, num_return_sequences=1, **kwargs)
            all_poems.extend(poems)
        
        return all_poems

