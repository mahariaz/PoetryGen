"""
Data loading and preprocessing module for Urdu poetry corpus.
"""

import os
from typing import List


def load_corpus_files(corpus_dir: str = ".") -> str:
    """
    Load all corpus files and combine them into a single text.
    
    Args:
        corpus_dir: Directory containing corpus files
        
    Returns:
        Combined text from all corpus files
    """
    corpus_files = ["faiz.txt", "ghalib.txt", "iqbal.txt"]
    combined_text = []
    
    for filename in corpus_files:
        filepath = os.path.join(corpus_dir, filename)
        if os.path.exists(filepath):
            print(f"Loading {filename}...")
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read().strip()
                combined_text.append(content)
                combined_text.append("\n\n")  # Separate different poets
        else:
            print(f"Warning: {filename} not found at {filepath}")
    
    return "\n".join(combined_text)


def prepare_training_text(text: str, max_length: int = 512) -> List[str]:
    """
    Prepare text for training by splitting into chunks.
    
    Args:
        text: Combined corpus text
        max_length: Maximum length of each chunk
        
    Returns:
        List of text chunks
    """
    # Split by double newlines (poem boundaries)
    poems = text.split("\n\n")
    
    # Combine poems into chunks of appropriate length
    chunks = []
    current_chunk = []
    current_length = 0
    
    for poem in poems:
        poem = poem.strip()
        if not poem:
            continue
            
        poem_length = len(poem.split())
        
        if current_length + poem_length > max_length and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = [poem]
            current_length = poem_length
        else:
            current_chunk.append(poem)
            current_length += poem_length
    
    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
    
    return chunks

