"""
Main entry point for the PoetryGen project.
Trains GPT-2 on Urdu poetry corpus and generates new poetry.
"""

import argparse
import os
from src.data_loader import load_corpus_files, prepare_training_text
from src.trainer import PoetryTrainer
from src.generator import PoetryGenerator


def train_model(
    corpus_dir: str = ".",
    model_output_dir: str = "./models/urdu_poetry_gpt2",
    num_epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 5e-5
):
    """Train the model on the corpus."""
    print("=" * 60)
    print("URDU POETRY GENERATOR - TRAINING")
    print("=" * 60)
    
    # Load corpus
    print("\n[1/3] Loading corpus files...")
    combined_text = load_corpus_files(corpus_dir)
    print(f"Loaded {len(combined_text)} characters of poetry")
    
    # Prepare training data
    print("\n[2/3] Preparing training data...")
    training_chunks = prepare_training_text(combined_text, max_length=512)
    print(f"Prepared {len(training_chunks)} training chunks")
    
    # Train model
    print("\n[3/3] Training model...")
    trainer = PoetryTrainer(
        model_name="gpt2",
        output_dir=model_output_dir,
        max_length=512
    )
    
    trainer.train(
        texts=training_chunks,
        num_epochs=num_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate
    )
    
    print(f"\n✓ Model trained and saved to {model_output_dir}")
    return model_output_dir


def generate_poetry(
    model_path: str = "./models/urdu_poetry_gpt2",
    num_poems: int = 5,
    prompt: str = None,
    max_length: int = 200,
    temperature: float = 0.8
):
    """Generate poetry using the trained model."""
    print("=" * 60)
    print("URDU POETRY GENERATOR - GENERATION")
    print("=" * 60)
    
    if not os.path.exists(model_path):
        print(f"\n✗ Model not found at {model_path}")
        print("Please train the model first using: python main.py --train")
        return
    
    # Load generator
    generator = PoetryGenerator(model_path=model_path)
    
    # Generate poetry
    print(f"\nGenerating {num_poems} poem(s)...")
    if prompt:
        print(f"Using prompt: {prompt}")
    
    poems = generator.generate_multiple_poems(
        num_poems=num_poems,
        prompts=[prompt] * num_poems if prompt else None,
        max_length=max_length,
        temperature=temperature,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.2
    )
    
    # Display results
    print("\n" + "=" * 60)
    print("GENERATED POETRY")
    print("=" * 60)
    for i, poem in enumerate(poems, 1):
        print(f"\n--- Poem {i} ---")
        print(poem)
        print()


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Urdu Poetry Generator using GPT-2"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the model on corpus files"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate poetry using trained model"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./models/urdu_poetry_gpt2",
        help="Path to model directory"
    )
    parser.add_argument(
        "--num-poems",
        type=int,
        default=5,
        help="Number of poems to generate"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Starting prompt for generation"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=200,
        help="Maximum length of generated text"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (0.1-2.0)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-5,
        help="Learning rate"
    )
    
    args = parser.parse_args()
    
    if args.train:
        train_model(
            model_output_dir=args.model_path,
            num_epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate
        )
    
    if args.generate:
        generate_poetry(
            model_path=args.model_path,
            num_poems=args.num_poems,
            prompt=args.prompt,
            max_length=args.max_length,
            temperature=args.temperature
        )
    
    if not args.train and not args.generate:
        # Default: show help and suggest training
        parser.print_help()
        print("\n" + "=" * 60)
        print("QUICK START:")
        print("=" * 60)
        print("1. Train the model:")
        print("   python main.py --train")
        print("\n2. Generate poetry:")
        print("   python main.py --generate")
        print("\n3. Generate with custom prompt:")
        print("   python main.py --generate --prompt 'گلوں میں رنگ بھرے'")


if __name__ == "__main__":
    main()
