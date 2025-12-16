# PoetryGen: AI-Powered Urdu Poetry Generation

> *"Reviving the voices of classical poets through the power of Generative AI"*

## 🌟 Overview

**PoetryGen** is an advanced poetry generation system that leverages state-of-the-art Large Language Models (LLMs) to create original Urdu poetry in the style of legendary poets. By fine-tuning GPT-2 on the works of **Faiz Ahmed Faiz**, **Mirza Ghalib**, and **Allama Iqbal**, this project demonstrates how modern AI can preserve, extend, and reimagine classical literary traditions.

## 🚀 The Power of Generative AI

Generative AI represents a paradigm shift in computational creativity. Unlike traditional rule-based systems, modern LLMs learn complex linguistic patterns, stylistic nuances, and semantic relationships directly from data. This project showcases how transformer-based architectures can:

- **Capture Stylistic Essence**: Learn the unique voice, meter, and thematic patterns of each poet
- **Generate Contextually Coherent Verse**: Produce poetry that maintains semantic consistency and emotional resonance
- **Preserve Cultural Heritage**: Digitally immortalize classical poetry while enabling new creative expressions
- **Bridge Past and Future**: Combine the wisdom of classical poets with the innovation of modern AI

## 🧠 Technical Architecture

### Model Selection: GPT-2

We employ **GPT-2** (Generative Pre-trained Transformer 2) as our base model for several compelling reasons:

- **Autoregressive Generation**: GPT-2's decoder-only architecture is ideal for sequential text generation, making it perfect for poetry where each line builds upon previous context
- **Multilingual Capabilities**: Despite being primarily English-trained, GPT-2's tokenizer and embedding space can effectively handle Urdu script through fine-tuning
- **Parameter Efficiency**: With 124M parameters, GPT-2 provides a balance between model capacity and computational feasibility
- **Transfer Learning**: Pre-trained on diverse text, GPT-2 brings rich linguistic knowledge that transfers to Urdu poetry through domain adaptation

### Fine-Tuning Process

The fine-tuning pipeline transforms the general-purpose GPT-2 into a specialized Urdu poetry generator:

1. **Corpus Aggregation**: Combining works from three master poets creates a rich, diverse training dataset
2. **Tokenization & Encoding**: Urdu text is tokenized and encoded into the model's vocabulary space
3. **Domain Adaptation**: Through supervised fine-tuning, the model learns:
   - Urdu poetic meter (Behr) and rhyme schemes
   - Classical vocabulary and metaphors
   - Emotional and thematic patterns
   - Stylistic variations across poets

### Generation Mechanism

Poetry generation employs advanced sampling strategies:

- **Temperature Sampling**: Controls creativity vs. coherence (default: 0.8)
- **Top-k Sampling**: Limits vocabulary to most probable tokens (k=50)
- **Nucleus (Top-p) Sampling**: Dynamic vocabulary selection (p=0.95)
- **Repetition Penalty**: Prevents repetitive patterns (penalty=1.2)

## 📊 Project Structure

```
PoetryGen/
├── main.py                 # CLI interface for training and generation
├── requirements.txt        # Python dependencies
├── faiz.txt               # Corpus: Faiz Ahmed Faiz
├── ghalib.txt             # Corpus: Mirza Ghalib
├── iqbal.txt              # Corpus: Allama Iqbal
├── models/                # Fine-tuned model directory
│   └── urdu_poetry_gpt2/
└── src/
    ├── data_loader.py     # Corpus loading and preprocessing
    ├── trainer.py         # Fine-tuning logic
    └── generator.py       # Poetry generation engine
```

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.8+
- 8GB+ RAM (16GB recommended)
- GPU optional but recommended for faster training

### Setup

```bash
# Clone or navigate to the project directory
cd PoetryGen

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🎯 Usage

### Training the Model

Fine-tune GPT-2 on the Urdu poetry corpus:

```bash
python main.py --train --epochs 3 --batch-size 4 --learning-rate 5e-5
```

**Training Parameters:**
- `--epochs`: Number of training epochs (default: 3)
- `--batch-size`: Training batch size (default: 4, adjust based on GPU memory)
- `--learning-rate`: Learning rate for fine-tuning (default: 5e-5)

### Generating Poetry

Generate new poetry using the fine-tuned model:

```bash
# Generate 5 poems with default settings
python main.py --generate

# Generate with custom prompt
python main.py --generate --prompt "گلوں میں رنگ بھرے" --num-poems 3

# Advanced generation with custom parameters
python main.py --generate \
    --temperature 0.9 \
    --max-length 300 \
    --num-poems 10
```

**Generation Parameters:**
- `--num-poems`: Number of poems to generate (default: 5)
- `--prompt`: Starting text for generation (optional)
- `--temperature`: Sampling temperature, 0.1-2.0 (default: 0.8)
  - Lower (0.1-0.5): More conservative, coherent
  - Higher (0.8-1.5): More creative, diverse
- `--max-length`: Maximum length of generated text (default: 200)

## 🔬 Technical Deep Dive

### Why LLMs for Poetry?

Large Language Models excel at poetry generation because they:

1. **Learn Hierarchical Patterns**: From character-level to semantic-level structures
2. **Capture Context**: Maintain thematic coherence across multiple lines
3. **Emulate Style**: Internalize stylistic signatures through exposure to diverse examples
4. **Generate Novelty**: Create original compositions, not mere recombinations

### Fine-Tuning vs. Training from Scratch

Fine-tuning leverages:
- **Pre-trained Knowledge**: GPT-2's understanding of language structure
- **Efficiency**: Requires significantly less data and compute
- **Transfer Learning**: Linguistic patterns transfer across languages and domains

### Challenges & Solutions

**Challenge**: Urdu script and poetic meter
- **Solution**: Fine-tuning adapts the model's embedding space to Urdu patterns

**Challenge**: Maintaining classical style
- **Solution**: Curated corpus ensures model learns authentic poetic traditions

**Challenge**: Avoiding repetition
- **Solution**: Repetition penalty and diverse sampling strategies

## 🎨 Reviving Classical Poets with AI

This project represents a novel approach to **digital humanities** and **cultural preservation**:

### Preserving Heritage
- Digitally immortalizes the works of master poets
- Creates a living, evolving extension of classical traditions
- Enables new generations to interact with classical poetry through AI

### Creative Extension
- Generates new poetry in the style of classical masters
- Explores "what if" scenarios: How would Ghalib write about modern themes?
- Bridges classical and contemporary poetic expression

### Educational Value
- Demonstrates the stylistic differences between poets
- Provides interactive learning through AI-generated examples
- Showcases the evolution of Urdu poetry

## 📈 Future Enhancements

- **Multi-Poet Style Transfer**: Generate poetry in a specific poet's style on demand
- **Thematic Control**: Guide generation toward specific themes or emotions
- **Meter-Aware Generation**: Explicitly enforce classical poetic meters
- **Interactive Web Interface**: Real-time poetry generation with user prompts
- **Larger Models**: Experiment with GPT-3.5/4 or specialized multilingual models

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional corpus data
- Model architecture experiments
- Generation quality improvements
- User interface development

## 📝 License

This project is for educational and research purposes. Please respect copyright for the original poetry corpus.

## 🙏 Acknowledgments

- **Faiz Ahmed Faiz**: Revolutionary poet and intellectual
- **Mirza Ghalib**: Master of classical Urdu poetry
- **Allama Iqbal**: Philosopher-poet and national poet of Pakistan
- **Hugging Face**: For the transformers library and model infrastructure
- **OpenAI**: For the GPT-2 architecture

## 📚 References

- Radford, A., et al. (2019). "Language Models are Unsupervised Multitask Learners"
- Vaswani, A., et al. (2017). "Attention Is All You Need"
- Hugging Face Transformers Documentation

---

**Built with ❤️ using Generative AI**

*"The best way to predict the future of poetry is to create it."*

