# WhisperPrompt Documentation

## Overview

Welcome to the comprehensive documentation for **WhisperPrompt**, an advanced automatic speech recognition (ASR) system that enhances OpenAI's Whisper with LLM-generated contextual prompts for improved domain-specific performance.

This project implements the research paper "Improving ASR with LLM Description" (INTERSPEECH 2024), providing a complete framework for training, evaluating, and deploying prompt-enhanced Whisper models.

## 📚 Documentation Structure

### Core Documentation

| Document | Description | Audience |
|----------|-------------|----------|
| [**API Reference**](API_REFERENCE.md) | Complete API documentation for all classes and functions | Developers, Researchers |
| [**Usage Guide**](USAGE_GUIDE.md) | Practical examples and step-by-step tutorials | All Users |
| [**Model Architecture**](MODEL_ARCHITECTURE.md) | Detailed technical architecture and design decisions | Researchers, Advanced Users |
| [**Training Guide**](TRAINING_GUIDE.md) | Comprehensive training and fine-tuning instructions | ML Engineers, Researchers |
| [**Data Guide**](DATA_GUIDE.md) | Data handling, preprocessing, and dataset management | Data Engineers, Users |

## 🚀 Quick Start

### 1. Installation
```bash
# Create environment
conda create -n llm-description python=3.9 -y
conda activate llm-description

# Install dependencies
sudo apt update && sudo apt install ffmpeg
pip install -r requirements.txt
```

### 2. Basic Usage
```python
from transformers_prompt import WhisperPromptForConditionalGeneration
from data.dataloader import PromptWhisperDataset
from utils_prompt import compute_wer

# Load model
model = WhisperPromptForConditionalGeneration.from_pretrained('openai/whisper-base')

# Prepare data
dataset = PromptWhisperDataset(
    base_path="/path/to/data",
    phase="train",
    feature_extractor=feature_extractor,
    tokenizer=tokenizer,
    prompt=True
)

# Train (see Training Guide for details)
trainer.train()
```

### 3. Command Line Training
```bash
# Train with LLM-generated prompts
CUDA_VISIBLE_DEVICES=0 python whisper_fine.py \
    --dataset ocw \
    --batch 32 \
    --freeze \
    --exp-name ocw_llm_prompts

# Train with context perturbation
CUDA_VISIBLE_DEVICES=0 python whisper_fine.py \
    --dataset earning \
    --batch 32 \
    --freeze \
    --random \
    --exp-name earning_perturbation
```

## 🏗️ Architecture Overview

WhisperPrompt extends the standard Whisper architecture with prompt-aware components:

```
Audio Input → Feature Extractor → Encoder → Prompt-Enhanced Decoder → Text Output
                                              ↑
                                    Contextual Prompts
```

### Key Innovations

- **Decoder-Only Fine-tuning**: Preserves pre-trained audio encoding while learning prompt integration
- **Context Perturbation**: Improves robustness through random prompt selection during training
- **LLM-Generated Prompts**: Uses large language models to create domain-specific contextual descriptions
- **Prompt-Aware Attention**: Modified attention mechanism that allows target tokens to attend to prompts

## 📊 Performance Results

### Earnings Call Dataset
| Model | WER (20h) | WER (40h) |
|-------|-----------|-----------|
| Whisper (Frozen) | 16.39% | 16.39% |
| + LLM Prompts | 16.24% | **15.15%** |

### OCW Academic Dataset  
| Model | WER (20h) | WER (40h) |
|-------|-----------|-----------|
| Whisper (Frozen) | 11.98% | 11.98% |
| + LLM Prompts | **9.79%** | **9.67%** |

## 📖 Documentation Guide

### For New Users
1. Start with the [**Usage Guide**](USAGE_GUIDE.md) for practical examples
2. Review [**Data Guide**](DATA_GUIDE.md) for dataset preparation
3. Follow [**Training Guide**](TRAINING_GUIDE.md) for model training

### For Developers
1. Explore [**API Reference**](API_REFERENCE.md) for detailed function documentation
2. Study [**Model Architecture**](MODEL_ARCHITECTURE.md) for technical details
3. Use [**Training Guide**](TRAINING_GUIDE.md) for advanced configurations

### For Researchers
1. Read [**Model Architecture**](MODEL_ARCHITECTURE.md) for architectural innovations
2. Review [**Training Guide**](TRAINING_GUIDE.md) for experimental setups
3. Consult [**API Reference**](API_REFERENCE.md) for implementation details

## 🔧 Key Components

### Models
- `WhisperPromptForConditionalGeneration`: Main model with prompt support
- `WhisperFeatureExtractor`: Audio preprocessing
- `WhisperTokenizer`: Text tokenization with prompt handling
- `WhisperProcessor`: Combined audio and text processing

### Data Handling
- `PromptWhisperDataset`: Custom dataset class for prompt-enhanced training
- `DataCollatorSpeechS2SWhitPadding`: Batch collation with prompt support
- Audio preprocessing utilities and text normalization

### Training
- `Seq2SeqTrainer`: Extended trainer with prompt-aware evaluation
- `compute_wer`: WER computation excluding prompt tokens
- Custom training arguments and optimization strategies

### Utilities
- Text normalization and cleaning functions
- Metrics computation and evaluation tools
- Data validation and quality control utilities

## 🎯 Use Cases

### Domain-Specific ASR
- **Financial**: Earnings calls, financial reports, investor meetings
- **Academic**: Lectures, seminars, educational content
- **Medical**: Clinical consultations, medical dictation
- **Technical**: Engineering discussions, software documentation
- **Legal**: Court proceedings, legal consultations

### Training Scenarios
- **From Scratch**: Train new domain-specific models
- **Domain Adaptation**: Adapt existing models to new domains
- **Few-Shot Learning**: Improve performance with limited data
- **Multi-Domain**: Train models that work across multiple domains

## 🛠️ Advanced Features

### Context Perturbation
Improves model robustness by randomly selecting prompts during training:
```python
# Enable context perturbation
dataset = PromptWhisperDataset(..., random=True)
```

### Multi-GPU Training
Scale training across multiple GPUs:
```bash
torchrun --nproc_per_node=2 train_multi_gpu.py
```

### Real-Time Inference
Deploy models for real-time transcription:
```python
asr = RealTimeASR("./model_path")
asr.start_streaming(prompt_text="Domain context...")
```

## 📈 Monitoring and Evaluation

### Training Monitoring
- TensorBoard integration for loss and metric visualization
- Wandb support for experiment tracking
- Custom callbacks for detailed monitoring
- Resource utilization tracking

### Evaluation Metrics
- **Word Error Rate (WER)**: Primary evaluation metric
- **Character Error Rate (CER)**: Character-level accuracy
- Domain-specific terminology accuracy
- Prompt effectiveness analysis

## 🔍 Troubleshooting

### Common Issues
- **Out of Memory**: Reduce batch size, enable gradient checkpointing
- **Slow Training**: Optimize data loading, use mixed precision
- **Poor Convergence**: Adjust learning rate, validate data quality
- **Model Loading**: Check compatibility, use appropriate torch_dtype

### Performance Optimization
- Memory optimization strategies
- Speed optimization techniques  
- Stability improvements
- Resource monitoring tools

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a development environment
3. Install dependencies with `pip install -r requirements.txt`
4. Run tests to ensure functionality

### Documentation Updates
- Follow the existing documentation structure
- Include practical examples for new features
- Update API references for new functions
- Test all code examples before submission

## 📄 Citation

If you use this work in your research, please cite:

```bibtex
@inproceedings{suh2024improving,
  title={Improving ASR with LLM Description},
  author={Suh, Jiwon and others},
  booktitle={INTERSPEECH 2024},
  year={2024}
}
```

## 📞 Support

### Getting Help
- Check the documentation for detailed explanations
- Review troubleshooting sections for common issues
- Search existing issues in the repository
- Create new issues with detailed descriptions

### Community
- Share your results and improvements
- Contribute to documentation and examples
- Report bugs and suggest enhancements
- Help other users with their questions

## 🔗 Related Resources

### Research Papers
- [Original Paper](https://www.isca-archive.org/interspeech_2024/suh24_interspeech.html) - INTERSPEECH 2024
- OpenAI Whisper - Base model architecture
- Related ASR and prompt-based learning research

### Datasets
- [Earnings Call Dataset](https://drive.google.com/file/d/13R44k-u5yoJ06dlg4LJsQM3bKWXBGvZG/view?usp=sharing)
- [OCW Dataset](https://drive.google.com/file/d/17rZoXrldUkqI1GdeYtkIUr8hreAijl2f/view?usp=sharing)
- Guidelines for creating custom datasets

### Tools and Libraries
- Transformers library for model implementation
- PyTorch for deep learning framework
- TensorBoard/Wandb for experiment tracking
- Audio processing libraries (torchaudio, librosa)

---

## 📋 Documentation Navigation

| Section | Quick Links |
|---------|-------------|
| **Getting Started** | [Installation](#installation) • [Quick Start](#quick-start) • [Basic Usage](USAGE_GUIDE.md#quick-start) |
| **Core Concepts** | [Architecture](MODEL_ARCHITECTURE.md) • [Training Strategy](TRAINING_GUIDE.md#training-fundamentals) • [Data Format](DATA_GUIDE.md#dataset-structure) |
| **Implementation** | [API Reference](API_REFERENCE.md) • [Training Examples](TRAINING_GUIDE.md#basic-training-setup) • [Data Preparation](DATA_GUIDE.md#data-preparation-workflows) |
| **Advanced Topics** | [Optimization](TRAINING_GUIDE.md#optimization-strategies) • [Multi-GPU](TRAINING_GUIDE.md#multi-gpu-training) • [Deployment](USAGE_GUIDE.md#inference-and-deployment) |
| **Troubleshooting** | [Common Issues](TRAINING_GUIDE.md#troubleshooting) • [Performance](TRAINING_GUIDE.md#performance-debugging) • [Best Practices](TRAINING_GUIDE.md#best-practices) |

This documentation provides everything you need to successfully implement, train, and deploy WhisperPrompt models for your domain-specific ASR needs. Each document is designed to be comprehensive yet practical, with working examples and clear explanations.