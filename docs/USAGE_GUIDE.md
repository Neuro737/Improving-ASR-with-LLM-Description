# Usage Guide

## Table of Contents

1. [Quick Start](#quick-start)
2. [Installation and Setup](#installation-and-setup)
3. [Data Preparation](#data-preparation)
4. [Training Models](#training-models)
5. [Evaluation and Testing](#evaluation-and-testing)
6. [Inference and Deployment](#inference-and-deployment)
7. [Advanced Usage](#advanced-usage)
8. [Troubleshooting](#troubleshooting)

## Quick Start

### Basic Example

Here's a minimal example to get you started with the ASR system:

```python
import torch
from transformers_prompt import (
    WhisperPromptForConditionalGeneration,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor
)
from data.dataloader import PromptWhisperDataset
from utils_prompt import DataCollatorSpeechS2SWhitPadding, compute_wer

# 1. Initialize components
feature_extractor = WhisperFeatureExtractor.from_pretrained('openai/whisper-base')
tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-base', language='en', task='transcribe')
processor = WhisperProcessor.from_pretrained('openai/whisper-base', language='en', task='transcribe')

# 2. Load model
model = WhisperPromptForConditionalGeneration.from_pretrained('openai/whisper-base')

# 3. Prepare data
train_dataset = PromptWhisperDataset(
    base_path="/path/to/your/data",
    phase="train",
    feature_extractor=feature_extractor,
    tokenizer=tokenizer,
    prompt=True
)

# 4. Start training (see detailed examples below)
```

## Installation and Setup

### Environment Setup

1. **Create Conda Environment**:
```bash
conda create -n llm-description python=3.9 -y
conda activate llm-description
```

2. **Install System Dependencies**:
```bash
sudo apt update && sudo apt install ffmpeg
```

3. **Install Python Dependencies**:
```bash
pip install -r requirements.txt
```

### Verify Installation

```python
import torch
from transformers_prompt import WhisperPromptForConditionalGeneration

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Test model loading
model = WhisperPromptForConditionalGeneration.from_pretrained('openai/whisper-base')
print("✓ Model loaded successfully")
```

## Data Preparation

### Data Structure

Your data should be organized as follows:

```
data_root/
├── train/
│   ├── audio1.mp3
│   ├── audio1.json
│   ├── audio2.mp3
│   ├── audio2.json
│   └── ...
├── dev/
│   ├── audio1.mp3
│   ├── audio1.json
│   └── ...
└── test/
    ├── audio1.mp3
    ├── audio1.json
    └── ...
```

### JSON Format

Each audio file should have a corresponding JSON file with the following structure:

```json
{
    "text": "The actual transcription of the audio",
    "prompt1_response": "LLM-generated contextual description that helps with domain-specific terms",
    "basic": "Optional: collected/manual description as fallback"
}
```

### Example JSON Files

**For Earnings Call Dataset**:
```json
{
    "text": "Our quarterly revenue increased by fifteen percent reaching two point three billion dollars",
    "prompt1_response": "This is an earnings call discussion focusing on financial metrics, quarterly performance, revenue figures, and business growth indicators commonly used in corporate financial reporting.",
    "basic": "Financial earnings call"
}
```

**For Academic Lectures (OCW)**:
```json
{
    "text": "The photosynthesis process converts carbon dioxide and water into glucose using sunlight",
    "prompt1_response": "This is an academic biology lecture covering photosynthesis, biochemical processes, cellular metabolism, and plant biology concepts typically found in university-level science courses.",
    "basic": "Biology lecture"
}
```

### Data Preprocessing Script

Create a preprocessing script to prepare your data:

```python
import os
import json
import librosa
import soundfile as sf

def preprocess_audio_dataset(input_dir, output_dir, target_sr=16000):
    """
    Preprocess audio files to ensure consistent format and sampling rate.
    
    Args:
        input_dir: Directory containing original audio files
        output_dir: Directory to save processed audio files
        target_sr: Target sampling rate (default: 16000 Hz)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in os.listdir(input_dir):
        if filename.endswith(('.wav', '.mp3', '.flac', '.m4a')):
            input_path = os.path.join(input_dir, filename)
            
            # Load audio
            audio, sr = librosa.load(input_path, sr=target_sr)
            
            # Save as WAV
            output_filename = os.path.splitext(filename)[0] + '.wav'
            output_path = os.path.join(output_dir, output_filename)
            sf.write(output_path, audio, target_sr)
            
            print(f"Processed: {filename} -> {output_filename}")

# Usage
preprocess_audio_dataset('/path/to/raw/audio', '/path/to/processed/audio')
```

## Training Models

### Basic Training

Here's a complete training script:

```python
import os
import torch
from transformers_prompt import (
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    WhisperPromptForConditionalGeneration,
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor
)
from data.dataloader import PromptWhisperDataset
from utils_prompt import DataCollatorSpeechS2SWhitPadding, compute_wer

def train_whisper_prompt_model(
    data_root,
    dataset_name,
    model_name="base.en",
    output_dir="./results",
    batch_size=8,
    learning_rate=1e-4,
    num_epochs=10,
    use_prompts=True,
    freeze_encoder=True
):
    """
    Train a Whisper model with prompt enhancement.
    
    Args:
        data_root: Root directory containing train/dev/test splits
        dataset_name: Name of the dataset ('earning' or 'ocw')
        model_name: Whisper model variant to use
        output_dir: Directory to save model checkpoints
        batch_size: Training batch size
        learning_rate: Learning rate for optimization
        num_epochs: Number of training epochs
        use_prompts: Whether to use prompt enhancement
        freeze_encoder: Whether to freeze encoder weights
    """
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize components
    feature_extractor = WhisperFeatureExtractor.from_pretrained(f'openai/whisper-{model_name}')
    tokenizer = WhisperTokenizer.from_pretrained(f'openai/whisper-{model_name}', language='en', task='transcribe')
    processor = WhisperProcessor.from_pretrained(f'openai/whisper-{model_name}', language='en', task='transcribe')
    
    # Data collator
    data_collator = DataCollatorSpeechS2SWhitPadding(processor=processor)
    
    # Load datasets
    if dataset_name == 'earning':
        data_path = os.path.join(data_root, "Earnings_Call/")
        audio_type = ".mp3"
    elif dataset_name == 'ocw':
        data_path = os.path.join(data_root, "ocw/")
        audio_type = ".mp3"
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    train_dataset = PromptWhisperDataset(
        base_path=data_path,
        phase='train',
        feature_extractor=feature_extractor,
        audio_type=audio_type,
        tokenizer=tokenizer,
        prompt=use_prompts
    )
    
    eval_dataset = PromptWhisperDataset(
        base_path=data_path,
        phase='dev',
        feature_extractor=feature_extractor,
        audio_type=audio_type,
        tokenizer=tokenizer,
        prompt=use_prompts
    )
    
    # Load model
    model = WhisperPromptForConditionalGeneration.from_pretrained(f'openai/whisper-{model_name}')
    
    # Configure model parameters
    if freeze_encoder:
        # Freeze all parameters first
        for param in model.parameters():
            param.requires_grad = False
        
        # Unfreeze decoder parameters
        for name, module in model.named_modules():
            if 'decoder' in name:
                for param in module.parameters():
                    param.requires_grad = True
    
    model.to(device)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    
    # Calculate training steps
    total_steps = len(train_dataset) * num_epochs // batch_size
    eval_steps = max(1, total_steps // 10)  # Evaluate 10 times during training
    logging_steps = max(1, total_steps // 50)  # Log 50 times during training
    
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(eval_dataset)}")
    print(f"Total training steps: {total_steps}")
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=1,  # Use batch size 1 for evaluation
        gradient_accumulation_steps=1,
        learning_rate=learning_rate,
        warmup_steps=min(100, total_steps // 10),
        max_steps=total_steps,
        gradient_checkpointing=True,
        fp16=True,
        evaluation_strategy="steps",
        eval_steps=eval_steps,
        save_steps=eval_steps,
        logging_steps=logging_steps,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=3,
        dataloader_num_workers=4,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to=["tensorboard"],
        pos_token_id=tokenizer.convert_tokens_to_ids("<|startofprev|>")
    )
    
    # Initialize trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_wer,
        tokenizer=processor.feature_extractor,
    )
    
    # Start training
    print("Starting training...")
    trainer.train()
    
    # Save final model
    trainer.save_model(os.path.join(output_dir, "final_model"))
    print(f"Training completed. Model saved to {output_dir}")
    
    return trainer

# Example usage
if __name__ == "__main__":
    trainer = train_whisper_prompt_model(
        data_root="/data/whisper-datasets/main",
        dataset_name="ocw",
        model_name="base.en",
        output_dir="./results/ocw_base_prompt",
        batch_size=16,
        learning_rate=1e-4,
        num_epochs=5,
        use_prompts=True,
        freeze_encoder=True
    )
```

### Training with Context Perturbation

Enable context perturbation for improved robustness:

```python
# Modified dataset initialization for training with perturbation
train_dataset = PromptWhisperDataset(
    base_path=data_path,
    phase='train',
    feature_extractor=feature_extractor,
    audio_type=audio_type,
    tokenizer=tokenizer,
    prompt=True,
    random=True  # Enable context perturbation
)
```

### Training Script Usage

Run training with command-line arguments:

```bash
# OCW dataset with LLM-generated descriptions
CUDA_VISIBLE_DEVICES=0 python whisper_fine.py --dataset ocw --batch 32 --freeze --exp-name ocw_llm_desc

# OCW dataset with collected descriptions
CUDA_VISIBLE_DEVICES=0 python whisper_fine.py --dataset ocw --batch 32 --freeze --basic --exp-name ocw_basic_desc

# Earnings Call dataset with LLM-generated descriptions
CUDA_VISIBLE_DEVICES=0 python whisper_fine.py --dataset earning --batch 32 --freeze --exp-name earning_llm_desc

# With context perturbation
CUDA_VISIBLE_DEVICES=0 python whisper_fine.py --dataset ocw --batch 32 --freeze --random --exp-name ocw_perturbation
```

## Evaluation and Testing

### Basic Evaluation

```python
def evaluate_model(model_path, test_dataset, processor):
    """
    Evaluate a trained model on test data.
    
    Args:
        model_path: Path to trained model
        test_dataset: Test dataset
        processor: WhisperProcessor instance
    """
    # Load trained model
    model = WhisperPromptForConditionalGeneration.from_pretrained(model_path)
    model.eval()
    
    # Setup evaluation
    eval_args = Seq2SeqTrainingArguments(
        output_dir="./eval_results",
        per_device_eval_batch_size=1,
        predict_with_generate=True,
        generation_max_length=225,
        dataloader_num_workers=1,
        remove_unused_columns=False
    )
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=eval_args,
        eval_dataset=test_dataset,
        data_collator=DataCollatorSpeechS2SWhitPadding(processor=processor),
        compute_metrics=compute_wer,
        tokenizer=processor.feature_extractor,
    )
    
    # Run evaluation
    results = trainer.evaluate()
    print(f"Test WER: {results['eval_wer']:.2f}%")
    
    return results

# Usage
test_dataset = PromptWhisperDataset(
    base_path="/data/ocw/",
    phase="test",
    feature_extractor=feature_extractor,
    tokenizer=tokenizer,
    prompt=True
)

results = evaluate_model("./results/final_model", test_dataset, processor)
```

### Detailed Analysis

```python
def analyze_predictions(model_path, test_dataset, output_file="analysis.txt"):
    """
    Perform detailed analysis of model predictions.
    """
    model = WhisperPromptForConditionalGeneration.from_pretrained(model_path)
    model.eval()
    
    predictions = []
    references = []
    
    for i, sample in enumerate(test_dataset):
        # Process single sample
        input_features = sample['input_features'].unsqueeze(0)
        prompt = sample['prompt'].unsqueeze(0) if 'prompt' in sample else None
        
        # Generate prediction
        with torch.no_grad():
            generated_ids = model.generate(
                input_features=input_features,
                decoder_prompts_ids=prompt,
                max_length=225
            )
        
        # Decode
        pred_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        ref_text = tokenizer.decode(sample['labels'], skip_special_tokens=True)
        
        predictions.append(pred_text)
        references.append(ref_text)
        
        if i < 10:  # Print first 10 examples
            print(f"Example {i+1}:")
            print(f"Reference: {ref_text}")
            print(f"Prediction: {pred_text}")
            print("-" * 50)
    
    # Save detailed results
    with open(output_file, 'w') as f:
        for i, (ref, pred) in enumerate(zip(references, predictions)):
            f.write(f"Example {i+1}:\n")
            f.write(f"Reference: {ref}\n")
            f.write(f"Prediction: {pred}\n")
            f.write("\n")
    
    return references, predictions
```

## Inference and Deployment

### Single Audio File Inference

```python
import librosa
import torch

def transcribe_audio(audio_path, model_path, prompt_text=None):
    """
    Transcribe a single audio file.
    
    Args:
        audio_path: Path to audio file
        model_path: Path to trained model
        prompt_text: Optional contextual prompt
    
    Returns:
        str: Transcription text
    """
    # Load model and processor
    model = WhisperPromptForConditionalGeneration.from_pretrained(model_path)
    processor = WhisperProcessor.from_pretrained('openai/whisper-base')
    model.eval()
    
    # Load and preprocess audio
    audio, sr = librosa.load(audio_path, sr=16000)
    
    # Extract features
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    
    # Prepare prompt if provided
    prompt_ids = None
    if prompt_text:
        prompt_ids = processor.tokenizer.encode(prompt_text, add_special_tokens=False)
        prompt_ids = torch.tensor([prompt_ids])
    
    # Generate transcription
    with torch.no_grad():
        generated_ids = model.generate(
            input_features=inputs.input_features,
            decoder_prompts_ids=prompt_ids,
            max_length=225,
            num_beams=5,
            early_stopping=True
        )
    
    # Decode result
    transcription = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    return transcription

# Example usage
audio_file = "/path/to/audio.wav"
model_path = "./results/final_model"
prompt = "This is a financial earnings call discussing quarterly results and revenue figures."

transcription = transcribe_audio(audio_file, model_path, prompt)
print(f"Transcription: {transcription}")
```

### Batch Inference

```python
def batch_transcribe(audio_files, model_path, prompts=None, batch_size=8):
    """
    Transcribe multiple audio files in batches.
    
    Args:
        audio_files: List of audio file paths
        model_path: Path to trained model
        prompts: List of prompts (optional)
        batch_size: Batch size for processing
    
    Returns:
        List[str]: List of transcriptions
    """
    model = WhisperPromptForConditionalGeneration.from_pretrained(model_path)
    processor = WhisperProcessor.from_pretrained('openai/whisper-base')
    model.eval()
    
    transcriptions = []
    
    for i in range(0, len(audio_files), batch_size):
        batch_files = audio_files[i:i+batch_size]
        batch_prompts = prompts[i:i+batch_size] if prompts else [None] * len(batch_files)
        
        batch_transcriptions = []
        for audio_file, prompt in zip(batch_files, batch_prompts):
            transcription = transcribe_audio(audio_file, model_path, prompt)
            batch_transcriptions.append(transcription)
        
        transcriptions.extend(batch_transcriptions)
        print(f"Processed {i+len(batch_files)}/{len(audio_files)} files")
    
    return transcriptions

# Example usage
audio_files = ["/path/to/audio1.wav", "/path/to/audio2.wav", "/path/to/audio3.wav"]
prompts = [
    "Financial earnings call",
    "Academic biology lecture", 
    "Technical conference presentation"
]

results = batch_transcribe(audio_files, "./results/final_model", prompts)
for i, result in enumerate(results):
    print(f"File {i+1}: {result}")
```

### Real-time Streaming (Advanced)

```python
import pyaudio
import numpy as np
from collections import deque

class RealTimeASR:
    def __init__(self, model_path, chunk_duration=5.0, sample_rate=16000):
        """
        Real-time ASR system.
        
        Args:
            model_path: Path to trained model
            chunk_duration: Duration of audio chunks in seconds
            sample_rate: Audio sampling rate
        """
        self.model = WhisperPromptForConditionalGeneration.from_pretrained(model_path)
        self.processor = WhisperProcessor.from_pretrained('openai/whisper-base')
        self.model.eval()
        
        self.chunk_duration = chunk_duration
        self.sample_rate = sample_rate
        self.chunk_size = int(chunk_duration * sample_rate)
        
        # Audio buffer
        self.audio_buffer = deque(maxlen=self.chunk_size)
        
        # PyAudio setup
        self.audio = pyaudio.PyAudio()
        self.stream = None
    
    def start_streaming(self, prompt_text=None):
        """Start real-time transcription."""
        self.stream = self.audio.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=1024,
            stream_callback=self._audio_callback
        )
        
        self.prompt_text = prompt_text
        self.stream.start_stream()
        print("Started real-time transcription. Press Ctrl+C to stop.")
        
        try:
            while self.stream.is_active():
                time.sleep(0.1)
        except KeyboardInterrupt:
            self.stop_streaming()
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Process incoming audio data."""
        audio_data = np.frombuffer(in_data, dtype=np.float32)
        self.audio_buffer.extend(audio_data)
        
        # Process when buffer is full
        if len(self.audio_buffer) >= self.chunk_size:
            audio_chunk = np.array(list(self.audio_buffer))
            transcription = self._transcribe_chunk(audio_chunk)
            if transcription.strip():
                print(f"Transcription: {transcription}")
        
        return (in_data, pyaudio.paContinue)
    
    def _transcribe_chunk(self, audio_chunk):
        """Transcribe audio chunk."""
        inputs = self.processor(audio_chunk, sampling_rate=self.sample_rate, return_tensors="pt")
        
        prompt_ids = None
        if self.prompt_text:
            prompt_ids = self.processor.tokenizer.encode(self.prompt_text, add_special_tokens=False)
            prompt_ids = torch.tensor([prompt_ids])
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                input_features=inputs.input_features,
                decoder_prompts_ids=prompt_ids,
                max_length=225
            )
        
        return self.processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    def stop_streaming(self):
        """Stop real-time transcription."""
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.audio.terminate()
        print("Stopped real-time transcription.")

# Usage
asr = RealTimeASR("./results/final_model")
asr.start_streaming(prompt_text="This is a live meeting discussion about technical topics.")
```

## Advanced Usage

### Custom Prompt Generation

```python
def generate_contextual_prompt(audio_metadata, domain="general"):
    """
    Generate contextual prompts based on audio metadata.
    
    Args:
        audio_metadata: Dictionary with metadata about the audio
        domain: Domain type ('financial', 'academic', 'medical', etc.)
    
    Returns:
        str: Generated prompt
    """
    domain_templates = {
        'financial': "This is a financial discussion covering earnings, revenue, market performance, and business metrics commonly used in corporate reporting.",
        'academic': "This is an academic lecture covering scientific concepts, technical terminology, and educational content from university-level courses.",
        'medical': "This is a medical discussion involving clinical terminology, patient care, treatment procedures, and healthcare-related topics.",
        'technical': "This is a technical presentation discussing engineering concepts, software development, and technology-related terminology.",
        'legal': "This is a legal discussion involving legal terminology, court proceedings, and jurisprudence concepts."
    }
    
    base_prompt = domain_templates.get(domain, "This is a general discussion.")
    
    # Add specific context if available
    if 'speaker' in audio_metadata:
        base_prompt += f" The speaker is {audio_metadata['speaker']}."
    
    if 'topic' in audio_metadata:
        base_prompt += f" The main topic is {audio_metadata['topic']}."
    
    return base_prompt

# Usage
metadata = {
    'speaker': 'CEO',
    'topic': 'quarterly earnings',
    'company': 'Tech Corp'
}

prompt = generate_contextual_prompt(metadata, domain='financial')
print(prompt)
```

### Model Comparison

```python
def compare_models(model_paths, test_dataset, model_names=None):
    """
    Compare multiple trained models on the same test dataset.
    
    Args:
        model_paths: List of paths to trained models
        test_dataset: Test dataset
        model_names: Optional list of model names for display
    
    Returns:
        dict: Comparison results
    """
    if model_names is None:
        model_names = [f"Model_{i+1}" for i in range(len(model_paths))]
    
    results = {}
    processor = WhisperProcessor.from_pretrained('openai/whisper-base')
    
    for model_path, model_name in zip(model_paths, model_names):
        print(f"Evaluating {model_name}...")
        
        # Load model
        model = WhisperPromptForConditionalGeneration.from_pretrained(model_path)
        model.eval()
        
        # Evaluate
        eval_results = evaluate_model(model_path, test_dataset, processor)
        results[model_name] = eval_results
        
        print(f"{model_name} WER: {eval_results['eval_wer']:.2f}%")
    
    # Print comparison
    print("\n" + "="*50)
    print("MODEL COMPARISON RESULTS")
    print("="*50)
    
    for name, result in results.items():
        print(f"{name:20s}: {result['eval_wer']:.2f}% WER")
    
    return results

# Usage
model_paths = [
    "./results/baseline_model",
    "./results/prompt_model", 
    "./results/prompt_perturbation_model"
]

model_names = ["Baseline", "With Prompts", "With Perturbation"]

comparison = compare_models(model_paths, test_dataset, model_names)
```

### Fine-tuning for New Domains

```python
def domain_adaptation(base_model_path, domain_data_path, domain_name, num_epochs=3):
    """
    Adapt a trained model to a new domain.
    
    Args:
        base_model_path: Path to pre-trained model
        domain_data_path: Path to domain-specific data
        domain_name: Name of the target domain
        num_epochs: Number of adaptation epochs
    """
    # Load pre-trained model
    model = WhisperPromptForConditionalGeneration.from_pretrained(base_model_path)
    
    # Prepare domain-specific dataset
    feature_extractor = WhisperFeatureExtractor.from_pretrained('openai/whisper-base')
    tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-base', language='en', task='transcribe')
    
    domain_dataset = PromptWhisperDataset(
        base_path=domain_data_path,
        phase='train',
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        prompt=True
    )
    
    # Use lower learning rate for fine-tuning
    training_args = Seq2SeqTrainingArguments(
        output_dir=f"./results/{domain_name}_adapted",
        per_device_train_batch_size=4,
        learning_rate=5e-5,  # Lower learning rate
        max_steps=len(domain_dataset) * num_epochs // 4,
        warmup_steps=50,
        save_steps=100,
        logging_steps=25,
        fp16=True,
        gradient_checkpointing=True
    )
    
    # Fine-tune
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=domain_dataset,
        data_collator=DataCollatorSpeechS2SWhitPadding(
            WhisperProcessor.from_pretrained('openai/whisper-base')
        )
    )
    
    trainer.train()
    trainer.save_model(f"./results/{domain_name}_adapted/final")
    
    print(f"Domain adaptation completed for {domain_name}")

# Usage
domain_adaptation(
    base_model_path="./results/general_model",
    domain_data_path="/data/medical_conversations",
    domain_name="medical",
    num_epochs=5
)
```

## Troubleshooting

### Common Issues and Solutions

#### 1. CUDA Out of Memory

```python
# Reduce batch size
training_args = Seq2SeqTrainingArguments(
    per_device_train_batch_size=1,  # Reduce from default
    gradient_accumulation_steps=8,  # Increase to maintain effective batch size
    gradient_checkpointing=True,    # Enable gradient checkpointing
    fp16=True,                      # Use mixed precision
    dataloader_pin_memory=False     # Disable pin memory
)
```

#### 2. Slow Training

```python
# Optimize data loading
training_args = Seq2SeqTrainingArguments(
    dataloader_num_workers=4,       # Increase workers
    dataloader_pin_memory=True,     # Enable pin memory if memory allows
    remove_unused_columns=False,    # Keep all columns
    group_by_length=True           # Group samples by length
)
```

#### 3. Poor WER Performance

```python
# Check data quality
def validate_dataset(dataset, num_samples=10):
    """Validate dataset quality."""
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        
        # Check audio features
        features = sample['input_features']
        print(f"Sample {i}: Audio shape {features.shape}")
        
        # Check labels
        labels = sample['labels']
        text = dataset.tokenizer.decode(labels, skip_special_tokens=True)
        print(f"Sample {i}: Text '{text}'")
        
        # Check prompt
        if 'prompt' in sample:
            prompt = sample['prompt']
            prompt_text = dataset.tokenizer.decode(prompt, skip_special_tokens=True)
            print(f"Sample {i}: Prompt '{prompt_text}'")
        
        print("-" * 40)

validate_dataset(train_dataset)
```

#### 4. Model Not Loading

```python
# Debug model loading
try:
    model = WhisperPromptForConditionalGeneration.from_pretrained(model_path)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Model loading failed: {e}")
    
    # Try loading with different options
    try:
        model = WhisperPromptForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True
        )
        print("✓ Model loaded with alternative settings")
    except Exception as e2:
        print(f"✗ Alternative loading also failed: {e2}")
```

### Performance Monitoring

```python
import psutil
import GPUtil

def monitor_training_resources():
    """Monitor system resources during training."""
    # CPU usage
    cpu_percent = psutil.cpu_percent(interval=1)
    
    # Memory usage
    memory = psutil.virtual_memory()
    memory_percent = memory.percent
    
    # GPU usage
    gpus = GPUtil.getGPUs()
    if gpus:
        gpu = gpus[0]
        gpu_memory_percent = (gpu.memoryUsed / gpu.memoryTotal) * 100
        gpu_utilization = gpu.load * 100
        
        print(f"GPU Utilization: {gpu_utilization:.1f}%")
        print(f"GPU Memory: {gpu_memory_percent:.1f}%")
    
    print(f"CPU Usage: {cpu_percent:.1f}%")
    print(f"RAM Usage: {memory_percent:.1f}%")
    print("-" * 30)

# Use during training
import threading
import time

def resource_monitor_thread():
    while True:
        monitor_training_resources()
        time.sleep(30)  # Monitor every 30 seconds

# Start monitoring in background
monitor_thread = threading.Thread(target=resource_monitor_thread, daemon=True)
monitor_thread.start()
```

This comprehensive usage guide provides practical examples and solutions for common scenarios when working with the ASR system. Each section includes working code examples that can be directly used or adapted for specific needs.