# API Reference

## Overview

This project implements **Improving ASR with LLM Description**, a method to enhance domain-specific automatic speech recognition using Whisper models with LLM-generated contextual descriptions. The API provides tools for training, evaluation, and inference with prompt-enhanced Whisper models.

## Core Components

### Models

#### `WhisperPromptForConditionalGeneration`

**Location**: `transformers_prompt.models.whisper.modeling_whisper`

A custom Whisper model that supports prompt-based conditional generation for improved domain-specific ASR.

```python
from transformers_prompt import WhisperPromptForConditionalGeneration

model = WhisperPromptForConditionalGeneration.from_pretrained('openai/whisper-base')
```

**Key Methods**:

- `forward(input_features, decoder_prompts_ids=None, labels=None, prompts=None, **kwargs)`: Forward pass with optional prompt support
- `freeze_encoder()`: Freezes encoder parameters for decoder-only fine-tuning
- `get_encoder()`: Returns the encoder component
- `get_decoder()`: Returns the decoder component

**Parameters**:
- `input_features` (torch.FloatTensor): Log-mel spectrogram features
- `decoder_prompts_ids` (torch.LongTensor, optional): Tokenized prompt sequences
- `labels` (torch.LongTensor, optional): Target transcription tokens
- `prompts` (torch.LongTensor, optional): Prompt token sequences

**Returns**: `Seq2SeqLMOutput` with loss, logits, and hidden states

#### `WhisperFeatureExtractor`

**Location**: `transformers_prompt.models.whisper.feature_extraction_whisper`

Extracts log-mel spectrogram features from audio for Whisper models.

```python
from transformers_prompt import WhisperFeatureExtractor

feature_extractor = WhisperFeatureExtractor.from_pretrained('openai/whisper-base')
features = feature_extractor(audio_array, sampling_rate=16000)
```

**Methods**:
- `__call__(raw_speech, sampling_rate=16000)`: Extract features from audio
- `from_pretrained(model_name)`: Load pretrained feature extractor

#### `WhisperTokenizer`

**Location**: `transformers_prompt.models.whisper.tokenization_whisper`

Tokenizer for Whisper models with language and task specification.

```python
from transformers_prompt import WhisperTokenizer

tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-base', language='en', task='transcribe')
tokens = tokenizer.encode("Hello world")
```

**Methods**:
- `encode(text, add_special_tokens=True)`: Encode text to token IDs
- `decode(token_ids, skip_special_tokens=True)`: Decode token IDs to text
- `batch_decode(sequences, **kwargs)`: Batch decode multiple sequences

#### `WhisperProcessor`

**Location**: `transformers_prompt.models.whisper.processing_whisper`

Combines feature extraction and tokenization for convenient preprocessing.

```python
from transformers_prompt import WhisperProcessor

processor = WhisperProcessor.from_pretrained('openai/whisper-base', language='en', task='transcribe')
```

### Data Handling

#### `PromptWhisperDataset`

**Location**: `data.dataloader`

Custom dataset class for loading audio files with associated prompts and transcriptions.

```python
from data.dataloader import PromptWhisperDataset

dataset = PromptWhisperDataset(
    base_path="/path/to/data",
    phase="train",
    feature_extractor=feature_extractor,
    tokenizer=tokenizer,
    prompt=True,
    audio_type=".mp3"
)
```

**Parameters**:
- `base_path` (str): Root directory containing audio and JSON files
- `phase` (str): Dataset split ('train', 'dev', 'test')
- `feature_extractor`: Whisper feature extractor instance
- `tokenizer`: Whisper tokenizer instance
- `prompt` (bool): Whether to use prompts (default: False)
- `audio_type` (str): Audio file extension (default: ".wav")
- `sample_rate` (int): Audio sampling rate (default: 16000)
- `random` (bool): Enable context perturbation during training
- `basic` (bool): Use collected descriptions instead of LLM-generated ones

**Methods**:
- `__len__()`: Returns dataset size
- `__getitem__(idx)`: Returns preprocessed audio features, prompts, and labels

**Returns**: Dictionary with keys:
- `input_features`: Log-mel spectrogram features
- `prompt`: Tokenized prompt sequence (if enabled)
- `labels`: Tokenized transcription

#### `DataCollatorSpeechS2SWhitPadding`

**Location**: `utils_prompt`

Data collator for batching speech-to-speech samples with proper padding.

```python
from utils_prompt import DataCollatorSpeechS2SWhitPadding

data_collator = DataCollatorSpeechS2SWhitPadding(processor=processor)
```

**Parameters**:
- `processor`: WhisperProcessor instance for feature extraction and tokenization

**Methods**:
- `__call__(features)`: Collates a batch of features with appropriate padding

### Training Components

#### `Seq2SeqTrainer`

**Location**: `transformers_prompt.trainer_seq2seq`

Extended trainer class with sequence-to-sequence specific functionality.

```python
from transformers_prompt import Seq2SeqTrainer, Seq2SeqTrainingArguments

training_args = Seq2SeqTrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    learning_rate=1e-4,
    max_steps=1000,
    evaluation_strategy="steps",
    predict_with_generate=True,
    generation_max_length=225
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    compute_metrics=compute_wer
)
```

#### `Seq2SeqTrainingArguments`

**Location**: `transformers_prompt.training_args_seq2seq`

Training arguments specifically designed for sequence-to-sequence tasks.

**Key Parameters**:
- `predict_with_generate` (bool): Use generation for evaluation
- `generation_max_length` (int): Maximum generation length
- `pos_token_id` (int): Position token ID for prompt separation

### Utility Functions

#### `compute_wer`

**Location**: `utils_prompt`

Computes Word Error Rate (WER) for ASR evaluation.

```python
from utils_prompt import compute_wer

def compute_wer(pred, args, prompts):
    """
    Compute WER between predictions and references.
    
    Args:
        pred: Prediction object with predictions and label_ids
        args: Training arguments containing model and batch size info
        prompts: List of prompt sequences for cutting predictions
        
    Returns:
        dict: Dictionary containing WER score
    """
```

**Parameters**:
- `pred`: Trainer prediction output with `predictions` and `label_ids`
- `args`: Training arguments object
- `prompts`: List of prompt sequences to exclude from evaluation

**Returns**: Dictionary with `wer` key containing the computed WER score

#### `BasicTextNormalizer`

**Location**: `utils_prompt`

Text normalization utility for consistent WER computation.

```python
from utils_prompt import BasicTextNormalizer

normalizer = BasicTextNormalizer(remove_diacritics=False, split_letters=False)
normalized_text = normalizer("Hello, World!")
```

**Parameters**:
- `remove_diacritics` (bool): Whether to remove diacritical marks
- `split_letters` (bool): Whether to split text into individual characters

**Methods**:
- `__call__(text)`: Normalize input text

#### `prepare_dataset`

**Location**: `utils_prompt`

Preprocesses audio and text data for training.

```python
from utils_prompt import prepare_dataset

batch = prepare_dataset({
    'audio': {'array': audio_array, 'sampling_rate': 16000},
    'sentence': 'transcription text'
})
```

**Parameters**:
- `batch` (dict): Dictionary containing audio and sentence data

**Returns**: Dictionary with `input_features` and `labels`

#### Helper Functions

##### `remove_symbols_and_diacritics`

```python
def remove_symbols_and_diacritics(s: str, keep: str = "") -> str:
    """
    Remove symbols, punctuation, and diacritics from text.
    
    Args:
        s: Input string
        keep: Characters to preserve
        
    Returns:
        Cleaned string
    """
```

##### `remove_symbols`

```python
def remove_symbols(s: str) -> str:
    """
    Remove symbols and punctuation while keeping diacritics.
    
    Args:
        s: Input string
        
    Returns:
        Cleaned string with diacritics preserved
    """
```

##### `load_wave`

**Location**: `data.dataloader`

```python
def load_wave(wave_path: str, sample_rate: int = 16000) -> torch.Tensor:
    """
    Load audio file and resample to target sample rate.
    
    Args:
        wave_path: Path to audio file
        sample_rate: Target sampling rate
        
    Returns:
        Audio tensor with shape (num_samples,)
    """
```

### Metrics and Evaluation

#### `calc_metrics`

**Location**: `data.dataloader`

Utility class for computing various ASR metrics.

```python
from data.dataloader import calc_metrics

metrics_calculator = calc_metrics()
results = metrics_calculator(references, predictions)
```

**Methods**:
- `__call__(refs, preds)`: Compute metrics between references and predictions

**Returns**: Tuple of (metrics_dict, detailed_results)

## Configuration

### Model Configuration

The project uses standard Whisper model configurations with additional prompt-specific parameters:

```python
# Standard model sizes
model_sizes = ['tiny', 'base', 'small', 'medium', 'large']

# Language-specific models
model_variants = ['base.en', 'medium.en', 'large-v2']
```

### Training Configuration

Key training parameters for optimal performance:

```python
training_config = {
    'learning_rate': 1e-4,
    'batch_size': 32,
    'gradient_accumulation_steps': 1,
    'warmup_steps': 100,
    'weight_decay': 0.01,
    'fp16': True,
    'gradient_checkpointing': True
}
```

## Error Handling

The API includes comprehensive error handling for common issues:

- **Audio Loading Errors**: Graceful handling of corrupted or missing audio files
- **Tokenization Errors**: Automatic fallback for out-of-vocabulary tokens
- **Memory Management**: Gradient checkpointing and mixed precision training
- **Data Validation**: Automatic validation of audio-text pairs

## Performance Optimization

### Memory Optimization
- Gradient checkpointing for reduced memory usage
- Mixed precision training (FP16)
- Efficient data loading with proper batching

### Speed Optimization
- Parallel data loading with multiple workers
- Optimized attention mechanisms
- Cached feature extraction

## Integration Examples

### Basic Training Pipeline

```python
# Initialize components
feature_extractor = WhisperFeatureExtractor.from_pretrained('openai/whisper-base')
tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-base', language='en', task='transcribe')
processor = WhisperProcessor.from_pretrained('openai/whisper-base', language='en', task='transcribe')

# Load model
model = WhisperPromptForConditionalGeneration.from_pretrained('openai/whisper-base')

# Prepare datasets
train_dataset = PromptWhisperDataset(
    base_path="/data/train",
    phase="train",
    feature_extractor=feature_extractor,
    tokenizer=tokenizer,
    prompt=True
)

# Setup training
training_args = Seq2SeqTrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    learning_rate=1e-4,
    predict_with_generate=True
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    compute_metrics=compute_wer
)

# Train
trainer.train()
```

### Inference Pipeline

```python
# Load trained model
model = WhisperPromptForConditionalGeneration.from_pretrained('./results/best_model')
processor = WhisperProcessor.from_pretrained('openai/whisper-base')

# Process audio
audio_features = processor(audio_array, sampling_rate=16000, return_tensors="pt")

# Generate with prompt
prompt_ids = processor.tokenizer.encode("Domain-specific context", add_special_tokens=False)
generated_ids = model.generate(
    input_features=audio_features.input_features,
    decoder_prompts_ids=torch.tensor([prompt_ids])
)

# Decode result
transcription = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
```