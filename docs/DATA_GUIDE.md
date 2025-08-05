# Data Handling and Preprocessing Guide

## Overview

This guide covers all aspects of data handling in the WhisperPrompt ASR system, including dataset structure, preprocessing pipelines, data loading mechanisms, and best practices for preparing your own datasets.

## Dataset Structure

### Required Directory Layout

The system expects a specific directory structure for training, validation, and testing:

```
data_root/
├── train/
│   ├── audio_001.mp3
│   ├── audio_001.json
│   ├── audio_002.mp3
│   ├── audio_002.json
│   └── ...
├── dev/
│   ├── audio_001.mp3
│   ├── audio_001.json
│   └── ...
└── test/
    ├── audio_001.mp3
    ├── audio_001.json
    └── ...
```

### Audio File Requirements

**Supported Formats**:
- MP3 (primary format used in examples)
- WAV (recommended for best quality)
- FLAC
- M4A

**Audio Specifications**:
- **Sampling Rate**: 16kHz (automatically resampled if different)
- **Channels**: Mono (stereo files are converted to mono)
- **Bit Depth**: 16-bit or 32-bit float
- **Duration**: No strict limits, but optimal performance with 5-30 second segments

### JSON Metadata Format

Each audio file must have a corresponding JSON file with the same base name:

```json
{
    "text": "The actual transcription of the audio content",
    "prompt1_response": "LLM-generated contextual description providing domain-specific context",
    "basic": "Optional: simpler, manually-created description as fallback"
}
```

#### Field Descriptions

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | Yes | Ground truth transcription of the audio |
| `prompt1_response` | string | Yes | LLM-generated contextual prompt |
| `basic` | string | No | Simple/manual description (used with `--basic` flag) |

#### Example JSON Files

**Financial Domain (Earnings Call)**:
```json
{
    "text": "Our quarterly revenue increased by fifteen percent reaching two point three billion dollars with strong performance across all business segments",
    "prompt1_response": "This is an earnings call discussion focusing on financial metrics, quarterly performance, revenue figures, profit margins, and business growth indicators commonly used in corporate financial reporting and investor communications.",
    "basic": "Financial earnings call"
}
```

**Academic Domain (OCW Lecture)**:
```json
{
    "text": "The photosynthesis process converts carbon dioxide and water into glucose using sunlight energy captured by chlorophyll in plant cells",
    "prompt1_response": "This is an academic biology lecture covering photosynthesis, biochemical processes, cellular metabolism, plant biology concepts, and scientific terminology typically found in university-level life science courses.",
    "basic": "Biology lecture"
}
```

**Medical Domain**:
```json
{
    "text": "The patient presents with acute myocardial infarction requiring immediate percutaneous coronary intervention",
    "prompt1_response": "This is a medical consultation discussing cardiovascular conditions, diagnostic procedures, treatment protocols, and clinical terminology commonly used in cardiology and emergency medicine.",
    "basic": "Medical consultation"
}
```

## Data Loading Pipeline

### PromptWhisperDataset Class

**Location**: `data/dataloader.py:60`

The core dataset class handles loading and preprocessing:

```python
class PromptWhisperDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        base_path: str,
        phase: str,
        feature_extractor,
        tokenizer,
        prompt: bool = False,
        audio_type: str = ".wav",
        sample_rate: int = 16000,
        random: bool = False,
        basic: bool = False
    ):
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_path` | str | - | Root directory containing data splits |
| `phase` | str | - | Data split ('train', 'dev', 'test') |
| `feature_extractor` | WhisperFeatureExtractor | - | Whisper feature extractor instance |
| `tokenizer` | WhisperTokenizer | - | Whisper tokenizer instance |
| `prompt` | bool | False | Whether to use prompts |
| `audio_type` | str | ".wav" | Audio file extension |
| `sample_rate` | int | 16000 | Target sampling rate |
| `random` | bool | False | Enable context perturbation |
| `basic` | bool | False | Use basic prompts instead of LLM-generated |

#### Key Methods

##### `_load_data()`
Scans directory structure and builds dataset index:

```python
def _load_data(self):
    """Load dataset by scanning directory structure."""
    for root, dirs, files in os.walk(os.path.join(self.base_path, self.phase)):
        wav_files = [f for f in files if f.endswith(f'{self.audio_type}')]
        json_files = [f for f in files if f.endswith('.json')]
        
        for wav_file in wav_files:
            base_name = os.path.splitext(wav_file)[0]
            json_file_name = f"{base_name}.json"
            
            if json_file_name in json_files:
                # Load metadata
                json_path = os.path.join(root, json_file_name)
                with open(json_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                
                # Store file path and metadata
                self.data.append([
                    os.path.join(root, wav_file),  # Audio path
                    metadata.get("prompt1_response", ""),  # LLM prompt
                    "",  # Random prompt (filled later)
                    metadata.get("basic", ""),  # Basic prompt
                    metadata.get("text", "")  # Transcription
                ])
```

##### `__getitem__(idx)`
Processes individual samples:

```python
def __getitem__(self, idx):
    """Get preprocessed sample."""
    audio_path, prompt, random_prompt, basic_prompt, raw_text = self.data[idx]
    
    # Load and process audio
    audio, _ = torchaudio.load(audio_path)
    audio = audio.squeeze().numpy()
    processed_audio = self.feature_extractor(
        audio, 
        sampling_rate=self.sample_rate
    ).input_features[0]
    
    # Encode transcription
    encoded_labels = torch.tensor(
        self.tokenizer.encode(raw_text.lower())
    )
    
    # Handle prompts
    if self.prompt:
        # Select prompt type
        if self.random_prompt and 'train' in self.phase:
            if torch.rand([]) < 0.05:  # 5% random prompt
                selected_prompt = random_prompt
            else:
                selected_prompt = prompt
        elif self.basic:
            selected_prompt = basic_prompt
        else:
            selected_prompt = prompt
        
        # Encode prompt
        encoded_prompt = self.tokenizer.encode(
            selected_prompt.lower(), 
            add_special_tokens=False
        )
        
        # Truncate if too long
        if len(encoded_prompt) > 190:
            encoded_prompt = encoded_prompt[:190]
        
        return {
            "input_features": torch.tensor(processed_audio),
            "prompt": torch.tensor(encoded_prompt),
            "labels": encoded_labels
        }
    else:
        return {
            "input_features": torch.tensor(processed_audio),
            "labels": encoded_labels
        }
```

### Audio Preprocessing

#### Audio Loading Function

**Location**: `data/dataloader.py:43`

```python
def load_wave(wave_path: str, sample_rate: int = 16000) -> torch.Tensor:
    """
    Load audio file with proper format handling.
    
    Args:
        wave_path: Path to audio file
        sample_rate: Target sampling rate
        
    Returns:
        Audio tensor with shape (num_samples,)
    """
    with av.open(wave_path, metadata_errors="ignore") as container:
        decode = container.decode(audio=0)
        aframes_list = [frame.to_ndarray() for frame in decode]
        aframes = np.concatenate(aframes_list, 1)
        
        # Convert to float32 and normalize
        wav = torch.from_numpy(aframes).float() / 32768.0
        wav = wav.mean(dim=0)  # Convert stereo to mono
        
        # Resample if necessary
        cur_sample_rate = container.streams.audio[0].rate
        if cur_sample_rate != sample_rate:
            resampler = at.Resample(
                orig_freq=cur_sample_rate, 
                new_freq=sample_rate
            )
            wav = resampler(wav)
        
        # Check for empty audio
        if wav.mean() == 0:
            print(f"Warning: {wave_path} contains silent audio!")
    
    return wav
```

#### Feature Extraction

The Whisper feature extractor converts audio to log-mel spectrograms:

```python
# Feature extraction process
feature_extractor = WhisperFeatureExtractor.from_pretrained('openai/whisper-base')

# Process audio
input_features = feature_extractor(
    audio_array,
    sampling_rate=16000,
    return_tensors="pt"
).input_features
```

**Feature Specifications**:
- **Window Size**: 25ms Hanning window
- **Hop Length**: 10ms
- **Mel Bins**: 80
- **Frequency Range**: 0-8000 Hz
- **Normalization**: Log-scale with dynamic range compression

### Text Preprocessing

#### Text Normalization

**Location**: `utils_prompt.py:74`

```python
class BasicTextNormalizer:
    """Text normalizer for consistent WER computation."""
    
    def __init__(self, remove_diacritics: bool = False, split_letters: bool = False):
        self.clean = remove_symbols_and_diacritics if remove_diacritics else remove_symbols
        self.split_letters = split_letters
    
    def __call__(self, s: str) -> str:
        """Normalize text string."""
        s = s.lower()
        s = re.sub(r"[<\[][^>\]]*[>\]]", "", s)  # Remove bracketed content
        s = re.sub(r"\(([^)]+?)\)", "", s)      # Remove parenthetical content
        s = self.clean(s).lower()
        
        if self.split_letters:
            s = " ".join(regex.findall(r"\X", s, regex.U))
        
        s = re.sub(r"\s+", " ", s)  # Normalize whitespace
        return s.strip()
```

#### Symbol and Diacritic Handling

```python
# Special character mappings
ADDITIONAL_DIACRITICS = {
    "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O",
    "æ": "ae", "Æ": "AE", "ß": "ss", "ẞ": "SS",
    "đ": "d", "Đ": "D", "ð": "d", "Ð": "D",
    "þ": "th", "Þ": "th", "ł": "l", "Ł": "L",
}

def remove_symbols_and_diacritics(s: str, keep: str = "") -> str:
    """Remove symbols and diacritics while preserving specified characters."""
    def replace_character(char):
        if char in keep:
            return char
        elif char in ADDITIONAL_DIACRITICS:
            return ADDITIONAL_DIACRITICS[char]
        elif unicodedata.category(char) == "Mn":  # Diacritical marks
            return ""
        elif unicodedata.category(char)[0] in "MSP":  # Symbols/punctuation
            return " "
        return char
    
    return "".join(
        replace_character(c) for c in unicodedata.normalize("NFKD", s)
    )
```

## Data Collation

### DataCollatorSpeechS2SWhitPadding

**Location**: `utils_prompt.py:107`

Handles batching with proper padding for variable-length sequences:

```python
@dataclass
class DataCollatorSpeechS2SWhitPadding:
    """Data collator for speech-to-speech tasks with padding."""
    processor: Any
    
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Extract input features
        input_features = [{'input_features': feature['input_features']} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors='pt')
        
        # Handle prompts if present
        if features[0]['prompt'].numel() > 0:
            prompt_features = [{'input_ids': feature['prompt']} for feature in features]
            label_features = [{'input_ids': feature['labels']} for feature in features]
            
            # Combine prompts with labels
            combined_features = []
            for prompt, label in zip(prompt_features, label_features):
                prompt_ids = prompt['input_ids'].tolist() if isinstance(prompt['input_ids'], torch.Tensor) else prompt['input_ids']
                label_ids = label['input_ids'].tolist() if isinstance(label['input_ids'], torch.Tensor) else label['input_ids']
                
                # Concatenate: [PROMPT] + [SEPARATOR] + [LABELS]
                combined_ids = prompt_ids + [50257] + label_ids  # 50257 = separator token
                combined_features.append({'input_ids': combined_ids})
            
            # Pad combined sequences
            labels_batch = self.processor.tokenizer.pad(combined_features, return_tensors='pt')
            labels = labels_batch['input_ids'].masked_fill(labels_batch.attention_mask.ne(1), -100)
            
            # Remove BOS token if present
            if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
                labels = labels[:, 1:]
            
            # Prepare padded prompts
            prompts = [prompt['input_ids'].clone().detach() for prompt in prompt_features]
            max_len = max([prompt.size(0) for prompt in prompts])
            padded_prompts = [
                torch.nn.functional.pad(
                    prompt, 
                    (0, max_len - prompt.size(0)), 
                    value=self.processor.tokenizer.pad_token_id
                ) for prompt in prompts
            ]
            
            batch['prompts'] = torch.stack(padded_prompts)
            batch['labels'] = labels
        else:
            # Handle case without prompts
            label_features = [{'input_ids': feature['labels']} for feature in features]
            labels_batch = self.processor.tokenizer.pad(label_features, return_tensors='pt')
            labels = labels_batch['input_ids'].masked_fill(labels_batch.attention_mask.ne(1), -100)
            
            if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
                labels = labels[:, 1:]
            
            batch['labels'] = labels
            batch['prompts'] = None
        
        return batch
```

## Data Preparation Workflows

### 1. Basic Dataset Creation

```python
import os
import json
import torchaudio
from pathlib import Path

def create_dataset_structure(source_dir: str, output_dir: str, splits: dict):
    """
    Create dataset structure from source files.
    
    Args:
        source_dir: Directory containing source audio and text files
        output_dir: Output directory for structured dataset
        splits: Dictionary with split ratios {'train': 0.8, 'dev': 0.1, 'test': 0.1}
    """
    # Create output directories
    for split in splits.keys():
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    
    # Process files
    audio_files = list(Path(source_dir).glob("*.wav"))
    total_files = len(audio_files)
    
    # Calculate split indices
    train_end = int(total_files * splits['train'])
    dev_end = train_end + int(total_files * splits['dev'])
    
    # Distribute files
    for i, audio_file in enumerate(audio_files):
        if i < train_end:
            split = 'train'
        elif i < dev_end:
            split = 'dev'
        else:
            split = 'test'
        
        # Copy audio file
        output_audio = os.path.join(output_dir, split, audio_file.name)
        torchaudio.save(output_audio, *torchaudio.load(str(audio_file)))
        
        # Create corresponding JSON (you'll need to provide transcriptions)
        json_path = os.path.join(output_dir, split, audio_file.stem + '.json')
        with open(json_path, 'w') as f:
            json.dump({
                "text": "YOUR_TRANSCRIPTION_HERE",
                "prompt1_response": "YOUR_PROMPT_HERE",
                "basic": "YOUR_BASIC_PROMPT_HERE"
            }, f, indent=2)
```

### 2. Audio Preprocessing Pipeline

```python
def preprocess_audio_dataset(
    input_dir: str,
    output_dir: str,
    target_sr: int = 16000,
    target_format: str = 'wav'
):
    """
    Preprocess entire dataset for optimal performance.
    
    Args:
        input_dir: Directory containing raw audio files
        output_dir: Directory for processed audio files
        target_sr: Target sampling rate
        target_format: Target audio format
    """
    import librosa
    import soundfile as sf
    
    os.makedirs(output_dir, exist_ok=True)
    
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith(('.wav', '.mp3', '.flac', '.m4a')):
                input_path = os.path.join(root, file)
                
                # Create corresponding output path
                rel_path = os.path.relpath(root, input_dir)
                output_root = os.path.join(output_dir, rel_path)
                os.makedirs(output_root, exist_ok=True)
                
                # Process audio
                try:
                    # Load with librosa for robust format handling
                    audio, sr = librosa.load(input_path, sr=target_sr, mono=True)
                    
                    # Normalize audio
                    audio = librosa.util.normalize(audio)
                    
                    # Save in target format
                    output_filename = os.path.splitext(file)[0] + f'.{target_format}'
                    output_path = os.path.join(output_root, output_filename)
                    sf.write(output_path, audio, target_sr)
                    
                    print(f"Processed: {file} -> {output_filename}")
                    
                except Exception as e:
                    print(f"Error processing {file}: {e}")
```

### 3. Prompt Generation Pipeline

```python
def generate_prompts_for_dataset(dataset_dir: str, domain: str, llm_client=None):
    """
    Generate prompts for existing dataset.
    
    Args:
        dataset_dir: Directory containing dataset
        domain: Domain type for prompt generation
        llm_client: LLM client for prompt generation (optional)
    """
    domain_templates = {
        'financial': "This is a financial discussion covering earnings, revenue, market performance, and business metrics commonly used in corporate financial reporting.",
        'academic': "This is an academic lecture covering scientific concepts, technical terminology, and educational content from university-level courses.",
        'medical': "This is a medical discussion involving clinical terminology, patient care, treatment procedures, and healthcare-related topics.",
        'technical': "This is a technical presentation discussing engineering concepts, software development, and technology-related terminology."
    }
    
    base_prompt = domain_templates.get(domain, "This is a general discussion.")
    
    for root, dirs, files in os.walk(dataset_dir):
        json_files = [f for f in files if f.endswith('.json')]
        
        for json_file in json_files:
            json_path = os.path.join(root, json_file)
            
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            # Generate or use template prompt
            if llm_client:
                # Use LLM to generate contextual prompt
                prompt = llm_client.generate_prompt(data['text'], domain)
            else:
                # Use template
                prompt = base_prompt
            
            # Update JSON
            data['prompt1_response'] = prompt
            if 'basic' not in data:
                data['basic'] = f"{domain.title()} content"
            
            with open(json_path, 'w') as f:
                json.dump(data, f, indent=2)
            
            print(f"Updated prompts for {json_file}")
```

## Data Validation and Quality Control

### 1. Dataset Validation

```python
def validate_dataset(dataset_path: str) -> dict:
    """
    Validate dataset structure and content.
    
    Args:
        dataset_path: Path to dataset root
        
    Returns:
        Validation report dictionary
    """
    report = {
        'total_samples': 0,
        'missing_files': [],
        'invalid_json': [],
        'empty_transcriptions': [],
        'audio_issues': [],
        'splits': {}
    }
    
    for split in ['train', 'dev', 'test']:
        split_path = os.path.join(dataset_path, split)
        if not os.path.exists(split_path):
            continue
            
        split_report = {
            'samples': 0,
            'avg_audio_duration': 0,
            'avg_text_length': 0,
            'avg_prompt_length': 0
        }
        
        durations = []
        text_lengths = []
        prompt_lengths = []
        
        for root, dirs, files in os.walk(split_path):
            audio_files = [f for f in files if f.endswith(('.wav', '.mp3', '.flac', '.m4a'))]
            
            for audio_file in audio_files:
                base_name = os.path.splitext(audio_file)[0]
                json_file = base_name + '.json'
                
                audio_path = os.path.join(root, audio_file)
                json_path = os.path.join(root, json_file)
                
                # Check JSON exists
                if not os.path.exists(json_path):
                    report['missing_files'].append(json_path)
                    continue
                
                # Validate JSON
                try:
                    with open(json_path, 'r') as f:
                        data = json.load(f)
                    
                    # Check required fields
                    if not data.get('text', '').strip():
                        report['empty_transcriptions'].append(json_path)
                    
                    text_lengths.append(len(data.get('text', '')))
                    prompt_lengths.append(len(data.get('prompt1_response', '')))
                    
                except json.JSONDecodeError:
                    report['invalid_json'].append(json_path)
                    continue
                
                # Check audio
                try:
                    audio, sr = torchaudio.load(audio_path)
                    duration = audio.shape[1] / sr
                    durations.append(duration)
                    
                    # Check for issues
                    if duration < 0.5:
                        report['audio_issues'].append(f"{audio_path}: too short ({duration:.2f}s)")
                    elif duration > 30:
                        report['audio_issues'].append(f"{audio_path}: too long ({duration:.2f}s)")
                    
                except Exception as e:
                    report['audio_issues'].append(f"{audio_path}: {str(e)}")
                
                split_report['samples'] += 1
        
        # Calculate averages
        if durations:
            split_report['avg_audio_duration'] = sum(durations) / len(durations)
        if text_lengths:
            split_report['avg_text_length'] = sum(text_lengths) / len(text_lengths)
        if prompt_lengths:
            split_report['avg_prompt_length'] = sum(prompt_lengths) / len(prompt_lengths)
        
        report['splits'][split] = split_report
        report['total_samples'] += split_report['samples']
    
    return report

# Usage
report = validate_dataset('/path/to/dataset')
print(f"Total samples: {report['total_samples']}")
print(f"Issues found: {len(report['missing_files']) + len(report['invalid_json']) + len(report['audio_issues'])}")
```

### 2. Data Quality Metrics

```python
def compute_dataset_statistics(dataset: PromptWhisperDataset) -> dict:
    """Compute comprehensive dataset statistics."""
    stats = {
        'audio_durations': [],
        'text_lengths': [],
        'prompt_lengths': [],
        'vocabulary_size': set(),
        'sample_count': len(dataset)
    }
    
    for i in range(len(dataset)):
        sample = dataset[i]
        
        # Audio duration (approximate from features)
        audio_features = sample['input_features']
        duration = audio_features.shape[0] * 0.02  # 20ms per frame
        stats['audio_durations'].append(duration)
        
        # Text length
        labels = sample['labels']
        text = dataset.tokenizer.decode(labels, skip_special_tokens=True)
        stats['text_lengths'].append(len(text.split()))
        stats['vocabulary_size'].update(text.lower().split())
        
        # Prompt length
        if 'prompt' in sample:
            prompt = sample['prompt']
            prompt_text = dataset.tokenizer.decode(prompt, skip_special_tokens=True)
            stats['prompt_lengths'].append(len(prompt_text.split()))
    
    # Compute summary statistics
    summary = {
        'total_samples': stats['sample_count'],
        'avg_duration': np.mean(stats['audio_durations']),
        'avg_text_length': np.mean(stats['text_lengths']),
        'avg_prompt_length': np.mean(stats['prompt_lengths']) if stats['prompt_lengths'] else 0,
        'vocabulary_size': len(stats['vocabulary_size']),
        'duration_range': (min(stats['audio_durations']), max(stats['audio_durations'])),
        'text_length_range': (min(stats['text_lengths']), max(stats['text_lengths']))
    }
    
    return summary
```

## Performance Optimization

### 1. Efficient Data Loading

```python
# Optimized dataset initialization
dataset = PromptWhisperDataset(
    base_path="/data/dataset",
    phase="train",
    feature_extractor=feature_extractor,
    tokenizer=tokenizer,
    prompt=True
)

# Optimized data loader
data_loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=16,
    shuffle=True,
    num_workers=4,          # Parallel loading
    pin_memory=True,        # Faster GPU transfer
    prefetch_factor=2,      # Prefetch batches
    persistent_workers=True # Keep workers alive
)
```

### 2. Memory-Efficient Processing

```python
def create_memory_efficient_dataset(
    dataset_path: str,
    cache_dir: str = None,
    max_cache_size: int = 1000
):
    """Create memory-efficient dataset with caching."""
    
    class CachedPromptWhisperDataset(PromptWhisperDataset):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cache = {}
            self.cache_dir = cache_dir
            self.max_cache_size = max_cache_size
            
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
        
        def __getitem__(self, idx):
            # Check cache first
            if idx in self.cache:
                return self.cache[idx]
            
            # Load and process
            sample = super().__getitem__(idx)
            
            # Cache if under limit
            if len(self.cache) < self.max_cache_size:
                self.cache[idx] = sample
            
            return sample
    
    return CachedPromptWhisperDataset
```

## Best Practices

### 1. Data Quality Guidelines

- **Audio Quality**: Use high-quality recordings with minimal background noise
- **Transcription Accuracy**: Ensure transcriptions are accurate and properly formatted
- **Prompt Relevance**: Generate domain-specific prompts that provide useful context
- **Consistent Formatting**: Maintain consistent file naming and JSON structure
- **Balanced Splits**: Ensure representative data distribution across train/dev/test splits

### 2. Performance Tips

- **Batch Size**: Use largest batch size that fits in memory
- **Data Loading**: Use multiple workers for parallel data loading
- **Caching**: Cache preprocessed features for frequently accessed data
- **Validation**: Regularly validate data integrity during preprocessing
- **Monitoring**: Monitor data loading performance and identify bottlenecks

### 3. Troubleshooting Common Issues

#### Audio Loading Errors
```python
# Robust audio loading with error handling
def safe_load_audio(audio_path, sample_rate=16000):
    try:
        audio, sr = torchaudio.load(audio_path)
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            audio = resampler(audio)
        return audio.squeeze().numpy()
    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        # Return silence as fallback
        return np.zeros(sample_rate)
```

#### JSON Parsing Errors
```python
# Safe JSON loading
def safe_load_json(json_path):
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"Error parsing {json_path}: {e}")
        return {"text": "", "prompt1_response": "", "basic": ""}
```

This comprehensive data guide covers all aspects of data handling in the WhisperPrompt system, from basic structure to advanced optimization techniques.