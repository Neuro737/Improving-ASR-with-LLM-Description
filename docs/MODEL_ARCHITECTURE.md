# Model Architecture Documentation

## Overview

This document describes the architecture of the **WhisperPrompt** model, a modified version of OpenAI's Whisper that incorporates contextual prompts to improve domain-specific automatic speech recognition (ASR). The model extends the standard Whisper architecture with prompt-aware components that enable better recognition of domain-specific terminology.

## Base Whisper Architecture

### Standard Whisper Components

The base Whisper model consists of:

1. **Encoder**: Processes log-mel spectrogram features
2. **Decoder**: Generates text tokens autoregressively
3. **Feature Extractor**: Converts audio to log-mel spectrograms
4. **Tokenizer**: Handles text encoding/decoding

```
Audio → Feature Extractor → Encoder → Decoder → Text
                              ↑         ↑
                         Attention   Attention
```

## WhisperPrompt Architecture

### Key Modifications

The WhisperPrompt model introduces several architectural changes:

#### 1. Prompt-Enhanced Decoder

**Location**: `transformers_prompt/models/whisper/modeling_whisper.py:3518`

The main modification is in the decoder, which now accepts contextual prompts:

```python
class WhisperPromptForConditionalGeneration(WhisperPreTrainedModel):
    def forward(
        self,
        input_features: Optional[torch.FloatTensor] = None,
        decoder_prompts_ids: Optional[torch.LongTensor] = None,  # New parameter
        prompts: Optional[torch.LongTensor] = None,              # New parameter
        # ... other parameters
    ):
```

#### 2. Prompt Integration Mechanism

The model integrates prompts at the decoder level through:

**A. Prompt Tokenization**
- Prompts are tokenized using the same tokenizer as the target text
- Special tokens separate prompts from the actual transcription
- Maximum prompt length is limited to 190 tokens

**B. Concatenated Input Sequence**
```
[PROMPT_TOKENS] + [SEPARATOR_TOKEN] + [TARGET_TOKENS]
```

**C. Attention Masking**
- Prompts are visible to all decoder positions
- Target tokens can attend to prompts but not future target tokens
- Standard causal masking is preserved for target sequence

### Architecture Diagram

```
                    Audio Input
                        ↓
              ┌─────────────────────┐
              │  Feature Extractor  │
              │   (Log-mel Spec)    │
              └─────────────────────┘
                        ↓
              ┌─────────────────────┐
              │      Encoder        │
              │   (Transformer)     │
              └─────────────────────┘
                        ↓
                 Encoder Outputs
                        ↓
    ┌─────────────────────────────────────────┐
    │              Decoder                    │
    │                                         │
    │  ┌─────────────┐    ┌─────────────┐    │
    │  │   Prompt    │    │   Target     │    │
    │  │  Embedding  │    │  Embedding   │    │
    │  └─────────────┘    └─────────────┘    │
    │         ↓                   ↓          │
    │  ┌─────────────────────────────────┐    │
    │  │      Concatenated Input         │    │
    │  │  [PROMPT] + [SEP] + [TARGET]    │    │
    │  └─────────────────────────────────┘    │
    │                 ↓                       │
    │  ┌─────────────────────────────────┐    │
    │  │     Multi-Head Attention        │    │
    │  │    (with Prompt Awareness)      │    │
    │  └─────────────────────────────────┘    │
    │                 ↓                       │
    │  ┌─────────────────────────────────┐    │
    │  │       Feed Forward              │    │
    │  └─────────────────────────────────┘    │
    └─────────────────────────────────────────┘
                        ↓
              ┌─────────────────────┐
              │    Output Layer     │
              │   (Vocabulary)      │
              └─────────────────────┘
                        ↓
                  Text Output
```

## Detailed Component Analysis

### 1. WhisperPromptEncoder

**Location**: `transformers_prompt/models/whisper/modeling_whisper.py:2925`

The encoder remains largely unchanged from the base Whisper model:

```python
class WhisperPromptEncoder(WhisperPreTrainedModel):
    def __init__(self, config: WhisperConfig):
        super().__init__(config)
        self.conv1 = nn.Conv1d(config.num_mel_bins, config.d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(config.d_model, config.d_model, kernel_size=3, stride=2, padding=1)
        self.layers = nn.ModuleList([WhisperPromptEncoderLayer(config) for _ in range(config.encoder_layers)])
        # ... initialization code
```

**Key Features**:
- Processes log-mel spectrogram features
- Uses standard transformer encoder layers
- Generates contextual representations of audio

### 2. WhisperPromptDecoder

**Location**: `transformers_prompt/models/whisper/modeling_whisper.py:3078`

The decoder is significantly modified to handle prompts:

```python
class WhisperPromptDecoder(WhisperPreTrainedModel):
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        prompt_ids: torch.LongTensor = None,  # New parameter
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        # ... other parameters
    ):
```

**Key Modifications**:

#### A. Input Processing
```python
# Combine prompts with target tokens
if prompt_ids is not None:
    # Concatenate prompt and target sequences
    combined_input_ids = torch.cat([prompt_ids, separator_token, input_ids], dim=1)
    
    # Adjust attention masks
    prompt_attention = torch.ones_like(prompt_ids)
    combined_attention_mask = torch.cat([prompt_attention, attention_mask], dim=1)
```

#### B. Position Embeddings
```python
# Extended position embeddings for prompt + target
position_ids = torch.arange(combined_input_ids.size(1), device=device)
position_embeddings = self.embed_positions(position_ids)
```

#### C. Attention Mechanism
The attention mechanism is modified to handle the prompt-target structure:

```python
# Causal mask with prompt visibility
causal_mask = self._make_causal_mask(
    input_shape=combined_input_ids.shape,
    prompt_length=prompt_ids.size(1) if prompt_ids is not None else 0
)
```

### 3. WhisperPromptDecoderLayer

**Location**: `transformers_prompt/models/whisper/modeling_whisper.py:2804`

Individual decoder layers are enhanced with prompt-aware attention:

```python
class WhisperPromptDecoderLayer(nn.Module):
    def __init__(self, config: WhisperConfig):
        super().__init__(config)
        self.self_attn = WhisperAttention(
            embed_dim=config.d_model,
            num_heads=config.decoder_attention_heads,
            is_decoder=True,
            is_causal=True,
        )
        # ... other components
```

**Attention Pattern**:
```
Target Token Positions:  0  1  2  3  4  5  6  7  8
Prompt Positions:       [P][P][P][S]
Target Positions:                   [T][T][T][T][T]

Attention Matrix:
P P P S T T T T T
P ✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗ ✗  [P] can see other prompts
P ✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗ ✗  [P] can see other prompts  
P ✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗ ✗  [P] can see other prompts
S ✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗ ✗  [S] separator
T ✓ ✓ ✓ ✓ ✓ ✗ ✗ ✗ ✗  [T] can see prompts + past targets
T ✓ ✓ ✓ ✓ ✓ ✓ ✗ ✗ ✗  [T] can see prompts + past targets
T ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✗ ✗  [T] can see prompts + past targets
T ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✗  [T] can see prompts + past targets
T ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓  [T] can see prompts + past targets
```

## Training Methodology

### 1. Decoder-Only Fine-tuning

The training strategy focuses on decoder-only fine-tuning:

```python
# Freeze encoder parameters
for name, param in model.named_parameters():
    if 'encoder' in name:
        param.requires_grad = False
    elif 'decoder' in name:
        param.requires_grad = True
```

**Benefits**:
- Preserves pre-trained audio encoding capabilities
- Reduces computational requirements
- Focuses learning on prompt integration

### 2. Context Perturbation

During training, context perturbation is applied:

```python
# Random prompt selection with 5% probability
if self.random_prompt and 'train' in self.phase:
    if torch.rand([]) < 0.05:
        encoded_prompt = self.tokenizer.encode(random_prompt.lower())
    else:
        encoded_prompt = self.tokenizer.encode(prompt.lower())
```

**Purpose**:
- Improves model robustness
- Prevents overfitting to specific prompts
- Enhances generalization capabilities

### 3. Loss Computation

The loss is computed only on target tokens, excluding prompts:

```python
# Mask prompt tokens in loss computation
labels = labels_batch['input_ids'].masked_fill(
    labels_batch.attention_mask.ne(1), -100
)

# Exclude prompt tokens from loss
if prompts is not None:
    prompt_length = prompts.size(1)
    labels = labels[:, prompt_length+1:]  # +1 for separator token
```

## Prompt Design and Generation

### 1. LLM-Generated Prompts

Prompts are generated using large language models with domain-specific instructions:

**Example for Financial Domain**:
```
Input: "Our quarterly revenue increased by fifteen percent"
Prompt: "This is an earnings call discussion focusing on financial metrics, 
         quarterly performance, revenue figures, and business growth indicators 
         commonly used in corporate financial reporting."
```

**Example for Academic Domain**:
```
Input: "The photosynthesis process converts carbon dioxide"
Prompt: "This is an academic biology lecture covering photosynthesis, 
         biochemical processes, cellular metabolism, and plant biology 
         concepts typically found in university-level science courses."
```

### 2. Prompt Structure

Effective prompts follow a structured format:

1. **Domain Identification**: "This is a [domain] [type]"
2. **Content Description**: "covering [topics]"
3. **Context Specification**: "commonly used in [context]"

### 3. Prompt Length Optimization

Prompts are optimized for length:
- Maximum 190 tokens to prevent memory issues
- Truncation preserves most important information
- Balance between context and efficiency

## Performance Characteristics

### 1. Memory Usage

The prompt-enhanced model has increased memory requirements:

**Memory Breakdown**:
- Base model parameters: ~244M (base.en)
- Additional prompt processing: ~5-10% overhead
- Sequence length increase: Proportional to prompt length

**Optimization Strategies**:
- Gradient checkpointing
- Mixed precision training (FP16)
- Efficient attention implementation

### 2. Computational Complexity

**Training Complexity**:
- Time: O(n × (L_prompt + L_target)²) where n = batch_size
- Space: O(n × (L_prompt + L_target) × d_model)

**Inference Complexity**:
- Similar to base Whisper with prompt preprocessing overhead
- Cached prompt representations for repeated use

### 3. Convergence Properties

**Training Characteristics**:
- Faster convergence than full fine-tuning
- Stable training with frozen encoder
- Effective learning rate: 1e-4 to 5e-5

## Implementation Details

### 1. Special Tokens

The model uses special tokens for prompt separation:

```python
# Special token for prompt-target separation
SEPARATOR_TOKEN = "<|startofprev|>"
separator_token_id = tokenizer.convert_tokens_to_ids(SEPARATOR_TOKEN)
```

### 2. Data Collation

Custom data collator handles prompt-target concatenation:

```python
class DataCollatorSpeechS2SWhitPadding:
    def __call__(self, features):
        # Combine prompts with labels
        if features[0]['prompt'].numel() > 0:
            combined_ids = prompt_ids + [separator_token_id] + label_ids
            # Handle padding and attention masks
            # ...
```

### 3. Generation Process

During inference, the model generates text considering prompts:

```python
# Generation with prompt context
generated_ids = model.generate(
    input_features=audio_features,
    decoder_prompts_ids=prompt_ids,
    max_length=225,
    num_beams=5,
    early_stopping=True
)

# Extract only target tokens (exclude prompt)
target_ids = generated_ids[:, prompt_length+1:]
transcription = tokenizer.decode(target_ids, skip_special_tokens=True)
```

## Comparison with Base Whisper

### Architectural Differences

| Component | Base Whisper | WhisperPrompt |
|-----------|--------------|---------------|
| Encoder | Standard | Unchanged |
| Decoder Input | Target tokens only | Prompt + Target tokens |
| Attention | Causal masking | Prompt-aware causal masking |
| Training | Full model | Decoder-only |
| Context | Audio only | Audio + Textual prompts |

### Performance Improvements

**Domain-Specific Recognition**:
- Earnings Call: 16.39% → 15.15% WER (base.en)
- OCW Academic: 11.98% → 9.67% WER (base.en)

**Key Benefits**:
- Better handling of technical terminology
- Improved proper noun recognition
- Domain adaptation without full retraining
- Maintained generalization capabilities

## Future Enhancements

### 1. Multi-Modal Prompts

Potential extensions could include:
- Visual prompts for video content
- Speaker identification prompts
- Temporal context prompts

### 2. Dynamic Prompt Selection

Advanced prompt selection strategies:
- Confidence-based prompt weighting
- Hierarchical prompt structures
- Adaptive prompt length

### 3. Prompt Optimization

Automated prompt optimization:
- Gradient-based prompt tuning
- Reinforcement learning for prompt selection
- Meta-learning for domain adaptation

This architecture enables significant improvements in domain-specific ASR while maintaining the robustness and generalization capabilities of the base Whisper model.