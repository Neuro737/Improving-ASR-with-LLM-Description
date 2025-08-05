# Training and Fine-tuning Guide

## Overview

This guide provides comprehensive instructions for training and fine-tuning WhisperPrompt models for domain-specific automatic speech recognition. It covers everything from basic training setups to advanced optimization techniques and best practices.

## Table of Contents

1. [Training Fundamentals](#training-fundamentals)
2. [Basic Training Setup](#basic-training-setup)
3. [Advanced Training Configurations](#advanced-training-configurations)
4. [Optimization Strategies](#optimization-strategies)
5. [Monitoring and Evaluation](#monitoring-and-evaluation)
6. [Troubleshooting](#troubleshooting)
7. [Best Practices](#best-practices)

## Training Fundamentals

### Training Strategy

The WhisperPrompt system uses a **decoder-only fine-tuning** approach:

1. **Frozen Encoder**: The Whisper encoder remains frozen to preserve pre-trained audio encoding capabilities
2. **Trainable Decoder**: Only decoder parameters are updated to learn prompt integration
3. **Prompt Integration**: The model learns to use contextual prompts for better domain-specific recognition

### Key Benefits

- **Efficiency**: Faster training with fewer parameters to update
- **Stability**: Preserves robust audio encoding from pre-trained Whisper
- **Effectiveness**: Focuses learning on domain-specific improvements
- **Generalization**: Maintains performance on general speech recognition tasks

## Basic Training Setup

### 1. Environment Preparation

```bash
# Activate environment
conda activate llm-description

# Verify CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Set environment variables for optimal performance
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
```

### 2. Basic Training Script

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

def basic_training_setup():
    """Basic training configuration for getting started."""
    
    # Model configuration
    model_name = "base.en"
    data_root = "/path/to/your/data"
    output_dir = "./results/basic_training"
    
    # Initialize components
    feature_extractor = WhisperFeatureExtractor.from_pretrained(f'openai/whisper-{model_name}')
    tokenizer = WhisperTokenizer.from_pretrained(f'openai/whisper-{model_name}', language='en', task='transcribe')
    processor = WhisperProcessor.from_pretrained(f'openai/whisper-{model_name}', language='en', task='transcribe')
    
    # Load model
    model = WhisperPromptForConditionalGeneration.from_pretrained(f'openai/whisper-{model_name}')
    
    # Freeze encoder, unfreeze decoder
    for name, param in model.named_parameters():
        if 'encoder' in name:
            param.requires_grad = False
        elif 'decoder' in name:
            param.requires_grad = True
    
    # Data preparation
    train_dataset = PromptWhisperDataset(
        base_path=os.path.join(data_root, "train"),
        phase='train',
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        prompt=True
    )
    
    eval_dataset = PromptWhisperDataset(
        base_path=os.path.join(data_root, "dev"),
        phase='dev',
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        prompt=True
    )
    
    # Data collator
    data_collator = DataCollatorSpeechS2SWhitPadding(processor=processor)
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        warmup_steps=100,
        max_steps=1000,
        gradient_checkpointing=True,
        fp16=True,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        logging_steps=50,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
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
    
    return trainer

# Run training
if __name__ == "__main__":
    trainer = basic_training_setup()
    trainer.train()
    trainer.save_model("./results/basic_training/final_model")
```

### 3. Command Line Training

Use the provided training script with command-line arguments:

```bash
# Basic training with prompts
python whisper_fine.py \
    --dataset ocw \
    --model base.en \
    --batch 16 \
    --lr 1e-4 \
    --epoch 5 \
    --freeze \
    --exp-name ocw_basic_prompt

# Training with context perturbation
python whisper_fine.py \
    --dataset ocw \
    --model base.en \
    --batch 16 \
    --lr 1e-4 \
    --epoch 5 \
    --freeze \
    --random \
    --exp-name ocw_with_perturbation

# Training with basic prompts
python whisper_fine.py \
    --dataset earning \
    --model base.en \
    --batch 16 \
    --lr 1e-4 \
    --epoch 5 \
    --freeze \
    --basic \
    --exp-name earning_basic_prompts
```

## Advanced Training Configurations

### 1. Multi-GPU Training

```python
def setup_multi_gpu_training():
    """Configure training for multiple GPUs."""
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/multi_gpu",
        per_device_train_batch_size=4,  # Reduce per-device batch size
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,   # Maintain effective batch size
        learning_rate=1e-4,
        warmup_steps=100,
        max_steps=2000,
        
        # Multi-GPU specific settings
        dataloader_num_workers=8,        # More workers for data loading
        dataloader_pin_memory=True,      # Pin memory for faster transfer
        ddp_find_unused_parameters=False, # Optimize DDP
        ddp_backend="nccl",              # Use NCCL for multi-GPU
        
        # Memory optimization
        gradient_checkpointing=True,
        fp16=True,
        group_by_length=True,            # Group samples by length
        
        # Evaluation and logging
        evaluation_strategy="steps",
        eval_steps=250,
        save_steps=250,
        logging_steps=50,
        
        # Generation settings
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=1,          # Reduce beams for speed
        
        # Model selection
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        
        remove_unused_columns=False,
        report_to=["tensorboard", "wandb"],
        pos_token_id=50360
    )
    
    return training_args

# Launch multi-GPU training
# torchrun --nproc_per_node=2 train_multi_gpu.py
```

### 2. Mixed Precision Training

```python
def setup_mixed_precision_training():
    """Configure advanced mixed precision training."""
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/mixed_precision",
        
        # Mixed precision settings
        fp16=True,                       # Enable FP16
        fp16_opt_level="O1",            # Optimization level
        fp16_backend="auto",            # Auto-select backend
        
        # Gradient scaling
        gradient_checkpointing=True,
        max_grad_norm=1.0,              # Gradient clipping
        
        # Batch configuration
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        
        # Learning rate and scheduling
        learning_rate=1e-4,
        lr_scheduler_type="cosine",     # Cosine annealing
        warmup_ratio=0.1,               # 10% warmup
        
        # Training steps
        max_steps=1500,
        
        # Memory optimization
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        
        # Evaluation
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        logging_steps=25,
        
        predict_with_generate=True,
        generation_max_length=225,
        
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        
        report_to=["tensorboard"],
        pos_token_id=50360
    )
    
    return training_args
```

### 3. Advanced Learning Rate Scheduling

```python
def setup_advanced_lr_scheduling():
    """Configure advanced learning rate scheduling."""
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/advanced_lr",
        
        # Learning rate configuration
        learning_rate=2e-4,              # Higher initial LR
        lr_scheduler_type="polynomial",   # Polynomial decay
        poly_power=2.0,                  # Polynomial power
        warmup_steps=200,                # Longer warmup
        
        # Alternative scheduling options:
        # lr_scheduler_type="cosine_with_restarts"
        # lr_scheduler_type="constant_with_warmup"
        # lr_scheduler_type="linear"
        
        # Training configuration
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        max_steps=2000,
        
        # Optimization
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        max_grad_norm=1.0,
        
        # Memory and performance
        gradient_checkpointing=True,
        fp16=True,
        dataloader_num_workers=4,
        
        # Evaluation and saving
        evaluation_strategy="steps",
        eval_steps=250,
        save_steps=250,
        logging_steps=50,
        
        predict_with_generate=True,
        generation_max_length=225,
        
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=3,
        
        remove_unused_columns=False,
        report_to=["tensorboard"],
        pos_token_id=50360
    )
    
    return training_args
```

### 4. Domain Adaptation Training

```python
def setup_domain_adaptation(base_model_path, target_domain_data):
    """Configure training for domain adaptation."""
    
    # Load pre-trained model
    model = WhisperPromptForConditionalGeneration.from_pretrained(base_model_path)
    
    # Use lower learning rate for adaptation
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/domain_adaptation",
        
        # Adaptation-specific settings
        learning_rate=5e-5,              # Lower LR for fine-tuning
        warmup_steps=50,                 # Shorter warmup
        max_steps=500,                   # Fewer steps for adaptation
        
        # Conservative training
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        weight_decay=0.001,              # Lower weight decay
        
        # Frequent evaluation
        evaluation_strategy="steps",
        eval_steps=50,
        save_steps=50,
        logging_steps=10,
        
        # Memory optimization
        gradient_checkpointing=True,
        fp16=True,
        
        # Generation settings
        predict_with_generate=True,
        generation_max_length=225,
        
        # Model selection
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=5,              # Save more checkpoints
        
        remove_unused_columns=False,
        report_to=["tensorboard"],
        pos_token_id=50360
    )
    
    return model, training_args
```

## Optimization Strategies

### 1. Memory Optimization

```python
def optimize_memory_usage():
    """Strategies for reducing memory usage during training."""
    
    # 1. Gradient Checkpointing
    training_args = Seq2SeqTrainingArguments(
        gradient_checkpointing=True,     # Trade compute for memory
        fp16=True,                       # Use half precision
        dataloader_pin_memory=False,     # Disable if memory constrained
        remove_unused_columns=False,
        
        # 2. Reduce batch size, increase accumulation
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        
        # 3. Optimize data loading
        dataloader_num_workers=1,        # Reduce workers if needed
        prefetch_factor=1,               # Reduce prefetch
        
        # Other settings...
        output_dir="./results/memory_optimized",
        learning_rate=1e-4,
        max_steps=1000,
        evaluation_strategy="steps",
        eval_steps=200,
        save_steps=200,
        logging_steps=50,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        pos_token_id=50360
    )
    
    return training_args

def setup_gradient_accumulation():
    """Configure gradient accumulation for large effective batch sizes."""
    
    # Target effective batch size: 32
    # Available GPU memory allows batch size: 4
    # Required accumulation steps: 32 / 4 = 8
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/grad_accumulation",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,   # Effective batch size = 4 * 8 = 32
        
        # Adjust learning rate for effective batch size
        learning_rate=1e-4,              # May need to scale with batch size
        
        # Other optimizations
        gradient_checkpointing=True,
        fp16=True,
        max_grad_norm=1.0,
        
        max_steps=1000,
        warmup_steps=100,
        evaluation_strategy="steps",
        eval_steps=125,                  # Adjust for accumulation steps
        save_steps=125,
        logging_steps=25,
        
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        pos_token_id=50360
    )
    
    return training_args
```

### 2. Speed Optimization

```python
def optimize_training_speed():
    """Strategies for faster training."""
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/speed_optimized",
        
        # Batch and parallelization
        per_device_train_batch_size=16,  # Larger batches
        per_device_eval_batch_size=4,    # Larger eval batches
        dataloader_num_workers=8,        # More data loading workers
        dataloader_pin_memory=True,      # Pin memory for GPU transfer
        
        # Mixed precision
        fp16=True,
        
        # Efficient generation
        generation_max_length=225,
        generation_num_beams=1,          # Greedy decoding for speed
        
        # Reduced evaluation frequency
        evaluation_strategy="steps",
        eval_steps=500,                  # Less frequent evaluation
        save_steps=500,
        logging_steps=100,
        
        # Learning rate and steps
        learning_rate=1e-4,
        max_steps=1000,
        warmup_steps=50,
        
        # Other optimizations
        gradient_checkpointing=False,    # Disable if memory allows
        remove_unused_columns=False,
        group_by_length=True,            # Group similar length samples
        
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        pos_token_id=50360
    )
    
    return training_args

def setup_efficient_data_loading():
    """Configure efficient data loading."""
    
    # Custom data loader with optimizations
    from torch.utils.data import DataLoader
    
    def create_optimized_dataloader(dataset, batch_size=16):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=8,               # Parallel loading
            pin_memory=True,             # Pin memory for GPU
            prefetch_factor=4,           # Prefetch batches
            persistent_workers=True,     # Keep workers alive
            drop_last=True,              # Drop incomplete batches
            collate_fn=DataCollatorSpeechS2SWhitPadding(processor)
        )
    
    return create_optimized_dataloader
```

### 3. Stability Optimization

```python
def setup_stable_training():
    """Configure training for maximum stability."""
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/stable_training",
        
        # Conservative learning settings
        learning_rate=5e-5,              # Lower learning rate
        lr_scheduler_type="linear",      # Linear decay
        warmup_ratio=0.1,                # 10% warmup
        weight_decay=0.01,               # Regularization
        
        # Gradient management
        max_grad_norm=0.5,               # Conservative gradient clipping
        gradient_checkpointing=True,
        
        # Batch configuration
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        
        # Extended training
        max_steps=2000,                  # More training steps
        
        # Frequent monitoring
        evaluation_strategy="steps",
        eval_steps=100,                  # Frequent evaluation
        save_steps=100,
        logging_steps=25,
        
        # Conservative generation
        predict_with_generate=True,
        generation_max_length=225,
        generation_num_beams=3,          # Beam search for quality
        
        # Model selection and saving
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=5,              # Keep more checkpoints
        
        # Precision and optimization
        fp16=True,
        adam_epsilon=1e-8,
        
        remove_unused_columns=False,
        report_to=["tensorboard"],
        pos_token_id=50360
    )
    
    return training_args
```

## Monitoring and Evaluation

### 1. Training Monitoring

```python
def setup_comprehensive_monitoring():
    """Set up comprehensive training monitoring."""
    
    # TensorBoard logging
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results/monitored_training",
        logging_dir="./logs",            # TensorBoard logs
        logging_steps=25,                # Frequent logging
        report_to=["tensorboard", "wandb"],  # Multiple reporting backends
        
        # Evaluation settings
        evaluation_strategy="steps",
        eval_steps=100,
        save_steps=100,
        
        # Other training settings
        per_device_train_batch_size=8,
        learning_rate=1e-4,
        max_steps=1000,
        warmup_steps=100,
        
        gradient_checkpointing=True,
        fp16=True,
        
        predict_with_generate=True,
        generation_max_length=225,
        
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        
        remove_unused_columns=False,
        pos_token_id=50360
    )
    
    return training_args

def create_custom_callback():
    """Create custom training callback for monitoring."""
    
    from transformers import TrainerCallback
    import wandb
    
    class CustomMonitoringCallback(TrainerCallback):
        def on_log(self, args, state, control, model=None, logs=None, **kwargs):
            """Custom logging callback."""
            if logs:
                # Log additional metrics
                if 'train_loss' in logs:
                    print(f"Step {state.global_step}: Loss = {logs['train_loss']:.4f}")
                
                if 'eval_wer' in logs:
                    print(f"Step {state.global_step}: WER = {logs['eval_wer']:.2f}%")
                
                # Custom wandb logging
                if wandb.run:
                    wandb.log({
                        "custom/learning_rate": logs.get('learning_rate', 0),
                        "custom/grad_norm": logs.get('grad_norm', 0),
                    }, step=state.global_step)
        
        def on_evaluate(self, args, state, control, model=None, logs=None, **kwargs):
            """Custom evaluation callback."""
            if logs and 'eval_wer' in logs:
                wer = logs['eval_wer']
                print(f"Evaluation at step {state.global_step}: WER = {wer:.2f}%")
                
                # Early stopping based on WER
                if wer < 5.0:  # Stop if WER is very low
                    control.should_training_stop = True
                    print("Early stopping: Target WER achieved!")
    
    return CustomMonitoringCallback()
```

### 2. Evaluation Strategies

```python
def setup_comprehensive_evaluation():
    """Set up comprehensive evaluation during training."""
    
    def compute_detailed_metrics(eval_pred):
        """Compute detailed evaluation metrics."""
        predictions, labels = eval_pred
        
        # Decode predictions and labels
        tokenizer = WhisperTokenizer.from_pretrained('openai/whisper-base', language='en', task='transcribe')
        
        # Handle prompt cutting (similar to compute_wer)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        
        # Normalize text
        from utils_prompt import BasicTextNormalizer
        normalizer = BasicTextNormalizer()
        
        normalized_preds = [normalizer(pred) for pred in decoded_preds]
        normalized_labels = [normalizer(label) for label in decoded_labels]
        
        # Compute WER
        import jiwer
        wer = jiwer.wer(normalized_labels, normalized_preds)
        
        # Compute additional metrics
        cer = jiwer.cer(normalized_labels, normalized_preds)  # Character Error Rate
        
        # Word-level statistics
        total_words = sum(len(label.split()) for label in normalized_labels)
        total_chars = sum(len(label) for label in normalized_labels)
        
        return {
            'wer': wer * 100,           # Convert to percentage
            'cer': cer * 100,           # Convert to percentage
            'total_words': total_words,
            'total_chars': total_chars,
            'avg_pred_length': sum(len(pred.split()) for pred in normalized_preds) / len(normalized_preds),
            'avg_label_length': sum(len(label.split()) for label in normalized_labels) / len(normalized_labels)
        }
    
    return compute_detailed_metrics

def evaluate_on_multiple_datasets():
    """Evaluate model on multiple test datasets."""
    
    def multi_dataset_evaluation(trainer, model_path):
        """Evaluate trained model on multiple datasets."""
        
        datasets = {
            'earnings_call': '/data/earnings_call/test',
            'ocw_lectures': '/data/ocw/test',
            'general_speech': '/data/general/test'
        }
        
        results = {}
        
        for dataset_name, dataset_path in datasets.items():
            print(f"Evaluating on {dataset_name}...")
            
            # Load dataset
            test_dataset = PromptWhisperDataset(
                base_path=dataset_path,
                phase='test',
                feature_extractor=trainer.feature_extractor,
                tokenizer=trainer.tokenizer,
                prompt=True
            )
            
            # Evaluate
            eval_results = trainer.evaluate(test_dataset)
            results[dataset_name] = eval_results
            
            print(f"{dataset_name} WER: {eval_results['eval_wer']:.2f}%")
        
        return results
    
    return multi_dataset_evaluation
```

### 3. Performance Analysis

```python
def analyze_training_performance():
    """Analyze training performance and convergence."""
    
    import matplotlib.pyplot as plt
    import pandas as pd
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    
    def plot_training_curves(log_dir):
        """Plot training curves from TensorBoard logs."""
        
        # Load TensorBoard logs
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        
        # Extract metrics
        train_loss = pd.DataFrame(event_acc.Scalars('train/loss'))
        eval_wer = pd.DataFrame(event_acc.Scalars('eval/wer'))
        learning_rate = pd.DataFrame(event_acc.Scalars('train/learning_rate'))
        
        # Create plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training loss
        axes[0, 0].plot(train_loss['step'], train_loss['value'])
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        
        # Evaluation WER
        axes[0, 1].plot(eval_wer['step'], eval_wer['value'])
        axes[0, 1].set_title('Evaluation WER')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('WER (%)')
        
        # Learning rate
        axes[1, 0].plot(learning_rate['step'], learning_rate['value'])
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('Learning Rate')
        
        # WER improvement
        if len(eval_wer) > 1:
            improvement = eval_wer['value'].iloc[0] - eval_wer['value']
            axes[1, 1].plot(eval_wer['step'], improvement)
            axes[1, 1].set_title('WER Improvement')
            axes[1, 1].set_xlabel('Step')
            axes[1, 1].set_ylabel('WER Reduction (%)')
        
        plt.tight_layout()
        plt.savefig('training_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def analyze_convergence(log_dir):
        """Analyze training convergence characteristics."""
        
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        
        # Extract evaluation WER
        eval_wer = pd.DataFrame(event_acc.Scalars('eval/wer'))
        
        if len(eval_wer) < 5:
            print("Insufficient data for convergence analysis")
            return
        
        # Calculate convergence metrics
        initial_wer = eval_wer['value'].iloc[0]
        final_wer = eval_wer['value'].iloc[-1]
        best_wer = eval_wer['value'].min()
        
        # Find convergence point (when improvement becomes minimal)
        wer_diff = eval_wer['value'].diff().abs()
        convergence_threshold = 0.1  # 0.1% WER change
        convergence_steps = eval_wer[wer_diff < convergence_threshold]['step'].iloc[0] if len(eval_wer[wer_diff < convergence_threshold]) > 0 else eval_wer['step'].iloc[-1]
        
        print("Convergence Analysis:")
        print(f"Initial WER: {initial_wer:.2f}%")
        print(f"Final WER: {final_wer:.2f}%")
        print(f"Best WER: {best_wer:.2f}%")
        print(f"Total improvement: {initial_wer - final_wer:.2f}%")
        print(f"Convergence at step: {convergence_steps}")
        
        return {
            'initial_wer': initial_wer,
            'final_wer': final_wer,
            'best_wer': best_wer,
            'improvement': initial_wer - final_wer,
            'convergence_step': convergence_steps
        }
    
    return plot_training_curves, analyze_convergence
```

## Troubleshooting

### 1. Common Training Issues

#### Out of Memory Errors

```python
def handle_oom_errors():
    """Strategies for handling out-of-memory errors."""
    
    # Solution 1: Reduce batch size and increase accumulation
    training_args_oom_fix1 = Seq2SeqTrainingArguments(
        per_device_train_batch_size=1,    # Minimum batch size
        gradient_accumulation_steps=32,   # Maintain effective batch size
        gradient_checkpointing=True,      # Enable checkpointing
        fp16=True,                        # Use mixed precision
        dataloader_pin_memory=False,      # Disable pin memory
        remove_unused_columns=False,
        # ... other args
    )
    
    # Solution 2: Reduce sequence length
    def create_short_sequence_dataset():
        # Modify dataset to return shorter sequences
        class ShortSequenceDataset(PromptWhisperDataset):
            def __getitem__(self, idx):
                sample = super().__getitem__(idx)
                
                # Truncate audio features
                max_audio_length = 1500  # Reduce from default
                if sample['input_features'].shape[0] > max_audio_length:
                    sample['input_features'] = sample['input_features'][:max_audio_length]
                
                # Truncate text
                max_text_length = 150    # Reduce from default
                if len(sample['labels']) > max_text_length:
                    sample['labels'] = sample['labels'][:max_text_length]
                
                return sample
        
        return ShortSequenceDataset
    
    # Solution 3: Model sharding (for very large models)
    def setup_model_sharding():
        from accelerate import init_empty_weights, load_checkpoint_and_dispatch
        
        # Load model with sharding
        with init_empty_weights():
            model = WhisperPromptForConditionalGeneration.from_pretrained(
                'openai/whisper-base',
                torch_dtype=torch.float16
            )
        
        # Dispatch model across available GPUs
        model = load_checkpoint_and_dispatch(
            model,
            checkpoint='openai/whisper-base',
            device_map="auto"
        )
        
        return model
    
    return training_args_oom_fix1, create_short_sequence_dataset, setup_model_sharding
```

#### Slow Training

```python
def diagnose_slow_training():
    """Diagnose and fix slow training issues."""
    
    import time
    import psutil
    import GPUtil
    
    def profile_training_step(trainer, data_loader):
        """Profile a single training step."""
        
        model = trainer.model
        optimizer = trainer.optimizer
        
        # Get a batch
        batch = next(iter(data_loader))
        batch = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        
        # Profile forward pass
        start_time = time.time()
        with torch.cuda.amp.autocast():
            outputs = model(**batch)
            loss = outputs.loss
        forward_time = time.time() - start_time
        
        # Profile backward pass
        start_time = time.time()
        loss.backward()
        backward_time = time.time() - start_time
        
        # Profile optimizer step
        start_time = time.time()
        optimizer.step()
        optimizer.zero_grad()
        optimizer_time = time.time() - start_time
        
        print(f"Forward pass: {forward_time:.3f}s")
        print(f"Backward pass: {backward_time:.3f}s")
        print(f"Optimizer step: {optimizer_time:.3f}s")
        print(f"Total step time: {forward_time + backward_time + optimizer_time:.3f}s")
        
        # Check resource utilization
        cpu_percent = psutil.cpu_percent()
        memory_percent = psutil.virtual_memory().percent
        
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            gpu_util = gpu.load * 100
            gpu_memory = (gpu.memoryUsed / gpu.memoryTotal) * 100
            print(f"GPU Utilization: {gpu_util:.1f}%")
            print(f"GPU Memory: {gpu_memory:.1f}%")
        
        print(f"CPU Utilization: {cpu_percent:.1f}%")
        print(f"RAM Usage: {memory_percent:.1f}%")
    
    def optimize_data_loading():
        """Optimize data loading for speed."""
        
        # Optimized data loader settings
        optimized_settings = {
            'batch_size': 16,
            'num_workers': min(8, psutil.cpu_count()),
            'pin_memory': True,
            'prefetch_factor': 4,
            'persistent_workers': True,
            'drop_last': True
        }
        
        print("Optimized DataLoader settings:")
        for key, value in optimized_settings.items():
            print(f"  {key}: {value}")
        
        return optimized_settings
    
    return profile_training_step, optimize_data_loading
```

#### Convergence Issues

```python
def fix_convergence_issues():
    """Strategies for fixing convergence problems."""
    
    # Issue 1: Learning rate too high
    def setup_conservative_lr():
        return Seq2SeqTrainingArguments(
            learning_rate=5e-5,          # Lower learning rate
            lr_scheduler_type="linear",   # Linear decay
            warmup_ratio=0.2,            # Longer warmup
            weight_decay=0.01,           # Add regularization
            max_grad_norm=0.5,           # Conservative gradient clipping
            # ... other args
        )
    
    # Issue 2: Insufficient training data
    def setup_data_augmentation():
        """Set up data augmentation for small datasets."""
        
        class AugmentedPromptWhisperDataset(PromptWhisperDataset):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.augment_prob = 0.3
            
            def __getitem__(self, idx):
                sample = super().__getitem__(idx)
                
                # Audio augmentation (speed perturbation)
                if torch.rand(1) < self.augment_prob and 'train' in self.phase:
                    speed_factor = torch.uniform(0.9, 1.1, (1,)).item()
                    # Apply speed perturbation to features
                    # (This is a simplified example)
                    features = sample['input_features']
                    if speed_factor != 1.0:
                        new_length = int(features.shape[0] * speed_factor)
                        features = torch.nn.functional.interpolate(
                            features.unsqueeze(0).unsqueeze(0),
                            size=new_length,
                            mode='linear'
                        ).squeeze()
                        sample['input_features'] = features
                
                return sample
        
        return AugmentedPromptWhisperDataset
    
    # Issue 3: Poor prompt quality
    def validate_prompt_quality(dataset):
        """Validate prompt quality in dataset."""
        
        prompt_lengths = []
        prompt_relevance_scores = []
        
        for i in range(min(100, len(dataset))):  # Sample first 100
            sample = dataset[i]
            
            if 'prompt' in sample:
                prompt_text = dataset.tokenizer.decode(sample['prompt'], skip_special_tokens=True)
                label_text = dataset.tokenizer.decode(sample['labels'], skip_special_tokens=True)
                
                prompt_lengths.append(len(prompt_text.split()))
                
                # Simple relevance check (word overlap)
                prompt_words = set(prompt_text.lower().split())
                label_words = set(label_text.lower().split())
                overlap = len(prompt_words.intersection(label_words))
                relevance = overlap / max(len(prompt_words), 1)
                prompt_relevance_scores.append(relevance)
        
        avg_length = sum(prompt_lengths) / len(prompt_lengths)
        avg_relevance = sum(prompt_relevance_scores) / len(prompt_relevance_scores)
        
        print(f"Average prompt length: {avg_length:.1f} words")
        print(f"Average prompt relevance: {avg_relevance:.3f}")
        
        if avg_length < 10:
            print("Warning: Prompts may be too short")
        if avg_length > 50:
            print("Warning: Prompts may be too long")
        if avg_relevance < 0.1:
            print("Warning: Prompts may not be relevant to content")
        
        return avg_length, avg_relevance
    
    return setup_conservative_lr, setup_data_augmentation, validate_prompt_quality
```

### 2. Performance Debugging

```python
def debug_training_performance():
    """Debug training performance issues."""
    
    import torch.profiler
    
    def profile_with_pytorch_profiler(trainer):
        """Use PyTorch profiler to identify bottlenecks."""
        
        def trace_handler(prof):
            print(prof.key_averages().table(
                sort_by="self_cuda_time_total", 
                row_limit=10
            ))
            prof.export_chrome_trace("trace.json")
        
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=1,
                warmup=1,
                active=2
            ),
            on_trace_ready=trace_handler
        ) as prof:
            # Run a few training steps
            for step in range(4):
                trainer.train_step()
                prof.step()
    
    def check_data_loading_bottleneck(data_loader):
        """Check if data loading is a bottleneck."""
        
        import time
        
        print("Testing data loading speed...")
        
        start_time = time.time()
        for i, batch in enumerate(data_loader):
            if i >= 10:  # Test first 10 batches
                break
        
        end_time = time.time()
        avg_time_per_batch = (end_time - start_time) / 10
        
        print(f"Average time per batch: {avg_time_per_batch:.3f}s")
        
        if avg_time_per_batch > 1.0:
            print("Data loading may be a bottleneck. Consider:")
            print("- Increasing num_workers")
            print("- Enabling pin_memory")
            print("- Preprocessing and caching data")
    
    def monitor_gpu_utilization():
        """Monitor GPU utilization during training."""
        
        import threading
        import time
        
        def gpu_monitor():
            while True:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]
                    print(f"GPU Util: {gpu.load*100:.1f}%, "
                          f"GPU Mem: {(gpu.memoryUsed/gpu.memoryTotal)*100:.1f}%")
                time.sleep(5)
        
        monitor_thread = threading.Thread(target=gpu_monitor, daemon=True)
        monitor_thread.start()
        
        return monitor_thread
    
    return profile_with_pytorch_profiler, check_data_loading_bottleneck, monitor_gpu_utilization
```

## Best Practices

### 1. Training Best Practices

```python
def training_best_practices():
    """Comprehensive training best practices."""
    
    best_practices = {
        'data_preparation': [
            "Validate dataset quality before training",
            "Ensure balanced data splits",
            "Use consistent audio preprocessing",
            "Generate high-quality domain-specific prompts",
            "Implement data augmentation for small datasets"
        ],
        
        'model_configuration': [
            "Start with decoder-only fine-tuning",
            "Use appropriate model size for your data",
            "Enable gradient checkpointing for memory efficiency",
            "Use mixed precision training (FP16)",
            "Set reasonable generation parameters"
        ],
        
        'training_setup': [
            "Use appropriate learning rate (1e-4 to 5e-5)",
            "Implement proper warmup (10-20% of total steps)",
            "Use gradient clipping (max_grad_norm=1.0)",
            "Enable early stopping based on validation WER",
            "Save multiple checkpoints for model selection"
        ],
        
        'monitoring': [
            "Monitor training loss and validation WER",
            "Use TensorBoard or Wandb for visualization",
            "Implement custom callbacks for detailed monitoring",
            "Regular evaluation on held-out test sets",
            "Monitor resource utilization (GPU, CPU, memory)"
        ],
        
        'optimization': [
            "Use largest batch size that fits in memory",
            "Optimize data loading with multiple workers",
            "Enable persistent workers for efficiency",
            "Use gradient accumulation for effective large batches",
            "Profile training to identify bottlenecks"
        ]
    }
    
    print("Training Best Practices:")
    for category, practices in best_practices.items():
        print(f"\n{category.replace('_', ' ').title()}:")
        for practice in practices:
            print(f"  • {practice}")
    
    return best_practices
```

### 2. Hyperparameter Guidelines

```python
def hyperparameter_guidelines():
    """Guidelines for hyperparameter selection."""
    
    guidelines = {
        'learning_rate': {
            'decoder_only_finetuning': '1e-4 to 5e-5',
            'full_finetuning': '5e-5 to 1e-5',
            'domain_adaptation': '1e-5 to 5e-6',
            'notes': 'Lower LR for smaller datasets or domain adaptation'
        },
        
        'batch_size': {
            'small_gpu_memory': '1-4 per device',
            'medium_gpu_memory': '8-16 per device',
            'large_gpu_memory': '16-32 per device',
            'effective_batch_size': '32-128 (use gradient accumulation)',
            'notes': 'Adjust based on available GPU memory'
        },
        
        'training_steps': {
            'small_dataset': '500-1000 steps',
            'medium_dataset': '1000-2000 steps',
            'large_dataset': '2000-5000 steps',
            'domain_adaptation': '200-500 steps',
            'notes': 'Monitor validation WER for early stopping'
        },
        
        'warmup': {
            'warmup_steps': '50-200 steps',
            'warmup_ratio': '0.1-0.2 of total steps',
            'notes': 'Longer warmup for larger learning rates'
        },
        
        'regularization': {
            'weight_decay': '0.01-0.001',
            'max_grad_norm': '0.5-1.0',
            'dropout': 'Use model defaults',
            'notes': 'Increase regularization for overfitting'
        }
    }
    
    print("Hyperparameter Guidelines:")
    for param, values in guidelines.items():
        print(f"\n{param.replace('_', ' ').title()}:")
        for key, value in values.items():
            if key != 'notes':
                print(f"  {key}: {value}")
        if 'notes' in values:
            print(f"  Notes: {values['notes']}")
    
    return guidelines
```

### 3. Experiment Management

```python
def setup_experiment_management():
    """Set up experiment tracking and management."""
    
    import json
    import datetime
    from pathlib import Path
    
    class ExperimentManager:
        def __init__(self, base_dir="./experiments"):
            self.base_dir = Path(base_dir)
            self.base_dir.mkdir(exist_ok=True)
            
        def create_experiment(self, name, config):
            """Create new experiment with configuration."""
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            exp_name = f"{timestamp}_{name}"
            exp_dir = self.base_dir / exp_name
            exp_dir.mkdir(exist_ok=True)
            
            # Save configuration
            config_path = exp_dir / "config.json"
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=2)
            
            # Create subdirectories
            (exp_dir / "checkpoints").mkdir(exist_ok=True)
            (exp_dir / "logs").mkdir(exist_ok=True)
            (exp_dir / "results").mkdir(exist_ok=True)
            
            print(f"Created experiment: {exp_name}")
            return exp_dir
        
        def log_results(self, exp_dir, results):
            """Log experiment results."""
            results_path = exp_dir / "results" / "final_results.json"
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
        
        def compare_experiments(self):
            """Compare results across experiments."""
            experiments = []
            
            for exp_dir in self.base_dir.iterdir():
                if exp_dir.is_dir():
                    results_path = exp_dir / "results" / "final_results.json"
                    if results_path.exists():
                        with open(results_path, 'r') as f:
                            results = json.load(f)
                        
                        config_path = exp_dir / "config.json"
                        with open(config_path, 'r') as f:
                            config = json.load(f)
                        
                        experiments.append({
                            'name': exp_dir.name,
                            'config': config,
                            'results': results
                        })
            
            # Sort by WER
            experiments.sort(key=lambda x: x['results'].get('eval_wer', float('inf')))
            
            print("Experiment Comparison (sorted by WER):")
            print("-" * 80)
            for exp in experiments:
                wer = exp['results'].get('eval_wer', 'N/A')
                lr = exp['config'].get('learning_rate', 'N/A')
                batch_size = exp['config'].get('per_device_train_batch_size', 'N/A')
                print(f"{exp['name'][:40]:40s} WER: {wer:6.2f}% LR: {lr} BS: {batch_size}")
            
            return experiments
    
    # Example usage
    def run_managed_experiment():
        """Example of running a managed experiment."""
        
        manager = ExperimentManager()
        
        # Experiment configuration
        config = {
            'model_name': 'base.en',
            'dataset': 'ocw',
            'learning_rate': 1e-4,
            'per_device_train_batch_size': 8,
            'max_steps': 1000,
            'use_prompts': True,
            'freeze_encoder': True
        }
        
        # Create experiment
        exp_dir = manager.create_experiment("ocw_prompt_training", config)
        
        # Update training args to use experiment directory
        training_args = Seq2SeqTrainingArguments(
            output_dir=str(exp_dir / "checkpoints"),
            logging_dir=str(exp_dir / "logs"),
            **{k: v for k, v in config.items() if k in [
                'learning_rate', 'per_device_train_batch_size', 'max_steps'
            ]}
        )
        
        return manager, exp_dir, training_args
    
    return ExperimentManager, run_managed_experiment
```

This comprehensive training guide covers all aspects of training WhisperPrompt models, from basic setups to advanced optimization strategies. Use it as a reference for achieving optimal performance in your domain-specific ASR tasks.