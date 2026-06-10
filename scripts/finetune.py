"""
QLoRA Fine-tuning Script for Phi-3 Vision on ISRO EO Image-QA Dataset.
Run on a single 16GB GPU (Google Colab A100 recommended).

Usage:
    python scripts/finetune.py --dataset data/processed/qa_dataset.json
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from loguru import logger
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)


MODEL_ID = "microsoft/Phi-3-vision-128k-instruct"


def load_dataset(dataset_path: str) -> tuple[Dataset, Dataset]:
    """Load JSON dataset and split into train/val."""
    with open(dataset_path) as f:
        records = json.load(f)

    samples = []
    for rec in records:
        img_path = Path(rec["image_path"])
        if not img_path.exists():
            logger.warning(f"Image not found, skipping: {img_path}")
            continue
        for qa in rec["qa_pairs"]:
            samples.append({
                "image_path": str(img_path),
                "category": rec.get("category", "general"),
                "question": qa["question"],
                "answer": qa["answer"],
            })

    split = int(len(samples) * 0.9)
    train_data = Dataset.from_list(samples[:split])
    val_data = Dataset.from_list(samples[split:])
    logger.info(f"Dataset loaded — train: {len(train_data)}, val: {len(val_data)}")
    return train_data, val_data


def format_sample(sample: dict, processor) -> dict:
    """Format a sample into Phi-3 Vision chat template with image."""
    image = Image.open(sample["image_path"]).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": f"<|image_1|>\n{sample['question']}",
        },
        {
            "role": "assistant",
            "content": sample["answer"],
        },
    ]
    prompt = processor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    inputs = processor(prompt, images=[image], return_tensors="pt")
    inputs["labels"] = inputs["input_ids"].clone()
    return {k: v.squeeze(0) for k, v in inputs.items()}


def main(args):
    logger.info(f"Loading base model: {MODEL_ID}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        _attn_implementation="eager",
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset, val_dataset = load_dataset(args.dataset)
    train_dataset = train_dataset.map(
        lambda s: format_sample(s, processor),
        remove_columns=train_dataset.column_names,
    )
    val_dataset = val_dataset.map(
        lambda s: format_sample(s, processor),
        remove_columns=val_dataset.column_names,
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    logger.info("Starting fine-tuning...")
    trainer.train()

    model.save_pretrained(f"{args.output_dir}/lora_adapter")
    processor.save_pretrained(f"{args.output_dir}/lora_adapter")
    logger.info(f"Fine-tuning complete. Adapter saved to {args.output_dir}/lora_adapter")
    logger.info("Next step: run scripts/quantize.py to convert to GGUF.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/processed/qa_dataset.json")
    parser.add_argument("--output_dir", default="models/phi3-vision-isro-finetuned")
    parser.add_argument("--epochs", type=int, default=3)
    main(parser.parse_args())
