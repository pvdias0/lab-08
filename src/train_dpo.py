import argparse
import inspect
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import DPOConfig, DPOTrainer


REQUIRED_COLUMNS = {"prompt", "chosen", "rejected"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DPO alignment model.")
    parser.add_argument("--model-name", required=True, help="HF model id or local path.")
    parser.add_argument("--dataset-path", required=True, help="Path to the JSONL preference dataset.")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoints and final model.")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-prompt-length", type=int, default=256)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--eval-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--bf16", action="store_true", help="Enable bf16 if supported by the GPU.")
    return parser.parse_args()


def validate_dataset_columns(dataset) -> None:
    missing = REQUIRED_COLUMNS.difference(dataset.column_names)
    extra = set(dataset.column_names).difference(REQUIRED_COLUMNS)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if extra:
        raise ValueError(
            "Dataset must contain only the columns prompt, chosen and rejected. "
            f"Found extra columns: {sorted(extra)}"
        )


def load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(model_name: str, use_bf16: bool):
    dtype = torch.bfloat16 if (use_bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
    )
    model.config.use_cache = False
    return model


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    validate_dataset_columns(dataset)

    if len(dataset) < 30:
        raise ValueError("The lab requires at least 30 preference examples.")

    split = dataset.train_test_split(test_size=args.eval_ratio, seed=args.seed)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    tokenizer = load_tokenizer(args.model_name)
    actor_model = load_model(args.model_name, use_bf16=args.bf16)
    reference_model = load_model(args.model_name, use_bf16=args.bf16)

    dpo_kwargs = dict(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        beta=args.beta,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch",
        remove_unused_columns=False,
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        bf16=args.bf16,
        max_length=args.max_length,
        report_to="none",
    )
    if "max_prompt_length" in inspect.signature(DPOConfig.__init__).parameters:
        dpo_kwargs["max_prompt_length"] = args.max_prompt_length

    training_args = DPOConfig(**dpo_kwargs)

    trainer = DPOTrainer(
        model=actor_model,
        ref_model=reference_model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print(f"Training completed. Model saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
