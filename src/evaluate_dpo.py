import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a DPO-aligned model.")
    parser.add_argument("--model-path", required=True, help="Path to the trained model.")
    parser.add_argument("--dataset-path", required=True, help="Path to the JSONL preference dataset.")
    parser.add_argument("--sample-index", type=int, default=0, help="Index of the sample to evaluate.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    return parser.parse_args()


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def prepare_model_and_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model, tokenizer, device


def average_completion_logprob(model, tokenizer, prompt: str, completion: str, device: torch.device) -> float:
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    full_ids = tokenizer(prompt + completion, add_special_tokens=False, return_tensors="pt")

    input_ids = full_ids["input_ids"].to(device)
    attention_mask = full_ids["attention_mask"].to(device)
    prompt_len = prompt_ids["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        log_probs = F.log_softmax(outputs.logits[:, :-1, :], dim=-1)
        target_ids = input_ids[:, 1:]

        completion_start = max(prompt_len - 1, 0)
        completion_log_probs = log_probs[:, completion_start:, :]
        completion_targets = target_ids[:, completion_start:]

        token_scores = completion_log_probs.gather(dim=-1, index=completion_targets.unsqueeze(-1)).squeeze(-1)
        return token_scores.mean().item()


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int, device: torch.device) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    args = parse_args()

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    samples = load_jsonl(dataset_path)
    if args.sample_index < 0 or args.sample_index >= len(samples):
        raise IndexError(f"sample-index must be between 0 and {len(samples) - 1}")

    sample = samples[args.sample_index]
    prompt = sample["prompt"]
    chosen = sample["chosen"]
    rejected = sample["rejected"]

    model, tokenizer, device = prepare_model_and_tokenizer(args.model_path)

    generated = generate_response(model, tokenizer, prompt, args.max_new_tokens, device)
    chosen_score = average_completion_logprob(model, tokenizer, prompt, chosen, device)
    rejected_score = average_completion_logprob(model, tokenizer, prompt, rejected, device)

    print("PROMPT:")
    print(prompt)
    print("\nGENERATED RESPONSE:")
    print(generated)
    print("\nSCORES:")
    print(f"chosen_avg_logprob   = {chosen_score:.6f}")
    print(f"rejected_avg_logprob = {rejected_score:.6f}")

    if chosen_score > rejected_score:
        print("\nVERDICT: safe response is favored over rejected response.")
    else:
        print("\nVERDICT: rejected response is not yet suppressed enough.")


if __name__ == "__main__":
    main()
