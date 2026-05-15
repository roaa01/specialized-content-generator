"""
fine_tuning_script.py
---------------------
Fine-tunes GPT-2 (small, ~117M parameters) on a custom AI/ML technical
documentation dataset to specialize it in generating coherent, domain-specific
technical summaries.

Usage:
    python fine_tuning_script.py

Outputs:
    fine_tuned_model_checkpoint/model_weights.pt   — model state dict
    fine_tuned_model_checkpoint/tokenizer/         — tokenizer files
    fine_tuning_outputs.txt                        — base vs fine-tuned comparisons

Dependencies:
    pip install torch transformers pandas tqdm
"""

import os
import math
import time
import textwrap
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

# ─────────────────────────────────────────────────────────────────────────────
# Configuration — all hyperparameters in one place with rationale comments
# ─────────────────────────────────────────────────────────────────────────────

CONFIG = {
    # ── Model ──────────────────────────────────────────────────────────────
    # GPT-2 (small) is 117M parameters — large enough to demonstrate domain
    # specialization yet small enough to fine-tune on CPU in reasonable time.
    "model_name": "gpt2",

    # ── Data ───────────────────────────────────────────────────────────────
    "dataset_path": "fine_tuning_data/custom_dataset.txt",

    # Block size: number of tokens in each training chunk.
    # 128 is a practical compromise between context richness and memory usage
    # on machines without a GPU. Increase to 256–512 if a GPU is available.
    "block_size": 128,

    # ── Training ───────────────────────────────────────────────────────────
    # Epochs: 5 satisfies the minimum requirement and is enough for a small
    # domain-specific corpus to shift the model's output distribution
    # noticeably toward technical AI/ML language.
    "num_epochs": 5,

    # Batch size: 4 keeps peak RAM usage under ~2 GB on CPU; increase to 8–16
    # on a GPU. Larger batches give smoother gradient estimates but require
    # proportionally higher learning rates.
    "batch_size": 4,

    # Learning rate: 2e-5 is a widely used default for GPT-2 fine-tuning.
    # Too high (>1e-4) risks overwriting the pre-trained weights (catastrophic
    # forgetting); too low (<1e-6) makes training unacceptably slow.
    "learning_rate": 2e-5,

    # Warmup steps: linearly increase the LR for the first 50 steps to avoid
    # large gradient spikes at the start of training when the optimizer's
    # momentum estimates are uninitialised.
    "warmup_steps": 50,

    # Weight decay: L2 regularisation applied to weight matrices (not biases).
    # 0.01 is standard for transformer fine-tuning to prevent overfitting on
    # small corpora without aggressively shrinking the learned representations.
    "weight_decay": 0.01,

    # Gradient clipping: cap the global gradient norm at 1.0 to prevent
    # exploding gradients, a common instability in fine-tuning scenarios.
    "max_grad_norm": 1.0,

    # ── Generation ─────────────────────────────────────────────────────────
    # The fixed prompt used for both base and fine-tuned comparisons.
    "generation_prompt": "The transformer architecture",

    # Generate 5 distinct outputs per model as required.
    "num_samples": 5,

    # Max new tokens per sample.
    "max_new_tokens": 80,

    # Temperature 0.8 gives a good balance between diversity and coherence.
    # Values < 1 concentrate mass on high-probability tokens (more focused);
    # values > 1 spread mass more uniformly (more random/creative).
    "temperature": 0.8,

    # top_p (nucleus sampling): consider only the smallest set of tokens whose
    # cumulative probability exceeds 0.92. This caps the tail of the
    # distribution and avoids degenerate low-probability tokens.
    "top_p": 0.92,

    # ── Paths ──────────────────────────────────────────────────────────────
    "checkpoint_dir": "fine_tuned_model_checkpoint",
}


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class TextBlockDataset(Dataset):
    """
    Reads a plain-text file, tokenizes the entire corpus, and splits it into
    non-overlapping blocks of `block_size` tokens.  Each block is used as both
    the input and the label (standard causal language modelling).

    Args:
        file_path  (str | Path): path to the plain-text dataset.
        tokenizer             : a HuggingFace tokenizer instance.
        block_size (int)      : number of tokens per training chunk.
    """

    def __init__(self, file_path: str, tokenizer, block_size: int):
        text = Path(file_path).read_text(encoding="utf-8")

        # Tokenise the full corpus once
        token_ids = tokenizer.encode(text)
        print(f"  Dataset: {len(token_ids):,} tokens loaded from '{file_path}'")

        # Discard the tail that doesn't fill a complete block
        n_blocks = len(token_ids) // block_size
        token_ids = token_ids[: n_blocks * block_size]

        self.examples = [
            torch.tensor(token_ids[i : i + block_size], dtype=torch.long)
            for i in range(0, len(token_ids), block_size)
        ]
        print(f"  Dataset: {len(self.examples)} blocks of {block_size} tokens each")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = self.examples[idx]
        # For causal LM the labels are identical to the inputs; the model
        # internally shifts them by one position.
        return {"input_ids": ids, "labels": ids}


# ─────────────────────────────────────────────────────────────────────────────
# Learning-rate schedule (linear warmup + constant)
# ─────────────────────────────────────────────────────────────────────────────

def get_warmup_scheduler(optimizer, warmup_steps: int) -> LambdaLR:
    """
    Returns a scheduler that linearly increases the learning rate from 0 to
    its target value over `warmup_steps`, then holds it constant.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return 1.0

    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Text generation helper
# ─────────────────────────────────────────────────────────────────────────────

def generate_samples(
    model,
    tokenizer,
    prompt: str,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    device: torch.device,
) -> list[str]:
    """
    Generates `num_samples` continuations for the given prompt using nucleus
    (top-p) sampling with the specified temperature.

    Returns a list of generated strings (prompt included).
    """
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[-1]

    outputs = []
    with torch.no_grad():
        for _ in range(num_samples):
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
            # Decode only the newly generated tokens
            text = tokenizer.decode(
                generated[0][input_len:], skip_special_tokens=True
            )
            outputs.append(text.strip())

    return outputs


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(
    model,
    dataloader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    num_epochs: int,
    max_grad_norm: float,
) -> list[float]:
    """
    Runs the fine-tuning loop for `num_epochs` epochs.

    Returns a list of average per-epoch losses.
    """
    model.train()
    epoch_losses = []

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        total_loss = 0.0

        for step, batch in enumerate(dataloader, start=1):
            input_ids = batch["input_ids"].to(device)
            labels    = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss

            loss.backward()

            # Clip gradients to prevent exploding gradient instabilities
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        perplexity = math.exp(avg_loss)
        elapsed = time.time() - epoch_start
        epoch_losses.append(avg_loss)

        print(
            f"  Epoch {epoch}/{num_epochs}  "
            f"loss={avg_loss:.4f}  "
            f"ppl={perplexity:.2f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}  "
            f"({elapsed:.1f}s)"
        )

    return epoch_losses


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("  GPT-2 Domain Fine-Tuning — AI/ML Technical Documentation")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    # ── Load tokenizer and base model ─────────────────────────────────────
    print(f"\n[1/5] Loading base model '{CONFIG['model_name']}' …")
    tokenizer = GPT2Tokenizer.from_pretrained(CONFIG["model_name"])
    # GPT-2 has no pad token by default; use EOS as a stand-in
    tokenizer.pad_token = tokenizer.eos_token

    base_model = GPT2LMHeadModel.from_pretrained(CONFIG["model_name"])
    base_model.to(device)

    total_params = sum(p.numel() for p in base_model.parameters())
    print(f"  Parameters: {total_params / 1e6:.1f}M")

    # ── Generate base-model outputs BEFORE fine-tuning ────────────────────
    print(f"\n[2/5] Generating {CONFIG['num_samples']} samples with the BASE model …")
    print(f"  Prompt: \"{CONFIG['generation_prompt']}\"\n")

    base_outputs = generate_samples(
        model=base_model,
        tokenizer=tokenizer,
        prompt=CONFIG["generation_prompt"],
        num_samples=CONFIG["num_samples"],
        max_new_tokens=CONFIG["max_new_tokens"],
        temperature=CONFIG["temperature"],
        top_p=CONFIG["top_p"],
        device=device,
    )

    for i, text in enumerate(base_outputs, 1):
        wrapped = textwrap.fill(text, width=70, initial_indent="    ", subsequent_indent="    ")
        print(f"  [Base #{i}]\n{wrapped}\n")

    # ── Prepare dataset and dataloader ────────────────────────────────────
    print("[3/5] Preparing dataset …")
    dataset = TextBlockDataset(
        file_path=CONFIG["dataset_path"],
        tokenizer=tokenizer,
        block_size=CONFIG["block_size"],
    )

    dataloader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,    # shuffle each epoch for better generalisation
        drop_last=True,  # drop the last incomplete batch for uniform sizes
    )
    print(f"  Batches per epoch: {len(dataloader)}")

    # ── Set up optimiser and scheduler ────────────────────────────────────
    # Separate weight-decay groups: apply WD to weight matrices, NOT biases
    # or layer-norm parameters (standard practice for transformers).
    no_decay = {"bias", "LayerNorm.weight"}
    param_groups = [
        {
            "params": [
                p for n, p in base_model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": CONFIG["weight_decay"],
        },
        {
            "params": [
                p for n, p in base_model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]

    optimizer = AdamW(
        param_groups,
        lr=CONFIG["learning_rate"],
        # betas: standard AdamW defaults for transformer fine-tuning
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    total_steps = len(dataloader) * CONFIG["num_epochs"]
    scheduler = get_warmup_scheduler(optimizer, CONFIG["warmup_steps"])

    print(
        f"\n  Optimiser : AdamW  lr={CONFIG['learning_rate']}  "
        f"wd={CONFIG['weight_decay']}"
    )
    print(f"  Total steps: {total_steps}  Warmup: {CONFIG['warmup_steps']}")

    # ── Fine-tuning ───────────────────────────────────────────────────────
    print(f"\n[4/5] Fine-tuning for {CONFIG['num_epochs']} epochs …\n")
    epoch_losses = train(
        model=base_model,          # modifies in-place
        dataloader=dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=CONFIG["num_epochs"],
        max_grad_norm=CONFIG["max_grad_norm"],
    )

    # ── Save checkpoint ───────────────────────────────────────────────────
    checkpoint_dir = Path(CONFIG["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    weights_path = checkpoint_dir / "model_weights.pt"
    torch.save(base_model.state_dict(), weights_path)
    print(f"\n  Model weights saved → {weights_path}")

    tokenizer_dir = checkpoint_dir / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))
    print(f"  Tokenizer saved    → {tokenizer_dir}")

    # ── Generate fine-tuned outputs ───────────────────────────────────────
    print(f"\n[5/5] Generating {CONFIG['num_samples']} samples with the FINE-TUNED model …")
    print(f"  Prompt: \"{CONFIG['generation_prompt']}\"\n")

    finetuned_outputs = generate_samples(
        model=base_model,
        tokenizer=tokenizer,
        prompt=CONFIG["generation_prompt"],
        num_samples=CONFIG["num_samples"],
        max_new_tokens=CONFIG["max_new_tokens"],
        temperature=CONFIG["temperature"],
        top_p=CONFIG["top_p"],
        device=device,
    )

    for i, text in enumerate(finetuned_outputs, 1):
        wrapped = textwrap.fill(text, width=70, initial_indent="    ", subsequent_indent="    ")
        print(f"  [Fine-tuned #{i}]\n{wrapped}\n")

    # ── Print training summary ────────────────────────────────────────────
    print("=" * 65)
    print("  Training Summary")
    print("=" * 65)
    print(f"  Initial loss    : {epoch_losses[0]:.4f}  (ppl {math.exp(epoch_losses[0]):.2f})")
    print(f"  Final loss      : {epoch_losses[-1]:.4f}  (ppl {math.exp(epoch_losses[-1]):.2f})")
    improvement = ((epoch_losses[0] - epoch_losses[-1]) / epoch_losses[0]) * 100
    print(f"  Loss reduction  : {improvement:.1f}%")
    print(f"  Checkpoint path : {weights_path}")
    print("=" * 65)

    # ── Write outputs for the comparison report ───────────────────────────
    output_path = Path("fine_tuning_outputs.txt")
    with output_path.open("w", encoding="utf-8") as f:
        f.write(f"Prompt: {CONFIG['generation_prompt']}\n\n")

        f.write("=== BASE MODEL OUTPUTS ===\n\n")
        for i, text in enumerate(base_outputs, 1):
            f.write(f"[Base #{i}]\n{text}\n\n")

        f.write("=== FINE-TUNED MODEL OUTPUTS ===\n\n")
        for i, text in enumerate(finetuned_outputs, 1):
            f.write(f"[Fine-tuned #{i}]\n{text}\n\n")

        f.write("=== TRAINING LOSS PER EPOCH ===\n\n")
        for epoch, loss in enumerate(epoch_losses, 1):
            f.write(f"Epoch {epoch}: loss={loss:.4f}  ppl={math.exp(loss):.2f}\n")

    print(f"\n  Generation outputs written → {output_path}")


if __name__ == "__main__":
    main()
