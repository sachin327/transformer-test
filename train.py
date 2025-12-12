"""
Training script for the toy transformer model using the CausalLMWindowDataset.

Behavior:
- Searches `data/train_data/` for all files (text files; each line = one sequence).
- For each file (processed one-by-one) it creates a dataset using CausalLMWindowDataset.
  That dataset builds sliding windows (in memory) for that file only.
- Splits that file's windows into train/val (fraction configurable) using random_split.
- Trains the model on the train loader and evaluates on the val loader.
- Keeps the best validation accuracy seen across all epochs/files and saves the best model
  to `models/best_model.pt`.

Notes:
- This script expects `pytorch_transformer_dataloader.py` to be in the same directory
  (or on PYTHONPATH) so it can import `CausalLMWindowDataset` and `collate_fn`.
- It expects a `model.py` providing: get_device, Embedder, TransformerSeq2Seq.
- Labels are full-length (no -100). We compute cross-entropy over every position.

Example:
    python train.py --data_dir data/train_data --batch_size 8 --context_length 8 --epochs 3

"""

import os
import glob
import argparse
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# import our dataset (adjust path if needed)
from data_loader import CausalLMWindowDataset, collate_fn

# import model definitions from user-provided model.py
# model.py must define: get_device, Embedder, TransformerSeq2Seq
from model import get_device, Embedder, TransformerSeq2Seq

from tokenizer import Tokenizer


def find_text_files(data_dir: str) -> List[str]:
    patterns = [
        os.path.join(data_dir, "**", "*.txt"),
        os.path.join(data_dir, "**", "*.*"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p, recursive=True))
    # keep only files (ignore directories), and unique
    files = [f for f in sorted(set(files)) if os.path.isfile(f)]
    return files


def evaluate(model, embedder, dataloader, device, vocab_size, bos_id):
    model.eval()
    total_tokens = 0
    correct = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            # embeddings
            src_emb = embedder(inputs)

            # Decoder input: [BOS, label_0, label_1, ..., label_{N-1}]
            bsz, seq_len = labels.shape
            bos_tensor = torch.full((bsz, 1), bos_id, device=device, dtype=torch.long)
            decoder_input = torch.cat([bos_tensor, labels[:, :-1]], dim=1)
            tgt_emb = embedder(decoder_input)

            logits = model(src_emb=src_emb, tgt_emb=tgt_emb)  # (B, T, V)
            B, T, V = logits.shape
            loss = criterion(logits.view(-1, V), labels.view(-1))
            total_loss += loss.item() * (B * T)
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total_tokens += B * T
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0.0
    acc = correct / total_tokens if total_tokens > 0 else 0.0
    return avg_loss, acc


def train_on_file(
    file_path: str,
    bos_id: int,
    eos_id: int,
    context_length: int,
    stride: int,
    batch_size: int,
    device: torch.device,
    embedder: nn.Module,
    transformer: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epochs: int,
    val_fraction: float = 0.1,
    vocab_size: int = 500,
):
    """Train the model on a single file (creating dataset/dataloaders for it).

    Returns best validation accuracy observed while training on this file.
    """
    tokenizer = Tokenizer()
    dataset = CausalLMWindowDataset(
        file_path=file_path,
        tokenizer=tokenizer,
        bos_id=bos_id,
        eos_id=eos_id,
        context_length=context_length,
        stride=stride,
    )

    if len(dataset) == 0:
        print(f"  No windows produced for {file_path}, skipping.")
        return 0.0

    # split into train/val
    val_size = max(1, int(len(dataset) * val_fraction))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, epochs + 1):
        transformer.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            src_emb = embedder(inputs)

            # Decoder input: [BOS, label_0, label_1, ..., label_{N-1}]
            bsz, seq_len = labels.shape
            bos_tensor = torch.full((bsz, 1), bos_id, device=device, dtype=torch.long)
            decoder_input = torch.cat([bos_tensor, labels[:, :-1]], dim=1)
            tgt_emb = embedder(decoder_input)

            logits = transformer(src_emb=src_emb, tgt_emb=tgt_emb)  # (B, T, V)
            B, T, V = logits.shape
            loss = criterion(logits.view(-1, V), labels.view(-1))
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            epoch_loss += loss.item() * (B * T)
            epoch_tokens += B * T
        avg_train_loss = epoch_loss / epoch_tokens if epoch_tokens > 0 else 0.0

        val_loss, val_acc = evaluate(
            transformer, embedder, val_loader, device, vocab_size, bos_id
        )
        print(
            f"File: {os.path.basename(file_path)} | Epoch {epoch}/{epochs} | train_loss={avg_train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

    return best_val_acc


def main(args):
    device = get_device()
    print("Using device:", device)

    # Ensure vocab size is sufficient for special tokens
    max_special_id = max(args.bos_id, args.eos_id)
    if args.vocab_size <= max_special_id:
        print(
            f"Warning: vocab_size ({args.vocab_size}) is <= max special id ({max_special_id}). Increasing vocab_size to {max_special_id + 1}."
        )
        args.vocab_size = max_special_id + 1

    os.makedirs(args.models_dir, exist_ok=True)

    # instantiate model components
    embedder = Embedder(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        max_len=64,
        use_positional_embeddings=True,
    ).to(device)
    transformer = TransformerSeq2Seq(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        dim_feedforward=args.ffn_dim,
        max_len=512,
    ).to(device)

    # tie weights if method exists
    if hasattr(transformer, "tie_weights"):
        try:
            transformer.tie_weights(embedder)
        except Exception:
            pass

    # optimizer and scheduler
    # Deduplicate parameters (in case weights are tied)
    params = list(transformer.parameters()) + list(embedder.parameters())
    unique_params = []
    seen = set()
    for p in params:
        if id(p) not in seen:
            unique_params.append(p)
            seen.add(id(p))

    optimizer = torch.optim.AdamW(unique_params, lr=args.lr)
    scheduler = None

    best_overall_val = 0.0
    best_path = os.path.join(args.models_dir, "best_model.pt")

    files = find_text_files(args.data_dir)
    if len(files) == 0:
        print("No files found in", args.data_dir)
        return

    for file_path in files:
        best_val = train_on_file(
            file_path=file_path,
            bos_id=args.bos_id,
            eos_id=args.eos_id,
            context_length=args.context_length,
            stride=args.stride,
            batch_size=args.batch_size,
            device=device,
            embedder=embedder,
            transformer=transformer,
            optimizer=optimizer,
            scheduler=scheduler,
            epochs=args.epochs,
            val_fraction=args.val_fraction,
            vocab_size=args.vocab_size,
        )

        # If this file produced a better model on validation, save it
        if best_val > best_overall_val:
            best_overall_val = best_val
            torch.save(
                {
                    "transformer_state_dict": transformer.state_dict(),
                    "embedder_state_dict": embedder.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "vocab_size": args.vocab_size,
                    "context_length": args.context_length,
                },
                best_path,
            )
            print(f"Saved new best model (val_acc={best_val:.4f}) -> {best_path}")

    print(f"Training complete. Best validation accuracy: {best_overall_val:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/train_data")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--context_length", type=int, default=8)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--vocab_size", type=int, default=502)
    parser.add_argument("--d_model", type=int, default=384)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--enc_layers", type=int, default=2)
    parser.add_argument("--dec_layers", type=int, default=2)
    parser.add_argument("--ffn_dim", type=int, default=1024)
    parser.add_argument("--bos_id", type=int, default=500)
    parser.add_argument("--eos_id", type=int, default=501)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    args = parser.parse_args()
    main(args)
