import torch
import argparse
import os
from model import get_device, Embedder, TransformerSeq2Seq
from tokenizer import Tokenizer


def generate(
    model,
    embedder,
    tokenizer,
    device,
    prompt,
    max_len=50,
    bos_id=500,
    eos_id=501,
    vocab_size=502,
):
    model.eval()
    embedder.eval()

    # Tokenize
    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        # Default to BOS if empty
        input_ids = [bos_id]

    # Check for out-of-bounds tokens in input
    input_ids = [
        tid if tid < vocab_size else tokenizer.encode(" ")[0] for tid in input_ids
    ]

    src = torch.tensor([input_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        src_emb = embedder(src)

        # Start with BOS
        ys = torch.tensor([[bos_id]], dtype=torch.long, device=device)

        for i in range(max_len):
            tgt_emb = embedder(ys)

            # Forward pass
            # model(src_emb, tgt_emb) -> (1, len, vocab_size)
            out = model(src_emb=src_emb, tgt_emb=tgt_emb)

            # Get last token logits
            logits = out[:, -1, :]  # (1, vocab_size)

            # Greedy
            next_word = logits.argmax(dim=-1).item()

            if next_word == eos_id:
                break

            ys = torch.cat([ys, torch.tensor([[next_word]], device=device)], dim=1)

    # Decode
    output_ids = ys[0].tolist()
    # Remove BOS
    if output_ids and output_ids[0] == bos_id:
        output_ids = output_ids[1:]

    generated_text = tokenizer.decode(output_ids)
    return generated_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/best_model.pt")
    parser.add_argument("--prompt", type=str, default=None, help="Input prompt text")
    parser.add_argument("--max_len", type=int, default=50)
    args = parser.parse_args()

    device = get_device()
    print("Using device:", device)

    if not os.path.exists(args.model_path):
        print(f"Model path {args.model_path} does not exist.")
        return

    # Load checkpoint
    print(f"Loading model from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device)

    vocab_size = checkpoint.get("vocab_size", 502)
    # The saved checkpoint might have a smaller vocab_size
    # if it was trained before our fix.
    # But we rely on the checkpoint's value to shape the model.

    emb_weight = checkpoint["embedder_state_dict"]["token_embedding.weight"]
    d_model = emb_weight.shape[1]
    # Check if vocab_size matches weight shape
    if emb_weight.shape[0] != vocab_size:
        print(
            f"Warning: Checkpoint vocab_size {vocab_size} != "
            f"embedding weight shape {emb_weight.shape[0]}. "
            "Using weight shape."
        )
        vocab_size = emb_weight.shape[0]

    print(f"Model config: vocab_size={vocab_size}, d_model={d_model}")

    # Standard defaults from train.py
    nhead = 8
    enc_layers = 2
    dec_layers = 2
    ffn_dim = 1024

    embedder = Embedder(
        vocab_size=vocab_size,
        d_model=d_model,
        max_len=64,
        use_positional_embeddings=True,
    ).to(device)

    transformer = TransformerSeq2Seq(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=nhead,
        num_encoder_layers=enc_layers,
        num_decoder_layers=dec_layers,
        dim_feedforward=ffn_dim,
        max_len=512,
    ).to(device)

    try:
        embedder.load_state_dict(checkpoint["embedder_state_dict"])

        # Filter out _tied_embedding keys that might be present
        # if tie_weights was used
        trans_state = checkpoint["transformer_state_dict"]
        trans_state = {
            k: v for k, v in trans_state.items() if not k.startswith("_tied_embedding.")
        }

        transformer.load_state_dict(trans_state, strict=False)
        # We use strict=False to be safe, but we removed the unexpected ones.
        # We perform a second load with the filtered dict to ensure loading.
        transformer.load_state_dict(trans_state)
    except RuntimeError as e:
        print(
            "Error loading state dicts. The model architecture params "
            "(layers, heads) might not match."
        )
        print(e)
        return

    tokenizer = Tokenizer()

    # Interactive mode
    if args.prompt:
        output = generate(
            transformer,
            embedder,
            tokenizer,
            device,
            args.prompt,
            args.max_len,
            vocab_size=vocab_size,
        )
        print(f"\nPrompt: {args.prompt}")
        print(f"Generated: {output}")
    else:
        print("\nEnter a prompt (Ctrl+C to exit):")
        while True:
            try:
                p = input("> ")
                if not p:
                    continue
                output = generate(
                    transformer,
                    embedder,
                    tokenizer,
                    device,
                    p,
                    args.max_len,
                    vocab_size=vocab_size,
                )
                print(f"Generated: {output}")
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")


if __name__ == "__main__":
    main()
