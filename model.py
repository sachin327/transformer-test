# model.py
# PyTorch models: Embedder and Transformer (encoder-decoder).
# - Embedder: maps token id sequences -> embeddings (d_model, e.g. 384)
# - TransformerSeq2Seq: encoder-decoder that accepts embeddings (not raw token ids)
#   and returns logits over vocabulary; also helper to get predicted token ids.
#
# Usage:
#   from model import Embedder, TransformerSeq2Seq, get_device
#   device = get_device()
#   embedder = Embedder(vocab_size=10000, d_model=384).to(device)
#   transformer = TransformerSeq2Seq(vocab_size=10000, d_model=384, nhead=8,
#                                    num_encoder_layers=3, num_decoder_layers=3,
#                                    dim_feedforward=1024, max_len=512).to(device)
#
#   token_ids = torch.randint(0, 10000, (batch, src_len), device=device)
#   emb = embedder(token_ids)          # -> (batch, src_len, d_model)
#   logits = transformer(src_emb=emb, tgt_emb=emb)  # logits -> (batch, tgt_len, vocab_size)
#   preds = logits.argmax(dim=-1)  # token ids predicted per position
#
# The TransformerSeq2Seq accepts pre-computed embeddings. If you prefer the transformer
# to embed internally from token ids, wrap embedder + transformer accordingly.

import torch
import torch.nn as nn
import math
from typing import Optional


# -------------------------
# Utilities
# -------------------------
def get_device():
    """Return CUDA device if available else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------
# Embedder
# -------------------------
class Embedder(nn.Module):
    """
    Simple token embedder that maps token ids -> embeddings of size d_model.
    Optionally supports learnable position embeddings (useful when feeding directly
    into a Transformer that expects positional information).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        max_len: int = 512,
        use_positional_embeddings: bool = True,
        padding_idx: Optional[int] = None,
    ):
        """
        Args:
            vocab_size: number of tokens in vocab
            d_model: embedding dimension
            max_len: maximum sequence length for positional embeddings
            use_positional_embeddings: if True, add learned position embeddings
            padding_idx: optional index to use for padding (embedding vector zeroed)
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.use_positional_embeddings = use_positional_embeddings

        # token embedding
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size, embedding_dim=d_model, padding_idx=padding_idx
        )

        # positional embedding (learned)
        if use_positional_embeddings:
            self.pos_embedding = nn.Embedding(
                num_embeddings=max_len, embedding_dim=d_model
            )
        else:
            self.pos_embedding = None

        # small layer norm on outputs can help stability
        self.layernorm = nn.LayerNorm(d_model)

        # init
        self._reset_parameters()

    def _reset_parameters(self):
        # follow common initialization for embeddings
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=self.d_model**-0.5)
        if self.pos_embedding is not None:
            nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=self.d_model**-0.5)
        # if padding_idx exists, zero it
        if getattr(self.token_embedding, "padding_idx", None) is not None:
            with torch.no_grad():
                self.token_embedding.weight[self.token_embedding.padding_idx].zero_()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (batch, seq_len) long tensor of token ids
        Returns:
            embeddings: (batch, seq_len, d_model) float tensor
        """
        # token embedding
        emb = self.token_embedding(token_ids)  # (batch, seq_len, d_model)

        if self.use_positional_embeddings:
            batch, seq_len = token_ids.shape
            if seq_len > self.max_len:
                raise ValueError(
                    f"Sequence length ({seq_len}) exceeds max_len ({self.max_len})"
                )
            # create position ids [0,1,...,seq_len-1] and expand to batch
            pos_ids = (
                torch.arange(seq_len, dtype=torch.long, device=token_ids.device)
                .unsqueeze(0)
                .expand(batch, -1)
            )
            pos_emb = self.pos_embedding(pos_ids)  # (batch, seq_len, d_model)
            emb = emb + pos_emb

        emb = self.layernorm(emb)
        return emb  # (batch, seq_len, d_model)


# -------------------------
# Transformer Encoder-Decoder
# -------------------------
class TransformerSeq2Seq(nn.Module):
    """
    Transformer encoder-decoder that consumes embeddings as input (rather than raw token ids).
    - src_emb: (batch, src_len, d_model)
    - tgt_emb: (batch, tgt_len, d_model)
    Returns logits over vocab for each target position: (batch, tgt_len, vocab_size)
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        activation: str = "relu",
        max_len: int = 512,
        tie_embedding: bool = False,
    ):
        """
        Args:
            vocab_size: vocabulary size for output projection
            d_model: embedding dimension (must match embedder)
            nhead: number of attention heads
            num_encoder_layers: encoder depth
            num_decoder_layers: decoder depth
            dim_feedforward: hidden dim inside feedforward blocks
            dropout: dropout probability
            activation: activation in FFN ('relu' or 'gelu')
            max_len: maximum sequence length (for optional internal PE if needed)
            tie_embedding: whether to tie output projection with an external embedding; if True,
                         user must call tie_weights(external_embedding) after instantiation.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.nhead = nhead
        self.max_len = max_len
        self.tie_embedding = tie_embedding

        # Build encoder and decoder using PyTorch's modules
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

        # final linear head to produce vocab logits
        self.output_projection = nn.Linear(d_model, vocab_size)

        # optionally will be tied to an Embedder's token_embedding weight
        self._tied_embedding = None

        self._reset_parameters()

    def _reset_parameters(self):
        # init output proj
        nn.init.xavier_uniform_(self.output_projection.weight)
        if self.output_projection.bias is not None:
            nn.init.constant_(self.output_projection.bias, 0.0)
        # transformer layers already have default initializations

    def tie_weights(self, embedder: Embedder):
        """
        Tie output projection weights to embedder.token_embedding weights (common trick).
        After calling this, output proj weight is a reference to embedder weight.
        """
        self._tied_embedding = embedder
        # ensure dims match
        if embedder.d_model != self.d_model:
            raise ValueError(
                "Embedder d_model must equal Transformer d_model to tie weights."
            )
        # tie weights
        self.output_projection.weight = embedder.token_embedding.weight
        # optionally zero bias for tied embedding
        if (
            hasattr(self.output_projection, "bias")
            and self.output_projection.bias is not None
        ):
            nn.init.constant_(self.output_projection.bias, 0.0)

    # Helpers to create masks (PyTorch transformer expects shape (tgt_len, tgt_len) for causal mask)
    @staticmethod
    def generate_square_subsequent_mask(
        sz: int, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Create a causal mask of shape (sz, sz) with -inf for masked positions, 0 for allowed.
        This mask is additive (to be added to attention scores).
        """
        mask = torch.triu(torch.full((sz, sz), float("-inf")), diagonal=1)
        return mask.to(device) if device is not None else mask

    @staticmethod
    def _create_key_padding_mask(
        pad_mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        Convert pad_mask of shape (batch, seq_len) where 1 indicates real tokens and 0 pad
        to PyTorch's key_padding_mask where True indicates positions that should be masked.
        If pad_mask is None, return None.
        """
        if pad_mask is None:
            return None
        # expecting pad_mask 1 for real tokens; convert to True for padding (==0)
        if pad_mask.dtype != torch.bool:
            pad_bool = pad_mask == 0
        else:
            pad_bool = ~pad_mask
        return pad_bool  # shape (batch, seq_len)

    def forward(
        self,
        src_emb: torch.Tensor,
        tgt_emb: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        Args:
            src_emb: (batch, src_len, d_model)
            tgt_emb: (batch, tgt_len, d_model)
            src_key_padding_mask: (batch, src_len) mask with 1 for real tokens and 0 for padding (optional)
            tgt_key_padding_mask: (batch, tgt_len) same for target
            memory_key_padding_mask: (batch, src_len) optional explicit memory masking
        Returns:
            logits: (batch, tgt_len, vocab_size)
        """
        # PyTorch Transformer with batch_first=True expects shape (batch, seq_len, d_model)
        src = src_emb
        tgt = tgt_emb

        device = src.device

        # build masks
        tgt_len = tgt.shape[1]
        causal_mask = self.generate_square_subsequent_mask(
            tgt_len, device=device
        )  # (tgt_len, tgt_len)

        # convert pad masks into key_padding_mask format (True indicates padding)
        src_kpm = self._create_key_padding_mask(src_key_padding_mask)
        tgt_kpm = self._create_key_padding_mask(tgt_key_padding_mask)
        mem_kpm = self._create_key_padding_mask(
            memory_key_padding_mask
            if memory_key_padding_mask is not None
            else src_key_padding_mask
        )

        # encode
        memory = self.encoder(
            src, src_key_padding_mask=src_kpm
        )  # (src_len, batch, d_model)

        # decode
        output = self.decoder(
            tgt,
            memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_kpm,
            memory_key_padding_mask=mem_kpm,
        )  # (tgt_len, batch, d_model)

        # output is already (batch, tgt_len, d_model) because batch_first=True

        # project to logits
        logits = self.output_projection(output)  # (batch, tgt_len, vocab_size)
        return logits

    def predict_ids(
        self,
        src_emb: torch.Tensor,
        tgt_emb: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Convenience function that runs forward and returns the argmax token ids for each target position.
        Returns (batch, tgt_len) long tensor
        """
        logits = self.forward(
            src_emb=src_emb,
            tgt_emb=tgt_emb,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        preds = logits.argmax(dim=-1)  # (batch, tgt_len)
        return preds


# -------------------------
# Small example / quick test
# -------------------------
if __name__ == "__main__":
    device = get_device()
    print("Using device:", device)

    # toy config
    VOCAB = 500
    D_MODEL = 384
    BATCH = 3
    SRC_LEN = 8  # as requested context length
    TGT_LEN = 8

    # instantiate embedder and transformer
    embedder = Embedder(
        vocab_size=VOCAB, d_model=D_MODEL, max_len=64, use_positional_embeddings=True
    ).to(device)
    transformer = TransformerSeq2Seq(
        vocab_size=VOCAB,
        d_model=D_MODEL,
        nhead=8,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=1024,
        max_len=64,
    ).to(device)

    # tie weights (optional)
    transformer.tie_weights(embedder)

    # dummy token ids
    src_ids = torch.randint(0, VOCAB, (BATCH, SRC_LEN), dtype=torch.long, device=device)
    tgt_ids = torch.randint(0, VOCAB, (BATCH, TGT_LEN), dtype=torch.long, device=device)

    # get embeddings (embedder returns (batch, seq_len, d_model))
    src_emb = embedder(src_ids)
    tgt_emb = embedder(tgt_ids)

    # forward
    logits = transformer(src_emb=src_emb, tgt_emb=tgt_emb)
    print("Logits shape:", logits.shape)  # expected (batch, TGT_LEN, VOCAB)

    # predicted ids
    pred_ids = logits.argmax(dim=-1)
    print("Pred ids shape:", pred_ids.shape)  # (batch, tgt_len)
