import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Transformer Block
# -------------------------

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True
        )

        self.ln1 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        B, T, D = x.shape

        # causal mask (True = block attention)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device),
            diagonal=1
        ).bool()

        attn_out, _ = self.attn(
            x, x, x,
            attn_mask=causal_mask
        )

        x = self.ln1(x + attn_out)
        x = self.ln2(x + self.ff(x))
        return x


# -------------------------
# Backbone Model
# -------------------------
class Backbone(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        n_layers=2,
        max_len=128
    ):
        super().__init__()

        # REMOVED padding_idx - this was causing the issue
        self.token_emb = nn.Embedding(
            vocab_size,
            d_model
        )
        
        # print(f"[BACKBONE INIT] Created embedding with vocab_size={vocab_size}, num_embeddings={self.token_emb.num_embeddings}, padding_idx={self.token_emb.padding_idx}")

        self.pos_emb = nn.Embedding(
            max_len,
            d_model
        )

        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model) for _ in range(n_layers)]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        """
        x: (B, T) token ids
        returns: (B, T, vocab_size)
        """

        B, T = x.shape
        # print(f"[BACKBONE FORWARD] Input shape: {x.shape}, min={x.min().item()}, max={x.max().item()}")
        # print(f"[BACKBONE FORWARD] Embedding num_embeddings: {self.token_emb.num_embeddings}")

        positions = torch.arange(T, device=x.device)

        x = self.token_emb(x) + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)

        return logits