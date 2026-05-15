"""
basic_transformer_block.py
--------------------------
A self-contained implementation of a single Transformer encoder block using PyTorch.

The block consists of:
  1. Multi-Head Self-Attention (scaled dot-product attention)
  2. Add & Layer-Norm (post-attention residual connection)
  3. Position-wise Feed-Forward Network (two linear layers with GELU activation)
  4. Add & Layer-Norm (post-FFN residual connection)

Reference: "Attention Is All You Need" (Vaswani et al., 2017)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Scaled Dot-Product Attention (single head)
# ---------------------------------------------------------------------------

class ScaledDotProductAttention(nn.Module):
    """
    Computes attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    Args:
        dropout (float): dropout probability applied to attention weights.
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,   # (B, heads, T, d_k)
        key: torch.Tensor,     # (B, heads, T, d_k)
        value: torch.Tensor,   # (B, heads, T, d_v)
        mask: torch.Tensor | None = None,  # (B, 1, 1, T) or (B, 1, T, T)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_k = query.size(-1)
        # Compute raw attention scores
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)  # (..., T, T)

        # Apply optional mask (e.g., causal mask for decoder, padding mask)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, value)  # (..., T, d_v)
        return context, attn_weights


# ---------------------------------------------------------------------------
# 2. Multi-Head Self-Attention
# ---------------------------------------------------------------------------

class MultiHeadSelfAttention(nn.Module):
    """
    Splits the embedding into `num_heads` heads, applies scaled dot-product
    attention independently on each head, then projects the concatenated result.

    Args:
        embed_dim  (int): total embedding dimensionality (d_model).
        num_heads  (int): number of attention heads. Must divide embed_dim evenly.
        dropout    (float): dropout on attention weights.
        bias       (bool): whether projection layers use bias terms.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads  # d_k = d_v = d_model / h

        # Single fused linear for Q, K, V projections (3 × embed_dim output)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        # Output projection
        self.out_proj  = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,               # (B, T, embed_dim)
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape

        # Project and split into Q, K, V
        qkv = self.qkv_proj(x)          # (B, T, 3 * embed_dim)
        q, k, v = qkv.split(self.embed_dim, dim=-1)  # each (B, T, embed_dim)

        # Reshape to (B, num_heads, T, head_dim) for parallel head computation
        def reshape_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = reshape_heads(q), reshape_heads(k), reshape_heads(v)

        # Attention per head
        context, attn_weights = self.attention(q, k, v, mask=mask)
        # (B, num_heads, T, head_dim)

        # Concatenate heads and project back to embed_dim
        context = context.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(context)    # (B, T, embed_dim)
        return out, attn_weights


# ---------------------------------------------------------------------------
# 3. Position-Wise Feed-Forward Network
# ---------------------------------------------------------------------------

class PositionWiseFeedForward(nn.Module):
    """
    FFN(x) = GELU(x W_1 + b_1) W_2 + b_2

    The inner dimension is conventionally 4 × embed_dim (as in the original paper).

    Args:
        embed_dim  (int): input/output dimensionality.
        ffn_dim    (int): hidden layer size; defaults to 4 * embed_dim.
        dropout    (float): dropout after the inner activation.
    """

    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()
        ffn_dim = ffn_dim or 4 * embed_dim
        self.net = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(ffn_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 4. BasicTransformerBlock (encoder block)
# ---------------------------------------------------------------------------

class BasicTransformerBlock(nn.Module):
    """
    A single Transformer encoder block implementing the standard:

        x = LayerNorm(x + MultiHeadSelfAttention(x))
        x = LayerNorm(x + FFN(x))

    Uses *pre-norm* ordering (LayerNorm before the sub-layer) which is more
    stable during training than the original post-norm formulation.

    Args:
        embed_dim  (int):   model dimensionality (d_model).
        num_heads  (int):   number of attention heads.
        ffn_dim    (int):   inner FFN dimensionality (default: 4 × embed_dim).
        dropout    (float): dropout probability used in attention and FFN.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn   = PositionWiseFeedForward(
            embed_dim=embed_dim,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,               # (B, T, embed_dim)
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the transformer block.

        Returns:
            out         (torch.Tensor): shape (B, T, embed_dim)
            attn_weights (torch.Tensor): shape (B, num_heads, T, T)
        """
        # --- Self-Attention sub-layer (pre-norm) ---
        residual = x
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.attn(x_norm, mask=mask)
        x = residual + self.dropout(attn_out)

        # --- Feed-Forward sub-layer (pre-norm) ---
        residual = x
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = residual + self.dropout(ffn_out)

        return x, attn_weights


# ---------------------------------------------------------------------------
# 5. Verification / smoke-test
# ---------------------------------------------------------------------------

def verify_forward_pass(
    batch_size: int = 2,
    seq_len: int = 16,
    embed_dim: int = 128,
    num_heads: int = 4,
    ffn_dim: int = 512,
    dropout: float = 0.0,   # 0.0 so outputs are deterministic for testing
) -> None:
    """
    Instantiates a BasicTransformerBlock, runs a random input through it, and
    asserts that the output shape matches expectations.

    Args:
        batch_size : number of sequences in the batch.
        seq_len    : length of each sequence (tokens).
        embed_dim  : embedding / model dimensionality.
        num_heads  : number of self-attention heads.
        ffn_dim    : inner FFN width.
        dropout    : dropout probability (0 during verification for stability).
    """
    print("=" * 60)
    print("BasicTransformerBlock — Forward Pass Verification")
    print("=" * 60)
    print(f"  batch_size : {batch_size}")
    print(f"  seq_len    : {seq_len}")
    print(f"  embed_dim  : {embed_dim}")
    print(f"  num_heads  : {num_heads}")
    print(f"  ffn_dim    : {ffn_dim}")
    print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Running on : {device}")
    print()

    # Random input tensor representing token embeddings
    x = torch.randn(batch_size, seq_len, embed_dim, device=device)
    print(f"  Input  shape : {tuple(x.shape)}")

    # Optional causal (autoregressive) mask — upper-triangular zeros
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)
    # Shape: (1, 1, T, T) — broadcastable over batch and heads

    # Instantiate block
    block = BasicTransformerBlock(
        embed_dim=embed_dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        dropout=dropout,
    ).to(device)
    block.eval()  # disable dropout for deterministic verification

    # Forward pass (no gradient needed for verification)
    with torch.no_grad():
        out, attn_weights = block(x, mask=causal_mask)

    expected_out_shape  = (batch_size, seq_len, embed_dim)
    expected_attn_shape = (batch_size, num_heads, seq_len, seq_len)

    assert tuple(out.shape) == expected_out_shape, (
        f"Output shape mismatch: got {tuple(out.shape)}, expected {expected_out_shape}"
    )
    assert tuple(attn_weights.shape) == expected_attn_shape, (
        f"Attention shape mismatch: got {tuple(attn_weights.shape)}, expected {expected_attn_shape}"
    )

    # Residual connection check: output must not be the zero tensor
    assert out.abs().sum().item() > 0, "Output is all zeros — something is wrong."

    # Causal mask check: attention weights above the diagonal must be ~0
    attn_upper = attn_weights[0, 0].triu(diagonal=1)   # (T, T) upper triangle
    assert attn_upper.abs().max().item() < 1e-6, (
        "Causal mask not applied correctly — upper-triangle attention weights are non-zero."
    )

    print(f"  Output shape       : {tuple(out.shape)}  ✓")
    print(f"  Attention shape    : {tuple(attn_weights.shape)}  ✓")
    print(f"  Causal mask check  : passed  ✓")
    print()

    # Parameter count
    total_params = sum(p.numel() for p in block.parameters())
    print(f"  Total parameters   : {total_params:,}")
    print()
    print("All assertions passed — BasicTransformerBlock is working correctly.")
    print("=" * 60)


if __name__ == "__main__":
    verify_forward_pass()
