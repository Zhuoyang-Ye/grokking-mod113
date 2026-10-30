"""A minimal 1-layer transformer for modular addition, following
Nanda et al. (2023), "Progress measures for grokking via mechanistic interpretability".

Written from scratch (no TransformerLens) so every activation is easy to hook.
No LayerNorm, so the network stays as close to linear-algebra-readable as possible.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model, n_heads, d_head, n_ctx):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_head
        init = lambda *s: nn.Parameter(torch.randn(*s) / d_model ** 0.5)
        self.W_Q = init(n_heads, d_head, d_model)
        self.W_K = init(n_heads, d_head, d_model)
        self.W_V = init(n_heads, d_head, d_model)
        self.W_O = nn.Parameter(torch.randn(d_model, n_heads * d_head) / d_model ** 0.5)
        self.register_buffer("mask", torch.tril(torch.ones(n_ctx, n_ctx)))

    def forward(self, x, cache=None):
        """Attention output at the final position only.

        The task is read out at the "=" token, and with a causal mask the last
        position can see every token, so earlier query positions never affect
        the loss. Computing only the last query is ~3x cheaper and exact.
        x: [batch, pos, d_model] -> [batch, d_model]
        """
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head
        k = (x @ self.W_K.reshape(H * Dh, D).T).reshape(B, T, H, Dh).transpose(1, 2)  # [B,H,T,Dh]
        v = (x @ self.W_V.reshape(H * Dh, D).T).reshape(B, T, H, Dh).transpose(1, 2)
        q = (x[:, -1] @ self.W_Q.reshape(H * Dh, D).T).reshape(B, H, 1, Dh)
        scores = (q @ k.transpose(-1, -2)) / Dh ** 0.5  # [B,H,1,T]
        attn = F.softmax(scores, dim=-1)
        z = (attn @ v).reshape(B, H * Dh)  # [B, H*Dh]
        if cache is not None:
            cache["attn"] = attn[:, :, 0]  # [B, H, key]
        return z @ self.W_O.T


class OneLayerTransformer(nn.Module):
    def __init__(self, p=113, d_model=128, n_heads=4, d_head=32, d_mlp=512, n_ctx=3):
        super().__init__()
        d_vocab = p + 1  # residues 0..p-1 plus the "=" token
        self.p = p
        self.W_E = nn.Parameter(torch.randn(d_model, d_vocab) / d_model ** 0.5)
        self.W_pos = nn.Parameter(torch.randn(n_ctx, d_model) / d_model ** 0.5)
        self.attn = Attention(d_model, n_heads, d_head, n_ctx)
        self.W_in = nn.Parameter(torch.randn(d_mlp, d_model) / d_model ** 0.5)
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_model, d_mlp) / d_mlp ** 0.5)
        self.b_out = nn.Parameter(torch.zeros(d_model))
        self.W_U = nn.Parameter(torch.randn(d_model, p) / p ** 0.5)  # only predict residues

    def forward(self, tokens, cache=None):
        x = F.embedding(tokens, self.W_E.T) + self.W_pos  # [batch, pos, d_model]
        if cache is not None:
            cache["embed"] = x
        x = x[:, -1] + self.attn(x, cache)  # residual stream at "=" : [batch, d_model]
        if cache is not None:
            cache["resid_mid"] = x
        post = F.relu(x @ self.W_in.T + self.b_in)  # [batch, d_mlp]
        if cache is not None:
            cache["mlp_post"] = post
        x = x + post @ self.W_out.T + self.b_out
        if cache is not None:
            cache["resid_final"] = x
        return x @ self.W_U  # logits at "=" : [batch, p]


def make_data(p=113, frac_train=0.3, seed=0):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)
    tokens = torch.stack([a, b, eq], dim=1)
    labels = (a + b) % p
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(frac_train * p * p)
    return tokens, labels, perm[:n_train], perm[n_train:]
