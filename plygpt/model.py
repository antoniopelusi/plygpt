import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .config import DEVICE, HEAD_DIM

FF_MULT = 4
ROPE_BASE = 10000.0


def rope_tables(max_len):
    """
    Precompute cosine and sine tables for Rotary Position Embeddings (RoPE).

    Calculates geometric frequency bands across head dimension pairs, multiplies
    them by position indices up to max_len, and returns cosine and sine angles.
    """
    inv_freq = 1.0 / (ROPE_BASE ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
    angles = torch.cat([freqs, freqs], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """
    Rotate query or key vectors to inject relative positional information.

    Splits the last dimension into two halves, applies the 2D rotation formula
    [-x2, x1], and combines with cosine and sine tables matching the tensor dtype.
    """
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos + rotated * sin).type_as(x)


class Attention(nn.Module):
    """
    Multi-head causal self-attention layer with Rotary Position Embeddings.

    Projects inputs into Query, Key, and Value heads, rotates Q and K with RoPE,
    evaluates causal scaled dot-product attention, and projects heads back to d_model.
    """

    def __init__(self, d_model):
        super().__init__()
        self.n_heads = d_model // HEAD_DIM
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def project(self, x, cos, sin):
        """
        Project input representations into Query, Key, and Value heads with RoPE.

        Applies a linear layer to produce 3 * d_model features, reshapes into multiple
        heads of HEAD_DIM, and applies rotary embeddings to Q and K.
        """
        B, T, C = x.shape
        q, k, v = (
            t.view(B, T, self.n_heads, HEAD_DIM).transpose(1, 2)
            for t in self.qkv(x).split(C, dim=-1)
        )
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def merge(self, out):
        """
        Combine multi-head attention outputs into a single residual stream vector.

        Transposes and reshapes attention head outputs back into (batch, seq, d_model)
        and passes them through the output linear projection.
        """
        B, H, T, D = out.shape
        return self.proj(out.transpose(1, 2).reshape(B, T, H * D))

    def forward(self, x, cos, sin):
        """
        Compute causal self-attention across all tokens in parallel.

        Projects inputs into Q, K, and V heads, applies scaled dot-product attention
        with a causal mask, and merges output heads.
        """
        q, k, v = self.project(x, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.merge(out)

    def step(self, x, cos, sin, past):
        """
        Compute causal self-attention for new tokens using cached past Keys and Values.

        Projects new tokens, concatenates new K and V with the past KV cache along the
        sequence dimension, applies lower-triangular causal masking, and returns updated KV.
        """
        q, k, v = self.project(x, cos, sin)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        T, S = q.size(2), k.size(2)
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.merge(out), (k, v)


class Block(nn.Module):
    """
    Transformer decoder block with Pre-LayerNorm and residual connections.

    Normalizes inputs before self-attention and feed-forward sublayers, adding
    residual skip connections after each sublayer to preserve gradient flow.
    """

    def __init__(self, d_model):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = Attention(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff_in = nn.Linear(d_model, FF_MULT * d_model, bias=False)
        self.ff_out = nn.Linear(FF_MULT * d_model, d_model, bias=False)

    def ff(self, x):
        """
        Execute the two-layer feed-forward network (MLP) on normalized representations.

        Expands token dimension by 4x with a linear layer, applies GELU activation,
        and projects features back to d_model with an output linear layer.
        """
        return self.ff_out(F.gelu(self.ff_in(x)))

    def forward(self, x, cos, sin):
        """
        Process a sequence through self-attention and feed-forward sublayers.

        Adds causal attention on ln1-normalized input to residual x, then adds
        feed-forward output on ln2-normalized input to the updated residual.
        """
        x = x + self.attn(self.ln1(x), cos, sin)
        return x + self.ff(self.ln2(x))

    def step(self, x, cos, sin, past):
        """
        Process incremental tokens through the block using past attention cache.

        Steps attention on ln1-normalized input with cached KV, adds residual,
        applies feed-forward on ln2-normalized input, and returns updated state and KV.
        """
        out, kv = self.attn.step(self.ln1(x), cos, sin, past)
        x = x + out
        return x + self.ff(self.ln2(x)), kv


class PlyGPT(nn.Module):
    """
    Autoregressive GPT-style Transformer for chess move prediction.

    Embeds token IDs, routes activations through stacked Transformer blocks with
    RoPE attention, applies final LayerNorm, and projects to logits via weight tying.
    """

    def __init__(self, vocab_size, d_model, n_layers, context_len):
        super().__init__()
        self.arch = dict(d_model=d_model, n_layers=n_layers, context_len=context_len)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        cos, sin = rope_tables(context_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    def init_weights(self):
        """
        Initialize model parameters following GPT-2 scaling conventions.

        Samples linear and embedding weights from N(0, 0.02) and scales residual
        projections (proj, ff_out) down by 1/sqrt(2 * n_layers) to stabilize deep stacks.
        """
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        std = 0.02 / (2 * len(self.blocks)) ** 0.5
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, std=std)
            nn.init.normal_(block.ff_out.weight, std=std)

    def forward(self, x):
        """
        Compute vocabulary logits for complete input token sequences.

        Slices RoPE tables to sequence length T, embeds input IDs, passes tokens
        through all Transformer blocks, normalizes with ln_f, and ties weights with tok_emb.
        """
        T = x.size(1)
        cos, sin = self.cos[:T], self.sin[:T]
        h = self.tok_emb(x)
        for block in self.blocks:
            h = block(h, cos, sin)
        return F.linear(self.ln_f(h), self.tok_emb.weight)

    def step(self, x, past=None):
        """
        Compute next-token logits incrementally using cached Key-Value states.

        Determines position offset from past cache, slices RoPE tables, steps each block
        with its respective past cache, and projects final normalized states to logits.
        """
        offset = 0 if past is None else past[0][0].size(2)
        cos, sin = (
            self.cos[offset : offset + x.size(1)],
            self.sin[offset : offset + x.size(1)],
        )
        h = self.tok_emb(x)
        new_past = []
        for i, block in enumerate(self.blocks):
            h, kv = block.step(h, cos, sin, None if past is None else past[i])
            new_past.append(kv)
        return F.linear(self.ln_f(h), self.tok_emb.weight), new_past


ARCH_KEYS = ("d_model", "n_layers", "context_len")


def save_checkpoint(model, path):
    """
    Save model weights and architecture hyperparameters to a safetensors file.

    Extracts contiguous CPU state dict tensors and attaches d_model, n_layers,
    and context_len as file metadata before saving.
    """
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    metadata = {"format": "pt", **{k: str(model.arch[k]) for k in ARCH_KEYS}}
    save_file(state, path, metadata=metadata)


def read_arch(path):
    """
    Read architecture hyperparameters stored in a safetensors file's metadata.

    Opens the safetensors header, validates that all required architecture keys
    are present, and returns them as a dictionary of integers.
    """
    with safe_open(path, framework="pt") as f:
        metadata = f.metadata() or {}
    missing = [k for k in ARCH_KEYS if k not in metadata]
    if missing:
        raise ValueError(f"{path}: no {', '.join(missing)} in the file metadata")
    return {k: int(metadata[k]) for k in ARCH_KEYS}


def load_checkpoint(path):
    """
    Instantiate and load a PlyGPT model from a safetensors checkpoint.

    Reads architecture hyperparameters from file metadata, initializes a matching
    PlyGPT instance on the target device, and restores saved state dict weights.
    """
    arch = read_arch(path)
    state = load_file(path, device=DEVICE.type)
    vocab_size = state["tok_emb.weight"].size(0)
    model = PlyGPT(vocab_size, **arch).to(DEVICE)
    model.load_state_dict(state)
    return model
