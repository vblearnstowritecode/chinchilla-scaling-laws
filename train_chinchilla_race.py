"""
Day 10: Live Chinchilla Scaling Laws Race on WikiText-103 (Real Wikipedia)

Trains 4 GPT model sizes from 100% random weights on the EXACT SAME compute budget
(C = 6 * N * D = 0.36 PetaFLOPs):
  1. Tiny      (~0.85M params, ~80x tokens/param) -> overtrained, capacity-limited
  2. Small-Med (~1.9M  params, ~17x tokens/param) -> Chinchilla 20x sweet spot!
  3. Medium    (~3.7M  params,  ~4x tokens/param) -> slightly undertrained
  4. Large     (~9.3M  params, ~0.7x tokens/param) -> data-starved (like Gopher!)

Evaluates every model on the EXACT SAME official unseen WikiText-103 validation split
and plots:
  - Panel 1: Unseen Validation Loss vs. Compute (FLOPs)
  - Panel 2: The Chinchilla IsoFLOP U-Curve (Final Val Loss vs. Model Size N)
"""

import math
import subprocess
import sys
import time


def ensure_packages():
    for pkg in ("torch", "datasets", "tokenizers", "matplotlib"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


ensure_packages()

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, trainers


# =============================================================================
# 1. Clean Modern GPT (RoPE + GQA + RMSNorm + MLP + Tied Embeddings)
# =============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.scale


def build_rope_cache(seq_len, head_dim, device, base=10000.0):
    half = head_dim // 2
    freqs = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    positions = torch.arange(seq_len, device=device).float()
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    seq_len = x.size(2)
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.kv_repeat = n_heads // n_kv_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin):
        b, t, c = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(self.kv_repeat, dim=1)
        v = v.repeat_interleave(self.kv_repeat, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, c))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GQAAttention(d_model, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(d_model)
        self.up = nn.Linear(d_model, 4 * d_model, bias=False)
        self.down = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.down(F.gelu(self.up(self.norm2(x))))
        return x


class ScalingGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads=4, n_kv_heads=2):
        super().__init__()
        self.vocab_size = vocab_size
        self.head_dim = d_model // n_heads
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, n_kv_heads) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_params(self):
        return sum(p.numel() for p in set(self.parameters()))

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        cos, sin = build_rope_cache(idx.size(1), self.head_dim, idx.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.vocab_size), targets.view(-1))
        return logits, loss


def get_lr(step, warmup_steps, total_steps, max_lr, min_lr):
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


# =============================================================================
# 2. Load WikiText-103 & Build a Clean 4,096-Token BPE Tokenizer
# =============================================================================

def prepare_wikitext103(vocab_size=4096, max_train_tokens=75_000_000):
    print("Loading Salesforce/wikitext (wikitext-103-raw-v1)...")
    t0 = time.time()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    train_lines = [row["text"] for row in ds["train"] if row["text"].strip()]
    val_lines = [row["text"] for row in ds["validation"] if row["text"].strip()]

    print(f"Training a clean {vocab_size:,}-token BPE tokenizer on WikiText-103...")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<unk>", "<eos>"])
    tok.train_from_iterator(train_lines[:40_000], trainer=trainer)

    eos_id = tok.token_to_id("<eos>")

    def encode_lines(lines, cap=None):
        ids = []
        for batch_start in range(0, len(lines), 4096):
            batch = lines[batch_start : batch_start + 4096]
            for enc in tok.encode_batch(batch):
                ids.extend(enc.ids)
                ids.append(eos_id)
            if cap is not None and len(ids) >= cap:
                break
        if cap is not None:
            ids = ids[:cap]
        return torch.tensor(ids, dtype=torch.int32)

    val_tokens = encode_lines(val_lines)
    train_tokens = encode_lines(train_lines, cap=max_train_tokens)
    print(
        f"Prepared WikiText-103 in {time.time() - t0:.1f}s -> "
        f"Train: {len(train_tokens):,} tokens | Official Val: {len(val_tokens):,} tokens\n"
    )
    return train_tokens, val_tokens


def get_batch(tokens, step, batch_size, seq_len, device):
    tps = batch_size * seq_len
    start = (step * tps) % (len(tokens) - tps - 1)
    chunk = tokens[start : start + tps + 1].long()
    return chunk[:-1].view(batch_size, seq_len).to(device), chunk[1:].view(batch_size, seq_len).to(device)


@torch.no_grad()
def eval_val_loss(model, val_tokens, device, amp_dtype, n_batches=32, batch_size=32, seq_len=256):
    model.eval()
    losses = []
    for i in range(n_batches):
        x, y = get_batch(val_tokens, i, batch_size, seq_len, device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# =============================================================================
# 3. Train One Model Under the Exact Fixed Compute Budget (C = 6 * N * D)
# =============================================================================

def train_fixed_flops(cfg, train_tokens, val_tokens, target_flops, device, amp_dtype, batch_size=64, seq_len=256):
    torch.manual_seed(42)
    model = ScalingGPT(
        vocab_size=4096,
        d_model=cfg["d_model"],
        n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"],
        n_kv_heads=cfg["n_kv_heads"],
    ).to(device)

    n_params = model.count_params()
    target_tokens = int(target_flops / (6.0 * n_params))
    tokens_per_step = batch_size * seq_len
    total_steps = max(40, round(target_tokens / tokens_per_step))
    actual_tokens = total_steps * tokens_per_step
    actual_flops = 6.0 * n_params * actual_tokens
    dn_ratio = actual_tokens / n_params

    print("=" * 74)
    print(
        f"MODEL: {cfg['name']:10s} | N = {n_params / 1e6:5.2f}M | D = {actual_tokens / 1e6:5.2f}M tok | "
        f"D/N = {dn_ratio:5.1f}x | steps = {total_steps:4d} | FLOPs = {actual_flops / 1e15:.3f} PF"
    )
    print("=" * 74)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["max_lr"], betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))
    warmup_steps = max(10, int(0.05 * total_steps))
    eval_every = max(1, total_steps // 10)

    curve_flops = []
    curve_val = []

    # Step 0 unseen validation loss
    val0 = eval_val_loss(model, val_tokens, device, amp_dtype)
    curve_flops.append(0.0)
    curve_val.append(val0)

    t0 = time.time()
    for step in range(total_steps):
        lr = get_lr(step, warmup_steps, total_steps, cfg["max_lr"], cfg["max_lr"] * 0.1)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_tokens, step, batch_size, seq_len, device)
        optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % eval_every == 0 or (step + 1) == total_steps:
            val_loss = eval_val_loss(model, val_tokens, device, amp_dtype)
            flops_so_far = 6.0 * n_params * (step + 1) * tokens_per_step
            curve_flops.append(flops_so_far / 1e15)  # PetaFLOPs
            curve_val.append(val_loss)
            print(
                f"  Step {step + 1:4d}/{total_steps} | FLOPs: {flops_so_far / 1e15:.3f} PF | "
                f"train: {loss.item():.3f} | unseen val: {val_loss:.3f}"
            )

    elapsed = time.time() - t0
    final_val = curve_val[-1]
    print(f"Finished {cfg['name']} in {elapsed:.1f}s | Final Unseen Val Loss: {final_val:.3f} (PPL: {math.exp(final_val):.1f})\n")

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": cfg["name"],
        "n_params": n_params,
        "tokens": actual_tokens,
        "dn_ratio": dn_ratio,
        "flops_pf": actual_flops / 1e15,
        "final_val": final_val,
        "ppl": math.exp(final_val),
        "elapsed": elapsed,
        "curve_flops": curve_flops,
        "curve_val": curve_val,
        "color": cfg["color"],
    }


# =============================================================================
# 4. Plot White-Background Chinchilla Scaling Curve & IsoFLOP U-Curve
# =============================================================================

def plot_chinchilla(results, target_flops_pf, out_path="chinchilla_scaling_curve.png"):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor="white")

    # Left: Validation Loss vs. Compute (PetaFLOPs)
    ax1.set_facecolor("white")
    for r in results:
        lbl = f"{r['name']} ({r['n_params']/1e6:.2f}M, {r['dn_ratio']:.1f}x) -> {r['final_val']:.2f}"
        ax1.plot(r["curve_flops"][1:], r["curve_val"][1:], marker="o", markersize=4, linewidth=2.2, color=r["color"], label=lbl)
    ax1.set_title(f"WikiText-103 Unseen Val Loss vs. Compute ({target_flops_pf:.2f} PF)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Training Compute (PetaFLOPs = 6 * N * D)")
    ax1.set_ylabel("Unseen Validation Loss (lower = better)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Right: Chinchilla IsoFLOP U-Curve (Final Val Loss vs. Model Size N)
    ax2.set_facecolor("white")
    xs = [r["n_params"] / 1e6 for r in results]
    ys = [r["final_val"] for r in results]
    ax2.plot(xs, ys, "-o", color="#0f766e", linewidth=2.5, markersize=9)
    for r in results:
        x_m = r["n_params"] / 1e6
        ax2.annotate(
            f"{r['name']}\n{r['dn_ratio']:.1f}x tok/param\n(loss {r['final_val']:.2f})",
            xy=(x_m, r["final_val"]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xscale("log")
    ax2.set_title(f"Chinchilla IsoFLOP U-Curve (Fixed {target_flops_pf:.2f} PF Budget)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Model Size N (Millions of Parameters, log scale)")
    ax2.set_ylabel("Final Unseen Validation Loss (lower = better)")
    ax2.set_ylim(min(ys) - 0.25, max(ys) + 0.55)
    ax2.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor="white")
    print(f"Saved chart -> {out_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} | amp: {amp_dtype}\n")

    train_tokens, val_tokens = prepare_wikitext103(vocab_size=4096, max_train_tokens=75_000_000)

    # Fixed Compute Budget: 0.36 PetaFLOPs (C = 6 * N * D)
    TARGET_FLOPS = 3.6e14

    configs = [
        {"name": "Tiny",      "d_model": 128, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "max_lr": 2.0e-3, "color": "#dc2626"},
        {"name": "Small-Med", "d_model": 160, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2, "max_lr": 1.5e-3, "color": "#0f766e"},
        {"name": "Medium",    "d_model": 208, "n_layers": 6, "n_heads": 4, "n_kv_heads": 2, "max_lr": 1.2e-3, "color": "#2563eb"},
        {"name": "Large",     "d_model": 320, "n_layers": 8, "n_heads": 4, "n_kv_heads": 2, "max_lr": 8.0e-4, "color": "#d97706"},
    ]

    results = []
    for cfg in configs:
        res = train_fixed_flops(cfg, train_tokens, val_tokens, TARGET_FLOPS, device, amp_dtype)
        results.append(res)

    print("=" * 78)
    print(f"FINAL CHINCHILLA SCOREBOARD (Fixed Budget = {TARGET_FLOPS / 1e15:.2f} PetaFLOPs, WikiText-103)")
    print("=" * 78)
    print(f"{'Model':10s} | {'Params (N)':>10s} | {'Tokens (D)':>10s} | {'D/N Ratio':>9s} | {'Val Loss':>8s} | {'PPL':>6s} | {'Time':>6s}")
    print("-" * 78)
    best = min(results, key=lambda r: r["final_val"])
    for r in results:
        star = " <-- WINNER!" if r["name"] == best["name"] else ""
        print(
            f"{r['name']:10s} | {r['n_params']/1e6:9.2f}M | {r['tokens']/1e6:9.2f}M | "
            f"{r['dn_ratio']:8.1f}x | {r['final_val']:8.3f} | {r['ppl']:6.1f} | {r['elapsed']:5.1f}s{star}"
        )

    plot_chinchilla(results, TARGET_FLOPS / 1e15)


if __name__ == "__main__":
    main()
