#!/usr/bin/env python3
"""
Two-stage trainer for GGLLM:
  1) pretrain : Mixed Prompt-to-Code + Fill-in-the-Middle (PSM & SPM) SFT/Pretraining
  2) grpo     : Group Relative Policy Optimization using live ggplot2::ggplot_build() rewards

Examples:
  python train_ggllm.py pretrain --data-dir data --preset nano --steps 1200 --out ckpt_sft.pt
  python train_ggllm.py grpo --ckpt ckpt_sft.pt --data-dir data --steps 150 --group-size 6 --out ckpt_grpo.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ggllm_core import (
    GGLLM,
    GGLLMConfig,
    GGPlotTokenizer,
    anonymize,
    get_device,
    score_batch_parallel,
)


def load_jsonl(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_fim_split(code: str, rng: random.Random) -> Tuple[str, str, str]:
    """Split code into (prefix, middle, suffix) along token/line-friendly boundaries."""
    n = len(code)
    if n < 24:
        return "", code, ""
    span_len = rng.randint(max(8, n // 10), max(12, n // 2))
    start = rng.randint(4, max(4, n - span_len - 4))
    end = min(n - 2, start + span_len)
    return code[:start], code[start:end], code[end:]


def build_sft_batch(
    rows: List[Dict[str, str]],
    batch_size: int,
    max_seq_len: int,
    tok: GGPlotTokenizer,
    fim_rate: float,
    rng: random.Random,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    encoded: List[Tuple[List[int], int]] = []
    for _ in range(batch_size):
        row = rng.choice(rows)
        if rng.random() < fim_rate:
            pre, mid, suf = make_fim_split(row["code"], rng)
            mode = "spm" if rng.random() < 0.5 else "psm"
            schema = row["schema"] if rng.random() < 0.7 else ""
            ids, t_start = tok.encode_fim_task(pre, suf, mid, schema=schema, mode=mode)
        else:
            ids, t_start = tok.encode_prompt_task(row["schema"], row["prompt"], row["code"])
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
        encoded.append((ids, min(t_start, len(ids) - 1)))

    seq_len = max(len(ids) for ids, _ in encoded)
    x = torch.full((batch_size, seq_len - 1), tok.pad_id, dtype=torch.long)
    y = torch.full((batch_size, seq_len - 1), -100, dtype=torch.long)

    for i, (ids, t_start) in enumerate(encoded):
        L = len(ids)
        if L < 2:
            continue
        x[i, : L - 1] = torch.tensor(ids[:-1], dtype=torch.long)
        tgt = torch.tensor(ids[1:], dtype=torch.long)
        tgt[: max(0, t_start - 1)] = -100
        tgt[tgt == tok.pad_id] = -100
        y[i, : L - 1] = tgt

    return x.to(device), y.to(device)


# =============================================================================
# Stage 1: Mixed Prompt-to-Code + FIM Pretraining / SFT
# =============================================================================

def run_pretrain(args: argparse.Namespace) -> None:
    device = get_device()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    tok = GGPlotTokenizer(anon=args.anon, v5=args.v5)
    train_rows = load_jsonl(Path(args.data_dir) / "train.jsonl")
    val_rows = load_jsonl(Path(args.data_dir) / "val.jsonl")
    if args.anon:
        def _anon(r):
            sc, pr, (cd,), _ = anonymize(r["schema"], r["prompt"], r["code"])
            return {**r, "schema": sc, "prompt": pr, "code": cd}
        train_rows = [_anon(r) for r in train_rows]
        val_rows = [_anon(r) for r in val_rows]

    cfg = GGLLMConfig.from_preset(args.preset, vocab_size=tok.vocab_size, use_api_memory=not args.no_memory)
    cfg.max_seq_len = args.max_seq_len
    model = GGLLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Pretrain] preset={args.preset} params={n_params/1e6:.2f}M "
        f"vocab={tok.vocab_size} api_mem={cfg.use_api_memory} fim_rate={args.fim_rate} device={device}"
    )

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.ndim >= 2 and "emb" not in name else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model.train()
    for step in range(1, args.steps + 1):
        warmup = max(20, args.steps // 10)
        if step <= warmup:
            lr = args.lr * step / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = build_sft_batch(train_rows, args.batch_size, cfg.max_seq_len, tok, args.fim_rate, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss, _ = model(x, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.save_every == 0 and step != args.steps:
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "anon": args.anon, "v5": args.v5}, args.out + ".partial")
        if step % args.log_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = build_sft_batch(val_rows, args.batch_size, cfg.max_seq_len, tok, 0.0, rng, device)
                _, vloss_p, _ = model(vx, vy)
                fx, fy = build_sft_batch(val_rows, args.batch_size, cfg.max_seq_len, tok, 1.0, rng, device)
                _, vloss_f, _ = model(fx, fy)
            print(
                f"step {step:5d}/{args.steps} | lr {lr:.2e} | "
                f"train {loss.item():.4f} | val_prompt {vloss_p.item():.4f} | val_fim {vloss_f.item():.4f}"
            )
            model.train()

    torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "anon": args.anon, "v5": args.v5}, args.out)
    print(f"Saved SFT checkpoint -> {args.out}")


# =============================================================================
# Stage 2: GRPO Execution-Reward RL Trainer
# =============================================================================

def completion_logprobs(
    model: GGLLM, prompt_t: torch.Tensor, gen_t: torch.Tensor
) -> torch.Tensor:
    """Compute per-token log-probabilities for gen_t conditioned on prompt_t."""
    full = torch.cat([prompt_t, gen_t], dim=1)
    logits, _, _ = model(full[:, :-1])
    log_p = F.log_softmax(logits, dim=-1)
    p_len = prompt_t.size(1)
    gen_log_p = log_p[:, p_len - 1 :, :]
    return gen_log_p.gather(-1, gen_t.unsqueeze(-1)).squeeze(-1)


def run_grpo(args: argparse.Namespace) -> None:
    device = get_device()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    tok = GGPlotTokenizer(anon=ckpt.get("anon", False))
    rows = load_jsonl(Path(args.data_dir) / "train.jsonl")
    if tok.anon:
        def _anon(r):
            sc, pr, (cd,), _ = anonymize(r["schema"], r["prompt"], r["code"])
            return {**r, "schema": sc, "prompt": pr, "code": cd}
        rows = [_anon(r) for r in rows]
    cfg = GGLLMConfig(**ckpt["cfg"])

    policy = GGLLM(cfg).to(device)
    policy.load_state_dict(ckpt["state_dict"])

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    print(
        f"[GRPO] loaded={args.ckpt} steps={args.steps} G={args.group_size} "
        f"kl_beta={args.kl_beta} use_r={not args.no_r} device={device}"
    )

    running_reward = 0.0
    for step in range(1, args.steps + 1):
        row = rng.choice(rows)
        prompt_ids, _ = tok.encode_prompt_task(row["schema"], row["prompt"])

        # 1. Sample G rollouts from current policy
        gen_t, gen_mask = policy.generate_batch(
            prompt_ids=prompt_ids,
            eos_id=tok.eos_id,
            pad_id=tok.pad_id,
            n_samples=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temp,
            top_p=0.95,
            device=device,
        )
        if gen_t.size(1) == 0:
            continue

        codes = [tok.decode(seq.tolist(), skip_special=True) for seq in gen_t]

        # 2. Evaluate deterministic R execution + grammar fidelity rewards in parallel
        rewards_list = score_batch_parallel(row["schema"], row["prompt"], codes, use_r=not args.no_r)
        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=device)
        r_mean = rewards.mean()
        r_std = rewards.std(unbiased=False)
        running_reward = 0.9 * running_reward + 0.1 * r_mean.item() if step > 1 else r_mean.item()

        if r_std.item() < 1e-6:
            if step % args.log_every == 0:
                print(f"grpo {step:4d}/{args.steps} | mean_r {r_mean.item():+.3f} (zero variance, skipped)")
            continue

        adv = (rewards - r_mean) / (r_std + 1e-6)  # (G,)
        prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(args.group_size, -1)

        with torch.no_grad():
            old_lp = completion_logprobs(policy, prompt_t, gen_t)
            ref_lp = completion_logprobs(ref_policy, prompt_t, gen_t)

        # 3. GRPO clipped surrogate update + Schulman k3 KL regularization
        policy.train()
        last_loss, last_kl = 0.0, 0.0
        for _ in range(args.ppo_epochs):
            cur_lp = completion_logprobs(policy, prompt_t, gen_t)
            log_ratio = torch.clamp(cur_lp - old_lp, -5.0, 5.0)
            ratio = torch.exp(log_ratio)

            adv_tok = adv.unsqueeze(-1)
            unclipped = ratio * adv_tok
            clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_tok
            pg_obj = torch.minimum(unclipped, clipped)

            ref_diff = torch.clamp(ref_lp - cur_lp, -5.0, 5.0)
            kl_per_tok = torch.exp(ref_diff) - ref_diff - 1.0

            tok_loss = -(pg_obj - args.kl_beta * kl_per_tok) * gen_mask
            loss = tok_loss.sum() / gen_mask.sum().clamp(min=1.0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

            last_loss = loss.item()
            last_kl = ((kl_per_tok * gen_mask).sum() / gen_mask.sum().clamp(min=1.0)).item()

        if step % args.log_every == 0 or step == args.steps:
            print(
                f"grpo {step:4d}/{args.steps} | mean_r {r_mean.item():+.3f} | "
                f"ema_r {running_reward:+.3f} | kl {last_kl:.4f} | loss {last_loss:+.4f}"
            )

    torch.save({"cfg": asdict(cfg), "state_dict": policy.state_dict(), "anon": tok.anon}, args.out)
    print(f"Saved GRPO checkpoint -> {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train GGLLM (SFT+FIM and GRPO)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("pretrain")
    pt.add_argument("--data-dir", type=str, default="data")
    pt.add_argument("--preset", choices=["nano", "small", "v5", "medium"], default="nano")
    pt.add_argument("--steps", type=int, default=1200)
    pt.add_argument("--batch-size", type=int, default=32)
    pt.add_argument("--lr", type=float, default=1e-3)
    pt.add_argument("--fim-rate", type=float, default=0.45)
    pt.add_argument("--log-every", type=int, default=50)
    pt.add_argument("--no-memory", action="store_true")
    pt.add_argument("--anon", action="store_true", help="Train on anonymized schema/column placeholders")
    pt.add_argument("--v5", action="store_true", help="Add v5 tokenizer pieces (dplyr, EDA, profile tags)")
    pt.add_argument("--max-seq-len", type=int, default=512)
    pt.add_argument("--save-every", type=int, default=500)
    pt.add_argument("--preset-choices-v5", action="store_true", help=argparse.SUPPRESS)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--out", type=str, default="ckpt_sft.pt")

    rl = sub.add_parser("grpo")
    rl.add_argument("--ckpt", type=str, default="ckpt_sft.pt")
    rl.add_argument("--data-dir", type=str, default="data")
    rl.add_argument("--steps", type=int, default=150)
    rl.add_argument("--group-size", type=int, default=6)
    rl.add_argument("--ppo-epochs", type=int, default=2)
    rl.add_argument("--max-new-tokens", type=int, default=180)
    rl.add_argument("--temp", type=float, default=0.75)
    rl.add_argument("--lr", type=float, default=5e-5)
    rl.add_argument("--clip-eps", type=float, default=0.2)
    rl.add_argument("--kl-beta", type=float, default=0.04)
    rl.add_argument("--no-r", action="store_true", help="Use fast Python grammar reward without Rscript")
    rl.add_argument("--log-every", type=int, default=10)
    rl.add_argument("--seed", type=int, default=123)
    rl.add_argument("--out", type=str, default="ckpt_grpo.pt")

    args = p.parse_args()
    if args.cmd == "pretrain":
        run_pretrain(args)
    else:
        run_grpo(args)


if __name__ == "__main__":
    main()
