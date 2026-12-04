#!/usr/bin/env python3
"""
Fine-tune a checkpoint: grow the vocabulary (new pieces appended, old ids unchanged), copy all v5 weights,
initialise new embedding rows at the mean embedding, then continue training on the v6 mix.

  python finetune.py --init ckpt.pt --data-dir data_v7 --steps 900 --out ckpt_new.pt
"""
import argparse, json, math, random, sys
from dataclasses import asdict
from pathlib import Path
import torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from ggllm_core import GGLLM, GGLLMConfig, GGPlotTokenizer, anonymize
from train_ggllm import build_sft_batch, load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--fim-rate", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0); rng = random.Random(0)
    ck = torch.load(a.init, map_location="cpu", weights_only=True)
    tok = GGPlotTokenizer(anon=True, v5=True, v6=True)
    cfg = GGLLMConfig(**{**ck["cfg"], "vocab_size": tok.vocab_size})
    model = GGLLM(cfg)
    sd = ck["state_dict"]; old_v = sd["tok_emb.weight"].shape[0]
    new_emb = model.tok_emb.weight.data.clone()
    new_emb[:old_v] = sd["tok_emb.weight"]
    new_emb[old_v:] = sd["tok_emb.weight"].mean(0, keepdim=True) + 0.01 * torch.randn(tok.vocab_size - old_v, cfg.d_model)
    sd = {k: v for k, v in sd.items() if k not in ("tok_emb.weight", "lm_head.weight")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.tok_emb.weight.data.copy_(new_emb)
    print(f"vocab {old_v} -> {tok.vocab_size}; missing {missing}; unexpected {unexpected}; params {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    def anon(r):
        sc, pr, (cd,), _ = anonymize(r["schema"], r["prompt"], r["code"])
        return {**r, "schema": sc, "prompt": pr, "code": cd}
    tr = [anon(r) for r in load_jsonl(Path(a.data_dir) / "train.jsonl")]
    va = [anon(r) for r in load_jsonl(Path(a.data_dir) / "val.jsonl")]
    sub_va = [r for r in va if r.get("intent") == "holdout"] or va
    print(f"train {len(tr)}  val {len(va)}", flush=True)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 and "emb" not in n else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.95))
    model.train()
    for step in range(1, a.steps + 1):
        warm = 50
        lr = a.lr * step / warm if step <= warm else a.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * (step - warm) / (a.steps - warm))))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = build_sft_batch(tr, a.batch_size, cfg.max_seq_len, tok, a.fim_rate, rng, "cpu")
        opt.zero_grad(set_to_none=True)
        _, loss, _ = model(x, y)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % a.save_every == 0 and step != a.steps:
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "anon": True, "v5": True, "v6": True}, a.out + ".partial")
        if step % a.log_every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                vx, vy = build_sft_batch(va, a.batch_size, cfg.max_seq_len, tok, 0.0, rng, "cpu"); _, vl, _ = model(vx, vy)
                rx, ry = build_sft_batch(sub_va, min(32, len(sub_va)), cfg.max_seq_len, tok, 0.0, rng, "cpu"); _, rl, _ = model(rx, ry)
            print(f"step {step:5d}/{a.steps} | lr {lr:.2e} | train {loss.item():.4f} | val {vl.item():.4f} | subset val {rl.item():.4f}", flush=True)
            model.train()
    torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "anon": True, "v5": True, "v6": True}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
