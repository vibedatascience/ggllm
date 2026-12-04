#!/usr/bin/env python3
"""
Inference CLI, pass@1 R-execution evaluator, and local HTTP FIM autocomplete server
(for RStudio / Positron / Neovim plugins).

Examples:
  # 1. Prompt-to-code generation + R verification:
  python serve_ggllm.py prompt --ckpt ckpt_grpo.pt \
      --schema "sales_df(order_date:date, revenue:num, region:cat)" \
      --prompt "radial chart of revenue by region with donut 0.4, with minimal theme" \
      --verify-r

  # 2. Fill-in-the-Middle autocomplete:
  python serve_ggllm.py fim --ckpt ckpt_grpo.pt \
      --schema "sales_df(order_date:date, revenue:num, region:cat)" \
      --prefix "ggplot(sales_df, aes(x = order_date, y = revenue, color = region)) +\n  " \
      --suffix "\n  theme_minimal(base_size = 12)"

  # 3. Evaluate pass@1 execution rate on val.jsonl:
  python serve_ggllm.py eval --ckpt ckpt_grpo.pt --val data/val.jsonl --n 50

  # 4. Run local FIM + generation HTTP server on port 8099:
  python serve_ggllm.py serve --ckpt ckpt_grpo.pt --port 8099
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Tuple

import torch

from ggllm_core import (
    GGLLM,
    GGLLMConfig,
    GGPlotTokenizer,
    ANON_TOKENS,
    anonymize,
    deanonymize,
    get_device,
    score_ggplot_completion,
    verify_ggplot_in_r,
)


def load_model(ckpt_path: str) -> Tuple[GGLLM, GGPlotTokenizer, str]:
    device = get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    tok = GGPlotTokenizer(anon=ckpt.get("anon", False), v5=ckpt.get("v5", False), v6=ckpt.get("v6", False))
    cfg = GGLLMConfig(**ckpt["cfg"])
    model = GGLLM(cfg).to(device)
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=False)  # lm_head is tied to tok_emb
    model.eval()
    return model, tok, device


def generate_text(
    model: GGLLM,
    tok: GGPlotTokenizer,
    device: str,
    prompt_ids: list[int],
    max_new_tokens: int = 180,
    temp: float = 0.1,
    banned_ids=None,
) -> str:
    gen_t, _ = model.generate_batch(
        prompt_ids=prompt_ids,
        eos_id=tok.eos_id,
        pad_id=tok.pad_id,
        n_samples=1,
        max_new_tokens=max_new_tokens,
        temperature=temp,
        device=device,
        banned_ids=banned_ids,
    )
    return tok.decode(gen_t[0].tolist(), skip_special=True)


def generate_code(model, tok, device, schema: str, prompt: str, max_new_tokens: int = 180, temp: float = 0.1) -> str:
    """Prompt-to-code; anonymizes names first when the checkpoint was trained with --anon."""
    back, banned = {}, None
    if tok.anon:
        schema, prompt, _, back = anonymize(schema, prompt)
        banned = [tok.tok_to_id[t] for t in ANON_TOKENS if t in tok.tok_to_id and t not in back]
    ids, _ = tok.encode_prompt_task(schema, prompt)
    code = generate_text(model, tok, device, ids, max_new_tokens=max_new_tokens, temp=temp, banned_ids=banned).strip()
    return deanonymize(code, back) if back else code


def generate_fim(model, tok, device, prefix: str, suffix: str, schema: str = "", mode: str = "psm",
                 max_new_tokens: int = 96, temp: float = 0.1) -> str:
    back = {}
    if tok.anon and schema:
        schema, _, (prefix, suffix), back = anonymize(schema, "", prefix, suffix)
    ids, _ = tok.encode_fim_task(prefix, suffix, schema=schema, mode=mode)
    mid = generate_text(model, tok, device, ids, max_new_tokens=max_new_tokens, temp=temp)
    return deanonymize(mid, back) if back else mid


def run_prompt(args: argparse.Namespace) -> None:
    model, tok, device = load_model(args.ckpt)
    code = generate_code(model, tok, device, args.schema, args.prompt, args.max_tokens, args.temp)
    print(code)
    if args.verify_r:
        from verify_v5 import verify_many
        msg = verify_many([{"schema": args.schema}], [code])[0]
        print(f"\n[R check] {'PASS' if msg == 'OK' else 'FAIL'}: {msg}")


def run_fim(args: argparse.Namespace) -> None:
    model, tok, device = load_model(args.ckpt)
    prefix = args.prefix.replace("\\n", "\n")
    suffix = args.suffix.replace("\\n", "\n")
    middle = generate_fim(model, tok, device, prefix, suffix, args.schema, args.mode, args.max_tokens, args.temp)
    print("--- Infilled Middle ---")
    print(middle)
    print("\n--- Assembled Code ---")
    assembled = prefix + middle + suffix
    print(assembled)
    if args.verify_r and args.schema:
        ok, msg = verify_ggplot_in_r(args.schema, assembled)
        print(f"\n[R Verifier] {'PASS' if ok else 'FAIL'}: {msg}")


def run_eval(args: argparse.Namespace) -> None:
    model, tok, device = load_model(args.ckpt)
    rows = [json.loads(l) for l in Path(args.val).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = rows[: args.n]
    passed, total_r = 0, 0.0
    for idx, row in enumerate(rows, 1):
        code = generate_code(model, tok, device, row["schema"], row["prompt"], temp=0.0)
        ok, msg = verify_ggplot_in_r(row["schema"], code)
        r = score_ggplot_completion(row["schema"], row["prompt"], code, use_r=not args.no_r)
        passed += int(ok)
        total_r += r
        if args.verbose and not ok:
            print(f"[{idx}] FAIL ({msg}): {code[:100]}...")
    print(
        f"Evaluated {len(rows)} prompts | R pass@1: {passed}/{len(rows)} ({100*passed/len(rows):.1f}%) "
        f"| mean reward: {total_r/len(rows):+.3f}"
    )


def run_server(args: argparse.Namespace) -> None:
    model, tok, device = load_model(args.ckpt)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            temp = float(req.get("temperature", 0.1))
            max_toks = int(req.get("max_tokens", 160))

            if self.path == "/fim":
                middle = generate_fim(model, tok, device, req.get("prefix", ""), req.get("suffix", ""),
                                      req.get("schema", ""), req.get("mode", "psm"), max_toks, temp)
                self._send(200, {"completion": middle})
            elif self.path == "/generate":
                schema = req.get("schema", "")
                prompt = req.get("prompt", "")
                code = generate_code(model, tok, device, schema, prompt, max_toks, temp)
                res = {"code": code}
                if req.get("verify_r", False):
                    ok, msg = verify_ggplot_in_r(schema, code)
                    res["verified"] = ok
                    res["verifier_msg"] = msg
                self._send(200, res)
            else:
                self._send(404, {"error": "Use POST /generate or POST /fim"})

        def log_message(self, fmt: str, *a) -> None:
            return

    server = HTTPServer((args.host, args.port), Handler)
    print(f"GGLLM HTTP server listening on http://{args.host}:{args.port} (POST /generate, POST /fim)")
    server.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description="GGLLM inference, benchmark, and FIM autocomplete server")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("prompt")
    pr.add_argument("--ckpt", required=True)
    pr.add_argument("--schema", required=True)
    pr.add_argument("--prompt", required=True)
    pr.add_argument("--max-tokens", type=int, default=180)
    pr.add_argument("--temp", type=float, default=0.1)
    pr.add_argument("--verify-r", action="store_true")

    fm = sub.add_parser("fim")
    fm.add_argument("--ckpt", required=True)
    fm.add_argument("--prefix", required=True)
    fm.add_argument("--suffix", default="")
    fm.add_argument("--schema", default="")
    fm.add_argument("--mode", choices=["psm", "spm"], default="psm")
    fm.add_argument("--max-tokens", type=int, default=96)
    fm.add_argument("--temp", type=float, default=0.1)
    fm.add_argument("--verify-r", action="store_true")

    ev = sub.add_parser("eval")
    ev.add_argument("--ckpt", required=True)
    ev.add_argument("--val", default="data/val.jsonl")
    ev.add_argument("--n", type=int, default=50)
    ev.add_argument("--no-r", action="store_true")
    ev.add_argument("--verbose", action="store_true")

    sv = sub.add_parser("serve")
    sv.add_argument("--ckpt", required=True)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8099)

    args = p.parse_args()
    {"prompt": run_prompt, "fim": run_fim, "eval": run_eval, "serve": run_server}[args.cmd](args)


if __name__ == "__main__":
    main()
