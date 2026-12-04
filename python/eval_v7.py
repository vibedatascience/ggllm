#!/usr/bin/env python3
"""Evaluation sets.
  B  40 natural requests on the real TidyTuesday datasets in web/data (checks accept either code style)
  A  300 requests in held-out wording (fake data from the schema)
  P  100 polish requests (fake data)
  C  150 original template prompts (fake data)

  python eval_v7.py --ckpt ../weights/ggllm-v8.pt --out results.json
"""
import argparse, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from serve_ggllm import load_model, generate_code
from verify_v5 import mock_r, split_plots, verify_many
import eval_v5 as e5
import data_v7 as d7
from data_v6 import VARIANTS, polish_prompt

SAME = re.compile(r"(geom_\w+|facet_wrap|facet_grid|scale_[xy]_log10)")


def same(a, b):
    return set(SAME.findall(a)) == set(SAME.findall(b)) and len(split_plots(a)) == len(split_plots(b))


def gen(model, tok, schema, prompt):
    return generate_code(model, tok, "cpu", schema, prompt, 420, 0.0)


def setA(model, tok, n=300):
    rows = random.Random(0).sample([json.loads(l) for l in open("data_v7/test_unseen_phrasing.jsonl")], n)
    g = [gen(model, tok, r["schema"] if tok.v5 else e5.strip_tags(r["schema"]), r["prompt"]) for r in rows]
    ok = verify_many(rows, g)
    sm = [same(x, r["code"]) for r, x in zip(rows, g)]
    return dict(n=n, runs=sum(o == "OK" for o in ok) / n, same=sum(sm) / n, both=sum(o == "OK" and q for o, q in zip(ok, sm)) / n)


def setB(model, tok):
    codes = [gen(model, tok, e5.DS[d]["schema"] if tok.v5 else e5.strip_tags(e5.DS[d]["schema"]), p) for d, p, _, _ in e5.NATURAL]
    ok = e5.run_r([{"mock": e5.load_real(d), "plots": split_plots(c)} for (d, _, _, _), c in zip(e5.NATURAL, codes)])
    chk = [all(any(alt in c for alt in r_.split("|")) for r_ in req) and len(split_plots(c)) >= max(1, mp) and (mp > 0 or len(split_plots(c)) == 1)
           for (d, p, req, mp), c in zip(e5.NATURAL, codes)]
    n = len(codes)
    return dict(n=n, runs=sum(o == "OK" for o in ok) / n, same=sum(chk) / n, both=sum(o == "OK" and q for o, q in zip(ok, chk)) / n,
                samples=[dict(prompt=p, gen=c, r=o, ok=q) for (d, p, _, _), c, o, q in zip(e5.NATURAL, codes, ok, chk)])


def setP(model, tok, n=100):
    rng = random.Random(123); rows = []
    while len(rows) < n:
        r = d7.build(rng, "test")
        if r["intent"].startswith("r_eda"):
            continue
        var = rng.choice(list(VARIANTS)); rows.append({**r, "prompt": polish_prompt(r["prompt"], var, rng), "var": var})
    g = [gen(model, tok, r["schema"], r["prompt"]) for r in rows]
    ok = verify_many(rows, g)
    right = [f'plot.background = element_rect(fill = "{VARIANTS[r["var"]][0]}"' in x for r, x in zip(rows, g)]
    return dict(n=n, runs=sum(o == "OK" for o in ok) / n, same=sum(right) / n, both=sum(o == "OK" and q for o, q in zip(ok, right)) / n)


def setC(model, tok, n=150):
    rows = [json.loads(l) for l in open("data/val.jsonl")][:n]
    g = [gen(model, tok, r["schema"], r["prompt"]) for r in rows]
    ok = verify_many(rows, g)
    sm = [same(x, r["code"]) for r, x in zip(rows, g)]
    return dict(n=n, runs=sum(o == "OK" for o in ok) / n, same=sum(sm) / n, both=sum(o == "OK" and q for o, q in zip(ok, sm)) / n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--only", default="BAPC")
    a = ap.parse_args()
    model, tok, _ = load_model(a.ckpt)
    res = {"ckpt": a.ckpt}
    for k, f in (("B", lambda: setB(model, tok)), ("A", lambda: setA(model, tok)),
                 ("P", lambda: setP(model, tok)), ("C", lambda: setC(model, tok))):
        if k in a.only:
            res[k] = f()
            x = res[k]; print(f"{k}  runs {x['runs']:.1%}  same {x.get('same', 0):.1%}  both {x['both']:.1%}", flush=True)
            Path(a.out).write_text(json.dumps(res, indent=1))
