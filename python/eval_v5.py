#!/usr/bin/env python3
"""
v4 vs v5 evaluation.

Sets
  A. unseen phrasings : v5 generator with held-out templates (never in training). Fake data in R.
  B. natural          : 40 hand-written requests on the 7 real TidyTuesday datasets. Real data in R.
  C. legacy           : Gemini-style template prompts (data/val.jsonl). Fake data in R. Regression check.

Metrics
  runs      : every plot builds with ggplot_build()
  intent    : A/C: same set of geoms + dplyr verbs + log/flip/facet as the target (and same plot count for EDA)
              B: hand-written checks pass (required pieces, min plots for EDA)
  exact     : A/C only

  python eval_v5.py --ckpt ckpt_v5.pt --out results/v5_eval.json
"""
import argparse, json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from serve_ggllm import load_model, generate_code
from verify_v5 import mock_r, split_plots, R
import subprocess, tempfile

DATA = Path(__file__).resolve().parent.parent / "web" / "data"
DS = json.loads((DATA / "datasets.json").read_text())

NATURAL = [
    ("premier_league", "top 10 HomeTeam by total FTHG", ["slice_max|head(", "sum(FTHG"], 0),
    ("premier_league", "which HomeTeam takes the most shots on average (HS)", ["mean(HS|reorder(HomeTeam"], 0),
    ("premier_league", "do more HS lead to more HST", ["geom_point", "HS", "HST"], 0),
    ("premier_league", "how are FTHG distributed", ["geom_histogram|geom_bar|geom_density", "FTHG"], 0),
    ("premier_league", "explore FTR", [], 3),
    ("premier_league", "eda", [], 5),
    ("spotify", "top 10 subgenres", ["count(subgenre", "slice_max|head("], 0),
    ("spotify", "average energy per genre", ["mean(energy", "genre"], 0),
    ("spotify", "is danceability related to energy", ["geom_point", "danceability", "energy"], 0),
    ("spotify", "energy over time", ["geom_line", "energy"], 0),
    ("spotify", "tell me about tempo", ["tempo"], 3),
    ("spotify", "what share of songs is each genre", ["share|pct", "genre"], 0),
    ("spotify", "do an eda on this", [], 5),
    ("penguins", "body_mass_g by species", ["geom_boxplot|geom_violin|geom_jitter", "body_mass_g", "species"], 0),
    ("penguins", "compare flipper_length_mm between islands", ["geom_boxplot|geom_violin|geom_density", "flipper_length_mm", "island"], 0),
    ("penguins", "how many penguins per species", ["geom_bar|count(species", "species"], 0),
    ("penguins", "bill_length_mm against flipper_length_mm with a regression line", ["geom_point", 'method = "lm"'], 0),
    ("penguins", "explore the penguins data", [], 5),
    ("coffee", "which country has the best coffee by average total_cup_points", ["mean(total_cup_points", "country"], 0),
    ("coffee", "flavor vs aroma colored by process", ["geom_point", "color = process"], 0),
    ("coffee", "number of ratings per month", ["count(month|floor_date|count(year"], 0),
    ("coffee", "top 5 country by count", ["slice_max(n, n = 5)|head(5)|fct_lump(country, 5)"], 0),
    ("coffee", "distribution of total_cup_points by process", ["geom_density|geom_boxplot|geom_histogram", "total_cup_points", "process"], 0),
    ("himalaya", "which peak gets the most expeditions", ["count(peak|geom_bar"], 0),
    ("himalaya", "average members per season", ["mean(members", "season"], 0),
    ("himalaya", "members over time", ["geom_line", "members"], 0),
    ("himalaya", "deep dive into hired_staff", ["hired_staff"], 3),
    ("himalaya", "top 3 peak by total members", ["slice_max(total, n = 3)|head(3)", "sum(members"], 0),
    ("big_tech", "close over time per stock_symbol", ["geom_line", "close", "stock_symbol"], 0),
    ("big_tech", "monthly total volume_m", ["sum(volume_m", "geom_line"], 0),
    ("big_tech", "close vs volume_m", ["geom_point", "close", "volume_m"], 0),
    ("big_tech", "which stock_symbol trades the most volume_m", ["sum(volume_m|mean(volume_m", "stock_symbol"], 0),
    ("big_tech", "eda pls", [], 4),
    ("tour_de_france", "age distribution of winners", ["geom_histogram|geom_density", "age"], 0),
    ("tour_de_france", "stage_wins by nationality", ["stage_wins", "nationality"], 0),
    ("tour_de_france", "most common nationality", ["count(nationality|geom_bar"], 0),
    ("tour_de_france", "has distance gone down over time", ["geom_line", "distance"], 0),
    ("tour_de_france", "average age by nationality", ["mean(age", "nationality"], 0),
    ("tour_de_france", "explore distance", ["distance"], 3),
    ("spotify", "Top 10 Subgenres by average Danceability", ["slice_max|head(", "mean(danceability", "subgenre"], 0),
]

FEAT = re.compile(r"(geom_\w+|dplyr::\w+|coord_flip|scale_[xy]_log10|facet_wrap)")


def feats(code):
    return sorted(set(FEAT.findall(code))), len(split_plots(code))


def run_r(items):
    d = Path(tempfile.mkdtemp())
    (d / "in.json").write_text(json.dumps(items)); (d / "v.R").write_text(R)
    subprocess.run(["Rscript", "--vanilla", str(d / "v.R"), str(d / "in.json"), str(d / "out.json")], check=True, capture_output=True)
    return json.loads((d / "out.json").read_text())


def load_real(name):
    ds = DS[name]
    lines = [f'{name} <- read.csv("{DATA / (name + ".csv")}", stringsAsFactors = TRUE)']
    lines += [f"{name}${c} <- as.Date({name}${c})" for c, t in zip(ds["cols"], ds["types"]) if t == "date"]
    return "\n".join(lines)


def strip_tags(schema):
    return re.sub(r":(num|cat)_\w+", r":\1", schema)


def gen(model, tok, schema, prompt, v5):
    return generate_code(model, tok, "cpu", schema if v5 else strip_tags(schema), prompt, 420 if v5 else 200, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--nA", type=int, default=300)
    ap.add_argument("--nC", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, tok, _ = load_model(a.ckpt)
    v5 = tok.v5
    rng = random.Random(0)
    res = {"ckpt": a.ckpt}

    # A
    A = rng.sample([json.loads(l) for l in open("data_v5/test_unseen_phrasing.jsonl")], a.nA)
    codes = [gen(model, tok, r["schema"], r["prompt"], v5) for r in A]
    ok = run_r([{"mock": mock_r(r["schema"], c), "plots": split_plots(c)} for r, c in zip(A, codes)])
    intent = [feats(c) == feats(r["code"]) for r, c in zip(A, codes)]
    res["A"] = dict(n=len(A), runs=sum(o == "OK" for o in ok) / len(A), intent=sum(intent) / len(A),
                    both=sum(o == "OK" and i for o, i in zip(ok, intent)) / len(A),
                    exact=sum(c == r["code"].strip() for r, c in zip(A, codes)) / len(A),
                    by_intent={}, samples=[dict(prompt=r["prompt"], schema=r["schema"], intent=r["intent"], target=r["code"], gen=c, r=o, intent_ok=i)
                                          for r, c, o, i in zip(A, codes, ok, intent)])
    for r, o, i in zip(A, ok, intent):
        b = res["A"]["by_intent"].setdefault(r["intent"], [0, 0]); b[0] += (o == "OK" and i); b[1] += 1
    print(f"A unseen phrasing  runs {res['A']['runs']:.1%}  intent {res['A']['intent']:.1%}  both {res['A']['both']:.1%}  exact {res['A']['exact']:.1%}")

    # B
    codes = [gen(model, tok, DS[d]["schema"], p, v5) for d, p, _, _ in NATURAL]
    ok = run_r([{"mock": load_real(d), "plots": split_plots(c)} for (d, _, _, _), c in zip(NATURAL, codes)])
    chk = []
    for (d, p, req, mp), c in zip(NATURAL, codes):
        good = all(any(alt in c for alt in r_.split("|")) for r_ in req) and len(split_plots(c)) >= max(1, mp) and (mp > 0 or len(split_plots(c)) == 1)
        chk.append(good)
    res["B"] = dict(n=len(NATURAL), runs=sum(o == "OK" for o in ok) / len(NATURAL), intent=sum(chk) / len(NATURAL),
                    both=sum(o == "OK" and g for o, g in zip(ok, chk)) / len(NATURAL),
                    samples=[dict(dataset=d, prompt=p, gen=c, r=o, intent_ok=g) for (d, p, _, _), c, o, g in zip(NATURAL, codes, ok, chk)])
    print(f"B natural (real)   runs {res['B']['runs']:.1%}  intent {res['B']['intent']:.1%}  both {res['B']['both']:.1%}")

    # C
    C = [json.loads(l) for l in open("data/val.jsonl")][: a.nC]
    codes = [gen(model, tok, r["schema"], r["prompt"], v5) for r in C]
    ok = run_r([{"mock": mock_r(r["schema"], c), "plots": split_plots(c)} for r, c in zip(C, codes)])
    intent = [feats(c) == feats(r["code"]) for r, c in zip(C, codes)]
    res["C"] = dict(n=len(C), runs=sum(o == "OK" for o in ok) / len(C), intent=sum(intent) / len(C),
                    exact=sum(c == r["code"].strip() for r, c in zip(C, codes)) / len(C))
    print(f"C legacy prompts   runs {res['C']['runs']:.1%}  intent {res['C']['intent']:.1%}  exact {res['C']['exact']:.1%}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
