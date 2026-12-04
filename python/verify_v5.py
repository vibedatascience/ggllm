#!/usr/bin/env python3
"""Batch-verify v5 code in ONE R process: mock data from the schema (profile tags respected),
then every plot (split on '# ---- ') must build with ggplot_build()."""
import json, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from ggllm_core import parse_schema

def mock_r(schema: str, code: str) -> str:
    df, cols = parse_schema(schema)
    quoted = list(dict.fromkeys(re.findall(r'== "([^"]+)"', code)))
    parts = []
    for name, t in cols:
        base = t.split("_")[0]
        if base == "date":
            parts.append(f'{name} = seq.Date(as.Date("2024-01-01"), by = "day", length.out = 300)')
        elif base == "cat":
            k = 25 if t == "cat_many" else 10 if t == "cat" else 4
            lv = [f"L{i}" for i in range(k)] + quoted
            parts.append(f'{name} = factor(sample(c({", ".join(repr(v).replace(chr(39), chr(34)) for v in lv)}), 300, TRUE))')
        else:
            parts.append(f"{name} = {'rlnorm(300, 3, 1)' if t == 'num_skew' else 'rnorm(300, 50, 10)'}")
    return f"set.seed(1)\n{df} <- data.frame({', '.join(parts)})"

def split_plots(code: str):
    if code.lstrip().startswith("# ---- "):
        return [p.split("\n", 1)[1] for p in re.split(r"(?m)^# ---- ", code) if p.strip()]
    return [code]

R = r'''
suppressPackageStartupMessages({library(ggplot2); library(jsonlite); library(dplyr); library(tidyr); library(forcats); library(stringr); library(lubridate); library(scales)})
items <- fromJSON(commandArgs(TRUE)[1], simplifyVector = FALSE)
res <- vapply(items, function(it) {
  env <- new.env()
  m <- tryCatch({eval(parse(text = it$mock), env); "OK"}, error = function(e) paste("MOCK:", conditionMessage(e)))
  if (m != "OK") return(m)
  for (code in it$plots) {
    r <- tryCatch({ p <- eval(parse(text = code), env)
      if (!inherits(p, "ggplot")) stop("not a ggplot")
      suppressWarnings(suppressMessages(invisible(ggplot_build(p)))); "OK" },
      error = function(e) conditionMessage(e))
    if (r != "OK") return(r)
  }
  "OK"
}, character(1))
writeLines(toJSON(res), commandArgs(TRUE)[2])
'''

def verify_many(rows, codes=None):
    codes = codes or [r["code"] for r in rows]
    items = [{"mock": mock_r(r["schema"], c), "plots": split_plots(c)} for r, c in zip(rows, codes)]
    d = Path(tempfile.mkdtemp())
    (d / "in.json").write_text(json.dumps(items)); (d / "v.R").write_text(R)
    subprocess.run(["Rscript", "--vanilla", str(d / "v.R"), str(d / "in.json"), str(d / "out.json")], check=True, capture_output=True)
    return json.loads((d / "out.json").read_text())

if __name__ == "__main__":
    import collections, random
    rows = [json.loads(l) for l in open(sys.argv[1])]
    random.seed(0); rows = random.sample(rows, min(int(sys.argv[2]), len(rows)))
    res = verify_many(rows)
    ok = sum(r == "OK" for r in res); print(f"valid {ok}/{len(rows)}")
    by = collections.defaultdict(lambda: [0, 0])
    for r, v in zip(rows, res): by[r["intent"]][0] += v == "OK"; by[r["intent"]][1] += 1
    print({k: f"{a}/{b}" for k, (a, b) in sorted(by.items())})
    for m, c in collections.Counter(v for v in res if v != "OK").most_common(6): print(c, m[:200])
