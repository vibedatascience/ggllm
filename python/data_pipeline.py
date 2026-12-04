#!/usr/bin/env python3
"""
Harvest real ggplot2 chains from CRAN source tarballs or local R/Rmd/qmd files,
validate them with Rscript (ggplot2::ggplot_build), augment with synthetic
ggplot2 4.0 examples, and emit unified JSONL splits for SFT + FIM + GRPO.

Examples:
  # Pure synthetic (works offline immediately):
  python data_pipeline.py --synthetic 15000 --out-dir data

  # Harvest CRAN packages + validate with R + synthetic mix:
  python data_pipeline.py --cran-pkgs ggplot2,patchwork,ggrepel,scales \
      --verify-r --synthetic 15000 --out-dir data

  # Harvest a local repo folder of .R / .Rmd / .qmd scripts:
  python data_pipeline.py --local-dir ./my_r_repos --verify-r --synthetic 10000 --out-dir data
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ggllm_core import DEPRECATED_RE, has_balanced_delims, verify_ggplot_in_r


# =============================================================================
# 1. R / Rmd / qmd ggplot() Chain Extractor
# =============================================================================

CHUNK_RE = re.compile(r"```\{r[^}]*\}\n(.*?)```", re.DOTALL | re.IGNORECASE)
AES_COL_RE = re.compile(r"\b(?:x|y|color|colour|fill|size|shape|group|linetype)\s*=\s*([A-Za-z_.][A-Za-z0-9_.]*)")
R_KEYWORDS = {"TRUE", "FALSE", "NULL", "NA", "Inf", "factor", "after_stat", "I", "reorder", "as.factor", "c"}


def strip_r_comments(src: str) -> str:
    out_lines = []
    for line in src.splitlines():
        in_q: Optional[str] = None
        cut = len(line)
        for i, ch in enumerate(line):
            if in_q:
                if ch == in_q and (i == 0 or line[i - 1] != "\\"):
                    in_q = None
            elif ch in ('"', "'"):
                in_q = ch
            elif ch == "#":
                cut = i
                break
        cleaned = line[:cut].rstrip()
        if cleaned:
            out_lines.append(cleaned)
    return "\n".join(out_lines)


def extract_ggplot_chains(r_code: str) -> List[str]:
    """Parse balanced ggplot(...) + layer(...) + ... chains from arbitrary R source."""
    text = strip_r_comments(r_code)
    chains: List[str] = []
    n = len(text)
    pos = 0

    while True:
        m = re.search(r"\bggplot\s*\(", text[pos:])
        if not m:
            break
        start = pos + m.start()
        i = pos + m.end() - 1  # at '('

        # Walk balanced call + any chained `+ expr(...)`
        while i < n:
            depth = 0
            in_q: Optional[str] = None
            while i < n:
                ch = text[i]
                if in_q:
                    if ch == in_q and text[i - 1] != "\\":
                        in_q = None
                elif ch in ('"', "'"):
                    in_q = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            if depth != 0:
                break

            # Look ahead for '+' continuing the ggplot chain
            j = i
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] == "+":
                j += 1
                while j < n and text[j] in " \t\r\n":
                    j += 1
                # Advance to next '(' of the added layer call
                k = j
                while k < n and (text[k].isalnum() or text[k] in "._:"):
                    k += 1
                if k < n and text[k] == "(":
                    i = k
                    continue
            break

        snippet = text[start:i].strip()
        pos = max(i, start + 6)
        if (
            40 <= len(snippet) <= 900
            and "geom_" in snippet
            and has_balanced_delims(snippet)
            and not DEPRECATED_RE.search(snippet)
        ):
            chains.append(snippet)

    return chains


def infer_schema_and_prompt(code: str) -> Tuple[str, str]:
    """Infer a synthetic schema and concise natural-language prompt from a harvested ggplot chain."""
    m = re.match(r"ggplot\s*\(\s*(?:data\s*=\s*)?([A-Za-z_.][A-Za-z0-9_.]*)", code)
    df_name = m.group(1) if (m and m.group(1) != "aes") else "df"

    cols: Dict[str, str] = {}
    for aes_m in re.finditer(r"aes\s*\(([^)]*)\)", code):
        body = aes_m.group(1)
        for kv in re.finditer(r"\b(x|y|color|colour|fill|size|shape|group|linetype)\s*=\s*([A-Za-z_.][A-Za-z0-9_.]*)", body):
            arg, col = kv.group(1), kv.group(2)
            if col in R_KEYWORDS:
                continue
            if arg in ("color", "colour", "fill", "shape", "group", "linetype"):
                cols[col] = "cat"
            elif "date" in col.lower() or "time" in col.lower() or "year" in col.lower():
                cols.setdefault(col, "date")
            else:
                cols.setdefault(col, "num")

    for fm in re.finditer(r"facet_(?:wrap|grid)\s*\([^)]*?([A-Za-z_.][A-Za-z0-9_.]*)\s*\)", code):
        col = fm.group(1)
        if col not in R_KEYWORDS and col not in {"vars", "TRUE", "FALSE"}:
            cols.setdefault(col, "cat")

    if not cols:
        cols = {"x": "num", "y": "num", "group": "cat"}

    schema = f"{df_name}({', '.join(f'{c}:{t}' for c, t in cols.items())})"

    geoms = re.findall(r"geom_([a-z0-9_]+)\(", code)
    parts = [f"{geoms[0].replace('_', ' ')} plot" if geoms else "ggplot visualization"]
    if len(geoms) > 1:
        parts.append("with " + " and ".join(g.replace("_", " ") for g in geoms[1:3]))
    if "coord_radial(" in code:
        parts.append("using radial coordinates")
    if "coord_flip()" in code:
        parts.append("with flipped axes")
    if "scale_y_log10(" in code:
        parts.append("log y-axis")
    if "facet_wrap(" in code or "facet_grid(" in code:
        parts.append("faceted")
    for th in ("minimal", "classic", "bw", "light", "void"):
        if f"theme_{th}(" in code:
            parts.append(f"with {th} theme")
            break
    return schema, ", ".join(parts)


# =============================================================================
# 2. CRAN Source Tarball & Local Directory Harvesters
# =============================================================================

def fetch_cran_index() -> Dict[str, str]:
    url = "https://cran.r-project.org/src/contrib/PACKAGES"
    req = urllib.request.Request(url, headers={"User-Agent": "GGLLM-Harvester/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    versions: Dict[str, str] = {}
    pkg = None
    for line in raw.splitlines():
        if line.startswith("Package:"):
            pkg = line.split(":", 1)[1].strip()
        elif line.startswith("Version:") and pkg:
            versions[pkg] = line.split(":", 1)[1].strip()
    return versions


def harvest_cran_packages(pkg_names: List[str]) -> List[str]:
    print(f"Fetching CRAN PACKAGES index for {len(pkg_names)} packages...")
    versions = fetch_cran_index()
    chains: List[str] = []
    for pkg in pkg_names:
        ver = versions.get(pkg)
        if not ver:
            print(f"  [skip] {pkg} not found on CRAN")
            continue
        url = f"https://cran.r-project.org/src/contrib/{pkg}_{ver}.tar.gz"
        print(f"  Downloading {url} ...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "GGLLM-Harvester/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    low = member.name.lower()
                    if not low.endswith((".r", ".rmd", ".qmd")):
                        continue
                    f = tf.extractfile(member)
                    if f is None:
                        continue
                    txt = f.read().decode("utf-8", errors="replace")
                    if low.endswith((".rmd", ".qmd")):
                        for chunk in CHUNK_RE.findall(txt):
                            chains.extend(extract_ggplot_chains(chunk))
                    else:
                        chains.extend(extract_ggplot_chains(txt))
        except Exception as exc:
            print(f"  [warn] failed {pkg}: {exc}")
    return list(dict.fromkeys(chains))


def harvest_local_dir(root: Path) -> List[str]:
    chains: List[str] = []
    for ext in ("*.R", "*.r", "*.Rmd", "*.rmd", "*.qmd"):
        for path in root.rglob(ext):
            try:
                txt = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if path.suffix.lower() in (".rmd", ".qmd"):
                for chunk in CHUNK_RE.findall(txt):
                    chains.extend(extract_ggplot_chains(chunk))
            else:
                chains.extend(extract_ggplot_chains(txt))
    return list(dict.fromkeys(chains))


# =============================================================================
# 3. Synthetic ggplot2 4.0 Grammar-of-Graphics Generator
# =============================================================================

DOMAINS = [
    ("sales_df", ["revenue", "profit", "units_sold", "discount_pct", "margin"], ["region", "channel", "segment", "tier"], ["order_date", "month"]),
    ("clinical_df", ["systolic_bp", "bmi", "glucose_mg", "dosage_mg", "age_yrs"], ["cohort", "treatment", "site", "sex"], ["visit_date", "study_day"]),
    ("telemetry_df", ["latency_ms", "throughput_rps", "cpu_pct", "mem_gb", "error_rate"], ["cluster", "service", "env", "arch"], ["timestamp", "day"]),
    ("ecology_df", ["body_mass_g", "wing_len_mm", "elevation_m", "temp_c", "rainfall_mm"], ["species", "island", "habitat", "season"], ["obs_date", "year"]),
    ("metrics_df", ["dau", "churn_rate", "arpu_usd", "session_min", "nps_score"], ["plan", "country", "device", "cohort"], ["signup_date", "week"]),
    ("finance_df", ["close_price", "volume", "volatility", "pe_ratio", "yield_pct"], ["sector", "ticker", "exchange", "rating"], ["trade_date", "quarter"]),
    ("df", ["x_val", "y_val", "score", "cost", "duration"], ["group", "category", "status", "type"], ["date", "period"]),
]

# ---- Added: random column names so the model learns to COPY names from the schema
# (with only Gemini's fixed DOMAINS, the model memorizes 7 data frames and scores 0% on new names).
_WORDS = ("alpha beta gamma delta omega north south east west river stone cloud leaf grain steel "
          "copper silver amber coral maple cedar pine birch fern moss reef dune mesa ridge harbor "
          "pixel vector signal packet socket kernel buffer token cache shard batch epoch layer node "
          "orbit comet nova quasar lunar solar photon proton ion flux spin wave pulse tempo beat "
          "price stock order trade bid ask spread yield coupon bond fund asset share loan "
          "height width depth weight mass volume speed rate count score level rank index ratio "
          "patient visit dose trial arm site ward bed shift nurse clinic "
          "user page click view like pin board feed save share search query").split()
_UNITS = ["", "", "_ms", "_kg", "_pct", "_usd", "_cm", "_n", "_avg", "_total", "_mm", "_hr", "_x"]
_CAT_SUF = ["", "_type", "_group", "_class", "_name", "_code", "_tier", "_label"]
_DATE_SUF = ["_date", "_day", "_ts", "_month", "_week"]


def random_domain(rng: random.Random):
    def name(suffixes):
        w = rng.sample(_WORDS, k=rng.choice([1, 2]))
        return "_".join(w) + rng.choice(suffixes)
    used, nums, cats, dates = set(), [], [], []
    for pool, k, suf in ((nums, 3, _UNITS), (cats, 2, _CAT_SUF), (dates, 1, _DATE_SUF)):
        while len(pool) < k:
            n = name(suf)
            if n not in used:
                used.add(n); pool.append(n)
    df = rng.choice(["df", "data", rng.choice(_WORDS) + "_df", rng.choice(_WORDS) + "s"])
    return df, nums, cats, dates


THEMES = [
    ("with minimal theme", "theme_minimal(base_size = 12)"),
    ("with classic theme", "theme_classic()"),
    ("with bw theme", "theme_bw()"),
    ("with light theme", "theme_light()"),
]

LEGENDS = [
    ("", None),
    ("legend at bottom", 'theme(legend.position = "bottom")'),
    ("no legend", 'theme(legend.position = "none")'),
    ("legend on top", 'theme(legend.position = "top")'),
]


def sample_synthetic_example(rng: random.Random, random_domain_frac: float = 0.0) -> Dict[str, str]:
    if rng.random() < random_domain_frac:
        df_name, nums_pool, cats_pool, dates_pool = random_domain(rng)
    else:
        df_name, nums_pool, cats_pool, dates_pool = rng.choice(DOMAINS)
    nums = rng.sample(nums_pool, k=3)
    cats = rng.sample(cats_pool, k=2)
    dt = rng.choice(dates_pool)

    schema_cols = [f"{c}:num" for c in nums] + [f"{c}:cat" for c in cats] + [f"{dt}:date"]
    rng.shuffle(schema_cols)
    schema = f"{df_name}({', '.join(schema_cols)})"

    plot_type = rng.choice([
        "scatter", "line", "bar", "boxplot", "violin",
        "histogram", "density", "area", "radial_bar", "heatmap", "jitter",
    ])

    prompt_parts: List[str] = []
    layers: List[str] = []
    aes_args: List[str] = []
    x_num, y_num, z_num = nums
    cat1, cat2 = cats

    if plot_type == "scatter":
        aes_args.extend([f"x = {x_num}", f"y = {y_num}"])
        prompt_parts.append(f"scatter plot of {y_num} vs {x_num}")
        if rng.random() < 0.7:
            aes_args.append(f"color = {cat1}")
            prompt_parts.append(f"colored by {cat1}")
        if rng.random() < 0.35:
            aes_args.append(f"size = {z_num}")
            prompt_parts.append(f"sized by {z_num}")
        layers.append("geom_point(alpha = 0.75)" if rng.random() < 0.6 else "geom_point()")
        if rng.random() < 0.45:
            method = rng.choice(["lm", "loess"])
            se = rng.choice(["FALSE", "TRUE"])
            layers.append(f'geom_smooth(method = "{method}", se = {se})')
            prompt_parts.append("with linear trendline" if method == "lm" else "with smooth curve")

    elif plot_type == "line":
        aes_args.extend([f"x = {dt}", f"y = {y_num}"])
        prompt_parts.append(f"line chart of {y_num} over {dt}")
        if rng.random() < 0.75:
            aes_args.append(f"color = {cat1}")
            prompt_parts.append(f"colored by {cat1}")
        layers.append("geom_line(linewidth = 0.9)")
        if rng.random() < 0.3:
            layers.append("geom_point(size = 1.8)")
            prompt_parts.append("with point markers")

    elif plot_type == "bar":
        aes_args.extend([f"x = {cat1}", f"y = {y_num}"])
        prompt_parts.append(f"bar chart of {y_num} by {cat1}")
        pos_arg = ""
        if rng.random() < 0.6:
            aes_args.append(f"fill = {cat2}")
            pos = rng.choice(["dodge", "stack", "fill"])
            pos_arg = f'position = "{pos}"'
            prompt_parts.append(f"{pos.rstrip('e')}ed filled by {cat2}" if pos != "fill" else f"proportional stacked filled by {cat2}")
        layers.append(f"geom_col({pos_arg})")
        if rng.random() < 0.35:
            layers.append("coord_flip()")
            prompt_parts.append("flipped axes")

    elif plot_type == "boxplot":
        aes_args.extend([f"x = {cat1}", f"y = {y_num}"])
        prompt_parts.append(f"boxplot of {y_num} by {cat1}")
        if rng.random() < 0.6:
            aes_args.append(f"fill = {cat1}")
            prompt_parts.append(f"filled by {cat1}")
        if rng.random() < 0.35:
            layers.append("geom_boxplot(quantile.type = 2, alpha = 0.8)")
            prompt_parts.append("using quantile type 2")
        else:
            layers.append("geom_boxplot(alpha = 0.8)")

    elif plot_type == "violin":
        aes_args.extend([f"x = {cat1}", f"y = {y_num}", f"fill = {cat1}"])
        prompt_parts.append(f"violin plot of {y_num} by {cat1} filled by {cat1}")
        layers.append("geom_violin(alpha = 0.7)")
        if rng.random() < 0.5:
            layers.append("geom_boxplot(width = 0.15, alpha = 0.9)")
            prompt_parts.append("with inner boxplot")

    elif plot_type == "jitter":
        aes_args.extend([f"x = {cat1}", f"y = {y_num}", f"color = {cat1}"])
        prompt_parts.append(f"jittered scatter plot of {y_num} by {cat1} colored by {cat1}")
        layers.append("geom_jitter(width = 0.2, alpha = 0.7)")

    elif plot_type == "histogram":
        aes_args.append(f"x = {x_num}")
        bins = rng.choice([20, 30, 40])
        prompt_parts.append(f"histogram of {x_num} with {bins} bins")
        if rng.random() < 0.5:
            aes_args.append(f"fill = {cat1}")
            prompt_parts.append(f"filled by {cat1}")
            layers.append(f'geom_histogram(bins = {bins}, alpha = 0.65, position = "identity")')
        else:
            layers.append(f"geom_histogram(bins = {bins}, alpha = 0.8)")

    elif plot_type == "density":
        aes_args.extend([f"x = {x_num}", f"fill = {cat1}", f"color = {cat1}"])
        prompt_parts.append(f"density plot of {x_num} filled by {cat1}")
        layers.append("geom_density(alpha = 0.35)")

    elif plot_type == "area":
        aes_args.extend([f"x = {dt}", f"y = {y_num}", f"fill = {cat1}"])
        prompt_parts.append(f"stacked area chart of {y_num} over {dt} filled by {cat1}")
        layers.append("geom_area(alpha = 0.75)")

    elif plot_type == "radial_bar":
        aes_args.extend([f"x = {cat1}", f"y = {y_num}", f"fill = {cat1}"])
        donut = rng.choice([0.3, 0.4, 0.5])
        prompt_parts.append(f"radial chart of {y_num} by {cat1} with donut {donut}")
        layers.append("geom_col(width = 0.85)")
        layers.append(f"coord_radial(inner.radius = {donut}, expand = FALSE)")

    elif plot_type == "heatmap":
        aes_args.extend([f"x = {cat1}", f"y = {cat2}", f"fill = {y_num}"])
        prompt_parts.append(f"heatmap of {y_num} across {cat1} and {cat2}")
        layers.append("geom_tile()")
        layers.append("scale_fill_viridis_c()")

    if plot_type not in ("heatmap", "histogram", "density") and rng.random() < 0.25:
        layers.append("scale_y_log10()")
        prompt_parts.append("log y-axis")

    if any(a.startswith("color = ") for a in aes_args) and rng.random() < 0.4:
        layers.append("scale_color_viridis_d()")
        prompt_parts.append("viridis color scale")
    elif any(a.startswith("fill = ") for a in aes_args) and plot_type != "heatmap" and rng.random() < 0.4:
        layers.append('scale_fill_brewer(palette = "Set2")')
        prompt_parts.append("Set2 fill palette")

    if plot_type not in ("heatmap", "radial_bar") and rng.random() < 0.35:
        facet_col = cat2 if cat1 in " ".join(aes_args) else cat1
        free = ', scales = "free_y"' if rng.random() < 0.4 else ""
        layers.append(f"facet_wrap(vars({facet_col}){free})")
        prompt_parts.append(f"faceted by {facet_col}")

    if rng.random() < 0.45:
        title = f"{y_num.replace('_', ' ').title()} by {cat1.replace('_', ' ').title()}"
        layers.append(f'labs(title = "{title}")')
        prompt_parts.append(f'titled "{title}"')

    theme_prompt, theme_code = rng.choice(THEMES)
    layers.append(theme_code)
    prompt_parts.append(theme_prompt)

    leg_prompt, leg_code = rng.choice(LEGENDS)
    if leg_code:
        layers.append(leg_code)
        prompt_parts.append(leg_prompt)

    code = f"ggplot({df_name}, aes({', '.join(aes_args)})) +\n  " + " +\n  ".join(layers)
    return {"schema": schema, "prompt": ", ".join(prompt_parts), "code": code, "source": "synthetic"}


# =============================================================================
# 4. Main Build Pipeline
# =============================================================================

def write_jsonl(path: Path, rows: Iterable[Dict[str, str]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    p = argparse.ArgumentParser(description="Build verified ggplot2 4.0 dataset for GGLLM")
    p.add_argument("--cran-pkgs", type=str, default="", help="Comma-separated CRAN packages to harvest")
    p.add_argument("--local-dir", type=str, default="", help="Local directory of .R/.Rmd/.qmd files")
    p.add_argument("--synthetic", type=int, default=12000, help="Number of synthetic examples")
    p.add_argument("--random-domain-frac", type=float, default=0.0,
                   help="Share of synthetic rows with random df/column names (teaches copying)")
    p.add_argument("--verify-r", action="store_true", help="Filter harvested snippets through ggplot2::ggplot_build()")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="data")
    args = p.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    harvested_raw: List[str] = []
    if args.cran_pkgs.strip():
        pkgs = [x.strip() for x in args.cran_pkgs.split(",") if x.strip()]
        harvested_raw.extend(harvest_cran_packages(pkgs))
    if args.local_dir.strip():
        harvested_raw.extend(harvest_local_dir(Path(args.local_dir)))

    harvested_rows: List[Dict[str, str]] = []
    r_available = shutil.which("Rscript") is not None
    if harvested_raw:
        print(f"Extracted {len(harvested_raw)} unique ggplot2 chains.")
        for code in harvested_raw:
            schema, prompt = infer_schema_and_prompt(code)
            if args.verify_r and r_available:
                ok, _ = verify_ggplot_in_r(schema, code, timeout=8.0)
                if not ok:
                    continue
            harvested_rows.append({"schema": schema, "prompt": prompt, "code": code, "source": "harvested"})
        print(f"Kept {len(harvested_rows)} validated real-world ggplot2 chains.")

    synth_rows = [sample_synthetic_example(rng, args.random_domain_frac) for _ in range(args.synthetic)]
    all_rows = harvested_rows + synth_rows
    rng.shuffle(all_rows)

    val_n = max(100, int(len(all_rows) * args.val_frac))
    val_rows, train_rows = all_rows[:val_n], all_rows[val_n:]

    n_tr = write_jsonl(out_dir / "train.jsonl", train_rows)
    n_va = write_jsonl(out_dir / "val.jsonl", val_rows)
    print(f"Wrote {n_tr} train and {n_va} val examples to {out_dir}/")


if __name__ == "__main__":
    main()
