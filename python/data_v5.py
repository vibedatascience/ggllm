#!/usr/bin/env python3
"""
v5 data generator: open-ended(ish) requests -> ggplot2 (+ dplyr) code.

What is new vs the Gemini generator
  * 20 intent families, each with many hand-written phrasings. Every 5th phrasing is held out
    (split="test") so evaluation measures unseen wording, not memorized wording.
  * dplyr data steps: counts, top/bottom N, totals, averages, shares, monthly trends, filters.
  * Data profile in the schema type: num | num_skew, cat_few (<=6 levels) | cat (7-15) | cat_many (>15), date.
    Code adapts: log scales for skewed columns, top-10 + flipped axes for many-level categories.
  * EDA recipes: "do eda", "explore genre", "tell me about price" -> several plots separated by
    "# ---- <title>" lines.

  python data_v5.py --n 80000 --out-dir data_v5
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# ----------------------------------------------------------------------------- names
WORDS = ("price score rating sales revenue cost profit margin weight height length width depth speed "
         "duration age income spend clicks views saves likes shares visits orders units volume count "
         "temp rain wind pressure energy power distance time goals shots assists points minutes "
         "region country city state store channel segment tier plan device platform genre category "
         "type status group team league club species island brand product color size source stage "
         "season month quarter cohort market sector industry school grade level label kind mode").split()
NUM_SUF = ["", "", "", "_usd", "_ms", "_kg", "_pct", "_min", "_total", "_avg", "_m", "_km", "_n"]
CAT_SUF = ["", "", "", "_name", "_type", "_group", "_code", "_id"]
DATE_NAMES = ["date", "day", "week", "month_start", "order_date", "created_at", "signup_date", "release_date",
              "event_date", "start_date", "visit_date", "trade_date", "obs_date", "ts"]
LEVELS = ("north south east west rock pop jazz web app store gold silver bronze basic pro premium "
          "red blue green alpha beta new old low high mobile desktop tablet home away draw").split()
DF_NAMES = ["df", "data", "sales", "games", "songs", "users", "orders", "events", "trips", "matches", "listings",
            "penguins", "stocks", "survey", "flights", "products", "tracks", "visits", "posts", "pins"]


def make_schema(rng: random.Random):
    nn, nc, nd = rng.choice([1, 2, 2, 3, 3, 3, 4]), rng.choice([1, 1, 2, 2, 2, 3]), rng.choice([0, 1, 1, 1])
    used, cols = set(), []

    def nm(pool_suf, base=None):
        while True:
            w = base or rng.choice(WORDS)
            if rng.random() < 0.25:
                w = rng.choice(WORDS) + "_" + w
            n = w + rng.choice(pool_suf)
            if n not in used:
                used.add(n)
                return n
    for _ in range(nn):
        cols.append((nm(NUM_SUF), rng.choices(["num", "num_skew"], [0.65, 0.35])[0]))
    for _ in range(nc):
        cols.append((nm(CAT_SUF), rng.choices(["cat_few", "cat", "cat_many"], [0.5, 0.3, 0.2])[0]))
    if nd:
        d = rng.choice(DATE_NAMES)
        used.add(d)
        cols.append((d, "date"))
    rng.shuffle(cols)
    df = rng.choice(DF_NAMES)
    while df in used:
        df = rng.choice(DF_NAMES) + "_df"
    return df, cols


# ----------------------------------------------------------------------------- phrasings
# Slots: {y} {x} numeric, {c} {c2} categorical, {d} date, {n} integer, {s} quoted level (added separately)
P = {
    "scatter": ["scatter plot of {y} vs {x}", "{y} vs {x}", "plot {y} against {x}", "relationship between {x} and {y}",
                "how does {y} relate to {x}", "is {y} correlated with {x}", "{x} and {y} scatter", "scatter {x} {y}",
                "does {y} go up with {x}", "{y} as a function of {x}", "points of {y} by {x}", "correlation of {x} and {y}",
                "compare {x} with {y}", "{x} versus {y}", "plot {x} vs {y} points"],
    "hist": ["histogram of {x}", "distribution of {x}", "how is {x} distributed", "spread of {x}", "{x} histogram",
             "show the distribution of {x}", "what does {x} look like", "range of {x} values", "bin {x}",
             "frequency distribution of {x}", "plot {x} distribution", "{x} distribution please"],
    "density": ["density plot of {x} filled by {c}", "compare the distribution of {x} across {c}", "{x} density by {c}",
                "distribution of {x} for each {c}", "overlay {x} distributions by {c}", "smoothed distribution of {x} by {c}",
                "how does {x} differ between {c}", "kde of {x} per {c}", "{x} distributions split by {c}", "density of {x} by {c}"],
    "box": ["boxplot of {y} by {c}", "{y} by {c}", "how does {y} vary by {c}", "compare {y} across {c}", "{y} across {c}",
            "box plot {y} per {c}", "spread of {y} for each {c}", "which {c} has the highest {y}", "{y} for every {c}",
            "differences in {y} between {c}", "{c} vs {y} boxes", "median {y} by {c} with spread", "range of {y} by {c}",
            "is {y} different across {c}", "{y} broken down by {c}"],
    "violin": ["violin plot of {y} by {c}", "violin of {y} per {c}", "{y} violins by {c}", "show {y} by {c} as violins",
               "violin chart {y} across {c}", "shape of {y} for each {c}"],
    "jitter": ["jittered scatter plot of {y} by {c}", "strip plot of {y} by {c}", "every point of {y} by {c}",
               "dot plot of {y} per {c}", "jitter {y} by {c}", "individual {y} values per {c}"],
    "count": ["count of {c}", "how many rows per {c}", "number of records by {c}", "{c} counts", "frequency of {c}",
              "breakdown by {c}", "how many in each {c}", "rows by {c}", "count by {c}", "tally of {c}",
              "bar chart of {c} counts", "how common is each {c}", "volume by {c}", "observations per {c}", "{c} frequency"],
    "topn": ["top {n} {c}", "top {n} {c} by count", "{n} most common {c}", "most frequent {n} {c}", "the {n} biggest {c}",
             "which {n} {c} appear most", "top {n} most common {c}", "largest {n} {c} by rows", "{n} most popular {c}",
             "rank the top {n} {c}", "top {n} {c} by number of rows", "show the {n} most frequent {c}", "best {n} {c} by count",
             "most common {c}", "top {c}"],
    "topn_sum": ["top {n} {c} by total {y}", "top {n} {c} by {y}", "which {n} {c} have the most {y}", "{n} {c} with highest total {y}",
                 "biggest {n} {c} by {y}", "rank {c} by total {y} top {n}", "top {n} {c} by sum of {y}", "leading {n} {c} in {y}",
                 "highest {y} {c} top {n}", "{n} {c} with the most {y} overall"],
    "topn_avg": ["top {n} {c} by average {y}", "{n} {c} with highest average {y}", "highest mean {y} by {c} top {n}",
                 "which {n} {c} have the best average {y}", "top {n} {c} by mean {y}", "best {n} {c} on average {y}",
                 "rank {c} by average {y} top {n}", "{n} {c} with the highest {y} on average", "top {n} {c} by typical {y}",
                 "highest average {y} {n} {c}"],
    "bottomn": ["bottom {n} {c} by total {y}", "{n} {c} with the lowest {y}", "lowest {n} {c} by {y}", "worst {n} {c} by total {y}",
                "least {y} {n} {c}", "smallest {n} {c} by {y}", "bottom {n} {c} by {y}", "which {n} {c} have the least {y}"],
    "avg": ["average {y} by {c}", "mean {y} per {c}", "avg {y} for each {c}", "what is the average {y} by {c}",
            "mean of {y} grouped by {c}", "typical {y} by {c}", "average {y} across {c}", "{y} average per {c}",
            "compare average {y} by {c}", "bar chart of mean {y} by {c}"],
    "total": ["total {y} by {c}", "sum of {y} per {c}", "how much {y} per {c}", "{y} totals by {c}", "overall {y} by {c}",
              "sum {y} by {c}", "aggregate {y} by {c}", "total {y} for each {c}", "{y} summed by {c}", "add up {y} by {c}"],
    "share": ["share of {c}", "percentage of rows by {c}", "proportion of each {c}", "what percent is each {c}",
              "{c} share of total", "percent breakdown of {c}", "{c} mix", "composition by {c}", "relative frequency of {c}",
              "fraction of rows per {c}"],
    "trend": ["{y} over time", "trend of {y}", "how has {y} changed over time", "{y} time series", "monthly average {y}",
              "average {y} per month", "{y} by month", "show {y} trend", "is {y} going up", "track {y} over time",
              "{y} month by month", "evolution of {y}", "plot {y} through time", "{y} trend line", "change in {y} over time"],
    "trend_sum": ["total {y} per month", "monthly total {y}", "sum of {y} by month", "{y} added up each month",
                  "monthly {y} totals", "how much {y} each month", "cumulative-free monthly sum of {y}", "{y} per month total"],
    "rows_time": ["rows over time", "number of records per month", "how many rows each month", "monthly count",
                  "count of records over time", "volume over time", "activity per month", "how many entries per month",
                  "records by month", "monthly row count"],
    "heat": ["heatmap of {y} across {c} and {c2}", "{y} by {c} and {c2}", "average {y} for each {c} and {c2}",
             "grid of {y} by {c} x {c2}", "{c} by {c2} heatmap of {y}", "mean {y} for {c} and {c2} combinations",
             "tile chart of {y} over {c} and {c2}", "cross tab of {y} by {c} and {c2}"],
    "eda": ["do eda", "eda", "explore this data", "explore the data", "give me an overview", "quick look at the data",
            "what is in this dataset", "summarize this data visually", "run an exploratory analysis", "eda pls",
            "show me everything", "overview of the dataset", "exploratory data analysis", "first look at this data",
            "explore", "profile this data", "visual summary", "do a full eda", "analyze this dataset", "give me some charts"],
    "eda_c": ["explore {c}", "eda on {c}", "tell me about {c}", "deep dive into {c}", "analyze {c}", "everything about {c}",
              "break down {c}", "look into {c}", "profile {c}", "what about {c}"],
    "eda_n": ["explore {y}", "eda on {y}", "tell me about {y}", "deep dive into {y}", "analyze {y}", "everything about {y}",
              "what drives {y}", "look into {y}", "profile {y}", "investigate {y}"],
}
COLOR = ["colored by {c}", "color by {c}", "by {c}", "split by {c}", "with {c} as color", "colour by {c}", "per {c}"]
TREND = [("lm", ["with linear trendline", "add a trend line", "with regression line", "with a linear fit", "add lm line"]),
         ("loess", ["with smooth curve", "add loess", "with a smoother", "smooth trend"])]
FACET = ["faceted by {c}", "facet by {c}", "split into panels by {c}", "one panel per {c}", "small multiples by {c}"]
LOGY = ["log y-axis", "log scale", "on a log scale", "use log y"]
FLIP = ["flipped axes", "horizontal", "flip the axes", "horizontal bars"]
THEMES = [("theme_minimal(base_size = 12)", ["with minimal theme", "minimal theme", "clean minimal look"]),
          ("theme_classic()", ["with classic theme", "classic theme", "classic look"]),
          ("theme_bw()", ["with bw theme", "black and white theme", "theme bw"]),
          ("theme_light()", ["with light theme", "light theme"])]
LEGEND = [('theme(legend.position = "bottom")', ["legend at bottom", "put the legend at the bottom", "legend below"]),
          ('theme(legend.position = "none")', ["no legend", "hide legend", "without legend"]),
          ('theme(legend.position = "top")', ["legend on top", "legend at the top"])]
TITLE = ['titled "{t}"', 'with title "{t}"', 'call it "{t}"', 'title "{t}"']
FILTER = ['for "{s}" only', 'only {c} "{s}"', 'where {c} is "{s}"', 'just the "{s}" {c}', 'filter to "{s}"', 'only "{s}"']
PREFIX = ["", "", "", "", "show me ", "plot ", "make a chart of ", "can you plot ", "pls show ", "i want to see ", "chart ",
          "viz of ", "draw ", "visualize ", "give me "]
TOPN = [3, 5, 5, 8, 10, 10, 10, 12, 15, 20]


def phr(rng, lst, split):
    """Pick a phrasing; every 5th template is test-only."""
    pool = [t for i, t in enumerate(lst) if (i % 5 == 4) == (split == "test")] or lst
    return rng.choice(pool)


# ----------------------------------------------------------------------------- code builders
def gg(df, steps, aes, layers):
    if steps:
        head = f"{df} |>\n  " + " |>\n  ".join(steps) + f" |>\n  ggplot(aes({aes})) +\n  "
    else:
        head = f"ggplot({df}, aes({aes})) +\n  "
    return head + " +\n  ".join(layers)


def top10_filter(c):
    return f"dplyr::filter({c} %in% names(sort(table({c}), decreasing = TRUE))[1:10])"


def month_step(d):
    return f'dplyr::mutate(month = as.Date(format({d}, "%Y-%m-01")))'


class Ex:
    """Collects one example: prompt parts, data steps, aes, layers."""

    def __init__(s, rng, df, cols, split):
        s.rng, s.df, s.split = rng, df, split
        s.N = [c for c, t in cols if t.startswith("num")]
        s.C = [c for c, t in cols if t.startswith("cat")]
        s.D = [c for c, t in cols if t == "date"]
        s.T = dict(cols)
        s.few = [c for c in s.C if s.T[c] == "cat_few"]

    def skew(s, c):
        return s.T.get(c) == "num_skew"

    def many(s, c):
        return s.T.get(c) == "cat_many"


def build(rng: random.Random, split: str):
    df, cols = make_schema(rng)
    e = Ex(rng, df, cols, split)
    N, C, D = e.N, e.C, e.D
    intents = ["scatter", "hist", "density", "box", "violin", "jitter", "count", "topn", "topn_sum", "topn_avg",
               "bottomn", "avg", "total", "share", "heat", "eda", "eda_c", "eda_n"]
    if D:
        intents += ["trend", "trend_sum", "rows_time"]
    weights = {"eda": 3, "eda_c": 1.5, "eda_n": 1.5, "topn": 2, "box": 1.5, "scatter": 1.5, "count": 1.5, "trend": 1.5}
    ok = [i for i in intents if not ((i in ("scatter",) and len(N) < 2) or (i == "heat" and len(C) < 2))]
    intent = rng.choices(ok, [weights.get(i, 1) for i in ok])[0]

    y = rng.choice(N)
    x = rng.choice([n for n in N if n != y] or [y])
    c = rng.choice(C)
    c2 = rng.choice([k for k in C if k != c] or [c])
    colc = rng.choice(e.few) if e.few else None
    d = D[0] if D else None
    n = rng.choice(TOPN)
    slots = dict(y=y, x=x, c=c, c2=c2, d=d, n=n)
    theme_code, theme_txt = rng.choice(THEMES) if rng.random() < 0.45 else ("theme_minimal(base_size = 12)", None)
    mods, extra, steps = [], [], []
    title = None

    # optional filter on a category not used as an axis
    filt = None
    fcands = [k for k in C if k not in (c,)]
    if intent in ("scatter", "hist", "box", "trend", "topn", "count", "avg", "density") and fcands and rng.random() < 0.15:
        fc = rng.choice(fcands)
        filt = (fc, rng.choice(LEVELS))
        steps.append(f'dplyr::filter({fc} == "{filt[1]}")')
        mods.append(phr(rng, FILTER, split).format(s=filt[1], c=fc))

    body = phr(rng, P[intent], split).format(**slots)
    code = None
    if intent == "scatter":
        aes = f"x = {x}, y = {y}"
        if colc and rng.random() < 0.6:
            aes += f", color = {colc}"
            mods.append(rng.choice(COLOR).format(c=colc))
        layers = ["geom_point(alpha = 0.6)"]
        if rng.random() < 0.45:
            m, ph = rng.choice(TREND)
            layers.append(f'geom_smooth(method = "{m}", se = FALSE)')
            mods.append(rng.choice(ph))
        if e.skew(x):
            layers.append("scale_x_log10()")
        if e.skew(y):
            layers.append("scale_y_log10()")
    elif intent in ("hist", "density"):
        if intent == "density" or (colc and rng.random() < 0.3):
            cc = c if intent == "density" else colc
            if intent == "hist":
                mods.append(f"filled by {cc}")
            aes = f"x = {x}, fill = {cc}"
            layers = ["geom_density(alpha = 0.35)"] if intent == "density" else ['geom_histogram(bins = 30, alpha = 0.6, position = "identity")']
            if intent == "density":
                body = phr(rng, P["density"], split).format(**{**slots, "c": cc})
                if e.many(cc):
                    steps.append(top10_filter(cc))
        else:
            aes = f"x = {x}"
            layers = ["geom_histogram(bins = 30)"]
        if e.skew(x):
            layers.append("scale_x_log10()")
    elif intent in ("box", "violin", "jitter"):
        aes = f"x = {c}, y = {y}"
        geo = {"box": "geom_boxplot()", "violin": "geom_violin()", "jitter": "geom_jitter(width = 0.2, alpha = 0.5)"}[intent]
        if intent == "violin" or (intent == "box" and rng.random() < 0.4):
            aes += f", fill = {c}"
        if intent == "jitter":
            aes += f", color = {c}"
        layers = [geo]
        if e.many(c):
            steps.append(top10_filter(c))
        if e.skew(y):
            layers.append("scale_y_log10()")
        if e.many(c) or e.T[c] == "cat":
            layers.append("coord_flip()")
        if "fill" in aes or "color = " in aes:
            extra.append('theme(legend.position = "none")')
    elif intent in ("count", "topn", "share"):
        if intent == "count" and e.T[c] == "cat_few":
            aes, layers = f"x = {c}", ["geom_bar()"]
        else:
            nn = n if intent == "topn" else 10
            if intent == "share":
                steps += [f"dplyr::count({c})", "dplyr::mutate(share = n / sum(n))"]
                if not e.T[c] == "cat_few":
                    steps.append(f"dplyr::slice_max(share, n = 10)")
                aes, layers = f"x = reorder({c}, share), y = share", ["geom_col()", "scale_y_continuous(labels = scales::percent)", "coord_flip()", "labs(x = NULL)"]
            else:
                if intent == "topn" and str(n) not in body:
                    nn = 10
                steps += [f"dplyr::count({c})", f"dplyr::slice_max(n, n = {nn})"]
                aes, layers = f"x = reorder({c}, n), y = n", ["geom_col()", "coord_flip()", "labs(x = NULL)"]
    elif intent in ("topn_sum", "topn_avg", "bottomn", "avg", "total"):
        fn, col = ("mean", "avg") if intent in ("topn_avg", "avg") else ("sum", "total")
        steps.append(f"dplyr::summarise({col} = {fn}({y}, na.rm = TRUE), .by = {c})")
        if intent in ("topn_sum", "topn_avg"):
            steps.append(f"dplyr::slice_max({col}, n = {n})")
        elif intent == "bottomn":
            steps.append(f"dplyr::slice_min({col}, n = {n})")
        elif e.many(c):
            steps.append(f"dplyr::slice_max({col}, n = 10)")
        aes = f"x = reorder({c}, {col}), y = {col}"
        layers = ["geom_col()", "coord_flip()", "labs(x = NULL)"]
    elif intent in ("trend", "trend_sum", "rows_time"):
        steps.append(month_step(d))
        if intent == "rows_time":
            by = "month"
            if colc and rng.random() < 0.35:
                mods.append(rng.choice(COLOR).format(c=colc))
                steps.append(f"dplyr::count(month, {colc})")
                aes = f"x = month, y = n, color = {colc}"
            else:
                steps.append("dplyr::count(month)")
                aes = "x = month, y = n"
        else:
            fn, col = ("mean", "avg") if intent == "trend" else ("sum", "total")
            if colc and rng.random() < 0.35:
                mods.append(rng.choice(COLOR).format(c=colc))
                steps.append(f"dplyr::summarise({col} = {fn}({y}, na.rm = TRUE), .by = c(month, {colc}))")
                aes = f"x = month, y = {col}, color = {colc}"
            else:
                steps.append(f"dplyr::summarise({col} = {fn}({y}, na.rm = TRUE), .by = month)")
                aes = f"x = month, y = {col}"
        layers = ["geom_line(linewidth = 0.9)"]
        if rng.random() < 0.25:
            layers.append("geom_point(size = 1.5)")
            mods.append(rng.choice(["with points", "with point markers", "add dots"]))
    elif intent == "heat":
        steps.append(f"dplyr::summarise(avg = mean({y}, na.rm = TRUE), .by = c({c}, {c2}))")
        aes, layers = f"x = {c}, y = {c2}, fill = avg", ["geom_tile()", "scale_fill_viridis_c()"]
    elif intent.startswith("eda"):
        code = eda(e, intent, y, c)
        prompt = (rng.choice(PREFIX[:6]) if rng.random() < 0.5 else "") + body
        if rng.random() < 0.3:
            prompt = prompt[:1].upper() + prompt[1:]
        schema = f"{df}(" + ", ".join(f"{k}:{t}" for k, t in cols) + ")"
        return {"schema": schema, "prompt": prompt, "code": code, "intent": intent, "split": split}

    # shared modifiers
    if intent in ("scatter", "box", "hist", "density", "violin", "jitter") and C and rng.random() < 0.2:
        fc = rng.choice([k for k in e.few if k not in aes] or [None])
        if fc and (not filt or fc != filt[0]):
            layers.append(f"facet_wrap(vars({fc}))")
            mods.append(rng.choice(FACET).format(c=fc))
    if rng.random() < 0.15:
        t = rng.choice(["Overview", "My chart", "Breakdown", "Key numbers", "Trend check", "Top items", "Distribution",
                        "Q4 review", "Weekly report", "What stands out", f"{y.replace('_', ' ').title()}", f"By {c.replace('_', ' ')}"])
        layers.append(f'labs(title = "{t}")')
        mods.append(rng.choice(TITLE).format(t=t))
    layers.append(theme_code)
    if theme_txt:
        mods.append(rng.choice(theme_txt))
    layers += extra
    if ("color = " in aes or "fill = " in aes) and not extra and rng.random() < 0.3:
        lc, lt = rng.choice(LEGEND)
        layers.append(lc)
        mods.append(rng.choice(lt))
    code = gg(df, steps, aes, layers)

    rng.shuffle(mods) if rng.random() < 0.3 else None
    sep = rng.choice([", ", ", ", " ", " and ", ", "])
    prompt = rng.choice(PREFIX) + body + (sep + sep.join(mods) if mods else "")
    if rng.random() < 0.3:
        prompt = prompt[:1].upper() + prompt[1:]
    if rng.random() < 0.1:
        prompt += rng.choice(["?", ".", " pls", " please"])
    schema = f"{df}(" + ", ".join(f"{k}:{t}" for k, t in cols) + ")"
    return {"schema": schema, "prompt": prompt, "code": code, "intent": intent, "split": split}


def eda(e, intent, focus_n, focus_c):
    df, N, C, D, plots = e.df, e.N, e.C, e.D, []
    TH = "theme_minimal(base_size = 11)"

    def hist(x):
        return (f"distribution of {x}", gg(df, [], f"x = {x}", ["geom_histogram(bins = 30)"] + (["scale_x_log10()"] if e.skew(x) else []) + [TH]))

    def counts(c):
        if e.T[c] == "cat_few":
            return (f"rows by {c}", gg(df, [], f"x = {c}", ["geom_bar()", TH]))
        return (f"top 10 {c}", gg(df, [f"dplyr::count({c})", "dplyr::slice_max(n, n = 10)"], f"x = reorder({c}, n), y = n", ["geom_col()", "coord_flip()", "labs(x = NULL)", TH]))

    def box(y, c):
        st = [top10_filter(c)] if e.many(c) else []
        ly = ["geom_boxplot()"] + (["scale_y_log10()"] if e.skew(y) else []) + (["coord_flip()"] if e.T[c] != "cat_few" else []) + [TH]
        return (f"{y} by {c}", gg(df, st, f"x = {c}, y = {y}", ly))

    def scat(x, y):
        cc = e.few[0] if e.few else None
        aes = f"x = {x}, y = {y}" + (f", color = {cc}" if cc else "")
        ly = ["geom_point(alpha = 0.5)"] + (["scale_x_log10()"] if e.skew(x) else []) + (["scale_y_log10()"] if e.skew(y) else []) + [TH]
        return (f"{y} vs {x}", gg(df, [], aes, ly))

    def rows_month():
        return ("rows per month", gg(df, [month_step(D[0]), "dplyr::count(month)"], "x = month, y = n", ["geom_line(linewidth = 0.9)", TH]))

    def avg_month(y, c=None):
        if c:
            return (f"average {y} per month by {c}", gg(df, [month_step(D[0]), f"dplyr::summarise(avg = mean({y}, na.rm = TRUE), .by = c(month, {c}))"], f"x = month, y = avg, color = {c}", ["geom_line(linewidth = 0.9)", TH]))
        return (f"average {y} per month", gg(df, [month_step(D[0]), f"dplyr::summarise(avg = mean({y}, na.rm = TRUE), .by = month)"], "x = month, y = avg", ["geom_line(linewidth = 0.9)", TH]))

    if intent == "eda":
        plots += [hist(x) for x in N[:3]]
        plots += [counts(c) for c in C[:2]]
        if len(N) >= 2:
            plots.append(scat(N[0], N[1]))
        if C:
            plots.append(box(N[0], C[0]))
        if D:
            plots.append(rows_month())
    elif intent == "eda_c":
        c = focus_c
        plots.append(counts(c))
        plots += [box(y, c) for y in N[:3]]
        if D:
            plots.append(rows_month() if not e.T[c] == "cat_few" else
                         ("rows per month by " + c, gg(df, [month_step(D[0]), f"dplyr::count(month, {c})"], f"x = month, y = n, color = {c}", ["geom_line(linewidth = 0.9)", TH])))
    else:
        y = focus_n
        plots.append(hist(y))
        plots += [box(y, c) for c in C[:2]]
        plots += [scat(x, y) for x in [k for k in N if k != y][:2]]
        if D:
            plots.append(avg_month(y))
    plots = plots[:7]
    return "\n\n".join(f"# ---- {t}\n{code}" for t, code in plots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80000)
    ap.add_argument("--n-test", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out-dir", default="data_v5")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tr = [build(rng, "train") for _ in range(a.n)]
    te = [build(rng, "test") for _ in range(a.n_test)]
    vrng = random.Random(a.seed + 1)
    va = [build(vrng, "train") for _ in range(1000)]
    for name, rows in (("train", tr), ("val", va), ("test_unseen_phrasing", te)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"wrote {len(tr)} train, {len(va)} val, {len(te)} test (held-out phrasings) to {out}/")


if __name__ == "__main__":
    main()
