#!/usr/bin/env python3
"""
v7 data: tidyverse idioms (count, fct_lump, fct_reorder, pivot_longer, facets, log axes, expand_limits) as one house
style, generated over random profiled schemas with many phrasings per request (every 5th phrasing held out),
plus polish styles on top, plus the original template prompts.
"""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data_v5 import make_schema, PREFIX, LEVELS, THEMES, LEGEND, TITLE, FACET, phr
from data_v6 import POLISH, VARIANTS, polish, polish_prompt

P = {
    "count": ["most common {c}", "count of {c}", "how many rows per {c}", "{c} counts sorted", "which {c} appear most",
              "frequency of {c}", "number of records by {c}", "breakdown by {c}", "how common is each {c}", "tally {c}",
              "rows by {c}", "{c} frequency, sorted", "bar chart of {c} counts", "count by {c}", "what are the most common {c}"],
    "topn": ["top {n} {c}", "{n} most common {c}", "top {n} {c} by count", "the {n} most frequent {c}", "most popular {n} {c}",
             "show the top {n} {c}", "{n} biggest {c} by number of rows", "rank the top {n} {c}", "top {n} most common {c}",
             "best {n} {c} by count"],
    "lump": ["top {n} {c} with the rest lumped as Other", "{c} counts, lump everything outside the top {n}",
             "most common {c}, keep {n} and group the rest", "{n} main {c} plus Other", "lumped {c} counts, top {n}",
             "{c} with others lumped, top {n}"],
    "stack": ["{c} stacked by {c2}", "count of {c} split by {c2}", "which {c} have the most rows, filled by {c2}",
              "breakdown of {c} by {c2}", "{c} counts colored by {c2}", "rows per {c} broken down by {c2}",
              "how many {c} for each {c2}, stacked", "{c} by {c2} stacked bars"],
    "share_within": ["what share of each {c} is {c2}", "percent of {c2} within each {c}", "{c2} mix inside each {c}",
                     "proportion of {c2} by {c}", "composition of {c} by {c2} in percent", "{c2} share for every {c}"],
    "share": ["share of {c}", "percent of rows by {c}", "what percent is each {c}", "proportion of each {c}",
              "{c} share of total", "relative frequency of {c}", "fraction of rows per {c}", "percentage breakdown of {c}"],
    "avg": ["average {y} by {c}", "mean {y} per {c}", "which {c} has the highest average {y}", "avg {y} for each {c}",
            "typical {y} by {c}", "{y} average per {c}, sorted", "compare average {y} across {c}", "mean of {y} grouped by {c}",
            "rank {c} by average {y}", "what is the average {y} for each {c}"],
    "total": ["total {y} by {c}", "sum of {y} per {c}", "which {c} has the most {y}", "how much {y} per {c}",
              "{y} totals by {c}", "overall {y} by {c}", "add up {y} by {c}", "rank {c} by total {y}", "{y} summed per {c}"],
    "topn_avg": ["top {n} {c} by average {y}", "{n} {c} with the highest average {y}", "best {n} {c} on average {y}",
                 "highest mean {y}: top {n} {c}", "rank {c} by average {y}, top {n}", "{n} {c} with highest typical {y}"],
    "topn_sum": ["top {n} {c} by total {y}", "{n} {c} with the most {y}", "biggest {n} {c} by {y}", "top {n} {c} by {y}",
                 "rank {c} by total {y}, top {n}", "{n} leading {c} in {y}"],
    "bottomn": ["bottom {n} {c} by total {y}", "{n} {c} with the lowest {y}", "lowest {n} {c} by {y}", "least {y}: {n} {c}",
                "worst {n} {c} by {y}", "smallest {n} {c} by total {y}"],
    "hist": ["distribution of {x}", "histogram of {x}", "how is {x} distributed", "spread of {x}", "what does {x} look like",
             "{x} histogram", "range of {x} values", "show the distribution of {x}", "plot {x} distribution", "bin {x}"],
    "density": ["compare the distribution of {x} across {c}", "density of {x} by {c}", "{x} distribution for each {c}",
                "overlay {x} distributions by {c}", "how does {x} differ between {c}", "smoothed {x} by {c}"],
    "box": ["{y} by {c}", "boxplot of {y} by {c}", "compare {y} across {c}", "how does {y} vary by {c}", "{y} across {c}, sorted",
            "spread of {y} for each {c}", "differences in {y} between {c}", "{y} for every {c}", "is {y} different across {c}",
            "{y} broken down by {c}", "box plot {y} per {c}", "which {c} has the highest {y}"],
    "scatter": ["{y} vs {x}", "scatter plot of {y} vs {x}", "relationship between {x} and {y}", "how does {y} relate to {x}",
                "is {y} correlated with {x}", "plot {y} against {x}", "does {y} go up with {x}", "{x} versus {y}",
                "{y} as a function of {x}", "correlation of {x} and {y}"],
    "trend": ["{y} over time", "average {y} per year", "trend of {y}", "how has {y} changed over time", "{y} over the years",
              "yearly average {y}", "is {y} going up", "evolution of {y}", "{y} time series", "track {y} over time",
              "change in {y} over time", "{y} by year"],
    "trend_month": ["monthly average {y}", "average {y} per month", "{y} month by month", "{y} by month", "{y} each month"],
    "trend_sum": ["total {y} per year", "yearly total {y}", "sum of {y} by year", "how much {y} each year", "{y} added up per year"],
    "rows_time": ["rows over time", "records per year", "how many rows each year", "count of records over time",
                  "volume over time", "activity per year", "how many entries per year", "yearly count"],
    "decade": ["average {y} by decade", "{y} per decade", "how has {y} changed by decade", "decade averages of {y}"],
    "metrics": ["distribution of every numeric column", "histograms of all numeric variables", "compare all the metrics",
                "all numeric columns at once", "distributions of {y} and the other numbers", "every metric in one view",
                "plot all numeric variables"],
    "metrics_by": ["all numeric columns by {c}", "every metric split by {c}", "compare all metrics across {c}",
                   "how do all the numbers vary by {c}", "boxplots of every numeric column by {c}"],
    "heat": ["heatmap of {c} and {c2}", "{c} by {c2} counts as a heatmap", "how many rows for each {c} and {c2}",
             "cross tab of {c} and {c2}", "tile chart of {c} vs {c2}"],
    "heat_avg": ["average {y} for each {c} and {c2}", "heatmap of {y} across {c} and {c2}", "{y} by {c} and {c2}",
                 "mean {y} for {c} x {c2}"],
    "eda": ["do eda", "eda", "explore this data", "explore the data", "give me an overview", "quick look at the data",
            "what is in this dataset", "summarize this data visually", "run an exploratory analysis", "eda pls",
            "show me everything", "overview of the dataset", "exploratory data analysis", "first look at this data",
            "explore", "profile this data", "visual summary", "do a full eda", "analyze this dataset", "give me some charts"],
    "eda_c": ["explore {c}", "eda on {c}", "tell me about {c}", "deep dive into {c}", "analyze {c}", "everything about {c}",
              "break down {c}", "look into {c}", "profile {c}", "what about {c}"],
    "eda_n": ["explore {y}", "eda on {y}", "tell me about {y}", "deep dive into {y}", "analyze {y}", "everything about {y}",
              "what drives {y}", "look into {y}", "profile {y}", "investigate {y}"],
}
COLOR = ["colored by {c}", "color by {c}", "by {c}", "split by {c}", "per {c}"]
TRENDLINE = [('geom_smooth(method = "lm")', ["with a trend line", "add a linear fit", "with regression line", "with linear trendline"]),
             ("geom_smooth()", ["with a smoother", "with smooth curve", "add loess"])]
FILTER = ['for "{s}" only', 'only {c} "{s}"', 'where {c} is "{s}"', 'just the "{s}" {c}', 'filter to "{s}"']
TOPN = [5, 8, 10, 10, 12, 15, 20, 25]


def pipe(df, steps, aes, layers):
    head = f"{df} %>%\n  " + "".join(s + " %>%\n  " for s in steps)
    return head + f"ggplot(aes({aes})) +\n  " + " +\n  ".join(layers)


class S:
    def __init__(s, df, cols):
        s.df, s.T = df, dict(cols)
        s.N = [c for c, t in cols if t.startswith("num")]
        s.C = [c for c, t in cols if t.startswith("cat")]
        s.D = [c for c, t in cols if t == "date"]
        s.few = [c for c in s.C if s.T[c] == "cat_few"]

    def skew(s, c):
        return s.T.get(c) == "num_skew"

    def many(s, c):
        return s.T.get(c) in ("cat_many", "cat")


def count_code(s, c, n=None, lump=False):
    if lump:
        return pipe(s.df, [f"count({c} = fct_lump({c}, {n}), sort = TRUE)", f"mutate({c} = fct_reorder({c}, n))"], f"n, {c}", ["geom_col()", 'labs(y = "")'])
    st = [f"count({c}, sort = TRUE)"] + ([f"head({n})"] if n else []) + [f"mutate({c} = fct_reorder({c}, n))"]
    return pipe(s.df, st, f"n, {c}", ["geom_col()", 'labs(y = "")'])


def box_code(s, y, c):
    st = [f"mutate({c} = fct_lump({c}, 10), {c} = fct_reorder({c}, {y}))"] if s.many(c) else [f"mutate({c} = fct_reorder({c}, {y}))"]
    ly = ["geom_boxplot()"] + (["scale_x_log10(labels = comma)"] if s.skew(y) else []) + ['labs(y = "")']
    return pipe(s.df, st, f"{y}, {c}", ly)


def hist_code(s, x):
    return pipe(s.df, [], x, ["geom_histogram()"] + (["scale_x_log10(labels = comma)"] if s.skew(x) else []))


def scatter_code(s, x, y, color=None, smooth=None):
    aes = f"{x}, {y}" + (f", color = {color}" if color else "")
    ly = ["geom_point(alpha = .5)"] + ([smooth] if smooth else []) + (["scale_x_log10(labels = comma)"] if s.skew(x) else []) + (["scale_y_log10(labels = comma)"] if s.skew(y) else [])
    return pipe(s.df, [], aes, ly)


def year_code(s, y=None, c=None, fn="mean", unit="year"):
    d = s.D[0]
    g = f"year = year({d})" if unit == "year" else (f'month = floor_date({d}, "month")' if unit == "month" else f"decade = 10 * (year({d}) %/% 10)")
    key = g.split(" = ")[0]
    if y is None:
        st = [f"count({g}" + (f", {c})" if c else ")")]
        aes = f"{key}, n" + (f", color = {c}" if c else "")
    else:
        col = "average" if fn == "mean" else "total"
        st = [f"group_by({g}" + (f", {c})" if c else ")"), f"summarize({col} = {fn}({y}, na.rm = TRUE), n = n())"]
        aes = f"{key}, {col}" + (f", color = {c}" if c else "")
    return pipe(s.df, st, aes, ["geom_line()", "expand_limits(y = 0)"])


def metrics_code(s, c=None):
    nums = ", ".join(s.N[:4])
    st = [f'pivot_longer(c({nums}), names_to = "metric", values_to = "value")']
    if c:
        return pipe(s.df, st, f"{c}, value", ["geom_boxplot()", 'facet_wrap(~ metric, scales = "free_y")'])
    return pipe(s.df, st, "value", ["geom_histogram()", 'facet_wrap(~ metric, scales = "free")'])


def eda(s, intent, y, c):
    TH = []
    plots = []
    if intent == "eda":
        plots.append(("every numeric column", metrics_code(s)) if len(s.N) >= 2 else (f"distribution of {s.N[0]}", hist_code(s, s.N[0])))
        for cc in s.C[:2]:
            plots.append((f"most common {cc}", count_code(s, cc, 15 if s.many(cc) else None)))
        if s.C:
            plots.append((f"{s.N[0]} by {s.C[0]}", box_code(s, s.N[0], s.C[0])))
        if len(s.N) >= 2:
            plots.append((f"{s.N[1]} vs {s.N[0]}", scatter_code(s, s.N[0], s.N[1], s.few[0] if s.few else None)))
        if s.D:
            plots.append(("rows per year", year_code(s)))
    elif intent == "eda_c":
        plots.append((f"most common {c}", count_code(s, c, 15 if s.many(c) else None)))
        for yy in s.N[:3]:
            plots.append((f"{yy} by {c}", box_code(s, yy, c)))
        if s.D:
            plots.append((f"rows per year by {c}" if c in s.few else "rows per year", year_code(s, None, c if c in s.few else None)))
    else:
        plots.append((f"distribution of {y}", hist_code(s, y)))
        for cc in s.C[:2]:
            plots.append((f"{y} by {cc}", box_code(s, y, cc)))
        for xx in [k for k in s.N if k != y][:2]:
            plots.append((f"{y} vs {xx}", scatter_code(s, xx, y)))
        if s.D:
            plots.append((f"average {y} per year", year_code(s, y)))
    return "\n\n".join(f"# ---- {t}\n{code}" for t, code in plots[:7])


def build(rng, split):
    df, cols = make_schema(rng)
    s = S(df, cols)
    N, C, D = s.N, s.C, s.D
    y = rng.choice(N); x = rng.choice([k for k in N if k != y] or [y])
    c = rng.choice(C); c2 = rng.choice([k for k in C if k != c] or [c])
    few2 = [k for k in s.few if k != c]
    n = rng.choice(TOPN)
    ok = ["count", "topn", "lump", "share", "avg", "total", "topn_avg", "topn_sum", "bottomn", "hist", "box", "eda", "eda_c", "eda_n"]
    if s.few:
        ok += ["density"]
    if few2:
        ok += ["stack", "share_within"]
    if len(N) >= 2:
        ok += ["scatter", "metrics"]
        if s.few:
            ok += ["metrics_by"]
    if len(C) >= 2:
        ok += ["heat", "heat_avg"]
    if D:
        ok += ["trend", "trend_month", "trend_sum", "rows_time", "decade"]
    w = {"eda": 3, "eda_c": 1.5, "eda_n": 1.5, "count": 1.5, "topn": 2, "box": 1.5, "scatter": 1.5, "trend": 1.5}
    intent = rng.choices(ok, [w.get(i, 1) for i in ok])[0]
    slots = dict(y=y, x=x, c=c, c2=c2, n=n)
    if intent == "density":
        slots["c"] = rng.choice(s.few)
    if intent in ("stack", "share_within"):
        slots["c2"] = rng.choice(few2)
    if intent == "metrics_by":
        slots["c"] = rng.choice(s.few)
    body = phr(rng, P[intent], split).format(**slots)
    schema = f"{df}(" + ", ".join(f"{k}:{t}" for k, t in cols) + ")"
    if intent.startswith("eda"):
        code = eda(s, intent, y, c)
        pr = (rng.choice(PREFIX[:6]) if rng.random() < 0.5 else "") + body
        return {"schema": schema, "prompt": pr[:1].upper() + pr[1:] if rng.random() < 0.3 else pr, "code": code, "intent": "r_" + intent, "split": split}

    mods, pre = [], []
    cc, cc2 = slots["c"], slots["c2"]
    # optional filter on a category not otherwise used
    fc = [k for k in C if k not in (cc, cc2)]
    if fc and intent in ("count", "topn", "hist", "box", "scatter", "avg", "total", "trend") and rng.random() < 0.15:
        f = rng.choice(fc); v = rng.choice(LEVELS)
        pre.append(f'filter({f} == "{v}")'); mods.append(phr(rng, FILTER, split).format(s=v, c=f))

    if intent == "count":
        code = count_code(s, cc, 20 if s.T[cc] == "cat_many" else None)
    elif intent == "topn":
        code = count_code(s, cc, n if str(n) in body else 10)
    elif intent == "lump":
        code = count_code(s, cc, n, lump=True)
    elif intent == "stack":
        st = [f"count({cc}, {cc2})"] + ([f'filter(fct_lump({cc}, 15, w = n) != "Other")'] if s.T[cc] == "cat_many" else []) + [f"mutate({cc} = fct_reorder({cc}, n, sum))"]
        code = pipe(df, st, f"n, {cc}, fill = {cc2}", ["geom_col()", 'labs(y = "")'])
    elif intent == "share_within":
        st = ([f"mutate({cc} = fct_lump({cc}, 10))"] if s.many(cc) else []) + [f"count({cc}, {cc2})", f"group_by({cc})", "mutate(pct = n / sum(n))", "ungroup()"]
        code = pipe(df, st, f"pct, {cc}, fill = {cc2}", ["geom_col()", "scale_x_continuous(labels = percent)", 'labs(y = "")'])
    elif intent == "share":
        st = [f"count({cc}, sort = TRUE)", "mutate(pct = n / sum(n))"] + (["head(15)"] if s.T[cc] == "cat_many" else []) + [f"mutate({cc} = fct_reorder({cc}, pct))"]
        code = pipe(df, st, f"pct, {cc}", ["geom_col()", "scale_x_continuous(labels = percent)", 'labs(y = "")'])
    elif intent in ("avg", "total", "topn_avg", "topn_sum", "bottomn"):
        fn, col = ("mean", "average") if intent in ("avg", "topn_avg") else ("sum", "total")
        st = [f"group_by({cc})", f"summarize({col} = {fn}({y}, na.rm = TRUE), n = n())"]
        if intent in ("topn_avg", "topn_sum"):
            st += [f"arrange(desc({col}))", f"head({n})"]
        elif intent == "bottomn":
            st += [f"arrange({col})", f"head({n})"]
        elif s.T[cc] == "cat_many":
            st += [f"arrange(desc({col}))", "head(20)"]
        st.append(f"mutate({cc} = fct_reorder({cc}, {col}))")
        code = pipe(df, st, f"{col}, {cc}", ["geom_col()", 'labs(y = "")'])
    elif intent == "hist":
        code = hist_code(s, x)
    elif intent == "density":
        code = pipe(df, [], f"{x}, fill = {cc}", ["geom_density(alpha = .5)"] + (["scale_x_log10(labels = comma)"] if s.skew(x) else []))
    elif intent == "box":
        code = box_code(s, y, cc)
    elif intent == "scatter":
        col = None
        if s.few and rng.random() < 0.5:
            col = rng.choice(s.few); mods.append(rng.choice(COLOR).format(c=col))
        sm = None
        if rng.random() < 0.45:
            sm, ph = rng.choice(TRENDLINE); mods.append(rng.choice(ph))
        code = scatter_code(s, x, y, col, sm)
    elif intent in ("trend", "trend_month", "trend_sum", "decade"):
        col = None
        if s.few and rng.random() < 0.35:
            col = rng.choice(s.few); mods.append(rng.choice(COLOR).format(c=col))
        unit = {"trend": "year", "trend_month": "month", "trend_sum": "year", "decade": "decade"}[intent]
        code = year_code(s, y, col, "sum" if intent == "trend_sum" else "mean", unit)
    elif intent == "rows_time":
        col = None
        if s.few and rng.random() < 0.4:
            col = rng.choice(s.few); mods.append(rng.choice(COLOR).format(c=col))
        code = year_code(s, None, col)
    elif intent == "metrics":
        code = metrics_code(s)
    elif intent == "metrics_by":
        code = metrics_code(s, cc)
    elif intent == "heat":
        code = pipe(df, [f"count({cc}, {cc2})"], f"{cc2}, {cc}, fill = n", ["geom_tile()"])
    elif intent == "heat_avg":
        code = pipe(df, [f"group_by({cc}, {cc2})", f"summarize(average = mean({y}, na.rm = TRUE))"], f"{cc2}, {cc}, fill = average", ["geom_tile()", "scale_fill_viridis_c()"])

    if pre:
        code = code.replace(f"{df} %>%\n  ", f"{df} %>%\n  " + " %>%\n  ".join(pre) + " %>%\n  ", 1)
    extra = []
    if intent in ("box", "hist", "scatter") and few2 and rng.random() < 0.15:
        fcol = rng.choice(few2)
        if fcol not in code and not pre:
            extra.append(f"facet_wrap(~ {fcol})"); mods.append(rng.choice(FACET).format(c=fcol))
    if rng.random() < 0.12:
        t = rng.choice(["Overview", "Key numbers", "What stands out", "Breakdown", "Trend check", "Top items"])
        extra.append(f'labs(title = "{t}")'); mods.append(rng.choice(TITLE).format(t=t))
    if rng.random() < 0.25:
        tc, tt = rng.choice(THEMES); extra.append(tc); mods.append(rng.choice(tt))
    if ("fill = " in code or "color = " in code) and rng.random() < 0.2:
        lc, lt = rng.choice(LEGEND); extra.append(lc); mods.append(rng.choice(lt))
    if extra:
        code = code.rstrip() + " +\n  " + " +\n  ".join(extra)
    sep = rng.choice([", ", ", ", " ", " and "])
    pr = rng.choice(PREFIX) + body + (sep + sep.join(mods) if mods else "")
    if rng.random() < 0.3:
        pr = pr[:1].upper() + pr[1:]
    return {"schema": schema, "prompt": pr, "code": code, "intent": "r_" + intent, "split": split}


def polished(r, rng):
    var = rng.choices(list(VARIANTS), [0.55, 0.2, 0.25])[0]
    return {**r, "code": polish(r["code"], var, rng), "prompt": polish_prompt(r["prompt"], var, rng), "intent": r["intent"] + "_polish_" + var}


def main():
    rng = random.Random(7)
    out = Path("data_v7"); out.mkdir(exist_ok=True)
    gen = []
    while len(gen) < 60000:
        r = build(rng, "train")
        gen.append(polished(r, rng) if (not r["intent"].startswith("r_eda") and rng.random() < 0.15) else r)
    legacy = [{**json.loads(l), "intent": "legacy", "split": "train"} for l in open("data/train.jsonl")][:8000]
    train = gen + legacy
    rng.shuffle(train)
    vrng = random.Random(77)
    val = [build(vrng, "train") for _ in range(600)]
    trng = random.Random(777)
    test = [build(trng, "test") for _ in range(1500)]
    for name, rows in (("train", train), ("val", val), ("test_unseen_phrasing", test)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(f"train {len(train)} (generated {len(gen)}, legacy {len(legacy)}), val {len(val)}, test {len(test)}")


if __name__ == "__main__":
    main()
