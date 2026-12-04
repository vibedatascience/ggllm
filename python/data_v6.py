#!/usr/bin/env python3
"""
Polish styles: one background colour on plot and panel, dark text, a single highlight colour for un-mapped geoms,
left-aligned bold title, no minor grid, no axis ticks, legend on top, 10pt margins. Standard fonts only.
"""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import data_v5 as d5

VARIANTS = {
    "light": ("#F2F4F8", "#151C28", "#7F055F"),
    "paper": ("#fafafa", "#151C28", "#b20e10"),
    "dark": ("#151C28", "#F2F4F8", "#ABFF4F"),
}
POLISH = {
    "light": ["make it polished", "polish it", "make it look nice", "publication ready", "in a polished editorial style",
              "make it pretty", "presentation ready", "clean it up nicely", "make it look professional", "polished version",
              "on a light grey background", "magazine style"],
    "paper": ["polished on a paper background", "off-white background, polished", "make it polished with a red accent",
              "editorial style on white", "clean paper look"],
    "dark": ["dark mode", "make it polished in dark mode", "dark theme polished", "dark background version",
             "polished dark style", "night mode"],
}


def polish_block(var):
    bg, fg, _ = VARIANTS[var]
    return ("theme_minimal(base_size = 12) +\n  theme(\n    "
            + ",\n    ".join([
                f'plot.background = element_rect(fill = "{bg}", colour = "{bg}")',
                f'panel.background = element_rect(fill = "{bg}", colour = "{bg}")',
                f'text = element_text(colour = "{fg}")',
                f'axis.text = element_text(colour = "{fg}")',
                'plot.title = element_text(face = "bold", size = 16)',
                'plot.title.position = "plot"',
                'plot.caption.position = "plot"',
                "panel.grid.minor = element_blank()",
                "axis.ticks = element_blank()",
                'legend.position = "top"',
                "plot.margin = margin(10, 10, 10, 10)",
            ]) + "\n  )")


def highlight(code, hl):
    """Give geoms with no colour/fill mapping the highlight colour."""
    if re.search(r"\b(fill|color|colour) = ", code.split("+")[0]):
        return code
    reps = [("geom_col()", f'geom_col(fill = "{hl}")'), ("geom_bar()", f'geom_bar(fill = "{hl}")'),
            ("geom_histogram(bins = 30)", f'geom_histogram(bins = 30, fill = "{hl}")'),
            ("geom_histogram()", f'geom_histogram(fill = "{hl}")'),
            ("geom_line(linewidth = 0.9)", f'geom_line(linewidth = 0.9, colour = "{hl}")'),
            ("geom_line()", f'geom_line(colour = "{hl}")'),
            ("geom_point(alpha = 0.6)", f'geom_point(alpha = 0.6, colour = "{hl}")'),
            ("geom_point()", f'geom_point(colour = "{hl}")'),
            ("geom_boxplot()", f'geom_boxplot(fill = "{hl}", alpha = 0.5)'),
            ("geom_point(alpha = .5)", f'geom_point(alpha = .5, colour = "{hl}")')]
    for a, b in reps:
        code = code.replace(a, b)
    return code


THEME_LINE = re.compile(r"\s*\+\s*\n\s*(theme_(minimal|classic|bw|light)\([^)]*\)|theme_light\(\))\s*$")
LEGEND_LINE = re.compile(r'\s*\+\s*\n\s*theme\(legend\.position = "[a-z]+"\)')


def polish(code, var, rng):
    """Replace the final theme (or append) with the polish block."""
    code = LEGEND_LINE.sub("", code)
    code = THEME_LINE.sub("", code.rstrip())
    code = highlight(code, VARIANTS[var][2])
    return code.rstrip() + " +\n  " + polish_block(var)


def polish_prompt(prompt, var, rng):
    prompt = re.sub(r",?\s*(with )?(minimal|classic|bw|light|black and white|clean minimal) (theme|look)", "", prompt)
    prompt = re.sub(r",?\s*(legend (at|on|below)[a-z ]*|no legend|hide legend|without legend|put the legend at the bottom)", "", prompt)
    return prompt.rstrip(" ,") + rng.choice([", ", " and ", ", ", " - "]) + rng.choice(POLISH[var])


def polish_examples(n, seed=11):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        r = d5.build(rng, "train")
        if r["intent"].startswith("eda"):
            continue
        var = rng.choices(list(VARIANTS), [0.55, 0.2, 0.25])[0]
        out.append({**r, "code": polish(r["code"], var, rng), "prompt": polish_prompt(r["prompt"], var, rng),
                    "intent": "polish_" + var, "split": "train"})
    return out


if __name__ == "__main__":
    ex = polish_examples(6)
    for r in ex[:3]:
        print(r["prompt"], "\n" + r["code"], "\n")
