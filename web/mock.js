// Builds R code for a fake data frame that matches a schema like
// "pins(day:date, saves:num, clicks:num, surface:cat, country:cat)".
// First cat column x date column form a clean grid so line/area charts look right.
(function (root) {
  const LEVELS = [["North", "South", "East", "West"], ["Web", "App", "Store", "Partner"], ["Q1", "Q2", "Q3", "Q4"], ["S", "M", "L", "XL"]];
  function mockR(schema, parseSchema) {
    const [df, cols] = parseSchema(schema);
    const cats = cols.filter(c => c[1] === "cat_few" || c[1] === "cat").map(c => c[0]);
    const nWeeks = 24, nLev = 4, n = cats.length ? nWeeks * nLev : nWeeks * 4;
    const lines = ["set.seed(42)", `n <- ${n}`];
    const parts = []; let k = 0, j = 0;
    const firstFew = cols.find(c => c[1] === "cat_few" || c[1] === "cat");
    const grp = firstFew ? `factor(rep(c(${LEVELS[0].map(s => `"${s}"`).join(", ")}), each = ${nWeeks}))` : null;
    if (grp) lines.push(`.g <- ${grp}`);
    for (const [name, t] of cols) {
      const nm = /^[A-Za-z.][A-Za-z0-9._]*$/.test(name) ? name : "`" + name + "`";
      if (t === "date") parts.push(`${nm} = rep(seq.Date(as.Date("2026-01-05"), by = "week", length.out = ${nWeeks}), length.out = n)`);
      else if (t.startsWith("cat")) {
        if (t === "cat_many" || (t === "cat" && !(firstFew && firstFew[0] === name))) {
          const kk = t === "cat_many" ? 25 : 10;
          parts.push(`${nm} = factor(sample(paste0("${name.slice(0, 3)}_", 1:${kk}), n, TRUE, prob = ${kk}:1))`);
        } else parts.push(j === 0 ? `${nm} = .g` : `${nm} = factor(sample(c(${LEVELS[j % LEVELS.length].map(s => `"${s}"`).join(", ")}), n, TRUE))`);
        j++;
      } else if (t === "num_skew") {
        k++;
        parts.push(`${nm} = round(rlnorm(n, ${2 + k}, 1), 2)`);
      } else {
        k++;
        const walk = grp ? `ave(rnorm(n, 0, 1.5), .g, FUN = cumsum)` : `cumsum(rnorm(n, 0, 1.5))`;
        const lvl = grp ? ` + 7 * as.integer(.g)` : "";
        parts.push(`${nm} = round(abs(${20 + 9 * k}${lvl} + ${walk} + rnorm(n, 0, 3)), 2)`);
      }
    }
    const dfn = /^[A-Za-z.][A-Za-z0-9._]*$/.test(df) ? df : "df";
    lines.push(`${dfn} <- data.frame(\n  ${parts.join(",\n  ")}\n)`);
    return lines.join("\n");
  }
  // R code that loads a real dataset CSV (dates parsed, text as factors).
  function loadR(ds, path) {
    const lines = [`${ds.name} <- read.csv("${path}", stringsAsFactors = TRUE)`];
    ds.cols.forEach((c, i) => { if (ds.types[i] === "date") lines.push(`${ds.name}$${c} <- as.Date(${ds.name}$${c})`); });
    return lines.join("\n");
  }
  if (typeof module !== "undefined") module.exports = { mockR, loadR }; else { root.mockR = mockR; root.loadR = loadR; }
})(typeof window !== "undefined" ? window : globalThis);
