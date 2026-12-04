// GGLLM in plain JavaScript: a 5.16M-param ggplot2 code model (v4, schema anonymization).
// Same math as ggllm_core.py (PyTorch). Weights: fp16 in weights.bin, manifest in model.json.
(function (root) {
  "use strict";

  // ---------------------------------------------------------------- fp16 -> fp32
  function halfToFloat(u16) {
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      out[i] = e === 0 ? s * Math.pow(2, -14) * (f / 1024)
        : e === 31 ? (f ? NaN : s * Infinity)
        : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return out;
  }

  // ---------------------------------------------------------------- tokenizer
  class Tokenizer {
    constructor(meta) {
      this.vocab = meta.vocab;
      this.byteOffset = meta.byte_offset;
      Object.assign(this, meta.ids);
      this.byFirst = new Map();
      for (let id = this.byteOffset + 256; id < this.vocab.length; id++) {
        const t = this.vocab[id], c = t[0];
        if (!this.byFirst.has(c)) this.byFirst.set(c, []);
        this.byFirst.get(c).push([t, id]);
      }
      for (const arr of this.byFirst.values()) arr.sort((a, b) => b[0].length - a[0].length);
      this.enc = new TextEncoder(); this.dec = new TextDecoder();
    }
    encodeText(text) {
      const ids = []; let i = 0;
      while (i < text.length) {
        let hit = false;
        for (const [t, id] of this.byFirst.get(text[i]) || []) {
          if (text.startsWith(t, i)) { ids.push(id); i += t.length; hit = true; break; }
        }
        if (!hit) {
          const ch = String.fromCodePoint(text.codePointAt(i));
          for (const b of this.enc.encode(ch)) ids.push(this.byteOffset + b);
          i += ch.length;
        }
      }
      return ids;
    }
    encodePrompt(schema, prompt) {
      return [this.bos_id, this.schema_id, ...this.encodeText(schema), this.prompt_id, ...this.encodeText(prompt), this.code_id];
    }
    decode(ids) {
      const bytes = [];
      for (const id of ids) {
        if (id === this.eos_id) break;
        if (id < this.byteOffset) continue;
        if (id < this.byteOffset + 256) bytes.push(id - this.byteOffset);
        else for (const b of this.enc.encode(this.vocab[id])) bytes.push(b);
      }
      return this.dec.decode(new Uint8Array(bytes));
    }
  }

  // ---------------------------------------------------------------- schema anonymization
  const SCHEMA_RE = /^\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*\((.*)\)\s*$/s;
  function parseSchema(schema) {
    const m = schema.match(SCHEMA_RE);
    if (!m) return ["df", [["x", "num"], ["y", "num"], ["group", "cat"], ["date", "date"]]];
    const cols = [];
    for (let part of m[2].split(",")) {
      part = part.trim();
      if (part.includes(":")) { const k = part.indexOf(":"); cols.push([part.slice(0, k).trim(), part.slice(k + 1).trim()]); }
      else if (part) cols.push([part, "num"]);
    }
    return [m[1], cols];
  }
  const ARG_NAMES = new Set(["x", "y", "color", "colour", "fill", "size", "shape", "linetype", "group", "alpha", "label", "n", "w", "wt",
    "sort", "name", "value", "values", "scales", "ncol", "nrow", "bins", "binwidth", "width", "height", "method",
    "se", "title", "subtitle", "caption", "labels", "breaks", "position", "data", "mapping", "hjust", "vjust",
    "angle", "xmin", "xmax", "ymin", "ymax", "xintercept", "yintercept", "lty", "linewidth", "family", "face"]);
  const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  function anonymize(schema, prompt) {
    const [df, cols] = parseSchema(schema);
    const fwd = new Map([[df, "@DF@"]]), count = { N: 0, C: 0, D: 0 };
    for (const [name, t] of cols) {
      const k = { num: "N", cat: "C", date: "D" }[t.split("_")[0]] || "N";
      count[k]++;
      if (!fwd.has(name)) fwd.set(name, `@${k}${count[k]}@`);
    }
    const strs = [...new Set([...prompt.matchAll(/"([^"]+)"/g)].map(m => m[1]))].slice(0, 4);
    const sfwd = new Map(strs.map((s, i) => [s, `@S${i + 1}@`]));
    const names = [...fwd.keys()].sort((a, b) => b.length - a.length);
    // argument-like names (aes(x = x)) are left alone before "="; every other column name is always replaced
    const argn = names.filter(n => ARG_NAMES.has(n)), othn = names.filter(n => !ARG_NAMES.has(n)), alts = [];
    if (othn.length) alts.push("(?:" + othn.map(esc).join("|") + ")(?![A-Za-z0-9_.@])");
    if (argn.length) alts.push("(?:" + argn.map(esc).join("|") + ")(?![A-Za-z0-9_.@])(?!\\s*=(?!=))");
    const pat = new RegExp("(?<![A-Za-z0-9_.@])(" + alts.join("|") + ")", "g");
    // in the prompt: case-insensitive, and plural "s"/"es" also maps to the column
    const low = new Map();
    for (const k of names) for (const f of [k, k + "s", k + "es", ...(k.endsWith("y") ? [k.slice(0, -1) + "ies"] : [])]) if (!low.has(f.toLowerCase())) low.set(f.toLowerCase(), fwd.get(k));
    const loose = new RegExp("(?<![A-Za-z0-9_.@])(" + [...low.keys()].sort((a, b) => b.length - a.length).map(esc).join("|") + ")(?![A-Za-z0-9_.@])", "gi");
    const sub = (t, p = false) => {
      for (const [s, ph] of sfwd) t = t.split(`"${s}"`).join(`"${ph}"`);
      return p ? t.replace(loose, (m, g) => low.get(g.toLowerCase())) : t.replace(pat, m => fwd.get(m));
    };
    const back = new Map();
    for (const [k, v] of fwd) back.set(v, k);
    for (const [k, v] of sfwd) back.set(v, k);
    return { schema: sub(schema), prompt: sub(prompt, true), back };
  }
  function deanonymize(text, back) {
    for (const ph of [...back.keys()].sort((a, b) => b.length - a.length)) text = text.split(ph).join(back.get(ph));
    return text;
  }

  // ---------------------------------------------------------------- model
  class Model {
    constructor(meta, buffer) {
      this.cfg = meta.cfg;
      const all = halfToFloat(new Uint16Array(buffer));
      this.W = {};
      for (const [k, t] of Object.entries(meta.tensors)) {
        const n = t.shape.reduce((a, b) => a * b, 1);
        this.W[k] = all.subarray(t.offset, t.offset + n);
      }
      const c = this.cfg;
      this.D = c.d_model; this.H = c.n_heads; this.KV = c.n_kv_heads; this.hd = c.d_model / c.n_heads;
      this.hidden = Math.floor((Math.floor(c.d_model * c.ffn_mult) + 63) / 64) * 64;
      this.mask = c.mem_buckets - 1; this.memDim = c.mem_dim; this.V = c.vocab_size;
      const half = this.hd / 2;
      this.cos = []; this.sin = [];
      for (let p = 0; p < c.max_seq_len; p++) {
        const cs = new Float32Array(half), sn = new Float32Array(half);
        for (let i = 0; i < half; i++) {
          const f = 1 / Math.pow(10000, (2 * i) / this.hd), a = p * f;
          cs[i] = Math.cos(a); sn[i] = Math.sin(a);
        }
        this.cos.push(cs); this.sin.push(sn);
      }
    }
    lin(W, x, out, inDim, outDim, bias) {
      for (let o = 0; o < outDim; o++) {
        let s = bias ? bias[o] : 0; const r = o * inDim;
        for (let i = 0; i < inDim; i++) s += W[r + i] * x[i];
        out[o] = s;
      }
      return out;
    }
    rms(x, w, out, off = 0, n = x.length) {
      let ss = 0;
      for (let i = 0; i < n; i++) ss += x[off + i] * x[off + i];
      const r = 1 / Math.sqrt(ss / n + 1e-6);
      for (let i = 0; i < n; i++) out[off + i] = x[off + i] * r * w[i];
      return out;
    }
    rope(v, off, pos) {
      const half = this.hd / 2, c = this.cos[pos], s = this.sin[pos];
      for (let i = 0; i < half; i++) {
        const a = v[off + i], b = v[off + half + i];
        v[off + i] = a * c[i] - b * s[i];
        v[off + half + i] = b * c[i] + a * s[i];
      }
    }
    newState() {
      return { pos: 0, p1: 0, p2: 0, K: Array.from({ length: this.cfg.n_layers }, () => []), Vc: Array.from({ length: this.cfg.n_layers }, () => []) };
    }
    // One token through the network; returns logits (Float32Array of vocab size).
    step(id, st) {
      const { D, H, KV, hd, W } = this, rep = H / KV;
      const x = W["tok_emb.weight"].slice(id * D, (id + 1) * D);
      // hashed bigram/trigram memory, gated by the embedding
      const h2 = ((st.p1 * 1000003) ^ id) & this.mask;
      const h3 = (((st.p2 * 1000003) ^ (st.p1 * 10007)) ^ id) & this.mask;
      const md = this.memDim, mem = new Float32Array(2 * md);
      mem.set(W["api_mem.emb2.weight"].subarray(h2 * md, (h2 + 1) * md), 0);
      mem.set(W["api_mem.emb3.weight"].subarray(h3 * md, (h3 + 1) * md), md);
      const pr = this.lin(W["api_mem.proj.weight"], mem, new Float32Array(D), 2 * md, D);
      const g = this.lin(W["api_mem.gate.weight"], x, new Float32Array(D), D, D, W["api_mem.gate.bias"]);
      for (let i = 0; i < D; i++) x[i] += pr[i] / (1 + Math.exp(-g[i]));
      st.p2 = st.p1; st.p1 = id;

      const xn = new Float32Array(D), q = new Float32Array(D), att = new Float32Array(D), o = new Float32Array(D);
      const k = new Float32Array(KV * hd), v = new Float32Array(KV * hd);
      const hb = new Float32Array(2 * this.hidden), hg = new Float32Array(this.hidden), f = new Float32Array(D);
      const scale = 1 / Math.sqrt(hd);
      for (let l = 0; l < this.cfg.n_layers; l++) {
        const p = `blocks.${l}.`;
        this.rms(x, W[p + "norm1.weight"], xn);
        this.lin(W[p + "attn.q_proj.weight"], xn, q, D, D);
        this.lin(W[p + "attn.k_proj.weight"], xn, k, D, KV * hd);
        this.lin(W[p + "attn.v_proj.weight"], xn, v, D, KV * hd);
        for (let h = 0; h < H; h++) { this.rms(q, W[p + "attn.q_norm.weight"], q, h * hd, hd); this.rope(q, h * hd, st.pos); }
        for (let h = 0; h < KV; h++) { this.rms(k, W[p + "attn.k_norm.weight"], k, h * hd, hd); this.rope(k, h * hd, st.pos); }
        st.K[l].push(k.slice()); st.Vc[l].push(v.slice());
        const T = st.K[l].length, sc = new Float32Array(T);
        for (let h = 0; h < H; h++) {
          const kh = Math.floor(h / rep) * hd; let mx = -Infinity;
          for (let t = 0; t < T; t++) {
            let s = 0; const kk = st.K[l][t];
            for (let i = 0; i < hd; i++) s += q[h * hd + i] * kk[kh + i];
            sc[t] = s * scale; if (sc[t] > mx) mx = sc[t];
          }
          let z = 0;
          for (let t = 0; t < T; t++) { sc[t] = Math.exp(sc[t] - mx); z += sc[t]; }
          for (let i = 0; i < hd; i++) att[h * hd + i] = 0;
          for (let t = 0; t < T; t++) {
            const w = sc[t] / z, vv = st.Vc[l][t];
            for (let i = 0; i < hd; i++) att[h * hd + i] += w * vv[kh + i];
          }
        }
        this.lin(W[p + "attn.o_proj.weight"], att, o, D, D);
        for (let i = 0; i < D; i++) x[i] += o[i];
        this.rms(x, W[p + "norm2.weight"], xn);
        this.lin(W[p + "ffn.w12.weight"], xn, hb, D, 2 * this.hidden);
        for (let i = 0; i < this.hidden; i++) { const a = hb[i]; hg[i] = (a / (1 + Math.exp(-a))) * hb[this.hidden + i]; }
        this.lin(W[p + "ffn.w3.weight"], hg, f, this.hidden, D);
        for (let i = 0; i < D; i++) x[i] += f[i];
      }
      st.pos++;
      this.rms(x, W["norm_f.weight"], xn);
      return this.lin(W["tok_emb.weight"], xn, new Float32Array(this.V), D, this.V);   // tied head
    }
  }

  function sample(logits, temp, topP, rnd) {
    if (!(temp > 0)) { let b = 0; for (let i = 1; i < logits.length; i++) if (logits[i] > logits[b]) b = i; return b; }
    let mx = -Infinity; for (const v of logits) if (v / temp > mx) mx = v / temp;
    const idx = [...logits.keys()], p = Array.from(logits, v => Math.exp(v / temp - mx));
    const z = p.reduce((a, b) => a + b, 0);
    idx.sort((a, b) => p[b] - p[a]);
    let cum = 0; const keep = [];
    for (const i of idx) { const pi = p[i] / z; if (cum > topP) break; keep.push([i, pi]); cum += pi; }
    const s = keep.reduce((a, b) => a + b[1], 0); let r = rnd() * s;
    for (const [i, pi] of keep) { r -= pi; if (r <= 0) return i; }
    return keep[keep.length - 1][0];
  }

  // Full pipeline: anonymize -> encode -> prefill -> sample -> decode -> deanonymize.
  // onToken(partialCode) is called after each new token; async so the page can repaint.
  async function generate(model, tok, schema, prompt, { temp = 0, topP = 0.9, maxNew = 420, onToken, rnd = Math.random, yieldEvery = 4 } = {}) {
    const an = anonymize(schema, prompt);
    const ids = tok.encodePrompt(an.schema, an.prompt);
    const st = model.newState(); let logits;
    // placeholders that are not in this schema may never be generated
    const banned = tok.vocab.map((t, i) => /^@[A-Z]+\d*@$/.test(t) && !an.back.has(t) ? i : -1).filter(i => i >= 0);
    for (const id of ids) logits = model.step(id, st);
    const out = [], steps = Math.min(maxNew, model.cfg.max_seq_len - ids.length);
    for (let s = 0; s < steps; s++) {
      for (const b of banned) logits[b] = -Infinity;
      const id = sample(logits, temp, topP, rnd);
      if (id === tok.eos_id) break;
      out.push(id);
      if (onToken) onToken(deanonymize(tok.decode(out), an.back), out, an, ids);
      if (yieldEvery && s % yieldEvery === 0) await new Promise(r => setTimeout(r, 0));
      logits = model.step(id, st);
    }
    return { code: deanonymize(tok.decode(out), an.back).trim(), anon: an, promptIds: ids, outIds: out, promptTokens: ids.length, newTokens: out.length };
  }

  const api = { Tokenizer, Model, anonymize, deanonymize, parseSchema, generate, sample };
  if (typeof module !== "undefined") module.exports = api; else root.GGLLM = api;
})(typeof window !== "undefined" ? window : globalThis);
