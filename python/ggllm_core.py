#!/usr/bin/env python3
"""Core tokenizer, GGLLM Transformer with KV-cache + APIHashMemory, and R verifier."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Domain-Atomic + UTF-8 Byte-Fallback Tokenizer (with FIM + ggplot2 4.0)
# =============================================================================

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|schema|>",
    "<|prompt|>",
    "<|code|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
]

GGPLOT4_PRIMITIVES = [
    # Core grammar & pipes
    "library(ggplot2)\n", "ggplot(", "aes(", "vars(", "after_stat(", "I(",
    " +\n  ", " |>\n  ", " |> ", ", ", " = ", " == ", " != ", " <- ",
    # Geoms
    "geom_point(", "geom_line(", "geom_col(", "geom_bar(", "geom_histogram(",
    "geom_density(", "geom_boxplot(", "geom_violin(", "geom_smooth(",
    "geom_area(", "geom_tile(", "geom_bin_2d(", "geom_jitter(", "geom_hline(",
    "geom_vline(", "geom_text(", "geom_label(", "geom_ribbon(", "geom_errorbar(",
    "geom_step(", "geom_path(", "geom_rug(", "geom_sf(",
    # Scales & guides
    "scale_x_continuous(", "scale_y_continuous(", "scale_x_log10(",
    "scale_y_log10(", "scale_x_date(", "scale_color_viridis_d(",
    "scale_fill_viridis_d(", "scale_color_viridis_c(", "scale_fill_viridis_c(",
    "scale_color_brewer(", "scale_fill_brewer(", "scale_color_manual(",
    "scale_fill_manual(", "labels = scales::comma", "labels = scales::percent",
    "guide_axis_theta(", "guides(",
    # Coords & facets (ggplot2 4.0 native)
    "facet_wrap(", "facet_grid(", "coord_flip()", "coord_cartesian(",
    "coord_radial(", "inner.radius = ", "start = ", "end = ", "rotate_angle = TRUE",
    "expand = FALSE",
    # Themes & labels
    "labs(", "theme_minimal(", "theme_classic(", "theme_bw(", "theme_light(",
    "theme_void(", "theme_dark(", "theme(", "element_text(", "element_blank()",
    'legend.position = "bottom"', 'legend.position = "none"',
    'legend.position = "top"', "base_size = ",
    # Common arguments & values
    "x = ", "y = ", "color = ", "colour = ", "fill = ", "size = ",
    "linewidth = ", "alpha = ", "shape = ", "linetype = ", "group = ",
    "bins = ", "binwidth = ", "width = ", "height = ",
    'position = "dodge"', 'position = "fill"', 'position = "stack"',
    'position = "identity"', 'method = "lm"', 'method = "loess"',
    "se = FALSE", "se = TRUE", "quantile.type = ", 'scales = "free_y"',
    'scales = "free"', "ncol = ", "nrow = ", 'palette = "Set2"',
    'palette = "Dark2"', 'title = "', 'subtitle = "', 'x = "', 'y = "',
    'caption = "', "TRUE", "FALSE", "NULL", "NA",
    # High-frequency prompt phrases
    "scatter plot", "line chart", "bar chart", "boxplot", "violin plot",
    "histogram", "density plot", "heatmap", "radial chart", "donut chart",
    "area chart", "colored by ", "filled by ", "faceted by ", "sized by ",
    "with linear trendline", "with smooth curve", "with minimal theme",
    "with classic theme", "with bw theme", "with light theme",
    "log y-axis", "flipped axes", "legend at bottom", "no legend",
    "viridis color scale", "Set2 fill palette", ":num", ":cat", ":date",
]


V5_TOKENS = [
    ":num_skew", ":cat_few", ":cat_many", "# ---- ", "\n\n# ---- ", "distribution of ", "rows by ", "top 10 ", " vs ",
    "rows per month", "average ", " per month", " |>\n  ggplot(aes(", "ggplot(aes(", "dplyr::count(", "dplyr::slice_max(",
    "dplyr::slice_min(", "dplyr::summarise(", "dplyr::mutate(", "dplyr::filter(", "n, n = ", "reorder(", ", y = n",
    "na.rm = TRUE)", ".by = ", ".by = c(month, ", ".by = month)", "month", 'month = as.Date(format(', ', "%Y-%m-01")))',
    "avg = mean(", "total = sum(", "dplyr::mutate(share = n / sum(n))", "share", " %in% names(sort(table(",
    "), decreasing = TRUE))[1:10])", "labs(x = NULL)", "geom_col()", "geom_bar()", "geom_boxplot()",
    "geom_histogram(bins = 30)", "scale_x_log10()", "scale_y_log10()", "geom_line(linewidth = 0.9)",
    "geom_point(alpha = 0.5)", "geom_point(alpha = 0.6)", "theme_minimal(base_size = 11)",
    "theme_minimal(base_size = 12)", "scale_y_continuous(labels = scales::percent)",
    'geom_smooth(method = "lm", se = FALSE)', 'geom_smooth(method = "loess", se = FALSE)', "geom_density(alpha = 0.35)",
    "dplyr::count(month)", "geom_point(size = 1.5)", "theme(legend.position = ",
    # prompt words
    "top ", " by ", "average ", "total ", "explore", "over time", "per ", "count", "share of ", "how many", "show me ",
    "plot ", "distribution", "compare ", "trend", "colored by ", "most common ", "highest ", "lowest ", "monthly ",
]

V6_TOKENS = [
    # tidyverse idioms
    " %>%\n  ", " %>%", "fct_reorder(", "fct_lump(", "fct_lump_n(", "count(", "sort = TRUE)", "mutate(", "filter(",
    "summarize(", "group_by(", "ungroup()", "arrange(", "desc(", "n = n()", "head(", "pivot_longer(", "names_to = ",
    "values_to = ", "geom_point()", "geom_line()", "facet_wrap(~ ", 'scales = "free")', 'scales = "free_y")',
    'scales = "free_x")', "labels = percent", "labels = dollar", "labels = comma", "expand_limits(", "str_detect(",
    "year(", "floor_date(", "reorder_within(", "scale_y_reordered()", "%in% c(", "is.na(", "!is.na(", "ggplot(aes(",
    "geom_histogram()", "scale_y_continuous(labels = percent)", "scale_x_continuous(labels = percent)", "labs(x = ",
    "labs(title = ", ", y = ", "na.rm = TRUE", "mean(", "sum(", "median(", "n()", "pct = ", "total = ", "value",
    # polish block
    "theme(\n    ", "plot.background = element_rect(fill = ", "panel.background = element_rect(fill = ", ", colour = ",
    "text = element_text(colour = ", "axis.text = element_text(colour = ", 'plot.title = element_text(face = "bold", size = 16)',
    'plot.title.position = "plot"', 'plot.caption.position = "plot"', "panel.grid.minor = element_blank()",
    "axis.ticks = element_blank()", "plot.margin = margin(10, 10, 10, 10)", ",\n    ", "\n  )", '"#F2F4F8"', '"#151C28"',
    '"#7F055F"', '"#fafafa"', '"#b20e10"', '"#ABFF4F"', "polish", "polished", "<|unused_0|>",
]

ANON_TOKENS = (["@DF@"] + [f"@N{i}@" for i in range(1, 9)] + [f"@C{i}@" for i in range(1, 9)]
               + [f"@D{i}@" for i in range(1, 5)] + [f"@S{i}@" for i in range(1, 5)])


class GGPlotTokenizer:
    """Greedy longest-match ggplot2 4.0 tokenizer with UTF-8 byte fallback.
    anon=True adds placeholder tokens (@DF@, @N1@, @C1@, @D1@, @S1@) used by schema anonymization."""

    def __init__(self, anon: bool = False, v5: bool = False, v6: bool = False) -> None:
        self.anon = anon
        self.v5 = v5
        self.v6 = v6
        self.id_to_tok: List[str] = []
        self.tok_to_id: Dict[str, int] = {}

        for tok in SPECIAL_TOKENS:
            self._add(tok)
        self.byte_offset = len(self.id_to_tok)
        for b in range(256):
            self._add(f"<|byte_{b:02x}|>")
        prims = GGPLOT4_PRIMITIVES + (ANON_TOKENS if anon else []) + (V5_TOKENS if v5 else []) + (V6_TOKENS if v6 else [])
        for tok in prims:
            self._add(tok)

        self.by_first: Dict[str, List[Tuple[str, int]]] = {}
        for tok in prims:
            tid = self.tok_to_id[tok]
            self.by_first.setdefault(tok[0], []).append((tok, tid))
        for k in self.by_first:
            self.by_first[k].sort(key=lambda pair: len(pair[0]), reverse=True)

        self.pad_id = self.tok_to_id["<|pad|>"]
        self.bos_id = self.tok_to_id["<|bos|>"]
        self.eos_id = self.tok_to_id["<|eos|>"]
        self.schema_id = self.tok_to_id["<|schema|>"]
        self.prompt_id = self.tok_to_id["<|prompt|>"]
        self.code_id = self.tok_to_id["<|code|>"]
        self.fim_prefix_id = self.tok_to_id["<|fim_prefix|>"]
        self.fim_suffix_id = self.tok_to_id["<|fim_suffix|>"]
        self.fim_middle_id = self.tok_to_id["<|fim_middle|>"]

    def _add(self, tok: str) -> None:
        if tok not in self.tok_to_id:
            self.tok_to_id[tok] = len(self.id_to_tok)
            self.id_to_tok.append(tok)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_tok)

    def encode_text(self, text: str) -> List[int]:
        ids: List[int] = []
        i, n = 0, len(text)
        while i < n:
            matched = False
            for tok, tid in self.by_first.get(text[i], ()):
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                for b in text[i].encode("utf-8"):
                    ids.append(self.byte_offset + b)
                i += 1
        return ids

    def encode_prompt_task(
        self, schema: str, prompt: str, code: Optional[str] = None
    ) -> Tuple[List[int], int]:
        """Returns (token_ids, target_start_index)."""
        ids = (
            [self.bos_id, self.schema_id]
            + self.encode_text(schema)
            + [self.prompt_id]
            + self.encode_text(prompt)
            + [self.code_id]
        )
        target_start = len(ids)
        if code is not None:
            ids += self.encode_text(code) + [self.eos_id]
        return ids, target_start

    def encode_fim_task(
        self,
        prefix: str,
        suffix: str,
        middle: Optional[str] = None,
        schema: str = "",
        mode: str = "psm",
    ) -> Tuple[List[int], int]:
        """Encode Fill-in-the-Middle in PSM or SPM format. Returns (ids, target_start)."""
        ids = [self.bos_id]
        if schema:
            ids += [self.schema_id] + self.encode_text(schema)
        if mode == "spm":
            ids += (
                [self.fim_suffix_id]
                + self.encode_text(suffix)
                + [self.fim_prefix_id]
                + self.encode_text(prefix)
                + [self.fim_middle_id]
            )
        else:
            ids += (
                [self.fim_prefix_id]
                + self.encode_text(prefix)
                + [self.fim_suffix_id]
                + self.encode_text(suffix)
                + [self.fim_middle_id]
            )
        target_start = len(ids)
        if middle is not None:
            ids += self.encode_text(middle) + [self.eos_id]
        return ids, target_start

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        out = bytearray()
        for tid in ids:
            if tid == self.eos_id and skip_special:
                break
            if tid < self.byte_offset:
                if not skip_special:
                    out.extend(self.id_to_tok[tid].encode("utf-8"))
            elif tid < self.byte_offset + 256:
                out.append(tid - self.byte_offset)
            elif tid < len(self.id_to_tok):
                out.extend(self.id_to_tok[tid].encode("utf-8"))
        return out.decode("utf-8", errors="replace")


# =============================================================================
# 2. GGLLM Architecture (RMSNorm, RoPE, GQA+QK-Norm, SwiGLU, APIHashMemory, KV-Cache)
# =============================================================================

@dataclass
class GGLLMConfig:
    vocab_size: int = 512
    max_seq_len: int = 512
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 2
    ffn_mult: float = 2.667
    use_api_memory: bool = True
    mem_buckets: int = 4096
    mem_dim: int = 64

    @staticmethod
    def from_preset(name: str, vocab_size: int, use_api_memory: bool = True) -> "GGLLMConfig":
        presets = {
            "nano":   dict(d_model=256, n_layers=6,  n_heads=4,  n_kv_heads=2, mem_buckets=4096,  mem_dim=64),
            "small":  dict(d_model=512, n_layers=10, n_heads=8,  n_kv_heads=4, mem_buckets=16384, mem_dim=96),
            "v5":     dict(d_model=384, n_layers=8,  n_heads=6,  n_kv_heads=2, mem_buckets=4096,  mem_dim=96),
            "medium": dict(d_model=768, n_layers=16, n_heads=12, n_kv_heads=4, mem_buckets=32768, mem_dim=128),
        }
        return GGLLMConfig(vocab_size=vocab_size, use_api_memory=use_api_memory, **presets[name])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def precompute_rope(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    T, D = x.size(1), x.size(3)
    half = D // 2
    c = cos[start_pos : start_pos + T].unsqueeze(0).unsqueeze(2).to(x.dtype)
    s = sin[start_pos : start_pos + T].unsqueeze(0).unsqueeze(2).to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class APIHashMemory(nn.Module):
    """Causal bigram + trigram hashed embedding channel with exact KV-cache parity."""

    def __init__(self, d_model: int, num_buckets: int, mem_dim: int) -> None:
        super().__init__()
        assert (num_buckets & (num_buckets - 1)) == 0, "num_buckets must be power of 2"
        self.mask = num_buckets - 1
        self.emb2 = nn.Embedding(num_buckets, mem_dim)
        self.emb3 = nn.Embedding(num_buckets, mem_dim)
        self.proj = nn.Linear(mem_dim * 2, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=True)
        nn.init.normal_(self.emb2.weight, std=0.02)
        nn.init.normal_(self.emb3.weight, std=0.02)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden: torch.Tensor,
        prev_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = input_ids.size(0)
        if prev_ids is None:
            pad2 = torch.zeros((B, 2), dtype=input_ids.dtype, device=input_ids.device)
        else:
            pad2 = prev_ids
        ext = torch.cat([pad2, input_ids], dim=1)
        prev2 = ext[:, :-2]
        prev1 = ext[:, 1:-1]
        h2 = ((prev1 * 1000003) ^ input_ids) & self.mask
        h3 = (((prev2 * 1000003) ^ (prev1 * 10007)) ^ input_ids) & self.mask
        mem = torch.cat([self.emb2(h2), self.emb3(h3)], dim=-1)
        out = torch.sigmoid(self.gate(hidden)) * self.proj(mem)
        return out, ext[:, -2:].detach()


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: GGLLMConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, self.n_heads, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim))
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim)

        q = apply_rope(q, cos, sin, start_pos).transpose(1, 2)
        k = apply_rope(k, cos, sin, start_pos).transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)
        new_cache = (k, v)

        k_att = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_att = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        if T == 1:
            out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
        elif start_pos == 0:
            out = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=True)
        else:
            S = k_att.size(2)
            mask = torch.ones((T, S), dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask)

        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, C)), new_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: GGLLMConfig) -> None:
        super().__init__()
        hidden = ((int(cfg.d_model * cfg.ffn_mult) + 63) // 64) * 64
        self.w12 = nn.Linear(cfg.d_model, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * val)


class Block(nn.Module):
    def __init__(self, cfg: GGLLMConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = GroupedQueryAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        h, new_cache = self.attn(self.norm1(x), cos, sin, start_pos, kv_cache)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class GGLLM(nn.Module):
    def __init__(self, cfg: GGLLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.api_mem = (
            APIHashMemory(cfg.d_model, cfg.mem_buckets, cfg.mem_dim)
            if cfg.use_api_memory
            else None
        )
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(cfg.max_seq_len, cfg.d_model // cfg.n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        cache: Optional[dict] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[dict]]:
        start_pos = 0 if cache is None else cache["pos"]
        prev_ids = None if cache is None else cache["prev_ids"]
        kv_list = [None] * len(self.blocks) if cache is None else cache["kv"]

        x = self.tok_emb(input_ids)
        next_prev = prev_ids
        if self.api_mem is not None:
            mem_out, next_prev = self.api_mem(input_ids, x, prev_ids)
            x = x + mem_out

        new_kv = []
        for blk, kv in zip(self.blocks, kv_list):
            x, nkv = blk(x, self.rope_cos, self.rope_sin, start_pos, kv)
            if use_cache:
                new_kv.append(nkv)

        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        next_cache = (
            {"pos": start_pos + input_ids.size(1), "prev_ids": next_prev, "kv": new_kv}
            if use_cache
            else None
        )
        return logits, loss, next_cache

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_ids: List[int],
        eos_id: int,
        pad_id: int,
        n_samples: int = 1,
        max_new_tokens: int = 180,
        temperature: float = 0.2,
        top_p: float = 0.9,
        device: str = "cpu",
        banned_ids: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fast KV-cached batched sampling for inference & GRPO rollouts.
        banned_ids: token ids that may never be sampled (e.g. placeholders not in the schema)."""
        self.eval()
        max_prompt = self.cfg.max_seq_len - 16
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        max_steps = min(max_new_tokens, self.cfg.max_seq_len - len(prompt_ids))

        prompt_t = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(n_samples, -1)
        logits, _, cache = self(prompt_t, use_cache=True)
        next_logits = logits[:, -1, :]

        gen_tokens: List[torch.Tensor] = []
        gen_masks: List[torch.Tensor] = []
        finished = torch.zeros(n_samples, dtype=torch.bool, device=device)

        for _ in range(max_steps):
            if banned_ids:
                next_logits[:, banned_ids] = float("-inf")
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                sorted_p[(cum_p - sorted_p) > top_p] = 0.0
                sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                choice = torch.multinomial(sorted_p, 1)
                next_tok = sorted_idx.gather(-1, choice)

            active = ~finished
            gen_masks.append(active.float())
            emit = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, pad_id), next_tok)
            gen_tokens.append(emit.squeeze(-1))
            finished = finished | (next_tok.squeeze(-1) == eos_id)
            if finished.all():
                break

            logits, _, cache = self(emit, cache=cache, use_cache=True)
            next_logits = logits[:, -1, :]

        if not gen_tokens:
            empty = torch.empty((n_samples, 0), dtype=torch.long, device=device)
            return empty, empty.float()
        return torch.stack(gen_tokens, dim=1), torch.stack(gen_masks, dim=1)


# =============================================================================
# 3. Deterministic R Execution Verifier & GRPO Composite Reward Engine
# =============================================================================

SCHEMA_RE = re.compile(r"^\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*\((.*)\)\s*$")
DEPRECATED_RE = re.compile(r"\b(aes_string|opts)\s*\(|\.\.[a-z_]+\.\.")


def parse_schema(schema: str) -> Tuple[str, List[Tuple[str, str]]]:
    m = SCHEMA_RE.match(schema)
    if not m:
        return "df", [("x", "num"), ("y", "num"), ("group", "cat"), ("date", "date")]
    df_name = m.group(1)
    cols: List[Tuple[str, str]] = []
    for part in m.group(2).split(","):
        part = part.strip()
        if ":" in part:
            cname, ctype = [p.strip() for p in part.split(":", 1)]
            cols.append((cname, ctype))
        elif part:
            cols.append((part, "num"))
    return df_name, cols


ARG_NAMES = {"x", "y", "color", "colour", "fill", "size", "shape", "linetype", "group", "alpha", "label", "n", "w", "wt",
             "sort", "name", "value", "values", "scales", "ncol", "nrow", "bins", "binwidth", "width", "height", "method",
             "se", "title", "subtitle", "caption", "labels", "breaks", "position", "data", "mapping", "hjust", "vjust",
             "angle", "xmin", "xmax", "ymin", "ymax", "xintercept", "yintercept", "lty", "linewidth", "family", "face"}


def anonymize(schema: str, prompt: str, *texts: str) -> Tuple[str, str, List[str], Dict[str, str]]:
    """Replace df/column names with @DF@/@N1@/@C1@/@D1@ and quoted prompt strings with @S1@.
    Returns (schema, prompt, [texts...], back) where back maps placeholder -> original.
    The model then never has to copy unseen names byte by byte (text-to-SQL style)."""
    df_name, cols = parse_schema(schema)
    fwd: Dict[str, str] = {df_name: "@DF@"}
    count = {"N": 0, "C": 0, "D": 0}
    for name, ctype in cols:
        k = {"num": "N", "cat": "C", "date": "D"}.get(ctype.split("_")[0], "N")
        count[k] += 1
        fwd.setdefault(name, f"@{k}{count[k]}@")
    strs = list(dict.fromkeys(re.findall(r'"([^"]+)"', prompt)))[:4]
    sfwd = {st: f"@S{i}@" for i, st in enumerate(strs, 1)}
    names = sorted(fwd, key=len, reverse=True)
    # Names that are also argument names (aes(x = x), count(n = ...)) are left alone when followed by "=";
    # every other column name is always replaced, including mutate(col = ...) targets.
    argn = [n for n in names if n in ARG_NAMES]
    othn = [n for n in names if n not in ARG_NAMES]
    alts = []
    if othn:
        alts.append("(?:" + "|".join(map(re.escape, othn)) + r")(?![A-Za-z0-9_.@])")
    if argn:
        alts.append("(?:" + "|".join(map(re.escape, argn)) + r")(?![A-Za-z0-9_.@])(?!\s*=(?!=))")
    pat = re.compile(r"(?<![A-Za-z0-9_.@])(" + "|".join(alts) + ")")

    low = {k.lower(): v for k, v in fwd.items()}
    forms = {}
    for k in names:
        for f in (k, k + "s", k + "es") + ((k[:-1] + "ies",) if k.endswith("y") else ()):
            forms.setdefault(f.lower(), fwd[k])
    loose = re.compile(r"(?<![A-Za-z0-9_.@])(" + "|".join(map(re.escape, sorted(forms, key=len, reverse=True))) + r")(?![A-Za-z0-9_.@])", re.I)

    def sub(t: str, prompt_mode: bool = False) -> str:
        for st, ph in sfwd.items():
            t = t.replace(f'"{st}"', f'"{ph}"')
        if prompt_mode:
            return loose.sub(lambda m: forms[m.group(1).lower()], t)
        return pat.sub(lambda m: fwd[m.group(1)], t)

    back = {v: k for k, v in fwd.items()}
    back.update({v: k for k, v in sfwd.items()})
    return sub(schema), sub(prompt, True), [sub(t) for t in texts], back


def deanonymize(text: str, back: Dict[str, str]) -> str:
    for ph in sorted(back, key=len, reverse=True):
        text = text.replace(ph, back[ph])
    return text


def has_balanced_delims(code: str) -> bool:
    depth = 0
    in_quote: Optional[str] = None
    esc = False
    for ch in code:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if in_quote:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and in_quote is None


def verify_ggplot_in_r(schema: str, code: str, timeout: float = 10.0) -> Tuple[bool, str]:
    """Build a deterministic mock data.frame from schema and run ggplot2::ggplot_build()."""
    if not code.strip():
        return False, "Empty code"
    if not has_balanced_delims(code):
        return False, "Unbalanced parentheses or quotes"
    if shutil.which("Rscript") is None:
        return False, "Rscript not found in PATH"

    df_name, cols = parse_schema(schema)
    col_defs = []
    for name, ctype in cols:
        if ctype == "num":
            col_defs.append(f"{name} = abs(rnorm(24, 50, 12)) + 1")
        elif ctype == "date":
            col_defs.append(f'{name} = seq.Date(as.Date("2026-01-01"), by = "week", length.out = 24)')
        else:
            col_defs.append(f'{name} = factor(rep(c("A", "B", "C", "D"), 6))')

    r_script = (
        "suppressPackageStartupMessages(library(ggplot2))\n"
        "set.seed(1)\n"
        f"{df_name} <- data.frame({', '.join(col_defs)})\n"
        f"p <- {{\n{code}\n}}\n"
        'if (!inherits(p, "ggplot")) stop("Result is not a ggplot object")\n'
        "invisible(ggplot2::ggplot_build(p))\n"
        'cat("GGLLM_OK\\n")\n'
    )
    with tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as f:
        f.write(r_script)
        path = Path(f.name)
    try:
        proc = subprocess.run(
            ["Rscript", "--vanilla", str(path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0 and "GGLLM_OK" in proc.stdout:
            return True, "OK"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1] if err else "R execution failed")
    except subprocess.TimeoutExpired:
        return False, "R execution timed out"
    finally:
        path.unlink(missing_ok=True)


def score_ggplot_completion(schema: str, prompt: str, code: str, use_r: bool = True) -> float:
    """
    Deterministic GRPO reward in [-0.5, 1.5]:
      +1.00 : R ggplot2::ggplot_build() succeeds (or +0.45 heuristic fallback if R unavailable)
      +0.30 : Prompt constraint match (requested geoms, themes, facets, scales, columns)
      +0.20 : Clean ggplot2 4.0 formatting (balanced parens, no deprecated calls)
      -0.40 : Hallucinated dataframe or aesthetic column names
    """
    reward = 0.0
    clean = code.strip()
    if not clean or "ggplot(" not in clean:
        return -0.5

    balanced = has_balanced_delims(clean)
    deprecated = bool(DEPRECATED_RE.search(clean))
    if balanced and not deprecated:
        reward += 0.20

    # 1. Execution reward
    if use_r and shutil.which("Rscript") is not None:
        ok, _ = verify_ggplot_in_r(schema, clean)
        reward += 1.00 if ok else -0.25
    else:
        if balanced and "aes(" in clean and "geom_" in clean:
            reward += 0.45

    # 2. Schema grounding & hallucination check
    df_name, cols = parse_schema(schema)
    valid_cols = {c for c, _ in cols}
    if re.search(rf"ggplot\(\s*{re.escape(df_name)}\b", clean):
        reward += 0.05
    else:
        reward -= 0.20

    # Check prompt-requested cues
    p_low = prompt.lower()
    checks = [
        ("scatter", "geom_point"),
        ("line chart", "geom_line"),
        ("bar chart", "geom_col"),
        ("boxplot", "geom_boxplot"),
        ("violin", "geom_violin"),
        ("histogram", "geom_histogram"),
        ("density", "geom_density"),
        ("area chart", "geom_area"),
        ("heatmap", "geom_tile"),
        ("radial", "coord_radial"),
        ("donut", "inner.radius"),
        ("log y-axis", "scale_y_log10"),
        ("flipped axes", "coord_flip"),
        ("minimal theme", "theme_minimal"),
        ("classic theme", "theme_classic"),
        ("bw theme", "theme_bw"),
        ("light theme", "theme_light"),
        ("faceted by", "facet_wrap"),
        ("viridis", "viridis"),
        ("trendline", "geom_smooth"),
        ("smooth curve", "geom_smooth"),
        ("legend at bottom", '"bottom"'),
        ("no legend", '"none"'),
    ]
    matched, total = 0, 0
    for cue, expected in checks:
        if cue in p_low:
            total += 1
            if expected in clean:
                matched += 1
    # Also verify columns explicitly named in prompt appear in code
    for col in valid_cols:
        if re.search(rf"\b{re.escape(col)}\b", prompt):
            total += 1
            if re.search(rf"\b{re.escape(col)}\b", clean):
                matched += 1
    if total > 0:
        reward += 0.25 * (matched / total)

    # Penalize obviously unknown identifiers mapped inside aes(...)
    for aes_block in re.findall(r"aes\(([^)]*)\)", clean):
        for val in re.findall(r"=\s*([A-Za-z_.][A-Za-z0-9_.]*)", aes_block):
            if val not in valid_cols and val not in {"TRUE", "FALSE", "NULL", "NA", "after_stat", "factor"}:
                reward -= 0.20
                break

    return float(max(-0.5, min(1.5, reward)))


def score_batch_parallel(
    schema: str, prompt: str, codes: List[str], use_r: bool = True, max_workers: int = 8
) -> List[float]:
    if not use_r or shutil.which("Rscript") is None or len(codes) <= 1:
        return [score_ggplot_completion(schema, prompt, c, use_r=use_r) for c in codes]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(codes))) as ex:
        futs = [ex.submit(score_ggplot_completion, schema, prompt, c, True) for c in codes]
        return [f.result() for f in futs]


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
