from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from nodus_eval.charts import generate_benchmark_charts


# A4 Dikey (inches)
A4_W = 8.27
A4_H = 11.69
MARGIN_L = 0.055
MARGIN_R = 0.945
CONTENT_W = MARGIN_R - MARGIN_L
TOP_Y = 0.950
BOT_Y = 0.052


def _fmt_ppl(ppl: float) -> str:
    if ppl >= 1_000_000:
        return f"{ppl / 1_000_000:.2f}M"
    if ppl >= 10_000:
        return f"{ppl / 1_000:.1f}K"
    if ppl >= 100:
        return f"{ppl:.1f}"
    return f"{ppl:.2f}"


def _fmt_ratio(ratio: float) -> str:
    if ratio >= 100_000:
        return f"{ratio / 1_000:.0f}Kx"
    if ratio >= 1_000:
        return f"{ratio / 1_000:.1f}Kx"
    return f"{ratio:.2f}x"


def _sanitize_pdf_text(text: str) -> str:
    """DejaVu Sans içinde olmayan egzotik/CJK bozuk token gliflerini okunaklı yer tutucuya çevirir."""
    out_chars: list[str] = []
    for ch in str(text).replace("\n", " / "):
        cp = ord(ch)
        if cp == 0x09 or (0x20 <= cp <= 0x024F) or ch in "→←•Δ−≥≤≈×θ":
            out_chars.append(ch)
        else:
            out_chars.append("□")
    return "".join(out_chars)


class _A4PdfBuilder:
    """Matplotlib PdfPages üzerinde otomatik sayfa taşmalı temiz A4 vektörel PDF üreticisi."""

    def __init__(self, pdf: PdfPages, doc_title: str):
        self.pdf = pdf
        self.doc_title = doc_title
        self.page_num = 0
        self.fig = None
        self.ax = None
        self.y = TOP_Y
        self._new_page()

    def _new_page(self) -> None:
        if self.fig is not None:
            self._finalize_page()
        self.page_num += 1
        self.fig = plt.figure(figsize=(A4_W, A4_H), dpi=150)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, 1.0)
        self.ax.set_ylim(0.0, 1.0)
        self.ax.axis("off")
        self.y = TOP_Y
        if self.page_num > 1:
            self.ax.text(
                MARGIN_L, 0.972, self.doc_title, fontsize=7.5, color="#64748b",
                family="DejaVu Sans", va="center", ha="left",
            )
            self.ax.plot([MARGIN_L, MARGIN_R], [0.962, 0.962], color="#e2e8f0", linewidth=0.7)

    def _finalize_page(self) -> None:
        assert self.fig is not None and self.ax is not None
        self.ax.plot([MARGIN_L, MARGIN_R], [0.036, 0.036], color="#cbd5e1", linewidth=0.6)
        self.ax.text(
            0.5, 0.022, f"Nodus Compiler v3 Benchmark Raporu  •  Sayfa {self.page_num}",
            fontsize=7.5, color="#64748b", family="DejaVu Sans", ha="center", va="center",
        )
        self.pdf.savefig(self.fig)
        plt.close(self.fig)
        self.fig = None
        self.ax = None

    def close(self) -> None:
        if self.fig is not None:
            self._finalize_page()

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < BOT_Y:
            self._new_page()

    def add_cover_banner(self, title: str, subtitle: str, env_line: str) -> None:
        h = 0.095
        self.ensure_space(h + 0.04)
        rect = mpatches.FancyBboxPatch(
            (MARGIN_L, self.y - h), CONTENT_W, h,
            boxstyle="round,pad=0.0,rounding_size=0.01",
            facecolor="#0f172a", edgecolor="none",
        )
        self.ax.add_patch(rect)
        self.ax.text(
            MARGIN_L + 0.02, self.y - 0.032, title,
            fontsize=15.0, fontweight="bold", color="#ffffff", family="DejaVu Sans", va="center",
        )
        self.ax.text(
            MARGIN_L + 0.02, self.y - 0.068, subtitle,
            fontsize=9.0, color="#cbd5e1", family="DejaVu Sans", va="center",
        )
        self.y -= h + 0.012

        # Ortam şeridi
        bar_h = 0.034
        self.ax.add_patch(
            mpatches.Rectangle((MARGIN_L, self.y - bar_h), CONTENT_W, bar_h, facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.6)
        )
        self.ax.add_patch(
            mpatches.Rectangle((MARGIN_L, self.y - bar_h), 0.005, bar_h, facecolor="#0284c7", edgecolor="none")
        )
        wrapped = textwrap.wrap(env_line, width=116)[:2]
        self.ax.text(
            MARGIN_L + 0.014, self.y - bar_h * 0.5, "\n".join(wrapped),
            fontsize=7.3, color="#334155", family="DejaVu Sans", va="center",
        )
        self.y -= bar_h + 0.016

    def add_section_heading(self, text: str, min_after_space: float = 0.08) -> None:
        self.ensure_space(0.045 + min_after_space)
        self.y -= 0.006
        self.ax.text(
            MARGIN_L, self.y - 0.012, text,
            fontsize=11.4, fontweight="bold", color="#0f172a", family="DejaVu Sans", va="center",
        )
        self.ax.plot([MARGIN_L, MARGIN_R], [self.y - 0.025, self.y - 0.025], color="#94a3b8", linewidth=1.1)
        self.y -= 0.034

    def add_sub_heading(self, text: str, meta: str | None = None, min_after_space: float = 0.22) -> None:
        need = (0.045 if meta else 0.030) + min_after_space
        self.ensure_space(need)
        self.ax.text(
            MARGIN_L, self.y - 0.010, text,
            fontsize=9.8, fontweight="bold", color="#1e293b", family="DejaVu Sans", va="center",
        )
        self.y -= 0.022
        if meta:
            lines = textwrap.wrap(meta, width=132)
            for ln in lines:
                self.ax.text(MARGIN_L, self.y - 0.007, ln, fontsize=7.3, color="#475569", family="DejaVu Sans", va="center")
                self.y -= 0.013
            self.y -= 0.004

    def add_callout_bullets(self, bullets: list[str], bg: str = "#ecfdf5", border: str = "#6ee7b7") -> None:
        wrapped_items: list[list[str]] = []
        total_lines = 0
        for b in bullets:
            lines = textwrap.wrap(b, width=106)
            wrapped_items.append(lines)
            total_lines += len(lines)
        box_h = 0.018 + total_lines * 0.0145 + len(wrapped_items) * 0.005
        self.ensure_space(box_h + 0.01)
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (MARGIN_L, self.y - box_h), CONTENT_W, box_h,
                boxstyle="round,pad=0.0,rounding_size=0.006",
                facecolor=bg, edgecolor=border, linewidth=0.9,
            )
        )
        cy = self.y - 0.013
        for lines in wrapped_items:
            for l_idx, ln in enumerate(lines):
                prefix = "• " if l_idx == 0 else "  "
                self.ax.text(
                    MARGIN_L + 0.014, cy, f"{prefix}{ln}",
                    fontsize=7.9, color="#0f172a", family="DejaVu Sans", va="top",
                )
                cy -= 0.0145
            cy -= 0.005
        self.y -= box_h + 0.012

    def add_table(
        self,
        headers: list[str],
        rows: list[dict[str, Any]],
        col_widths: list[float],
        col_aligns: list[str],
        font_size: float = 7.2,
    ) -> None:
        """rows: [{'cells': [...], 'style': 'normal'|'good'|'warn'}]"""
        row_h = 0.020
        hdr_h = 0.023
        total_h = hdr_h + len(rows) * row_h + 0.006
        if total_h < (TOP_Y - BOT_Y):
            self.ensure_space(total_h)

        # Normalize col_widths to CONTENT_W
        w_sum = sum(col_widths)
        widths = [w * CONTENT_W / w_sum for w in col_widths]

        def _draw_header() -> None:
            self.ax.add_patch(
                mpatches.Rectangle((MARGIN_L, self.y - hdr_h), CONTENT_W, hdr_h, facecolor="#1e293b", edgecolor="none")
            )
            cx = MARGIN_L
            for title, cw, al in zip(headers, widths, col_aligns):
                tx = cx + 0.006 if al == "left" else cx + cw - 0.006
                self.ax.text(
                    tx, self.y - hdr_h * 0.5, title,
                    fontsize=font_size, fontweight="bold", color="#f8fafc",
                    family="DejaVu Sans", ha=al, va="center",
                )
                cx += cw
            self.y -= hdr_h

        _draw_header()
        for r_idx, r in enumerate(rows):
            if self.y - row_h < BOT_Y:
                self._new_page()
                _draw_header()
            st = r.get("style", "normal")
            bg = "#ecfdf5" if st == "good" else ("#fff1f2" if st == "warn" else ("#f8fafc" if r_idx % 2 == 1 else "#ffffff"))
            self.ax.add_patch(
                mpatches.Rectangle((MARGIN_L, self.y - row_h), CONTENT_W, row_h, facecolor=bg, edgecolor="none")
            )
            self.ax.plot([MARGIN_L, MARGIN_R], [self.y - row_h, self.y - row_h], color="#e2e8f0", linewidth=0.5)
            cx = MARGIN_L
            for c_idx, (val, cw, al) in enumerate(zip(r["cells"], widths, col_aligns)):
                tx = cx + 0.006 if al == "left" else cx + cw - 0.006
                weight = "bold" if (c_idx == 0 or st == "good") else "normal"
                self.ax.text(
                    tx, self.y - row_h * 0.5, str(val),
                    fontsize=font_size, fontweight=weight,
                    color="#065f46" if st == "good" and c_idx == 0 else ("#9f1239" if st == "warn" and c_idx == 0 else "#0f172a"),
                    family="DejaVu Sans", ha=al, va="center",
                )
                cx += cw
            self.y -= row_h
        self.y -= 0.012

    def add_figure(self, img_path: Path, caption: str, max_h: float = 0.42) -> None:
        img = mpimg.imread(str(img_path))
        img_h_px, img_w_px = img.shape[:2]
        aspect = float(img_h_px) / float(max(img_w_px, 1))
        # CONTENT_W in inches = CONTENT_W * A4_W
        target_w_in = CONTENT_W * A4_W
        nat_h_frac = (target_w_in * aspect) / A4_H
        draw_h = min(max_h, nat_h_frac)
        draw_w = min(CONTENT_W, (draw_h * A4_H) / (aspect * A4_W))

        total_need = draw_h + 0.028
        self.ensure_space(total_need)

        left = MARGIN_L + (CONTENT_W - draw_w) * 0.5
        bottom = self.y - draw_h
        img_ax = self.fig.add_axes([left, bottom, draw_w, draw_h])
        img_ax.imshow(img)
        img_ax.axis("off")

        self.y -= draw_h + 0.015
        self.ax.text(
            0.5, self.y, caption,
            fontsize=7.6, style="italic", color="#475569", family="DejaVu Sans", ha="center", va="center",
        )
        self.y -= 0.016

    def add_sample_card(self, prompt_txt: str, entries: list[tuple[str, str]]) -> None:
        lines_per_row: list[tuple[str, list[str]]] = []
        tot_lines = 0
        for name, comp in entries:
            clean = _sanitize_pdf_text(comp)[:145]
            if not clean.strip():
                clean = "<boş çıktı / sadece boşluk>"
            wrapped = textwrap.wrap(clean, width=82) or [clean]
            lines_per_row.append((_sanitize_pdf_text(name), wrapped[:2]))
            tot_lines += len(wrapped[:2])

        card_h = 0.026 + tot_lines * 0.0125 + len(entries) * 0.004
        self.ensure_space(card_h + 0.008)
        self.ax.add_patch(
            mpatches.FancyBboxPatch(
                (MARGIN_L, self.y - card_h), CONTENT_W, card_h,
                boxstyle="round,pad=0.0,rounding_size=0.004",
                facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=0.7,
            )
        )
        prompt_one_line = _sanitize_pdf_text(prompt_txt)[:96]
        self.ax.text(
            MARGIN_L + 0.01, self.y - 0.012, f"Prompt: {prompt_one_line}",
            fontsize=7.3, fontweight="bold", color="#0f172a", family="DejaVu Sans", va="center",
        )
        cy = self.y - 0.025
        for name, wlines in lines_per_row:
            self.ax.text(MARGIN_L + 0.012, cy, name[:28], fontsize=6.8, fontweight="bold", color="#334155", family="DejaVu Sans", va="top")
            for wl in wlines:
                self.ax.text(MARGIN_L + 0.25, cy, wl, fontsize=6.8, color="#0f172a", family="DejaVu Sans", va="top")
                cy -= 0.0125
            cy -= 0.003
        self.y -= card_h + 0.010


def _build_executive_bullets(data: dict[str, Any]) -> list[str]:
    bullets: list[str] = []
    tiny_hard = data.get("tinyml_hard")
    tiny_easy = data.get("tinyml")
    llms = data.get("llms", [])

    if tiny_easy:
        c99 = tiny_easy["c99_deployment"]
        bullets.append(
            f"6-Sınıf IMU TinyML MLP (C99): FP32 %{tiny_easy['fp32_accuracy_pct']:.1f} -> Nodus v3 (g=32 + Bias) "
            f"%{c99['c99_accuracy_pct']:.1f} C99 doğruluğu | {c99['nodus_bytes']/1024:.1f} KB Flash ({c99['compression_ratio']}x) | "
            f"{c99['sram_arena_bytes']} B SRAM | {c99['c99_us_per_inference']} us/çıkış (|C99-Py| = {c99['c99_vs_python_max_diff']:.1e})."
        )
    if tiny_hard:
        t_leg = next((v for v in tiny_hard["variants"] if "Legacy" in v["method"]), None)
        c99 = tiny_hard["c99_deployment"]
        if t_leg:
            bullets.append(
                f"16-Sınıf HDR Stress MLP (QAT'sız): Legacy v2 (bias yok + sentetik) %{t_leg['accuracy_pct']:.1f} doğrulukta kalırken "
                f"Nodus v3 (g=32 + Gerçek Kalibrasyon + Bias) %{c99['c99_accuracy_pct']:.1f} C99 doğruluğu ve {c99['compression_ratio']}x sıkıştırma sağladı."
            )

    for m in llms:
        mid = m["architecture"]["model_id"].split("/")[-1]
        res = m["results"]
        fp32_r = res[0]
        naive_r = next((r for r in res if "Naive 1.58b" in r["method"]), None)
        leg_r = next((r for r in res if "Legacy v2" in r["method"]), None)
        v3_r = next((r for r in res if r["method"].startswith("Nodus v3")), None)
        sal_r = next((r for r in res if r["method"].startswith("Nodus Salient+")), None)
        if v3_r and sal_r:
            leg_txt = f"Legacy v2 PPL={_fmt_ppl(leg_r['perplexity'])}" if leg_r else ""
            naive_txt = f"Naive PPL={_fmt_ppl(naive_r['perplexity'])}" if naive_r else ""
            extra_note = ""
            if "qwen" in mid.lower():
                bias_drop = next((r for r in res if "Bias Düşürülmüş" in r["method"]), None)
                if bias_drop:
                    extra_note = f" | Bias düşürülünce PPL={_fmt_ppl(bias_drop['perplexity'])} (çöküş kanıtı)"
            bullets.append(
                f"{mid}: FP32 PPL={_fmt_ppl(fp32_r['perplexity'])} | {naive_txt}, {leg_txt} -> "
                f"Nodus v3 PPL={_fmt_ppl(v3_r['perplexity'])} (Top-1: %{v3_r.get('top1_match_pct', 0):.1f}, {v3_r['eff_bits_per_linear_weight']:.2f}b) | "
                f"Salient+ PPL={_fmt_ppl(sal_r['perplexity'])} (Top-1: %{sal_r.get('top1_match_pct', 0):.1f}, Cosine: {sal_r.get('logit_cosine', 0):.4f}){extra_note}."
            )
    return bullets


def build_pdf_report(data: dict[str, Any], fig_paths: list[Path], out_pdf: Path) -> None:
    env = data.get("environment", {})
    llms = data.get("llms", [])
    tiny_easy = data.get("tinyml")
    tiny_hard = data.get("tinyml_hard")

    with PdfPages(out_pdf) as pdf:
        b = _A4PdfBuilder(pdf, "NODUS COMPILER v3 — Benchmark & Rehabilitasyon Raporu")
        env_line = (
            f"Ortam: {env.get('platform', '')} | Python {env.get('python', '')} | PyTorch {env.get('torch', '')} | "
            f"Threads: {env.get('cpu_threads', 4)} | C99: -std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding"
        )
        b.add_cover_banner(
            "NODUS COMPILER v3 — Benchmark & Rehabilitasyon Raporu",
            "QAT Olmayan Modellerin 1.58-Bit Kuantalanması, Alibaba Qwen Çöküş Analizi ve C99 Doğrulaması",
            env_line,
        )

        b.add_section_heading("1. Yönetici Özeti ve Deneysel Bulgular")
        b.add_callout_bullets(_build_executive_bullets(data), bg="#ecfdf5", border="#6ee7b7")

        b.add_section_heading("2. Alibaba Qwen & Eski Nodus Çöküşünün Kök Nedenleri")
        b.add_callout_bullets(
            [
                "Sentetik Kalibrasyon & Eksik Transformer Operatörleri: Eski pipeline yalnızca izole 2B Linear matrisleri Gaussian gürültüyle çarpıyordu; gerçek RMSNorm + RoPE + GQA Attention + SwiGLU aktivasyon kovaryansı yakalanmadığından Hessian hata telafisi yanlış yöne gitti.",
                "Bias Kaybı (Özellikle Qwen2.5): Qwen2.5 q_proj/k_proj/v_proj katmanları kritik bias vektörleri içerir. Eski .nodus v1/v2 formatı ve nodus_runtime.c bias alanını yok saydığı için dikkat skorları bozuldu.",
                "Grup Ölçeği Eksikliği (per-row vs group=64): Heterojen ağırlık bloklarında satır başına tek ölçek yeterli olmadı; v3 formatı group_size + ortak ridge en küçük kareler ayarı + Lloyd-Max monotoniklik korumasıyla çözüldü.",
                "Sözlük / LM Head Tuzağı: 151.936 tokenlik Qwen sözlüğünü max_vocab=4096 ile kör budamak veya lm_head katmanını 1.58-bite indirmek çıkış dağılımını parçalar; doğrusal bloklar 1.58b olurken embed/lm_head FP16/INT8 korunmalıdır.",
            ],
            bg="#f8fafc",
            border="#cbd5e1",
        )

        b.add_section_heading("2.1. Nodus v3 Kapsamında Tamamlanan Yükseltmeler")
        b.add_callout_bullets(
            [
                "Matematik & Format (.nodus v3): Group-wise (g=32/64) ölçekleme, ortak ridge LS ince ayarı, Lloyd-Max monotoniklik güvencesi, opsiyonel bias tablosu ve %10 salient artık düzlem desteği eklendi.",
                "Freestanding C99 Motoru (-Werror -ffreestanding): nodus_matmul_158_grouped, nodus_add_bias_f32, nodus_rmsnorm_f32, nodus_rope_f32, nodus_silu_mul_f32, nodus_softmax_f32 ve nodus_attention_gqa_f32 sıfır harici bağımlılıkla eklendi.",
                "Hibrit PyTorch Kalibratörü: Blok-blok gerçek ileri yayılım (forward hook) Hessian akışı, TinyML/LLM karşılaştırma paketi ve Python<->C99 bit-exact doğrulaması kuruldu.",
            ],
            bg="#f0f9ff",
            border="#7dd3fc",
        )

        # Şekiller (varsa)
        fig_map = {p.name: p for p in fig_paths}
        if fig_map:
            b.add_section_heading("3. Karşılaştırmalı Benchmark ve Ablazyon Grafikleri", min_after_space=0.45)
            captions = [
                ("bench_01_llm_ppl_top1.png", "Şekil 1: WikiText-2 Perplexity, Top-1 Token Eşleşmesi ve Logit Kosinüs Benzerliği", 0.56),
                ("bench_02_qwen_failure_anatomy.png", "Şekil 2: Alibaba Qwen2.5-0.5B Çöküş Anatomisi (Bias, LM Head ve Grup Ölçeği Ablazyonu)", 0.34),
                ("bench_03_pareto_memory_quality.png", "Şekil 3: Efektif Bit / Model Boyutu — Top-1 Doğruluk Pareto Sınırı", 0.35),
                ("bench_04_tinyml_c99_deployment.png", "Şekil 4: QAT'sız TinyML MLP Doğruluğu ve Gerçek C99 MCU Donanım Çıktısı", 0.34),
            ]
            for fn, cap, mh in captions:
                if fn in fig_map:
                    b.add_figure(fig_map[fn], cap, max_h=mh)

        if llms:
            b.add_section_heading("4. Büyük Dil Modelleri (LLM) Detaylı Ölçümleri (WikiText-2)")
            for m in llms:
                arch = m["architecture"]
                ds = m["dataset_split"]
                short_id = arch["model_id"].split("/")[-1]
                meta = (
                    f"Mimari: {', '.join(arch.get('architectures', []))} | D={arch['hidden_size']}, I={arch['intermediate_size']}, "
                    f"Katman={arch['num_hidden_layers']}, GQA={arch['num_attention_heads']}/{arch['num_key_value_heads']}, "
                    f"Vocab={arch['vocab_size']:,}, QKV Bias={'Evet' if arch['has_qkv_bias'] else 'Hayır'} | "
                    f"Calib={ds['total_calib_tokens']} tok / Eval={ds['total_eval_tokens']} tok"
                )
                b.add_sub_heading(f"{short_id} ({arch['total_params_m']}M Parametre)", meta=meta, min_after_space=0.22)

                fp32_ppl = float(m["results"][0]["perplexity"])
                tbl_rows = []
                for r in m["results"]:
                    mname = r["method"]
                    st = "good" if (mname.startswith("Nodus v3") or mname.startswith("Nodus Salient+")) else (
                        "warn" if ("Legacy" in mname or "Naive" in mname or "Bias Düşürülmüş" in mname or "LM Head 1.58b" in mname) else "normal"
                    )
                    ppl = float(r["perplexity"])
                    disp_name = mname.replace("Ablation: ", "Abl: ")
                    tbl_rows.append(
                        {
                            "style": st,
                            "cells": [
                                disp_name[:40],
                                _fmt_ppl(ppl),
                                _fmt_ratio(ppl / max(fp32_ppl, 1e-6)),
                                f"{r.get('kl_divergence', 0.0):.3f}",
                                f"{r.get('top1_match_pct', 100.0):.1f}%",
                                f"{r.get('top5_match_pct', 100.0):.1f}%",
                                f"{r.get('logit_cosine', 1.0):.4f}",
                                f"{r['linear_mb']:.1f} MB",
                                f"{r['eff_bits_per_linear_weight']:.2f}b ({r['linear_compression_vs_fp16']:.1f}x)",
                            ],
                        }
                    )
                b.add_table(
                    ["Yöntem", "PPL", "ΔFP32", "KL", "Top-1", "Top-5", "Cosine", "Lineer", "Bit (Sık.)"],
                    tbl_rows,
                    col_widths=[0.30, 0.08, 0.08, 0.07, 0.07, 0.07, 0.09, 0.09, 0.15],
                    col_aligns=["left", "right", "right", "right", "right", "right", "right", "right", "right"],
                    font_size=6.7,
                )

                gens = m.get("sample_generations", {})
                if gens:
                    prompts_n = len(next(iter(gens.values()), []))
                    for p_idx in range(min(2, prompts_n)):
                        p_txt = next(iter(gens.values()))[p_idx]["prompt"]
                        entries = []
                        for r in m["results"]:
                            mn = r["method"]
                            if mn in gens and p_idx < len(gens[mn]):
                                entries.append((mn, gens[mn][p_idx]["completion"]))
                        if entries:
                            b.add_sample_card(p_txt, entries)

        if tiny_easy or tiny_hard:
            b.add_section_heading("5. Gömülü TinyML / MLP ve Gerçek C99 MCU Donanım Çıktıları")
            for tag, item in (("6-Sınıf IMU Sensör MLP", tiny_easy), ("16-Sınıf HDR Stress MLP", tiny_hard)):
                if not item:
                    continue
                c99 = item["c99_deployment"]
                meta = (
                    f"C99 v3 Flash: {c99['nodus_bytes']/1024:.2f} KB ({c99['compression_ratio']}x sıkıştırma) | "
                    f"SRAM Arena: {c99['sram_arena_bytes']} B | C99 Acc: %{c99['c99_accuracy_pct']:.2f} | "
                    f"Hız: {c99['c99_us_per_inference']} us/çıkış | Max |C99-Python|: {c99['c99_vs_python_max_diff']:.2e}"
                )
                b.add_sub_heading(f"{tag} (FP32: %{item['fp32_accuracy_pct']:.2f})", meta=meta, min_after_space=0.19)
                trows = []
                for v in item["variants"]:
                    st = "good" if ("Nodus v3" in v["method"] or "Salient+" in v["method"]) else (
                        "warn" if ("Legacy" in v["method"] or "Naive" in v["method"]) else "normal"
                    )
                    trows.append(
                        {
                            "style": st,
                            "cells": [
                                v["method"],
                                f"{v['accuracy_pct']:.2f}%",
                                f"{v['fp32_agreement_pct']:.2f}%",
                                f"{v['logit_cosine']:.5f}",
                                f"{v['weight_bytes_kb']:.2f} KB",
                                f"{v['eff_bits']:.2f} b",
                            ],
                        }
                    )
                b.add_table(
                    ["Yöntem", "Doğruluk", "FP32 Uyum", "Logit Cos", "Boyut", "Bit/Ağırlık"],
                    trows,
                    col_widths=[0.36, 0.12, 0.12, 0.14, 0.13, 0.13],
                    col_aligns=["left", "right", "right", "right", "right", "right"],
                    font_size=7.0,
                )

        b.add_section_heading("6. Mühendislik Rehberi: Nodus Ne Zaman Kullanılmalı?")
        guide_rows = [
            {
                "style": "good",
                "cells": ["QAT'sız Gömülü MLP / Sensör / Robotik Kontrol", "Nodus v3 (g=32, Bias + C99)", "Güçle Önerilir"],
            },
            {
                "style": "good",
                "cells": ["QAT'sız Kompakt LLM (>=360M–0.5B, Edge RAM Kısıtlı)", "Nodus Salient+ (g=64 + %10 Artık)", "Önerilir"],
            },
            {
                "style": "normal",
                "cells": ["Sıfır Kalite Kaybı Gereken 135M–500M Genel Sohbet", "W4A8 (g=64) veya BitNet QAT Eğitimi", "Alternatif"],
            },
            {
                "style": "warn",
                "cells": ["Çok Küçük LLM (<150M) veya LM Head'i 1.58b Sıkıştırma", "Saf 1.58b PTQ Kullanmayın (FP16 Head Koruyun)", "Önerilmez"],
            },
        ]
        b.add_table(
            ["Senaryo", "Önerilen Konfigürasyon", "Karar"],
            guide_rows,
            col_widths=[0.46, 0.36, 0.18],
            col_aligns=["left", "left", "left"],
            font_size=7.3,
        )

        b.close()


def write_markdown_report(data: dict[str, Any], fig_paths: list[Path], out_md: Path) -> None:
    """Ölçüm JSON verisinden ve üretilen grafiklerden güncel Markdown raporu yazar."""
    env = data.get("environment", {})
    llms: list[dict[str, Any]] = data.get("llms", [])
    tiny_easy = data.get("tinyml")
    tiny_hard = data.get("tinyml_hard")

    lines: list[str] = [
        "# Nodus Compiler v3 — Karşılaştırmalı Benchmark ve Rehabilitasyon Raporu",
        "",
        f"**Tarih (UTC):** {str(data.get('generated_at_utc', ''))[:19]}  ",
        f"**Ortam:** {env.get('platform', '')} | Python {env.get('python', '')} | PyTorch {env.get('torch', '')} | {env.get('cpu_threads', 4)} CPU Thread  ",
        "**C99 Derleyici Kontrolü:** `cc -std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding`",
        "",
        "---",
        "",
        "## 1. Yönetici Özeti ve Temel Bulgular",
        "",
    ]
    for bul in _build_executive_bullets(data):
        lines.append(f"- {bul}")

    lines.extend(["", "## 2. Görsel Çıktılar", ""])
    for fp in fig_paths:
        rel = f"figures/{fp.name}"
        lines.append(f"- ![{fp.stem}]({rel})")

    if llms:
        lines.extend(["", "## 3. Büyük Dil Modelleri (LLM) WikiText-2 Ölçümleri", ""])
        for m in llms:
            arch = m["architecture"]
            ds = m["dataset_split"]
            lines.append(
                f"### `{arch['model_id']}` ({arch['total_params_m']}M Parametre, "
                f"QKV Bias = {'Evet' if arch['has_qkv_bias'] else 'Hayır'}, Vocab = {arch['vocab_size']:,})"
            )
            lines.append(
                f"*Kalibrasyon: {ds['total_calib_tokens']} token / Doğrulama: {ds['total_eval_tokens']} token*"
            )
            lines.extend([
                "",
                "| Yöntem | PPL | Δ FP32 | KL Div | Top-1 | Top-5 | Cosine | Lineer Boyut | Bit/Ağırlık (Sık.) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            fp32_ppl = float(m["results"][0]["perplexity"])
            for r in m["results"]:
                ppl = float(r["perplexity"])
                lines.append(
                    f"| {r['method']} | {_fmt_ppl(ppl)} | {_fmt_ratio(ppl / max(fp32_ppl, 1e-6))} | "
                    f"{r.get('kl_divergence', 0.0):.3f} | {r.get('top1_match_pct', 100.0):.1f}% | "
                    f"{r.get('top5_match_pct', 100.0):.1f}% | {r.get('logit_cosine', 1.0):.4f} | "
                    f"{r['linear_mb']:.1f} MB | {r['eff_bits_per_linear_weight']:.2f}b ({r['linear_compression_vs_fp16']:.2f}x FP16) |"
                )
            lines.append("")

    if tiny_easy or tiny_hard:
        lines.extend(["## 4. Gömülü TinyML ve Gerçek C99 Sonuçları", ""])
        for tag, item in (("6-Sınıf IMU MLP", tiny_easy), ("16-Sınıf HDR Stress MLP", tiny_hard)):
            if not item:
                continue
            c99 = item["c99_deployment"]
            lines.append(
                f"- **{tag}:** FP32 `%{item['fp32_accuracy_pct']:.2f}` → C99 `Nodus v3 (g=32)` "
                f"`%{c99['c99_accuracy_pct']:.2f}` (`{c99['nodus_bytes']/1024:.2f} KB` Flash, `{c99['compression_ratio']}x`, "
                f"`{c99['sram_arena_bytes']} B` SRAM, `{c99['c99_us_per_inference']} us/çıkış`, "
                f"`|C99-Python| = {c99['c99_vs_python_max_diff']:.2e}`)"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nodus Benchmark Raporu (PNG Grafikler + Vektörel A4 PDF)")
    parser.add_argument("--input", required=True, help="benchmark_results.json yolu")
    parser.add_argument("--figures-dir", required=True, help="Grafiklerin yazılacağı klasör")
    parser.add_argument("--out-pdf", required=True, help="PDF çıktı yolu")
    parser.add_argument("--out-md", default=None, help="Opsiyonel Markdown çıktı yolu")
    args = parser.parse_args(argv)

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    fig_paths = generate_benchmark_charts(data, Path(args.figures_dir))
    build_pdf_report(data, fig_paths, Path(args.out_pdf))
    if args.out_md:
        write_markdown_report(data, fig_paths, Path(args.out_md))
    print(f"PDF generated: {args.out_pdf} ({Path(args.out_pdf).stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
