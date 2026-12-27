from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_SHORT = {
    "FP32 (Referans)": "FP32",
    "W8A8 RTN": "W8A8",
    "W4A8 RTN (g=64)": "W4A8 (g64)",
    "W4A8 RTN (g=32)": "W4A8 (g32)",
    "Naive 1.58b RTN": "Naive 1.58b",
    "Nodus Legacy v2 (Sentetik + Bias Yok)": "Legacy v2 (Bozuk)",
    "Nodus Legacy v2 (No Bias/Noise)": "Legacy v2 (Bozuk)",
    "Nodus v3 (g=64 + Calib + Bias)": "Nodus v3 (g64)",
    "Nodus v3 (g=32 + Bias + Calib)": "Nodus v3 (g32)",
    "Nodus Salient+ (g=64 + 10% Artık)": "Nodus Salient+",
    "Nodus Salient+ (g=32 + 10%)": "Nodus Salient+",
}

METHOD_COLORS = {
    "FP32": "#334155",
    "W8A8": "#0284c7",
    "W4A8": "#0ea5e9",
    "Naive 1.58b": "#dc2626",
    "Legacy v2": "#ea580c",
    "Nodus v3": "#059669",
    "Nodus Salient+": "#10b981",
}


def _short_name(label: str) -> str:
    if label in METHOD_SHORT:
        return METHOD_SHORT[label]
    if label.startswith("Ablation:"):
        return label.replace("Ablation: ", "")
    return label


def _bar_color(short_label: str) -> str:
    for prefix, col in METHOD_COLORS.items():
        if short_label.startswith(prefix):
            return col
    if "LM Head" in short_label or "Bias Düşürülmüş" in short_label:
        return "#e11d48"
    if "Per-Row" in short_label:
        return "#f59e0b"
    return "#64748b"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
        }
    )


def generate_benchmark_charts(data: dict[str, Any], out_dir: Path) -> list[Path]:
    """benchmark_results.json verilerinden 300 DPI karşılaştırmalı grafikler üretir."""
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    llms: list[dict[str, Any]] = data.get("llms", [])
    if llms:
        generated.append(_plot_llm_comparison(llms, out_dir / "bench_01_llm_ppl_top1.png"))
        qwen_list = [m for m in llms if "qwen" in m["architecture"]["model_id"].lower()]
        if qwen_list:
            generated.append(_plot_qwen_failure_anatomy(qwen_list[0], out_dir / "bench_02_qwen_failure_anatomy.png"))
        generated.append(_plot_pareto_frontier(llms, out_dir / "bench_03_pareto_memory_quality.png"))

    if data.get("tinyml") or data.get("tinyml_hard"):
        generated.append(_plot_tinyml_summary(data, out_dir / "bench_04_tinyml_c99_deployment.png"))

    return generated


def _plot_llm_comparison(llms: list[dict[str, Any]], out_path: Path) -> Path:
    n_models = len(llms)
    fig, axes = plt.subplots(n_models, 2, figsize=(11.5, 3.4 * n_models), constrained_layout=True)
    if n_models == 1:
        axes = np.array([axes])

    for r_idx, m in enumerate(llms):
        model_name = m["architecture"]["model_id"].split("/")[-1]
        rows = [row for row in m["results"] if not row["method"].startswith("Ablation:")]
        labels = [_short_name(r["method"]) for r in rows]
        colors = [_bar_color(lbl) for lbl in labels]

        # Sol panel: Perplexity (kırpılmış üst sınır + gerçek değer etiketi)
        ax_ppl = axes[r_idx, 0]
        ppls = [float(r["perplexity"]) for r in rows]
        fp32_ppl = ppls[0]
        cap = max(fp32_ppl * 15.0, 250.0)
        disp_ppls = [min(p, cap) for p in ppls]
        y_pos = np.arange(len(labels))
        ax_ppl.barh(y_pos, disp_ppls, color=colors, height=0.62, edgecolor="#1e293b", linewidth=0.5)
        ax_ppl.set_xscale("log")
        ax_ppl.set_xlim(left=max(1.0, fp32_ppl * 0.65), right=cap * 2.8)
        ax_ppl.set_yticks(y_pos)
        ax_ppl.set_yticklabels(labels)
        ax_ppl.invert_yaxis()
        ax_ppl.set_title(f"{model_name} — WikiText-2 Perplexity (Düşük = Daha İyi)")
        if r_idx == n_models - 1:
            ax_ppl.set_xlabel("Perplexity (Log Ölçek)")
        for i, (real_p, d_p) in enumerate(zip(ppls, disp_ppls)):
            tag = f"{real_p:,.1f}" if real_p < 10000 else f"{real_p:,.0f} (ÇÖKTÜ)"
            ax_ppl.text(d_p * 1.08, i, tag, va="center", fontsize=8.3, fontweight="bold" if "Nodus" in labels[i] else "normal")

        # Sağ panel: Top-1 Match (%) ve Logit Cosine (% cinsinden)
        ax_q = axes[r_idx, 1]
        top1 = [float(r.get("top1_match_pct", 100.0)) for r in rows]
        cos_pct = [max(0.0, float(r.get("logit_cosine", 1.0))) * 100.0 for r in rows]
        h = 0.34
        ax_q.barh(y_pos - h / 2, top1, height=h, color=colors, alpha=0.92, label="Top-1 Token Eşleşmesi (%)")
        ax_q.barh(y_pos + h / 2, cos_pct, height=h, color="#94a3b8", alpha=0.65, label="Logit Kosinüs Benzerliği (%)")
        ax_q.set_xlim(0, 114)
        ax_q.set_yticks(y_pos)
        ax_q.set_yticklabels([""] * len(labels))
        ax_q.invert_yaxis()
        ax_q.set_title(f"{model_name} — FP32 Sadakati (Yüksek = Daha İyi)", pad=22 if r_idx == 0 else 8)
        if r_idx == n_models - 1:
            ax_q.set_xlabel("Yüzde (%)")
        for i, (t1, cs) in enumerate(zip(top1, cos_pct)):
            ax_q.text(max(t1, cs) + 1.5, i, f"{t1:.1f}% / {cs:.1f}%", va="center", fontsize=8.0)
        if r_idx == 0:
            ax_q.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_qwen_failure_anatomy(qwen: dict[str, Any], out_path: Path) -> Path:
    rows = qwen["results"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    labels = [_short_name(r["method"]) for r in rows]
    colors = [_bar_color(lbl) for lbl in labels]
    kls = [float(r.get("kl_divergence", 0.0)) for r in rows]
    ppls = [float(r["perplexity"]) for r in rows]
    y_pos = np.arange(len(labels))

    ax1.barh(y_pos, kls, color=colors, height=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(kls) * 1.28)
    ax1.set_xlabel("KL-Divergence vs FP32 (Düşük = Daha İyi)")
    ax1.set_title("Qwen2.5-0.5B Çöküş Anatomisi (KL-Divergence)")
    for i, val in enumerate(kls):
        ax1.text(val + max(kls) * 0.02, i, f"{val:.2f}", va="center", fontsize=8.2)

    fp32_ppl = ppls[0]
    cap = max(fp32_ppl * 25.0, 500.0)
    disp = [min(p, cap) for p in ppls]
    ax2.barh(y_pos, disp, color=colors, height=0.62, edgecolor="#1e293b", linewidth=0.5)
    ax2.set_xscale("log")
    ax2.set_xlim(left=max(1.0, fp32_ppl * 0.7), right=cap * 3.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(labels))
    ax2.invert_yaxis()
    ax2.set_xlabel("Perplexity (Log Ölçek)")
    ax2.set_title("Hangi Hata Qwen'i Bozdu? (Ablazyon Testi)")
    for i, (rp, dp) in enumerate(zip(ppls, disp)):
        lbl_txt = f"{rp:,.1f}" if rp < 5000 else f"{rp:,.0f} (ÇÖKTÜ)"
        ax2.text(dp * 1.08, i, lbl_txt, va="center", fontsize=8.2)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_pareto_frontier(llms: list[dict[str, Any]], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 4.4), constrained_layout=True)
    markers = ["o", "s", "^", "D"]

    for m_idx, m in enumerate(llms):
        model_name = m["architecture"]["model_id"].split("/")[-1]
        rows = [r for r in m["results"] if not r["method"].startswith("Ablation:")]
        xs = [float(r["eff_bits_per_linear_weight"]) for r in rows]
        ys = [float(r.get("top1_match_pct", 100.0)) for r in rows]
        mk = markers[m_idx % len(markers)]

        ax.plot(xs, ys, linestyle="--", alpha=0.35, color="#94a3b8")
        for r, x, y in zip(rows, xs, ys):
            sname = _short_name(r["method"])
            col = _bar_color(sname)
            ax.scatter([x], [y], color=col, marker=mk, s=75, edgecolors="#0f172a", linewidths=0.7, zorder=4)
            if m_idx == len(llms) - 1:
                offset_map = {
                    "FP32": (-8, -12, "right"),
                    "W8A8": (8, 4, "left"),
                    "W4A8 (g64)": (8, 4, "left"),
                    "Nodus v3 (g64)": (-10, -14, "right"),
                    "Nodus Salient+": (12, 8, "left"),
                    "Naive 1.58b": (10, 6, "left"),
                    "Legacy v2 (Bozuk)": (10, -6, "left"),
                }
                dx, dy, ha = offset_map.get(sname, (6, 4, "left"))
                ax.annotate(
                    f"{model_name}: {sname}",
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize=7.3,
                    arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.6} if "Nodus" in sname or "Naive" in sname or "Legacy" in sname else None,
                    fontweight="bold" if "Nodus" in sname else "normal",
                )
            elif m_idx == 1 and sname in ("Nodus Salient+", "W4A8 (g64)"):
                dx, dy = (14, 16) if "Salient" in sname else (-10, -12)
                ha = "left" if dx > 0 else "right"
                ax.annotate(
                    f"{model_name}: {sname}",
                    (x, y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    fontsize=7.1,
                    color="#334155",
                    arrowprops={"arrowstyle": "-", "color": "#cbd5e1", "lw": 0.6},
                )

    # Model şekli açıklaması (marker legend)
    for m_idx, m in enumerate(llms):
        mname = m["architecture"]["model_id"].split("/")[-1]
        ax.scatter([], [], marker=markers[m_idx % len(markers)], color="#475569", s=60, label=mname)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.92)

    ax.set_xlabel("Etkin Bit / Lineer Ağırlık (Ölçek + Bias Dahil, Düşük = Daha Sıkı)")
    ax.set_ylabel("FP32 Top-1 Next-Token Eşleşmesi (%)")
    ax.set_title("Boyut–Kalite Pareto Sınırı (Efektif Bit vs Top-1 Doğruluk)")
    ax.set_ylim(-5, 107)
    ax.set_xlim(1.0, 34.0)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _plot_tinyml_summary(data: dict[str, Any], out_path: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    target = data.get("tinyml_hard") or data.get("tinyml")
    variants = target["variants"]
    labels = [_short_name(v["method"]) for v in variants]
    accs = [float(v["accuracy_pct"]) for v in variants]
    cos_pct = [float(v["logit_cosine"]) * 100.0 for v in variants]
    colors = [_bar_color(lbl) for lbl in labels]
    y_pos = np.arange(len(labels))
    h = 0.35

    ax1.barh(y_pos - h / 2, accs, height=h, color=colors, label="Sınıflandırma Doğruluğu (%)")
    ax1.barh(y_pos + h / 2, cos_pct, height=h, color="#94a3b8", alpha=0.7, label="Logit Kosinüs (%)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(65, 108)
    ax1.set_xlabel("Skor (%)")
    ax1.set_title("QAT'sız Zorlu TinyML (16-Sınıf HDR MLP)", pad=22)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    for i, a in enumerate(accs):
        ax1.text(a + 0.5, i - h / 2, f"{a:.1f}%", va="center", fontsize=8)

    # Sağ panel: Gerçek C99 MCU Donanım Çıktısı (Easy vs Hard Flash sıkıştırma & Hız)
    items = []
    if data.get("tinyml"):
        items.append(("6-Sınıf IMU MLP", data["tinyml"]["c99_deployment"]))
    if data.get("tinyml_hard"):
        items.append(("16-Sınıf HDR MLP", data["tinyml_hard"]["c99_deployment"]))

    names = [x[0] for x in items]
    fp32_kb = [x[1]["fp32_bytes"] / 1024.0 for x in items]
    nodus_kb = [x[1]["nodus_bytes"] / 1024.0 for x in items]
    x_pos = np.arange(len(names))
    w = 0.34
    ax2.bar(x_pos - w / 2 - 0.02, fp32_kb, width=w, color="#64748b", label="FP32 Flash (KB)")
    ax2.bar(x_pos + w / 2 + 0.02, nodus_kb, width=w, color="#059669", label="Nodus v3 .nodus Flash (KB)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(names)
    ax2.set_xlim(-0.55, len(names) - 0.35)
    ax2.set_ylabel("Flash Bellek (KB)")
    ax2.set_title("Gerçek C99 MCU Flash Ayak İzi & Hız (Bit-Exact)", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    for i, (fkb, nkb) in enumerate(zip(fp32_kb, nodus_kb)):
        dep = items[i][1]
        ax2.text(i - w / 2 - 0.02, fkb + 2.0, f"{fkb:.1f} KB", ha="center", fontsize=8.2)
        ax2.text(
            i + w / 2 + 0.02,
            nkb + 2.5,
            f"{nkb:.1f} KB ({dep['compression_ratio']}x)\nSRAM: {dep['sram_arena_bytes']}B\n{dep['c99_us_per_inference']} us/inf",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#065f46",
        )
    ax2.set_ylim(0, max(fp32_kb) * 1.24)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path
