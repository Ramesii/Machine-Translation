"""Generate publication-grade vector PDF figures for the English LaTeX paper."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/zinan/Machine-Translation")
OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Publication-grade rcParams
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Cohesive Nature/ACL colorblind-safe palette
TEAL = "#0F766E"
TEAL_LIGHT = "#CCFBF1"
BLUE = "#2563EB"
BLUE_LIGHT = "#DBEAFE"
CORAL = "#EA580C"
CORAL_LIGHT = "#FFEDD5"
SLATE = "#334155"
SLATE_LIGHT = "#F1F5F9"
PURPLE = "#7C3AED"
GRAY = "#64748B"


def make_fig1_architecture() -> None:
    """Clean horizontal 4-stage pipeline diagram for ACL/NeurIPS two-column span."""
    fig, ax = plt.subplots(figsize=(10.5, 3.3))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    def draw_box(x, y, w, h, title, items, edge, fill, title_color=None):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            linewidth=1.3, edgecolor=edge, facecolor=fill,
        )
        ax.add_patch(rect)
        # Header band
        ax.text(
            x + w / 2, y + h - 0.24, title,
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            color=title_color or edge,
        )
        ax.plot([x + 0.12, x + w - 0.12], [y + h - 0.43, y + h - 0.43],
                color=edge, lw=0.6, alpha=0.45)
        body = "\n".join(f"• {it}" for it in items)
        ax.text(
            x + 0.12, y + h - 0.56, body,
            ha="left", va="top", fontsize=7.6, color="#1E293B", linespacing=1.42,
        )

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32",
                            color=color, lw=1.3),
        )

    # Stage 1: Document Parser
    draw_box(
        0.15, 0.35, 2.25, 2.60,
        "1. Academic PDF Parser",
        [
            "Ligature & de-hyphenation",
            "Font-ratio classifier\n  (math / code / author)",
            "PyMuPDF find_tables()",
            "Two-column reading order",
            "Float-aware cross-page\n  paragraph merging",
            "Skip figure OCR; keep Refs",
        ],
        edge=TEAL, fill="#F0FDFA",
    )

    # Stage 2: Segmentation & Guard
    draw_box(
        2.75, 0.35, 2.25, 2.60,
        "2. Academic Guard",
        [
            "Abbreviation-aware\n  sentence splitter\n  (et al., Fig., Eq., Sec.)",
            "Sentinel span protection\n  (LaTeX math, [1,2], URLs)",
            "110+ AI/CS built-in\n  bilingual glossary",
            "User custom term overrides",
        ],
        edge=BLUE, fill="#EFF6FF",
    )

    # Stage 3: Dual-Engine NMT (stacked two boxes)
    draw_box(
        5.35, 1.72, 2.35, 1.23,
        "3a. Self-Trained Transformer",
        [
            "2+2 layers, d=192, 3.22M",
            "Shared 8k SentencePiece",
            "Beam-3 + repetition penalty",
        ],
        edge=CORAL, fill="#FFF7ED",
    )
    draw_box(
        5.35, 0.35, 2.35, 1.23,
        "3b. Pretrained OPUS-MT",
        [
            "Lazy-loaded en-zh / zh-en",
            "256 / 384 token budget",
            "no_repeat_ngram_size=4",
        ],
        edge=PURPLE, fill="#F5F3FF",
    )

    # Stage 4: Restoration & Export
    draw_box(
        8.05, 0.35, 2.30, 2.60,
        "4. Restore & Render",
        [
            "Sentinel restoration &\n  dropped-citation recovery",
            "Glossary post-enforcement",
            "Side-by-side PDF\n  (left vector page + right MT)",
            "Interleaved bilingual PDF",
            "Translated PDF / DOCX",
        ],
        edge=SLATE, fill="#F8FAFC",
    )

    # Arrows
    arrow(2.46, 1.65, 2.70, 1.65, TEAL)
    arrow(5.06, 2.05, 5.30, 2.33, BLUE)
    arrow(5.06, 1.25, 5.30, 0.96, BLUE)
    arrow(7.76, 2.33, 8.00, 2.05, CORAL)
    arrow(7.76, 0.96, 8.00, 1.25, PURPLE)

    # Top stage banner caption
    ax.text(5.25, 3.16, "End-to-End Bilingual Neural Machine Translation & Academic Document Processing Pipeline",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color="#0F172A")

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_training_dynamics() -> None:
    """Two-panel training/validation NLL and Perplexity dynamics from history.json."""
    history = json.loads((ROOT / "runs" / "mixed-zh-en" / "history.json").read_text())
    epochs = [h["epoch"] for h in history]
    train_nll = [h["train_loss"] for h in history]
    val_mean = [h["valid_loss"] for h in history]
    val_enzh = [h["valid_by_direction"]["en-zh"] for h in history]
    val_zhen = [h["valid_by_direction"]["zh-en"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.35))

    # Panel (a): NLL Loss
    ax1.plot(epochs, val_enzh, marker="s", ms=4.5, lw=1.8, ls="--", color=CORAL, label="Valid en→zh (3.944)")
    ax1.plot(epochs, val_mean, marker="o", ms=5.0, lw=2.2, color=TEAL, label="Valid Mean (3.370)")
    ax1.plot(epochs, train_nll, marker="^", ms=4.5, lw=1.8, color=SLATE, label="Train NLL (3.193)")
    ax1.plot(epochs, val_zhen, marker="D", ms=4.2, lw=1.8, ls=":", color=BLUE, label="Valid zh→en (2.797)")
    ax1.fill_between(epochs, train_nll, val_mean, color=TEAL, alpha=0.08)
    ax1.set_title("(a) Token-Level NLL Loss Convergence")
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Negative Log-Likelihood (NLL)")
    ax1.set_xticks(epochs)
    ax1.set_ylim(2.55, 5.05)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel (b): Perplexity exp(NLL)
    ppl_enzh = [math.exp(x) for x in val_enzh]
    ppl_mean = [math.exp(x) for x in val_mean]
    ppl_zhen = [math.exp(x) for x in val_zhen]

    ax2.plot(epochs, ppl_enzh, marker="s", ms=4.5, lw=1.9, ls="--", color=CORAL, label="Valid en→zh")
    ax2.plot(epochs, ppl_mean, marker="o", ms=5.0, lw=2.2, color=TEAL, label="Valid Mean")
    ax2.plot(epochs, ppl_zhen, marker="D", ms=4.2, lw=1.9, ls=":", color=BLUE, label="Valid zh→en")

    # Direct endpoint annotations
    ax2.annotate(f"{ppl_enzh[0]:.1f} → {ppl_enzh[-1]:.1f}", xy=(10, ppl_enzh[-1]),
                 xytext=(6.6, ppl_enzh[-1] + 14), fontsize=8.0, fontweight="bold", color=CORAL,
                 arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
    ax2.annotate(f"{ppl_mean[0]:.1f} → {ppl_mean[-1]:.1f}", xy=(10, ppl_mean[-1]),
                 xytext=(6.4, ppl_mean[-1] + 10), fontsize=8.0, fontweight="bold", color=TEAL,
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
    ax2.annotate(f"{ppl_zhen[0]:.1f} → {ppl_zhen[-1]:.1f}", xy=(10, ppl_zhen[-1]),
                 xytext=(6.4, ppl_zhen[-1] - 11), fontsize=8.0, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))

    ax2.set_title("(b) Validation Perplexity Trajectory")
    ax2.set_xlabel("Training Epoch")
    ax2.set_ylabel("Perplexity  exp(NLL)")
    ax2.set_xticks(epochs)
    ax2.set_ylim(0, 125)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig2_training_dynamics.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_benchmark_comparison() -> None:
    """Three-panel benchmark comparison: Overall BLEU/chrF2, Domain Split, Numeral Retention."""
    tr_zh = json.loads((ROOT / "runs/mixed-zh-en/zh-en/test-beam3/metrics.json").read_text())
    tr_en = json.loads((ROOT / "runs/mixed-zh-en/en-zh/test-beam3/metrics.json").read_text())
    op_zh = json.loads((ROOT / "runs/opus-mt/eval-mixed/zh-en/test-beam3/metrics.json").read_text())
    op_en = json.loads((ROOT / "runs/opus-mt/eval-mixed/en-zh/test-beam3/metrics.json").read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.5, 3.25))
    w = 0.34

    # Panel (a): Overall BLEU & chrF2
    labels_a = ["zh→en\nBLEU", "en→zh\nBLEU", "zh→en\nchrF2", "en→zh\nchrF2"]
    tr_vals_a = [tr_zh["model"]["BLEU"], tr_en["model"]["BLEU"], tr_zh["model"]["chrF2"], tr_en["model"]["chrF2"]]
    op_vals_a = [op_zh["model"]["BLEU"], op_en["model"]["BLEU"], op_zh["model"]["chrF2"], op_en["model"]["chrF2"]]
    x = np.arange(len(labels_a))
    b1 = ax1.bar(x - w / 2, tr_vals_a, w, label="Transformer (3.22M)", color=CORAL, alpha=0.90)
    b2 = ax1.bar(x + w / 2, op_vals_a, w, label="OPUS-MT (Pretrained)", color=TEAL, alpha=0.92)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.5, color="#1E293B")
    ax1.set_title("(a) Overall Test Quality")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 53)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel (b): Corpus Domain Breakdown (BLEU)
    labels_b = ["TED\n(zh→en)", "Subtitles\n(zh→en)", "TED\n(en→zh)", "Subtitles\n(en→zh)"]
    tr_vals_b = [
        tr_zh["by_corpus"]["iwslt2017"]["BLEU"], tr_zh["by_corpus"]["opensubtitles2016"]["BLEU"],
        tr_en["by_corpus"]["iwslt2017"]["BLEU"], tr_en["by_corpus"]["opensubtitles2016"]["BLEU"],
    ]
    op_vals_b = [
        op_zh["by_corpus"]["iwslt2017"]["BLEU"], op_zh["by_corpus"]["opensubtitles2016"]["BLEU"],
        op_en["by_corpus"]["iwslt2017"]["BLEU"], op_en["by_corpus"]["opensubtitles2016"]["BLEU"],
    ]
    xb = np.arange(len(labels_b))
    b1 = ax2.bar(xb - w / 2, tr_vals_b, w, color=CORAL, alpha=0.90)
    b2 = ax2.bar(xb + w / 2, op_vals_b, w, color=TEAL, alpha=0.92)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.5, color="#1E293B")
    ax2.set_title("(b) Domain-Specific BLEU")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("BLEU")
    ax2.set_ylim(0, 27.5)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel (c): Arabic Numeral Retention Rate
    labels_c = ["zh→en\n(Full Test)", "en→zh\n(Full Test)"]
    tr_vals_c = [81.95, 79.91]
    op_vals_c = [94.51, 92.15]
    xc = np.arange(len(labels_c))
    b1 = ax3.bar(xc - w / 2, tr_vals_c, w, color=CORAL, alpha=0.90)
    b2 = ax3.bar(xc + w / 2, op_vals_c, w, color=TEAL, alpha=0.92)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E293B")
    ax3.set_title("(c) Numeral Retention Rate")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(labels_c)
    ax3.set_ylabel("Retention (%)")
    ax3.set_ylim(65, 102)
    ax3.grid(axis="y", ls="--", alpha=0.35)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig3_benchmark_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_length_degradation() -> None:
    """Two-panel source-length degradation curve showing widening gap on long sentences."""
    tr_zh = json.loads((ROOT / "runs/mixed-zh-en/zh-en/test-beam3/metrics.json").read_text())
    tr_en = json.loads((ROOT / "runs/mixed-zh-en/en-zh/test-beam3/metrics.json").read_text())
    op_zh = json.loads((ROOT / "runs/opus-mt/eval-mixed/zh-en/test-beam3/metrics.json").read_text())
    op_en = json.loads((ROOT / "runs/opus-mt/eval-mixed/en-zh/test-beam3/metrics.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.15))

    # Panel (a): en-zh
    en_bins = ["1–10 words\n(n=4,662)", "11–25 words\n(n=4,302)", "26+ words\n(n=1,585)"]
    en_keys = ["1-10", "11-25", "26+"]
    tr_en_bleu = [tr_en["by_source_length"][k]["BLEU"] for k in en_keys]
    op_en_bleu = [op_en["by_source_length"][k]["BLEU"] for k in en_keys]
    x = np.arange(3)
    ax1.plot(x, op_en_bleu, marker="o", ms=6, lw=2.2, color=TEAL, label="OPUS-MT (Pretrained)")
    ax1.plot(x, tr_en_bleu, marker="s", ms=6, lw=2.2, color=CORAL, label="Transformer (3.22M)")
    ax1.fill_between(x, tr_en_bleu, op_en_bleu, color=TEAL, alpha=0.10)
    for i in range(3):
        ax1.text(i, op_en_bleu[i] + 0.65, f"{op_en_bleu[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=TEAL)
        ax1.text(i, tr_en_bleu[i] - 1.25, f"{tr_en_bleu[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=CORAL)
        mid = (op_en_bleu[i] + tr_en_bleu[i]) / 2
        ax1.text(i, mid, f"+{op_en_bleu[i] - tr_en_bleu[i]:.2f}", ha="center", va="center",
                 fontsize=7.8, color="#0F172A",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.7))
    ax1.set_title("(a) en→zh BLEU by Source Word Length")
    ax1.set_xticks(x)
    ax1.set_xticklabels(en_bins)
    ax1.set_ylabel("BLEU")
    ax1.set_ylim(11.5, 26.0)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    # Panel (b): zh-en
    zh_bins = ["1–20 chars\n(n=5,395)", "21–40 chars\n(n=3,254)", "41+ chars\n(n=1,900)"]
    zh_keys = ["1-20", "21-40", "41+"]
    tr_zh_bleu = [tr_zh["by_source_length"][k]["BLEU"] for k in zh_keys]
    op_zh_bleu = [op_zh["by_source_length"][k]["BLEU"] for k in zh_keys]
    ax2.plot(x, op_zh_bleu, marker="o", ms=6, lw=2.2, color=TEAL, label="OPUS-MT (Pretrained)")
    ax2.plot(x, tr_zh_bleu, marker="s", ms=6, lw=2.2, color=CORAL, label="Transformer (3.22M)")
    ax2.fill_between(x, tr_zh_bleu, op_zh_bleu, color=TEAL, alpha=0.10)
    for i in range(3):
        ax2.text(i, op_zh_bleu[i] + 0.65, f"{op_zh_bleu[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=TEAL)
        ax2.text(i, tr_zh_bleu[i] - 1.35, f"{tr_zh_bleu[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=CORAL)
        mid = (op_zh_bleu[i] + tr_zh_bleu[i]) / 2
        ax2.text(i, mid, f"+{op_zh_bleu[i] - tr_zh_bleu[i]:.2f}", ha="center", va="center",
                 fontsize=7.8, color="#0F172A",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.7))
    ax2.set_title("(b) zh→en BLEU by Source Character Length")
    ax2.set_xticks(x)
    ax2.set_xticklabels(zh_bins)
    ax2.set_ylabel("BLEU")
    ax2.set_ylim(8.5, 25.5)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig4_length_degradation.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_training_dynamics()
    make_fig3_benchmark_comparison()
    make_fig4_length_degradation()
    print("Generated all 4 publication-grade PDF figures in", OUT_DIR)
