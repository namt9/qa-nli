"""Vẽ các hình kiến trúc cho báo cáo: report/fig_pipeline.png, fig_reader.png, fig_nli.png, fig_cases.png.

  .venv/bin/python report/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
INK, MUTE, BLUE, ORANGE, GREY, DARK = "#1c2128", "#5a6170", "#2a78d6", "#d9622b", "#e9e7e1", "#16202c"


def box(ax, x, y, w, h, text, fc="#ffffff", ec="#9aa0a8", color=INK, size=10, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size,
            weight=weight, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=MUTE):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


# ---------- 1. pipeline ----------
fig, ax = canvas(10, 4.3)
box(ax, 0.1, 2.6, 1.6, 1.2, "Đoạn văn c\n+\nCâu hỏi q", fc=GREY)
box(ax, 2.1, 2.6, 2.0, 1.2, "READER\nRoBERTa-base\n(SQuAD 2.0)", fc="#eaf2fc", ec=BLUE, weight="bold")
box(ax, 4.5, 2.6, 2.1, 1.2, "Span top-1 â\nP_reader, margin\n(span so với null)")
box(ax, 4.5, 0.7, 2.1, 1.1, "Giả thuyết h(q, â)\n(template:\ncâu khẳng định)")
box(ax, 7.0, 0.7, 2.4, 1.1, "NLI VERIFIER\nDeBERTa-v3-large\ntinh chỉnh (-qa)", fc="#eaf2fc", ec=BLUE, weight="bold")
box(ax, 7.0, 2.6, 2.4, 1.2, "BỘ KẾT HỢP C\nhồi quy logistic\n4 đặc trưng → s", fc=DARK, ec=DARK, color="#f3f1ea", weight="bold")
arrow(ax, 1.7, 3.2, 2.1, 3.2)
arrow(ax, 4.1, 3.2, 4.5, 3.2)
arrow(ax, 5.55, 2.6, 5.55, 1.8)
arrow(ax, 6.6, 1.25, 7.0, 1.25)
arrow(ax, 8.2, 1.8, 8.2, 2.6)
arrow(ax, 6.6, 3.2, 7.0, 3.2)
ax.text(8.32, 2.15, "P_entail, P_contra", fontsize=9, color=MUTE)
ax.plot([0.9, 0.9, 8.2], [2.6, 0.25, 0.25], color=MUTE, lw=1.3)
arrow(ax, 8.2, 0.25, 8.2, 0.7)
ax.text(3.0, 0.32, "premise = đoạn văn c", fontsize=9, color=MUTE)
ax.text(8.2, 4.05, "s ≥ τ → trả lời â   ·   s < τ → từ chối", ha="center", fontsize=10, weight="bold", color=INK)
arrow(ax, 8.2, 3.8, 8.2, 3.95)
fig.savefig(HERE / "fig_pipeline.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 2. reader ----------
fig, ax = canvas(10, 4.6)
toks = ["<s>", "What", "town", "…", "</s></s>", "Jacksonville", "surrounds", "…", "Baldwin", "…", "</s>"]
xs = [0.25 + i * 0.86 for i in range(len(toks))]
for x, t in zip(xs, toks):
    q = t in ("What", "town")
    box(ax, x, 0.15, 0.78, 0.5, t, fc="#fdf0e9" if q else ("#eaf2fc" if t not in ("<s>", "</s></s>", "</s>", "…") else GREY),
        size=7.5)
ax.text(0.25, 0.8, "Đầu vào: <s> câu hỏi </s></s> đoạn văn </s>  (≤ 384 token; đoạn dài chia cửa sổ trượt, stride 128)", fontsize=8, color=MUTE)
box(ax, 0.25, 1.15, 9.4, 0.5, "Embedding (BPE 50 265 từ vựng, 768 chiều) + vị trí", size=9)
box(ax, 0.25, 1.9, 9.4, 0.9, "12 lớp Transformer encoder · 768 chiều · 12 head self-attention · FFN 3 072\n(RoBERTa-base ≈ 125M tham số, tiền huấn luyện MLM, tinh chỉnh trên SQuAD 2.0 train)",
    fc="#eaf2fc", ec=BLUE, size=9)
box(ax, 0.25, 3.05, 9.4, 0.5, "Đầu QA: Linear 768 → 2  ⇒  start logit sᵢ và end logit eᵢ cho mỗi token", size=9, weight="bold")
box(ax, 0.25, 3.8, 4.5, 0.65, "Điểm span (i, j) = sᵢ + eⱼ,  i ≤ j,  dài ≤ 30\n→ giữ top-5 span khác nhau", size=8.5)
box(ax, 5.15, 3.8, 4.5, 0.65, "Điểm null = s₀ + e₀ (token <s>)\nmargin = điểm span tốt nhất − điểm null", size=8.5)
for x in (2.5, 7.4):
    arrow(ax, x, 3.55, x, 3.8)
fig.savefig(HERE / "fig_reader.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 3. NLI ----------
fig, ax = canvas(10, 4.6)
toks = ["[CLS]", "premise: đoạn văn c (cả đoạn / câu / cửa sổ 3 câu)", "[SEP]", "hypothesis: h(q, â)", "[SEP]"]
widths = [0.8, 4.6, 0.7, 2.6, 0.7]
x = 0.25
for t, w in zip(toks, widths):
    box(ax, x, 0.15, w - 0.05, 0.5, t, fc=GREY if t.startswith("[") else ("#eaf2fc" if "premise" in t else "#fdf0e9"), size=8)
    x += w
box(ax, 0.25, 0.95, 9.4, 0.5, "Embedding nội dung (SentencePiece 128K từ vựng) · vị trí được mã hoá riêng (tương đối)", size=9)
box(ax, 0.25, 1.7, 9.4, 1.05,
    "N lớp Transformer với disentangled attention:\n"
    "điểm chú ý = nội dung↔nội dung + nội dung↔vị trí + vị trí↔nội dung\n"
    "xsmall 12 lớp·384 chiều (71M) · base 12 lớp·768 (184M) · large 24 lớp·1 024 (435M)",
    fc="#eaf2fc", ec=BLUE, size=9)
box(ax, 0.25, 3.0, 9.4, 0.5, "Pooler trên [CLS] → Linear → softmax 3 lớp", size=9, weight="bold")
for i, (t, c) in enumerate([("P_entail (kéo theo)", BLUE), ("P_neutral (trung lập)", MUTE), ("P_contra (mâu thuẫn)", ORANGE)]):
    box(ax, 0.25 + i * 3.17, 3.8, 3.0, 0.55, t, ec=c, color=c, size=9, weight="bold")
    arrow(ax, 1.75 + i * 3.17, 3.5, 1.75 + i * 3.17, 3.8)
fig.savefig(HERE / "fig_nli.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- 4. 2x2 cases (two verifiers side by side) ----------
res = HERE.parent / "runs/squad11k/results"
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, (fn, title) in zip(axes, [("case_analysis.json", "NLI tinh chỉnh (nli-large-qa)"),
                                  ("case_analysis_nli-large.json", "NLI có sẵn (nli-large)")]):
    g = json.loads((res / fn).read_text())["grid"]
    n = sum(v["n"] for v in g.values())
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    cells = {("R✓N✓"): (0, 1), "R✓N✗": (1, 1), "R✗N✓": (0, 0), "R✗N✗": (1, 0)}
    for k, (cx, cy) in cells.items():
        v = g[k]
        acc = v["combo_acc"]
        fc = "#eaf2fc" if acc > 0.6 else ("#fdf0e9" if acc < 0.4 else "#f5f1dc")
        ax.add_patch(FancyBboxPatch((cx + 0.04, cy + 0.04), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec="#c9ccd2"))
        ax.text(cx + 0.5, cy + 0.68, f"{v['n']:,} câu ({v['n'] / n * 100:.1f}%)".replace(",", " "), ha="center", fontsize=9.5)
        ax.text(cx + 0.5, cy + 0.42, f"C đúng {acc * 100:.1f}%", ha="center", fontsize=12, weight="bold")
        ax.text(cx + 0.5, cy + 0.18, f"có ĐA {v['ans']} · không ĐA {v['unans']}", ha="center", fontsize=8, color=MUTE)
    ax.text(0.5, 2.06, "NLI đúng", ha="center", fontsize=9.5, weight="bold", color=BLUE)
    ax.text(1.5, 2.06, "NLI sai", ha="center", fontsize=9.5, weight="bold", color=ORANGE)
    ax.text(-0.06, 1.5, "Reader\nđúng", ha="right", va="center", fontsize=9.5, weight="bold", color=BLUE)
    ax.text(-0.06, 0.5, "Reader\nsai", ha="right", va="center", fontsize=9.5, weight="bold", color=ORANGE)
    ax.set_title(title, fontsize=10.5, pad=22)
fig.tight_layout()
fig.savefig(HERE / "fig_cases.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("ok")

# ---------- 5. risk-coverage of the five methods (nli-large-qa) ----------
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from qaverify import methods as M  # noqa: E402
from qaverify.data import load_run  # noqa: E402
from qaverify.metrics import aurc, risk_coverage  # noqa: E402

KEY, LAM = "nli-large-qa|template|full", 0.5
rows = [r for r in load_run(str(HERE.parent / "runs/squad11k")).values() if KEY in r.get("nli", {})]
calib = [r for r in rows if r["split"] == "calib"]
test = [r for r in rows if r["split"] == "test"]
meths = [("B1 · xác suất reader", M.reader_prob, "#9aa0a8", "--"),
         ("B2 · margin reader", M.reader_margin, INK, "-"),
         ("V · chỉ NLI", lambda e: M.nli_verify(e, KEY), "#7fb0e6", "--"),
         ("R · NLI chọn lại", lambda e: M.nli_rerank(e, KEY, LAM), ORANGE, "-."),
         ("C · kết hợp (chính)", M.Combo(KEY).fit(calib), BLUE, "-")]
fig, ax = plt.subplots(figsize=(7.5, 4.3))
for name, f, c, ls in meths:
    out = [f(e) for e in test]
    conf = np.array([o["conf"] for o in out])
    ok = np.array([o["correct"] for o in out], float)
    cov, risk = risk_coverage(conf, ok)
    m = cov >= 0.03
    ax.plot(cov[m] * 100, risk[m] * 100, color=c, ls=ls, lw=2.2 if name.startswith("C") else 1.6,
            label=f"{name} — AURC {aurc(conf, ok) * 100:.1f}")
ax.set_xlabel("Coverage (% câu được trả lời)")
ax.set_ylabel("Risk (% sai trong các câu được trả lời)")
ax.grid(alpha=0.3)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_xlim(0, 100)
fig.savefig(HERE / "fig_risk_coverage.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("risk-coverage ok")
