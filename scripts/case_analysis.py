"""Khi nào reader tốt / xấu, NLI tốt / xấu, và bộ kết hợp C xử lý từng trường hợp ra sao.

  python scripts/case_analysis.py --run runs/squad11k --key "nli-large-qa|template|full"

Mỗi phương pháp ra một QUYẾT ĐỊNH trên từng câu test, với ngưỡng tau chọn trên calib (tối đa SQuAD2-F1):
  đúng  = trả lời và F1 >= 0.5, hoặc từ chối câu không có đáp án
  sai   = trả lời sai (câu có ĐA: span sai; câu không ĐA: trả lời bẫy) hoặc từ chối câu có ĐA (bỏ lỡ)
Reader = B2 (margin), NLI = V (P_entail của top-1), kết hợp = C (hồi quy logistic). Cả ba dùng cùng top-1
của reader, nên chỉ khác nhau ở việc trả lời hay từ chối.

Ghi runs/<run>/results/case_analysis.md và case_analysis.json (số liệu cho báo cáo).
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qaverify import methods as M  # noqa: E402
from qaverify.data import load_run  # noqa: E402
from qaverify.edge import EDGE_CASES, edge_flags, load_dev_plausible, load_dev_spans, sentence_at  # noqa: E402
from qaverify.hypothesis import template  # noqa: E402
from qaverify.text import overlap, unanswerable_type  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run", default="runs/squad11k")
p.add_argument("--key", default="nli-large-qa|template|full")
p.add_argument("--tag", default="")
p.add_argument("--n_examples", type=int, default=4)
args = p.parse_args()

rows = load_run(args.run)
rows = {i: r for i, r in rows.items() if args.key in r.get("nli", {})}
calib = [r for r in rows.values() if r["split"] == "calib"]
test = [r for r in rows.values() if r["split"] == "test"]
print(f"{len(calib)} calib / {len(test)} test, key={args.key}")

methods = {
    "reader": M.reader_margin,
    "nli": lambda ex: M.nli_verify(ex, args.key),
    "combo": M.Combo(args.key).fit(calib),
}
coef = dict(zip(["P_reader", "margin", "P_entail", "P_contra"], methods["combo"].clf.coef_[0].round(3).tolist()))
taus = {m: M.calib_threshold(f, calib) for m, f in methods.items()}


def decide(ex):
    out = {}
    for m, f in methods.items():
        o = f(ex)
        ans = o["conf"] >= taus[m]
        ok = (ans and o["correct"]) or (not ans and not ex["answers"])
        out[m] = {"answer": ans, "ok": bool(ok), "conf": o["conf"]}
    return out


D = {ex["id"]: decide(ex) for ex in test}
top1_ok = {ex["id"]: M.reader_prob(ex)["correct"] for ex in test}


def cell(i):
    return ("R✓" if D[i]["reader"]["ok"] else "R✗") + ("N✓" if D[i]["nli"]["ok"] else "N✗")


# ---------- 1. bảng 2x2 ----------
grid = defaultdict(lambda: {"n": 0, "combo_ok": 0, "ans": 0, "unans": 0})
for ex in test:
    i = ex["id"]
    g = grid[cell(i)]
    g["n"] += 1
    g["combo_ok"] += D[i]["combo"]["ok"]
    g["ans" if ex["answers"] else "unans"] += 1
for g in grid.values():
    g["combo_acc"] = g["combo_ok"] / g["n"]

# ---------- 2. kiểu lỗi trong từng ô (theo nhóm câu) ----------
def kind(ex, m):
    d = D[ex["id"]][m]
    if d["ok"]:
        return "đúng"
    if not ex["answers"]:
        return "trả lời câu không ĐA"
    return "bỏ lỡ (từ chối câu có ĐA)" if not d["answer"] else "trả lời span sai"


kinds = {m: Counter(kind(ex, m) for ex in test) for m in methods}
overall = {m: sum(D[i][m]["ok"] for i in D) / len(D) for m in methods}

# ---------- 3. NLI tốt / xấu ở đâu: theo edge case, loại bẫy, overlap ----------
spans, plaus = load_dev_spans(), load_dev_plausible()
flags = edge_flags({ex["id"]: ex for ex in test}, spans)
groups = {}


def add_group(name, ids):
    ids = list(ids)
    if len(ids) < 30:
        return
    groups[name] = {"n": len(ids), **{m: sum(D[i][m]["ok"] for i in ids) / len(ids) for m in methods}}


add_group("Tất cả", D)
add_group("Câu có ĐA", [ex["id"] for ex in test if ex["answers"]])
add_group("Câu không ĐA", [ex["id"] for ex in test if not ex["answers"]])
for flag, scope, name, _ in EDGE_CASES:
    add_group(f"Edge: {name}", [i for i in D if flag in flags[i]])
types = {}
for ex in test:
    if not ex["answers"] and ex["id"] in plaus:
        s = sentence_at(ex["context"], plaus[ex["id"]][0]) or ex["context"]
        types[ex["id"]] = unanswerable_type(ex["question"], s)
for t in ["ANT", "NEG", "ENT", "OTHER"]:
    add_group(f"Không ĐA, loại bẫy {t}", [i for i, v in types.items() if v == t])
ov = {ex["id"]: overlap(ex["question"], ex["context"]) for ex in test}
add_group("Không ĐA, overlap = 1 (mọi từ có trong đoạn)", [ex["id"] for ex in test if not ex["answers"] and ov[ex["id"]] >= 1.0])
add_group("Không ĐA, overlap < 0.6", [ex["id"] for ex in test if not ex["answers"] and ov[ex["id"]] < 0.6])
add_group("Có ĐA, top-1 reader sai", [ex["id"] for ex in test if ex["answers"] and not top1_ok[ex["id"]]])

# ---------- 4. ví dụ cho từng ô ----------
by_id = {ex["id"]: ex for ex in test}


def example(i):
    ex = by_id[i]
    c = ex["candidates"][0]["text"] if ex["candidates"] else ""
    return {"id": i, "question": ex["question"], "answer_top1": c,
            "gold": ex["answers"][:2] if ex["answers"] else "(không có đáp án)",
            "hypothesis": template(ex["question"], c),
            "evidence": (sentence_at(ex["context"], ex["candidates"][0]["start"]) if ex["candidates"] else "") or "",
            "margin": round(ex["candidates"][0]["logit"] - ex["null_logit"], 2) if ex["candidates"] else None,
            "P_entail": round(M.nli_of(ex, args.key, 0)[0], 3) if ex["candidates"] else None,
            "C_conf": round(D[i]["combo"]["conf"], 3),
            "reader": D[i]["reader"], "nli": D[i]["nli"], "combo": D[i]["combo"]}


rng = np.random.default_rng(0)
examples = {}
for name in ["R✓N✓", "R✓N✗", "R✗N✓", "R✗N✗"]:
    ids = [i for i in D if cell(i) == name and len(by_id[i]["question"]) < 90
           and len(example(i)["evidence"]) < 260]
    pick_ok = [i for i in ids if D[i]["combo"]["ok"]]
    pick_bad = [i for i in ids if not D[i]["combo"]["ok"]]
    sel = list(rng.choice(pick_ok, min(args.n_examples, len(pick_ok)), replace=False)) if pick_ok else []
    sel += list(rng.choice(pick_bad, min(args.n_examples, len(pick_bad)), replace=False)) if pick_bad else []
    examples[name] = [example(i) for i in sel]

# ---------- write ----------
res = {"key": args.key, "n_test": len(test), "taus": taus, "combo_coef": coef, "overall": overall,
       "grid": dict(grid), "kinds": {m: dict(k) for m, k in kinds.items()}, "groups": groups,
       "examples": examples}
out = os.path.join(args.run, "results")
with open(os.path.join(out, f"case_analysis{args.tag}.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1, default=float)

L = [f"# Phân tích trường hợp: reader (B2) × NLI (V) × kết hợp (C) — {args.key}", "",
     f"Test {len(test)} câu; ngưỡng chọn trên calib: " + ", ".join(f"{m} τ={t:.3f}" for m, t in taus.items()),
     f"Hệ số C (chuẩn hoá theo thang gốc): {coef}", "",
     "## Tỉ lệ quyết định đúng", "", "| | reader | NLI | C |", "|---|---|---|---|",
     "| tất cả | " + " | ".join(f"{overall[m] * 100:.1f}" for m in methods) + " |", "",
     "## Bảng 2×2", "", "| Ô | n | % | có ĐA | không ĐA | C đúng |", "|---|---|---|---|---|---|"]
for name in ["R✓N✓", "R✓N✗", "R✗N✓", "R✗N✗"]:
    g = grid[name]
    L.append(f"| {name} | {g['n']} | {g['n'] / len(test) * 100:.1f} | {g['ans']} | {g['unans']} | {g['combo_acc'] * 100:.1f}% |")
L += ["", "## Kiểu quyết định", "", "| | " + " | ".join(methods) + " |", "|---|---|---|---|"]
for k in ["đúng", "trả lời câu không ĐA", "trả lời span sai", "bỏ lỡ (từ chối câu có ĐA)"]:
    L.append(f"| {k} | " + " | ".join(str(kinds[m][k]) for m in methods) + " |")
L += ["", "## Theo nhóm câu (% quyết định đúng)", "", "| Nhóm | n | reader | NLI | C |", "|---|---|---|---|---|"]
for name, g in groups.items():
    L.append(f"| {name} | {g['n']} | {g['reader'] * 100:.1f} | {g['nli'] * 100:.1f} | {g['combo'] * 100:.1f} |")
L += ["", "## Ví dụ"]
for name, exs in examples.items():
    L += ["", f"### {name}"]
    for e in exs:
        L.append(f"- Q: {e['question']} | top-1: {e['answer_top1']} | gold: {e['gold']} | margin {e['margin']} | "
                 f"P_entail {e['P_entail']} | C {e['C_conf']} → C {'đúng' if e['combo']['ok'] else 'sai'}"
                 f" ({'trả lời' if e['combo']['answer'] else 'từ chối'}) | câu chứng cứ: {e['evidence']}")
with open(os.path.join(out, f"case_analysis{args.tag}.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(L) + "\n")
print("\n".join(L[:40]))
