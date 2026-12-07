"""
Kumpulkan semua angka untuk laporan evaluasi baseline (Template vs YOLO+LSTM)
-> cache/report_data.json  +  cache/fig_trackA_template_vs_lstm.png
   + cache/comparison_test_id.md (tabel ringkas)

Jalankan setelah train.py (5 seed) & evaluate.py:  python report_data.py
"""

import json
import os
import statistics

import cfg

C = cfg.CACHE_DIR
V1 = os.path.join(cfg.HERE, "cache_v1_concat_p6")


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def mv(r):
    return r["accuracy"] if r["answer_type"] == "open_ended" else r["f1"]


tmpl = load(os.path.join(cfg.DATA_VQA, "eval_results_test_id.json"))
base = load(os.path.join(C, "baseline_eval_test_id.json"))
seeds = load(os.path.join(C, "baseline_eval_test_id_seeds.json"))
v1 = load(os.path.join(V1, "baseline_eval_test_id_seeds.json"))
logs = [load(os.path.join(C, f"trainlog_seed{s}.json")) for s in cfg.SEEDS]
stats = load(os.path.join(cfg.DATA_VQA, "vqa_stats_id.json"))

TRACK_NAME = {"A": "A — Grade (GT)", "B": "B — Warna (HSV)", "C": "C — Komposit"}

# ---- agregat per jalur/level ----
agg = []
for tr in ("A", "B", "C"):
    for lv in ("global", "local"):
        for at in ("open_ended", "multi_label"):
            t = tmpl["aggregate"].get(f"Jalur_{tr}", {}).get(lv, {}).get(at)
            b = base["aggregate"].get(f"Jalur_{tr}", {}).get(lv, {}).get(at)
            if not t:
                continue
            s = seeds["aggregate"][f"Jalur_{tr}/{lv}/{at}"]
            s1 = v1["aggregate"].get(f"Jalur_{tr}/{lv}/{at}")
            agg.append({"track": tr, "level": lv, "atype": at, "n": t["n"],
                        "tmpl": t, "base": b, "mean": s["mean"], "sd": s["sd"],
                        "v1_mean": s1["mean"] if s1 else None})

# ---- per tipe ----
types = []
for qt, t in tmpl["per_question_type"].items():
    b = base["per_question_type"][qt]
    s = seeds["per_question_type"][qt]
    s1 = v1["per_question_type"][qt]
    types.append({"qt": qt, "track": cfg.track_of(qt), "level": cfg.level_of(qt),
                  "atype": t["answer_type"], "n": t["n"], "tmpl": t, "base": b,
                  "t": mv(t), "b": mv(b), "mean": s["mean"], "sd": s["sd"],
                  "v1_mean": s1["mean"]})
types.sort(key=lambda r: (r["track"], -r["t"], r["qt"]))


def macro(rows, key):
    xs = [r[key] for r in rows]
    return round(sum(xs) / len(xs), 4)


macros = {}
for tr in ("A", "B", "C", "ALL"):
    rows = [r for r in types if tr == "ALL" or r["track"] == tr]
    macros[tr] = {"n_types": len(rows), "tmpl": macro(rows, "t"), "base": macro(rows, "b"),
                  "mean": macro(rows, "mean"), "v1": macro(rows, "v1_mean")}
# macro per seed (sd dari makro)
for tr in ("A", "ALL"):
    per_seed = []
    for k in range(len(cfg.SEEDS)):
        rows = [r for r in types if tr == "ALL" or r["track"] == tr]
        per_seed.append(sum(seeds["per_question_type"][r["qt"]]["values"][k]
                            for r in rows) / len(rows))
    macros[tr]["sd"] = round(statistics.stdev(per_seed), 4)

# menang/seri/kalah (seed utama, selisih >0.005 dianggap beda)
wtl = {"template": [], "seri": [], "lstm": []}
for r in types:
    d = r["t"] - r["b"]
    (wtl["template"] if d > 0.005 else wtl["lstm"] if d < -0.005 else wtl["seri"]).append(r["qt"])

train_info = {
    "n_params": logs[0]["n_params"], "n_train": logs[0]["n_train"], "n_val": logs[0]["n_val"],
    "per_seed": [{"seed": l["seed"], "best_epoch": l["best_epoch"], "epochs_run": l["epochs_run"],
                  "val_score": l["best_val_score"], "sec": l["train_seconds"]} for l in logs],
}
vocab = load(cfg.VOCAB_PATH)["meta"]

out = {"agg": agg, "types": types, "macros": macros, "wtl": wtl, "train": train_info,
       "vocab": vocab, "label_level": base["per_question_type_label_level"],
       "config": base["config"], "tmpl_config": tmpl["config"], "stats": stats}
with open(os.path.join(C, "report_data.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=2)

# ---- tabel markdown ringkas ----
L = ["# Template vs YOLO+LSTM — TEST split (22 tipe, id)", "",
     "Baseline = seed 42 (mean ± sd 5 seed di kolom terakhir). acc utk open_ended, F1 utk multi_label.", "",
     "| Jalur | question_type | n | Template | YOLO+LSTM | Δ (T−L) | LSTM mean ± sd |",
     "|---|---|---:|---:|---:|---:|---:|"]
for r in types:
    L.append(f"| {r['track']} | {r['qt']} | {r['n']} | {r['t']:.3f} | {r['b']:.3f} | "
             f"{r['t'] - r['b']:+.3f} | {r['mean']:.3f} ± {r['sd']:.3f} |")
L += ["", "| Makro | Template | YOLO+LSTM (seed 42) | LSTM mean |", "|---|---:|---:|---:|"]
for tr, m in macros.items():
    L.append(f"| {tr} ({m['n_types']} tipe) | {m['tmpl']:.4f} | {m['base']:.4f} | {m['mean']:.4f} |")
with open(os.path.join(C, "comparison_test_id.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")

# ---- gambar: Jalur A per tipe ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [r for r in types if r["track"] == "A"][::-1]
names = [r["qt"] for r in rows]
y = range(len(rows))
fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=200)
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
for i, r in enumerate(rows):
    ax.plot([r["b"], r["t"]], [i, i], color="#c9c8c3", lw=2, zorder=1)
ax.scatter([r["t"] for r in rows], y, s=110, color=BLUE, zorder=3, label="Template (MangoVQA)",
           edgecolor="white", linewidth=1.2)
ax.scatter([r["b"] for r in rows], y, s=34, color=ORANGE, zorder=3, label="YOLO+LSTM (baseline)",
           edgecolor="white", linewidth=1.2, marker="s")
ax.set_yticks(list(y)); ax.set_yticklabels(names, fontsize=8.5, color=INK)
ax.set_xlim(0.5, 1.02)
ax.set_xlabel("Skor test (akurasi utk jawaban tunggal, F1 utk jawaban jamak)", fontsize=8.5, color=MUTED)
ax.grid(axis="x", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#c9c8c3")
ax.tick_params(axis="x", labelsize=8, colors=MUTED); ax.tick_params(axis="y", length=0)
ax.legend(loc="lower left", fontsize=8, frameon=False)
ax.text(0.505, len(rows) - 0.4, "Titik bertumpuk = skor sama", fontsize=7.5, color=MUTED)
fig.tight_layout()
fig.savefig(os.path.join(C, "fig_trackA_template_vs_lstm.png"), facecolor="white")
print("OK ->", os.path.join(C, "report_data.json"))
print(json.dumps(macros, indent=1)); print(wtl)
