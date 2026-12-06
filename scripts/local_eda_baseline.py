"""EDA + split + baseline TF-IDF/Logistic Regression di CPU.

Skrip ini dijalankan di workspace tanpa GPU/transformers untuk menghasilkan
statistik dan grafik nyata lebih awal. Notebook menjalankan ulang logika yang
sama di Colab; angka di sini harus identik karena seed dan kodenya sama.

Pemakaian: python scripts/local_eda_baseline.py data/raw/comment_sentiment.csv
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, ConfusionMatrixDisplay)
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mbg_core as core  # noqa: E402

SEED = 42
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
COLORS = {"Negatif": "#B3261E", "Netral": "#8A8F98", "Positif": "#1D6FA3"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E6E6E6", "axes.axisbelow": True})

raw = pd.read_csv(sys.argv[1], encoding="utf-8")
out = {"raw_shape": list(raw.shape), "columns": raw.columns.tolist()}

# ---------------- integritas data mentah ----------------
out["missing"] = raw.isna().sum().astype(int).to_dict()
out["raw_label_counts"] = raw["Sentiment"].value_counts().to_dict()
out["dup_comment_id"] = int(raw["Comment ID"].duplicated().sum())
out["dup_cleaned_comment_raw"] = int(raw["Cleaned Comment"].duplicated().sum())
out["unique_videos"] = int(raw["Comment Link"].str.extract(r"v=([^&]+)")[0].nunique())
out["unique_commenters"] = int(raw["Commenter ID"].nunique())
out["html_entity_rows"] = int(raw["Cleaned Comment"].str.contains(r"&\w+;|&#\d+;", regex=True).sum())
out["confidence_lt_0_6"] = int((raw["Confidence Score"] < 0.6).sum())
out["confidence_mean_by_label"] = raw.groupby("Sentiment")["Confidence Score"].mean().round(3).to_dict()

df, log = core.prepare_dataset(raw)
out["cleaning_log"] = log
df["n_words"] = df["text"].str.split().str.len()
df["n_chars"] = df["text"].str.len()

counts = df["label"].value_counts().reindex(core.LABELS)
out["clean_label_counts"] = counts.to_dict()
out["clean_label_pct"] = (counts / counts.sum() * 100).round(2).to_dict()
out["imbalance_ratio_max_min"] = round(counts.max() / counts.min(), 2)
q = df["n_words"].quantile([.5, .9, .95, .99]).round(1)
out["words_quantiles"] = {str(k): v for k, v in q.items()}
out["words_max"] = int(df["n_words"].max())
out["words_median_by_label"] = df.groupby("label")["n_words"].median().to_dict()
out["rows_le_2_words"] = int((df["n_words"] <= 2).sum())
out["rows_gt_128_words"] = int((df["n_words"] > 128).sum())

# ---------------- grafik 1: distribusi kelas ----------------
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(counts.index, counts.values, color=[COLORS[l] for l in counts.index], width=0.6)
for b, l in zip(bars, counts.index):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 40,
            f"{int(b.get_height()):,}\n({out['clean_label_pct'][l]:.1f}%)", ha="center", va="bottom")
ax.set_ylim(0, counts.max() * 1.25)
ax.set_title(f"Distribusi sentimen setelah pembersihan (n = {len(df):,})", loc="left")
ax.set_ylabel("Jumlah komentar")
ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(ASSETS / "sentiment_distribution.png", dpi=160); plt.close(fig)

# ---------------- grafik 2: histogram panjang ----------------
fig, ax = plt.subplots(figsize=(8, 4))
bins = np.logspace(0, np.log10(df["n_words"].max() + 1), 45)
ax.hist(df["n_words"], bins=bins, color="#B3261E", alpha=0.85, edgecolor="white", linewidth=0.6)
ax.set_xscale("log")
for p, ls in [(0.5, "--"), (0.95, ":")]:
    v = df["n_words"].quantile(p)
    ax.axvline(v, color="#333", ls=ls, lw=1.2)
    ax.text(v * 1.05, ax.get_ylim()[1] * 0.92, f"p{int(p*100)} = {v:.0f} kata", fontsize=9)
ax.set_title("Distribusi panjang komentar (skala log)", loc="left")
ax.set_xlabel("Jumlah kata"); ax.set_ylabel("Jumlah komentar")
fig.tight_layout(); fig.savefig(ASSETS / "comment_length_hist.png", dpi=160); plt.close(fig)

# ---------------- grafik 3: boxplot per kelas ----------------
fig, ax = plt.subplots(figsize=(7, 4))
data = [df.loc[df.label == l, "n_words"] for l in core.LABELS]
bp = ax.boxplot(data, tick_labels=core.LABELS, patch_artist=True, showfliers=True,
                flierprops=dict(marker="o", markersize=3, alpha=0.3))
for patch, l in zip(bp["boxes"], core.LABELS):
    patch.set_facecolor(COLORS[l]); patch.set_alpha(0.75)
for med in bp["medians"]:
    med.set_color("white"); med.set_linewidth(2)
ax.set_yscale("log")
for i, l in enumerate(core.LABELS, 1):
    ax.text(i + 0.32, out["words_median_by_label"][l], f"median {out['words_median_by_label'][l]:.0f}",
            va="center", fontsize=9)
ax.set_title("Panjang komentar per sentimen (skala log)", loc="left")
ax.set_ylabel("Jumlah kata")
fig.tight_layout(); fig.savefig(ASSETS / "length_by_sentiment.png", dpi=160); plt.close(fig)

# ---------------- contoh komentar per kelas ----------------
examples = {}
for l in core.LABELS:
    sub = df[(df.label == l) & df.n_words.between(5, 30)]
    examples[l] = sub.sample(3, random_state=SEED)[["text", "Confidence Score"]].round(3).to_dict("records")
out["examples"] = examples

# ---------------- split ----------------
train, val, test = core.stratified_split(df, seed=SEED)
split_tbl = pd.DataFrame({n: s["label"].value_counts().reindex(core.LABELS)
                          for n, s in [("train", train), ("val", val), ("test", test)]})
out["split_counts"] = split_tbl.to_dict()
out["split_sizes"] = {"train": len(train), "val": len(val), "test": len(test)}
out["leakage_text_overlap"] = {
    "train_val": len(set(train.text) & set(val.text)),
    "train_test": len(set(train.text) & set(test.text)),
    "val_test": len(set(val.text) & set(test.text)),
}
out["commenters_in_train_and_test"] = len(set(train["Commenter ID"]) & set(test["Commenter ID"]))
out["test_rows_with_commenter_in_train"] = int(test["Commenter ID"].isin(set(train["Commenter ID"])).sum())

# ---------------- baseline ----------------
def make_pipe(class_weight):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=2, sublinear_tf=True)),
    ])
    return Pipeline([("tfidf", feats),
                     ("clf", LogisticRegression(max_iter=3000, C=1.0, class_weight=class_weight,
                                                random_state=SEED))])

def metrics(y, p):
    return {"accuracy": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, average="macro"), 4),
            "per_class_f1": dict(zip(core.LABELS, np.round(f1_score(y, p, average=None), 4).tolist()))}

baseline = {}
for name, cw in [("tfidf_lr_no_weight", None), ("tfidf_lr_balanced", "balanced")]:
    pipe = make_pipe(cw).fit(train.text, train.label_id)
    baseline[name] = {"val": metrics(val.label_id, pipe.predict(val.text)), "_pipe": pipe}

# Majority-class reference
maj = train.label_id.mode()[0]
baseline["majority_class"] = {"val": metrics(val.label_id, np.full(len(val), maj)),
                              "test": metrics(test.label_id, np.full(len(test), maj))}

best = max(["tfidf_lr_no_weight", "tfidf_lr_balanced"], key=lambda k: baseline[k]["val"]["macro_f1"])
out["baseline_selected_by_val"] = best
for k in ["tfidf_lr_no_weight", "tfidf_lr_balanced"]:
    pipe = baseline[k].pop("_pipe")
    pred = pipe.predict(test.text)
    baseline[k]["test"] = metrics(test.label_id, pred)
    if k == best:
        out["baseline_best_report"] = classification_report(test.label_id, pred,
                                                            target_names=core.LABELS, digits=4)
        cm = confusion_matrix(test.label_id, pred)
        out["baseline_best_confusion"] = cm.tolist()
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        ConfusionMatrixDisplay(cm, display_labels=core.LABELS).plot(ax=ax, cmap="Reds", colorbar=False)
        ax.set_title(f"Baseline TF-IDF + LR ({'balanced' if 'balanced' in k else 'tanpa bobot'})\n"
                     "Confusion matrix data uji", loc="left", fontsize=10)
        ax.grid(False)
        fig.tight_layout(); fig.savefig(ASSETS / "baseline_confusion_matrix.png", dpi=160); plt.close(fig)
out["baseline"] = baseline

(ASSETS / "eda_baseline_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False,
                                                             default=str))
stats_public = {k: out[k] for k in ["clean_label_counts", "clean_label_pct", "cleaning_log",
                                    "split_sizes", "words_quantiles", "unique_videos"]}
(ASSETS / "dataset_stats.json").write_text(json.dumps(stats_public, indent=2, ensure_ascii=False))
print(json.dumps({k: v for k, v in out.items() if k not in ("examples", "baseline_best_report")},
                 indent=1, ensure_ascii=False, default=str))
print(out["baseline_best_report"])
for l, ex in examples.items():
    print(l, [e["text"][:90] for e in ex])
