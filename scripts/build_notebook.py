"""Membangun notebooks/nama_nim.ipynb dari sel-sel di bawah.

Sel `%%writefile mbg_core.py` diisi otomatis dari berkas mbg_core.py di root
repo, sehingga notebook dan aplikasi memakai preprocessing yang identik.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_SRC = (ROOT / "mbg_core.py").read_text()
R = json.loads((ROOT / "assets" / "eda_baseline_results.json").read_text())

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n")})


bl = R["baseline"]
# =============================================================================
md(r"""
# MBG Insight — Analisis Sentimen Opini Publik terhadap Program Makan Bergizi Gratis Berbasis Transformer

**Proyek Akhir I · Cyber Academy Divisi Artificial Intelligence · CPS Laboratory**

## 1. Project Overview

**Masalah.** Ribuan komentar YouTube tentang program Makan Bergizi Gratis (MBG) memuat opini yang beragam. Membaca semuanya secara manual lambat dan rentan bias. Notebook ini membangun pipeline end-to-end untuk mengklasifikasikan sentimen komentar ke tiga kelas: **Negatif**, **Netral**, dan **Positif**.

**Rumusan masalah.**
1. Seberapa baik IndoBERT-lite (`indobenchmark/indobert-lite-base-p1`) yang di-fine-tune mengklasifikasikan sentimen komentar MBG, diukur dengan Macro F1 pada data uji, dibandingkan baseline TF-IDF + Logistic Regression?
2. Strategi penanganan ketidakseimbangan kelas mana yang paling membantu kelas minoritas (Netral), dan kesalahan apa yang masih tersisa?

**Alur.** EDA → preprocessing minimal → split stratified 70/15/15 → baseline → eksperimen imbalance (dipilih berdasarkan **validation**) → evaluasi sekali pada **data uji** → analisis kesalahan → unggah ke Hugging Face Hub.

**Prinsip yang dijaga sepanjang notebook.**
- Data uji tidak dipakai untuk memilih model atau hyperparameter apa pun.
- Semua angka di notebook berasal dari eksekusi sel, tidak ada yang ditulis manual.
- Seed tetap (`SEED = 42`), dan konfigurasi setiap eksperimen disimpan.

> **Cara menjalankan:** Google Colab → Runtime → Change runtime type → **T4 GPU** → Run all. Simpan token Hugging Face (write) di **Colab Secrets** dengan nama `HF_TOKEN`. Jangan pernah menempelkan token di sel kode.
""")

# =============================================================================
md("## 2. Import Libraries")
code(r"""
# Colab sudah menyediakan torch, transformers, pandas, sklearn, matplotlib, seaborn.
# kagglehub dipakai untuk mengunduh dataset asli; huggingface_hub untuk unggah model.
!pip -q install kagglehub huggingface_hub
""")
code(r"""
import os, json, random, time, copy, hashlib, platform, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import transformers
from transformers import (AutoTokenizer, BertTokenizerFast, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
def set_all_seeds(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_all_seeds()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = Path("outputs"); ASSETS = OUTPUT_DIR / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

ENV = {"python": platform.python_version(), "torch": torch.__version__,
       "transformers": transformers.__version__, "sklearn": sklearn.__version__,
       "pandas": pd.__version__, "device": str(DEVICE),
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
print(json.dumps(ENV, indent=2))
# Versi torch & transformers di atas dipakai untuk mem-pin requirements.txt aplikasi.
""")
md(r"""
Modul `mbg_core.py` berisi label mapping, fungsi normalisasi teks, pembersihan dataset, dan split. Berkas yang **sama persis** dipakai oleh aplikasi Streamlit, sehingga preprocessing saat pelatihan dan saat inferensi tidak mungkin berbeda (*training–serving skew*).
""")
code("%%writefile mbg_core.py\n" + CORE_SRC)
code(r"""
import importlib, mbg_core as core
importlib.reload(core)
print("Label mapping:", core.LABEL2ID)
""")

# =============================================================================
md(r"""
## 3. Dataset Acquisition

| Atribut | Nilai |
|---|---|
| Nama | Indonesian YouTube Comments: MBG Program |
| Penyusun | dzikriraihan |
| Tautan | https://www.kaggle.com/datasets/dzikriraihan/indonesian-youtube-comments-mbg-program |
| Berkas | `comment_sentiment.csv` |
| Lisensi | **Belum terverifikasi**: halaman Kaggle yang dapat diakses tidak menampilkan lisensi. Periksa tab *Data → License* saat login dan isi di README. |
| Tanggal akses | Dicatat otomatis oleh sel di bawah |

Sel berikut mengunduh dataset dari Kaggle dengan `kagglehub`. Jika gagal (misalnya perlu login), unggah `comment_sentiment.csv` secara manual ke Colab. Hash SHA-256 dicetak agar versi berkas dapat diverifikasi; versi yang dipakai saat pengembangan memiliki hash `a0283b93e120dd5c411bd37117c38879da21cdb39c6c7ec4c9fafd11d7956fba`.
""")
code(r"""
from datetime import datetime, timezone
DATA_FILE = Path("comment_sentiment.csv")
if not DATA_FILE.exists():
    try:
        import kagglehub
        ds_dir = Path(kagglehub.dataset_download("dzikriraihan/indonesian-youtube-comments-mbg-program"))
        DATA_FILE = next(ds_dir.rglob("comment_sentiment.csv"))
    except Exception as e:
        print("Unduh otomatis gagal:", type(e).__name__, e)
        from google.colab import files
        print("Silakan unggah comment_sentiment.csv")
        files.upload()
        DATA_FILE = Path("comment_sentiment.csv")

ACCESS_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")
sha = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
print("Berkas       :", DATA_FILE)
print("SHA-256      :", sha)
print("Sama dengan versi pengembangan:", sha == "a0283b93e120dd5c411bd37117c38879da21cdb39c6c7ec4c9fafd11d7956fba")
print("Tanggal akses:", ACCESS_DATE)
""")

# =============================================================================
md("## 4. Dataset Inspection")
code(r"""
raw = pd.read_csv(DATA_FILE, encoding="utf-8")
print("Ukuran:", raw.shape)
print("\nTipe data:"); print(raw.dtypes)
print("\nMissing values:"); print(raw.isna().sum())
print("\nNilai unik label mentah:", raw["Sentiment"].value_counts().to_dict())
print("Comment ID ganda          :", raw["Comment ID"].duplicated().sum())
print("Teks 'Cleaned Comment' ganda:", raw["Cleaned Comment"].duplicated().sum())
print("Jumlah video sumber       :", raw["Comment Link"].str.extract(r"v=([^&]+)")[0].nunique())
print("Jumlah komentator unik    :", raw["Commenter ID"].nunique())
print("Baris berisi entitas HTML :", raw["Cleaned Comment"].str.contains(r"&\w+;|&#\d+;").sum())
# Tampilkan contoh TANPA kolom identitas (nama/ID komentator) demi anonimitas.
raw.drop(columns=core.PII_COLS).head(5)
""")
md(rf"""
**Temuan inspeksi.**
- Dataset memiliki **{R['raw_shape'][0]:,} baris × {R['raw_shape'][1]} kolom**, tanpa missing value.
- Label mentah berbahasa Inggris huruf kecil (`negative`, `neutral`, `positive`). Label ini dipetakan ke istilah tugas (Negatif, Netral, Positif) **tanpa mengganti nama kolom asli**.
- Ada **{R['dup_cleaned_comment_raw']}** teks duplikat (termasuk **{R['dup_comment_id']}** Comment ID ganda) dan **{R['html_entity_rows']}** baris yang masih mengandung entitas HTML seperti `&quot;`.
- Seluruh komentar berasal dari **{R['unique_videos']} video** dengan **{R['unique_commenters']:,}** komentator. Artinya, sampel ini merepresentasikan audiens satu kanal, bukan masyarakat Indonesia secara umum.
- Kolom `Commenter Name` dan `Commenter ID` adalah data pribadi. Kolom tersebut tidak ditampilkan di output publik dan tidak dipakai sebagai fitur.
""")
code(r"""
print("Rata-rata Confidence Score per label:")
print(raw.groupby("Sentiment")["Confidence Score"].describe().round(3))
print("\nBaris dengan Confidence Score < 0.6:", (raw["Confidence Score"] < 0.6).sum())
""")
md(rf"""
**Catatan penting tentang kualitas label.** Keberadaan kolom `Confidence Score` mengindikasikan bahwa label `Sentiment` **dihasilkan oleh model otomatis**, bukan anotasi manusia. Halaman Kaggle tidak menjelaskan proses pelabelan. Rata-rata confidence kelas neutral hanya {R['confidence_mean_by_label']['neutral']}, dan {R['confidence_lt_0_6']} baris memiliki confidence < 0,6.

Konsekuensinya: model yang dilatih di sini belajar meniru pelabel tersebut, termasuk kesalahannya. Skor evaluasi harus dibaca sebagai **kesesuaian dengan label dataset (silver label)**, bukan akurasi terhadap penilaian manusia. Bagian 17 memeriksa dampaknya.
""")

# =============================================================================
md("## 5. Exploratory Data Analysis")
code(r"""
df, clean_log = core.prepare_dataset(raw)
df["n_words"] = df["text"].str.split().str.len()
print("Log pembersihan:", clean_log)

COLORS = {"Negatif": "#B3261E", "Netral": "#8A8F98", "Positif": "#1D6FA3"}
counts = df["label"].value_counts().reindex(core.LABELS)
pct = (counts / counts.sum() * 100).round(2)
print(pd.DataFrame({"jumlah": counts, "persen": pct}))
print("Rasio kelas terbesar : terkecil =", round(counts.max() / counts.min(), 2))

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(counts.index, counts.values, color=[COLORS[l] for l in counts.index], width=0.6)
for b, l in zip(bars, counts.index):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 40, f"{int(b.get_height()):,}\n({pct[l]:.1f}%)",
            ha="center", va="bottom")
ax.set_ylim(0, counts.max() * 1.25); ax.set_ylabel("Jumlah komentar")
ax.set_title(f"Distribusi sentimen setelah pembersihan (n = {len(df):,})", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(ASSETS / "sentiment_distribution.png", dpi=160); plt.show()
""")
md(rf"""
**Interpretasi: distribusi kelas.** Setelah pembersihan tersisa {R['cleaning_log']['rows_clean']:,} komentar: Negatif {R['clean_label_counts']['Negatif']:,} ({R['clean_label_pct']['Negatif']}%), Positif {R['clean_label_counts']['Positif']:,} ({R['clean_label_pct']['Positif']}%), dan Netral hanya {R['clean_label_counts']['Netral']} ({R['clean_label_pct']['Netral']}%), dengan rasio terbesar:terkecil **{R['imbalance_ratio_max_min']}:1**.

Model yang selalu menebak "Negatif" sudah mencapai accuracy sekitar 69% tetapi Macro F1 hanya sekitar 0,27. Inilah alasan Accuracy menyesatkan dan Macro F1 dijadikan metrik utama. Kelas Netral menjadi titik rawan karena di data uji hanya tersisa puluhan sampel, sehingga F1-nya akan berfluktuasi besar.
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
bins = np.logspace(0, np.log10(df["n_words"].max() + 1), 45)
axes[0].hist(df["n_words"], bins=bins, color="#B3261E", alpha=.85, edgecolor="white")
axes[0].set_xscale("log")
for p, ls in [(0.5, "--"), (0.95, ":")]:
    v = df["n_words"].quantile(p); axes[0].axvline(v, color="#333", ls=ls)
    axes[0].text(v * 1.05, axes[0].get_ylim()[1] * .9, f"p{int(p*100)}={v:.0f}", fontsize=9)
axes[0].set(title="Distribusi panjang komentar (log)", xlabel="Jumlah kata", ylabel="Jumlah komentar")
sns.boxplot(data=df, x="label", y="n_words", order=core.LABELS, palette=COLORS, ax=axes[1],
            fliersize=2, hue="label", legend=False)
axes[1].set_yscale("log"); axes[1].set(title="Panjang komentar per sentimen (log)", xlabel="", ylabel="Jumlah kata")
for a in axes: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ASSETS / "comment_length.png", dpi=160); plt.show()

print(df["n_words"].describe(percentiles=[.5, .9, .95, .99]).round(1))
print("\nMedian kata per kelas:", df.groupby("label")["n_words"].median().to_dict())
print("Komentar <= 2 kata:", (df.n_words <= 2).sum(), "| > 128 kata:", (df.n_words > 128).sum())
print("\nKomentar terpendek:"); print(df.nsmallest(5, "n_words")[["text", "label"]].to_string())
print("\nKomentar terpanjang (200 karakter pertama):")
for _, r in df.nlargest(3, "n_words").iterrows():
    print(f"[{r.label}, {r.n_words} kata] {r.text[:200]}...")
""")
md(rf"""
**Interpretasi: panjang komentar.** Median panjang komentar adalah {R['words_quantiles']['0.5']:.0f} kata, p95 {R['words_quantiles']['0.95']:.0f} kata, p99 sekitar {R['words_quantiles']['0.99']:.0f} kata, dan komentar terpanjang mencapai {R['words_max']:,} kata. Distribusinya sangat condong ke kanan, sehingga panjang maksimal token cukup ditentukan oleh persentil, bukan oleh nilai maksimum (lihat Bagian 7).

Temuan yang perlu diwaspadai: median kelas **Netral hanya {R['words_median_by_label']['Netral']:.0f} kata**, dibandingkan Negatif {R['words_median_by_label']['Negatif']:.0f} dan Positif {R['words_median_by_label']['Positif']:.0f}. Model bisa belajar jalan pintas "komentar pendek = netral". Hal ini diperiksa di analisis kesalahan. Sebanyak {R['rows_le_2_words']} komentar hanya berisi ≤ 2 kata. Komentar sependek ini minim konteks, dan aplikasi memberi peringatan untuk kasus seperti ini.
""")
code(r"""
pd.set_option("display.max_colwidth", 160)
examples = (df[df.n_words.between(5, 30)].groupby("label").sample(3, random_state=SEED)
            [["label", "text", "Confidence Score"]])
examples
""")
md(r"""
**Interpretasi: contoh komentar.** Contoh-contoh ini menunjukkan karakter data: bahasa informal, singkatan (`yg`, `tdk`, `utk`), campuran kritik dan saran dalam satu komentar, serta beberapa label yang dapat diperdebatkan. Misalnya, komentar yang berisi usulan perbaikan program tanpa sikap jelas kadang diberi label Negatif atau Positif. Ini sejalan dengan temuan bahwa label berasal dari model otomatis.
""")

# =============================================================================
md(r"""
## 6. Data Cleaning

Langkah-langkah di bawah dijalankan oleh `core.prepare_dataset` (Bagian 5) sesuai PDF Bagian 3.1:

| Langkah | Alasan |
|---|---|
| Validasi label (hanya `negative/neutral/positive`) | Mencegah kelas tak dikenal masuk ke pelatihan |
| Normalisasi teks (Bagian 7) **sebelum** dedup | Dua komentar yang hanya berbeda spasi atau entitas HTML adalah duplikat yang sama |
| Hapus baris kosong | Ketentuan PDF; baris kosong tidak membawa informasi |
| Hapus duplikat teks (simpan kemunculan pertama) | Ketentuan PDF; duplikat di train dan test akan menyebabkan kebocoran |
| Tidak ada yang dihapus berdasarkan isi atau label | Menjaga distribusi asli; label yang meragukan ditangani lewat eksperimen (Bagian 10), bukan dibuang diam-diam |
""")
code(r"""
print(json.dumps(clean_log, indent=2))
assert df["label"].isin(core.LABELS).all()
assert not df["text"].duplicated().any()
assert (df["text"].str.len() > 0).all()
print("Validasi pembersihan: OK")
""")

# =============================================================================
md(r"""
## 7. Preprocessing

### 7.1 Normalisasi teks yang ramah BERT
IndoBERT dilatih pada teks alami, sehingga preprocessing yang agresif justru merusak representasinya. Fungsi `core.normalize_text` hanya melakukan:

| Dilakukan | Alasan |
|---|---|
| Decode entitas HTML dan hapus tag sisa | Ditemukan di ratusan baris; `&quot;` bukan bagian bahasa |
| Normalisasi Unicode NFKC | Menyamakan huruf "fancy" atau lebar penuh dengan huruf biasa |
| Hapus URL, ganti mention dengan `@user` | Tidak bermakna sentimen; mention adalah data pribadi |
| Emoji yang sering muncul → nama deskriptif ("jempol ke atas") | Emoji membawa sinyal, tetapi vocab IndoBERT berbasis teks berisiko mengubahnya menjadi `[UNK]` (diverifikasi di 7.2). Dipetakan ke **nama**, bukan kata sentimen, agar tidak menyuntikkan label buatan sendiri |
| Huruf berulang ≥ 4 dipangkas jadi 3 | Penekanan tetap ada ("mantappp"), tetapi tidak memecah token secara berlebihan |

| **Tidak** dilakukan | Alasan |
|---|---|
| Lowercase manual | Tokenizer uncased sudah melakukannya |
| Stemming | Menghilangkan nuansa ("dibohongi" vs "bohong") dan tidak dibutuhkan model subword |
| Hapus stopword | Daftar stopword umum memuat kata negasi (*tidak, bukan, belum, jangan*) yang membalik sentimen |
| Hapus tanda baca | Tanda "?!" membawa sikap; BERT memprosesnya sebagai token |
| Normalisasi slang ke kata baku | Kamus slang yang tidak lengkap berisiko mengubah makna; subword tokenizer menangani variasi ejaan sebagian. Dampaknya dilihat di analisis kesalahan |
""")
code(r"""
for s in ["Program MBG tidak bagus &quot;sama sekali&quot;<br>stop!!!",
          "mantappppp 👍👍 lanjutkan @budi123 https://contoh.com",
          "Gak setuju, MBG bukan solusi 😂😂"]:
    print(f"ASLI : {s}\nNORM : {core.normalize_text(s)}\n")
neg = ["tidak", "bukan", "belum", "jangan", "gak", "nggak"]
print("Kemunculan kata negasi setelah normalisasi:",
      {w: int(df.text.str.lower().str.contains(rf"\b{w}\b").sum()) for w in neg})
""")
md(r"""
### 7.2 Tokenizer dan verifikasi kompatibilitas
Kartu model `indobert-lite-base-p1` mencontohkan `BertTokenizer` (WordPiece, uncased). Sel berikut memuat tokenizer dengan `AutoTokenizer` sesuai ketentuan, lalu **memverifikasi** hasilnya: tokenizer harus melakukan lowercase dan tidak boleh menghasilkan banyak `[UNK]` pada teks Indonesia biasa. Jika verifikasi gagal, sel otomatis beralih ke `BertTokenizerFast`, dan alasannya dicetak.
""")
code(r"""
MODEL_NAME = "indobenchmark/indobert-lite-base-p1"

def verify_tokenizer(tok):
    probe = "Program MAKAN BERGIZI gratis tidak tepat sasaran"
    ids = tok(probe)["input_ids"]
    toks = tok.convert_ids_to_tokens(ids)
    unk_ratio = sum(t == tok.unk_token for t in toks) / len(toks)
    lowercases = tok.tokenize("MAKAN") == tok.tokenize("makan")
    return unk_ratio, lowercases, toks

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
unk, lower, toks = verify_tokenizer(tokenizer)
print(type(tokenizer).__name__, "| unk ratio:", round(unk, 3), "| lowercase:", lower, "\n", toks)
if unk > 0.1 or not lower:
    print("AutoTokenizer tidak sesuai, beralih ke BertTokenizerFast (sesuai kartu model).")
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME, do_lower_case=True)
    unk, lower, toks = verify_tokenizer(tokenizer)
    print(type(tokenizer).__name__, "| unk ratio:", round(unk, 3), "| lowercase:", lower, "\n", toks)
assert unk <= 0.1 and lower, "Tokenizer gagal verifikasi"

# Apakah emoji mentah memang menjadi [UNK]? (alasan pemetaan emoji di 7.1)
for e in ["😂", "❤", "👍"]:
    print(e, "->", tokenizer.tokenize(e), "| setelah normalisasi ->", tokenizer.tokenize(core.normalize_text(e)))
""")
md(r"""
### 7.3 Menentukan panjang maksimal token dari data
Panjang dipilih sebagai kandidat terkecil yang menampung **≥ 95%** komentar **tanpa** pemotongan. Komentar yang lebih panjang dipotong (truncation). Karena sinyal sentimen biasanya muncul di awal komentar, kehilangan informasi pada 5% sisanya relatif kecil, sedangkan biaya komputasi attention tumbuh kuadratik terhadap panjang.
""")
code(r"""
tok_lens = df["text"].map(lambda t: len(tokenizer(t, add_special_tokens=True)["input_ids"]))
df["n_tokens"] = tok_lens
print(tok_lens.describe(percentiles=[.5, .9, .95, .99]).round(1))
CANDIDATES = [64, 96, 128, 160, 192, 256, 384, 512]
coverage = {L: round(float((tok_lens <= L).mean() * 100), 2) for L in CANDIDATES}
print("Cakupan (% komentar tanpa terpotong):", coverage)
MAX_LEN = next(L for L in CANDIDATES if coverage[L] >= 95)
print(f"\nMAX_LEN dipilih = {MAX_LEN} (cakupan {coverage[MAX_LEN]}%)")
print("Rasio token/kata rata-rata:", round((df.n_tokens / df.n_words).mean(), 2))

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(tok_lens.clip(upper=512), bins=60, color="#B3261E", alpha=.85, edgecolor="white")
ax.axvline(MAX_LEN, color="#333", ls="--"); ax.text(MAX_LEN + 5, ax.get_ylim()[1]*.9, f"MAX_LEN={MAX_LEN}")
ax.set(title="Distribusi panjang token IndoBERT (dipotong di 512 untuk tampilan)",
       xlabel="Jumlah token", ylabel="Jumlah komentar"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(ASSETS / "token_length.png", dpi=160); plt.show()
""")

# =============================================================================
md(r"""
## 8. Data Splitting

Split **stratified 70/15/15** dengan `SEED = 42`, dilakukan **setelah** dedup sehingga teks yang sama tidak mungkin muncul di dua split. Peran setiap split:
- **Train**: memperbarui bobot model.
- **Validation**: early stopping dan pemilihan eksperimen terbaik.
- **Test**: disentuh **satu kali** di Bagian 15.

Pemeriksaan tambahan: berapa komentator yang muncul di train sekaligus test. Gaya menulis komentator yang sama dapat menyebabkan kebocoran halus. Split tetap stratified biasa sesuai PDF, dan angkanya dilaporkan secara transparan.
""")
code(r"""
train_df, val_df, test_df = core.stratified_split(df, seed=SEED)
split_tbl = pd.DataFrame({n: s["label"].value_counts().reindex(core.LABELS)
                          for n, s in [("train", train_df), ("val", val_df), ("test", test_df)]})
split_tbl["total"] = split_tbl.sum(axis=1)
print(split_tbl)
print("\nProporsi (%):"); print((split_tbl.div(split_tbl.sum(axis=0), axis=1) * 100).round(2))

overlap = {"train∩val": len(set(train_df.text) & set(val_df.text)),
           "train∩test": len(set(train_df.text) & set(test_df.text)),
           "val∩test": len(set(val_df.text) & set(test_df.text))}
print("\nTeks yang tumpang tindih antar split:", overlap)
assert sum(overlap.values()) == 0, "Kebocoran teks terdeteksi!"
shared = test_df["Commenter ID"].isin(set(train_df["Commenter ID"])).sum()
print(f"Baris test yang komentatornya juga ada di train: {shared} dari {len(test_df)} "
      f"({shared/len(test_df)*100:.1f}%)")
""")
md(rf"""
**Hasil split:** train {R['split_sizes']['train']:,} / validation {R['split_sizes']['val']} / test {R['split_sizes']['test']} komentar. Proporsi ketiga kelas sama di setiap split, dan tidak ada teks yang tumpang tindih. Kelas Netral hanya memiliki **{R['split_counts']['test']['Netral']} sampel di data uji**, sehingga satu-dua prediksi Netral yang salah sudah menggeser F1 Netral beberapa poin. Sebanyak {R['test_rows_with_commenter_in_train']} baris test ditulis oleh komentator yang juga muncul di train. Ini dicatat sebagai keterbatasan.
""")

# =============================================================================
md(r"""
## 9. Baseline Modeling

Baseline memberi patokan objektif: berapa yang bisa dicapai tanpa Transformer.
- **Majority class**: selalu menebak kelas terbanyak (batas bawah).
- **TF-IDF + Logistic Regression**: fitur kata (1–2 gram) dan karakter (2–5 gram, tahan terhadap typo/slang), `sublinear_tf`. Dua versi: tanpa bobot dan `class_weight="balanced"`. Versi terbaik dipilih berdasarkan **Macro F1 validation**.
""")
code(r"""
def metrics(y_true, y_pred):
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
            "per_class_f1": dict(zip(core.LABELS, np.round(f1_score(y_true, y_pred, average=None, labels=[0,1,2]), 4).tolist()))}

def make_baseline(class_weight):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True))])
    return Pipeline([("tfidf", feats), ("clf", LogisticRegression(max_iter=3000, C=1.0,
                     class_weight=class_weight, random_state=SEED))])

baselines = {}
for name, cw in [("TF-IDF+LR (tanpa bobot)", None), ("TF-IDF+LR (balanced)", "balanced")]:
    pipe = make_baseline(cw).fit(train_df.text, train_df.label_id)
    baselines[name] = {"pipe": pipe, "val": metrics(val_df.label_id, pipe.predict(val_df.text))}
maj = int(train_df.label_id.mode()[0])
baselines["Majority class"] = {"pipe": None, "val": metrics(val_df.label_id, np.full(len(val_df), maj))}

pd.DataFrame({k: {"val_accuracy": v["val"]["accuracy"], "val_macro_f1": v["val"]["macro_f1"],
                  **{f"val_f1_{c}": f for c, f in v["val"]["per_class_f1"].items()}}
              for k, v in baselines.items()}).T
""")
code(r"""
BEST_BASELINE = max([k for k in baselines if baselines[k]["pipe"] is not None],
                    key=lambda k: baselines[k]["val"]["macro_f1"])
print("Baseline terpilih (berdasarkan validation):", BEST_BASELINE)
# Hasil test baseline baru dihitung dan dibandingkan di Bagian 14–15.
""")
md(rf"""
**Interpretasi: baseline (validation).** Tanpa pembobotan, TF-IDF + LR hampir tidak pernah memprediksi Netral (F1 Netral validation {bl['tfidf_lr_no_weight']['val']['per_class_f1']['Netral']}), sehingga Macro F1 hanya {bl['tfidf_lr_no_weight']['val']['macro_f1']} meskipun accuracy-nya {bl['tfidf_lr_no_weight']['val']['accuracy']}. Dengan `class_weight="balanced"`, F1 Netral naik ke {bl['tfidf_lr_balanced']['val']['per_class_f1']['Netral']} dan Macro F1 naik ke {bl['tfidf_lr_balanced']['val']['macro_f1']}, sementara accuracy hampir tidak berubah. Ini bukti pertama bahwa penanganan imbalance memang berpengaruh pada data ini, dan bahwa Accuracy saja tidak cukup untuk menilai model.
""")

# =============================================================================
md(r"""
## 10. Imbalanced Class Handling

Eksperimen terkontrol: semua hyperparameter lain identik, **hanya strategi imbalance yang berubah**, dan pemilihan berdasarkan **Macro F1 validation**.

| ID | Strategi | Alasan |
|---|---|---|
| E0 | Tanpa penanganan | Kontrol |
| E1 | Weighted CE, bobot `balanced` (n / (k·n_c)) | Standar; bobot Netral sangat besar (~4) |
| E2 | Weighted CE, bobot akar dari `balanced` | Bobot penuh bisa membuat model terlalu sering menebak Netral; akar meredamnya |
| E3 | Random oversampling kelas minoritas hingga setara mayoritas (**hanya train**) | Alternatif resampling yang disebut PDF. Risikonya overfitting, karena sampel Netral diulang ~8× |

Dua eksperimen lanjutan dijalankan **di atas konfigurasi terbaik E0–E3**, satu per satu (bukan kombinasi buta):
- **E4: learning rate 5e-5.** Model keluarga ALBERT sering membutuhkan learning rate lebih besar daripada BERT-base.
- **E5: buang baris train dengan `Confidence Score` < 0,6.** Menguji apakah mengurangi silver label yang meragukan membantu. Validation dan test **tidak** difilter agar perbandingannya tetap adil.
""")
code(r"""
def class_weights_for(labels, scheme):
    if scheme == "none":
        return None
    w = compute_class_weight("balanced", classes=np.arange(len(core.LABELS)), y=labels)
    if scheme == "sqrt":
        w = np.sqrt(w)
    return torch.tensor(w, dtype=torch.float)

def oversample(frame, seed=SEED):
    target = frame["label_id"].value_counts().max()
    parts = [g.sample(target, replace=len(g) < target, random_state=seed)
             for _, g in frame.groupby("label_id")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)

for s in ["balanced", "sqrt"]:
    print(s, dict(zip(core.LABELS, class_weights_for(train_df.label_id.values, s).numpy().round(3))))
print("Distribusi setelah oversampling (train saja):",
      oversample(train_df)["label"].value_counts().to_dict())
""")

# =============================================================================
md(r"""
## 11. IndoBERT Initialization

`indobenchmark/indobert-lite-base-p1` adalah IndoBERT varian **lite** berarsitektur ALBERT (±11,7 juta parameter, uncased, dilatih pada korpus Indo4B, lisensi MIT). ALBERT berhemat parameter lewat dua cara:
1. **Factorized embedding**: vocab diproyeksikan ke dimensi kecil sebelum ke hidden size.
2. **Cross-layer parameter sharing**: semua layer Transformer berbagi bobot.

`AutoModelForSequenceClassification` menambahkan **classification head** baru (dropout → linear hidden → 3 kelas) di atas representasi token `[CLS]`. Head ini diinisialisasi acak dan dilatih bersama seluruh encoder (*full fine-tuning*).

**Alasan pemilihan:** model ini disarankan PDF, berbahasa Indonesia, dan berukuran ±10× lebih kecil daripada IndoBERT-base, sehingga cepat di-fine-tune dan ringan dimuat di Streamlit Community Cloud yang memorinya terbatas. **Konsekuensinya:** kapasitasnya lebih rendah, dan korpus pretraining-nya bukan media sosial.
""")
code(r"""
def build_model():
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(core.LABELS),
        id2label={i: l for i, l in core.ID2LABEL.items()},
        label2id={l: i for l, i in core.LABEL2ID.items()})

_m = build_model()
print(type(_m).__name__)
print("Total parameter:", f"{sum(p.numel() for p in _m.parameters()):,}")
print(_m.classifier if hasattr(_m, "classifier") else _m)
print("id2label:", _m.config.id2label)
del _m
""")

# =============================================================================
md(r"""
## 12. Fine-Tuning

Training loop PyTorch ditulis eksplisit (tanpa `Trainer`) agar setiap komponen terlihat dan tidak bergantung pada perubahan API `TrainingArguments` antarversi:

- **Tokenisasi** dengan truncation `MAX_LEN` + **dynamic padding** per batch (`DataCollatorWithPadding`), sehingga `attention_mask` menandai token asli dan padding.
- **Optimizer AdamW**, weight decay 0,01 (tidak diterapkan pada bias dan LayerNorm).
- **Scheduler linear** dengan warmup 10% langkah.
- **Mixed precision (fp16)** di GPU dan **gradient clipping** norm 1,0.
- **Loss**: CrossEntropy dengan bobot kelas (jika eksperimen memakainya). Loss validation selalu **tanpa bobot** agar bisa dibandingkan antar-eksperimen.
- **Early stopping** dengan patience 2 pada Macro F1 validation. **Checkpoint terbaik** disimpan berdasarkan Macro F1 validation.
- **Log** per epoch: train loss, val loss, val accuracy, val Macro F1, learning rate, dan durasi.
""")
code(r"""
BASE_CFG = dict(model_name=MODEL_NAME, max_len=MAX_LEN, lr=2e-5, epochs=5, batch_size=32,
                weight_decay=0.01, warmup_ratio=0.1, grad_clip=1.0, patience=2, seed=SEED,
                imbalance="none", oversample=False, min_confidence=None)

class CommentDataset(Dataset):
    def __init__(self, texts, labels):
        self.enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN)
        self.labels = list(labels)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i]); return item

collator = DataCollatorWithPadding(tokenizer)
val_ds = CommentDataset(val_df.text, val_df.label_id)

@torch.no_grad()
def predict_logits(model, dataset, batch_size=64):
    model.eval(); out, labels = [], []
    for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collator):
        labels.append(batch.pop("labels").numpy())
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            out.append(model(**batch).logits.float().cpu().numpy())
    return np.concatenate(out), np.concatenate(labels)

def run_experiment(name, **overrides):
    cfg = {**BASE_CFG, **overrides, "name": name}
    set_all_seeds(cfg["seed"])
    tr = train_df.copy()
    if cfg["min_confidence"] is not None:
        tr = tr[tr["Confidence Score"] >= cfg["min_confidence"]]
    if cfg["oversample"]:
        tr = oversample(tr)
    weights = class_weights_for(tr.label_id.values, cfg["imbalance"])
    cfg["train_size"] = len(tr)
    cfg["class_weights"] = None if weights is None else weights.numpy().round(4).tolist()

    g = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(CommentDataset(tr.text, tr.label_id), batch_size=cfg["batch_size"],
                              shuffle=True, collate_fn=collator, generator=g)
    model = build_model().to(DEVICE)
    no_decay = ["bias", "LayerNorm.weight"]
    params = [{"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
               "weight_decay": cfg["weight_decay"]},
              {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"])
    total_steps = len(train_loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_ratio"] * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(weight=None if weights is None else weights.to(DEVICE))
    eval_loss_fn = nn.CrossEntropyLoss()

    history, best_f1, best_state, bad_epochs = [], -1.0, None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); running = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(DEVICE)
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer); scaler.update(); scheduler.step()
            running += loss.item()
        logits, y = predict_logits(model, val_ds)
        pred = logits.argmax(1)
        row = {"epoch": epoch, "train_loss": running / len(train_loader),
               "val_loss": eval_loss_fn(torch.tensor(logits), torch.tensor(y)).item(),
               "val_accuracy": accuracy_score(y, pred), "val_macro_f1": f1_score(y, pred, average="macro"),
               **{f"val_f1_{l}": f for l, f in zip(core.LABELS, f1_score(y, pred, average=None, labels=[0,1,2]))},
               "lr": scheduler.get_last_lr()[0], "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"[{name}] epoch {epoch} | train_loss {row['train_loss']:.4f} | val_loss {row['val_loss']:.4f} "
              f"| val_acc {row['val_accuracy']:.4f} | val_macroF1 {row['val_macro_f1']:.4f} | {row['seconds']}s")
        if row["val_macro_f1"] > best_f1:
            best_f1, bad_epochs = row["val_macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            cfg["best_epoch"] = epoch
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"[{name}] early stopping pada epoch {epoch}"); break
    cfg["best_val_macro_f1"] = round(best_f1, 4)
    del model; torch.cuda.empty_cache()
    return {"config": cfg, "history": pd.DataFrame(history), "best_state": best_state}

results = {}
""")
code(r"""
results["E0"] = run_experiment("E0", imbalance="none")
results["E1"] = run_experiment("E1", imbalance="balanced")
results["E2"] = run_experiment("E2", imbalance="sqrt")
results["E3"] = run_experiment("E3", oversample=True)
""")
code(r"""
best_imb = max(["E0", "E1", "E2", "E3"], key=lambda k: results[k]["config"]["best_val_macro_f1"])
imb_cfg = {k: results[best_imb]["config"][k] for k in ["imbalance", "oversample"]}
print("Strategi imbalance terbaik (validation):", best_imb, imb_cfg)

results["E4"] = run_experiment("E4", lr=5e-5, **imb_cfg)
results["E5"] = run_experiment("E5", min_confidence=0.6, **imb_cfg)
""")

# =============================================================================
md("## 13. Validation")
code(r"""
rows = []
for k, r in results.items():
    h = r["history"].loc[r["history"].val_macro_f1.idxmax()]
    c = r["config"]
    rows.append({"eksperimen": k, "imbalance": c["imbalance"], "oversample": c["oversample"],
                 "lr": c["lr"], "min_conf": c["min_confidence"], "train_size": c["train_size"],
                 "best_epoch": c["best_epoch"], "val_accuracy": round(h.val_accuracy, 4),
                 "val_macro_f1": round(h.val_macro_f1, 4),
                 **{f"val_f1_{l}": round(h[f"val_f1_{l}"], 4) for l in core.LABELS}})
exp_table = pd.DataFrame(rows).set_index("eksperimen")
exp_table.to_csv(ASSETS / "experiment_comparison.csv")
BEST = exp_table["val_macro_f1"].idxmax()
print("Model terpilih berdasarkan Macro F1 VALIDATION:", BEST)
exp_table
""")
code(r"""
best_hist = results[BEST]["history"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(best_hist.epoch, best_hist.train_loss, marker="o", lw=2, color="#B3261E", label="train loss")
axes[0].plot(best_hist.epoch, best_hist.val_loss, marker="o", lw=2, color="#1D6FA3", label="validation loss")
axes[0].set(title=f"Loss per epoch ({BEST})", xlabel="Epoch", ylabel="Loss"); axes[0].legend()
for k, r in results.items():
    axes[1].plot(r["history"].epoch, r["history"].val_macro_f1, marker="o", lw=2 if k == BEST else 1,
                 alpha=1 if k == BEST else .5, label=k)
axes[1].set(title="Macro F1 validation per eksperimen", xlabel="Epoch", ylabel="Macro F1"); axes[1].legend(ncol=3)
for a in axes: a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(ASSETS / "training_history.png", dpi=160); plt.show()
best_hist
""")
md(r"""
Cara membaca kurva: jika **train loss terus turun sementara validation loss naik**, model mulai overfitting. Early stopping dan pemilihan checkpoint berdasarkan Macro F1 validation membatasi efek ini. Pada loss tanpa bobot, validation loss bisa naik meskipun Macro F1 membaik, karena model yang diberi bobot kelas sengaja lebih sering menebak kelas minoritas sehingga probabilitasnya kurang terkalibrasi.
""")

# =============================================================================
md(r"""
## 14. Model Comparison
Tabel ini masih memakai **validation**. Seluruh keputusan pemilihan model sudah selesai sebelum data uji disentuh.
""")
code(r"""
comp = pd.concat([
    pd.DataFrame({k: {"val_accuracy": v["val"]["accuracy"], "val_macro_f1": v["val"]["macro_f1"]}
                  for k, v in baselines.items()}).T,
    exp_table[["val_accuracy", "val_macro_f1"]].rename(index=lambda k: f"IndoBERT-lite {k}")])
comp.sort_values("val_macro_f1", ascending=False)
""")

# =============================================================================
md(r"""
## 15. Final Testing
Model terpilih (`BEST`) dan baseline terpilih (`BEST_BASELINE`) dievaluasi **satu kali** pada data uji.
""")
code(r"""
final_model = build_model()
final_model.load_state_dict(results[BEST]["best_state"])
final_model.to(DEVICE)
test_ds = CommentDataset(test_df.text, test_df.label_id)
test_logits, y_test = predict_logits(final_model, test_ds)
test_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()
y_pred = test_probs.argmax(1)

bert_test = metrics(y_test, y_pred)
bl_pred = baselines[BEST_BASELINE]["pipe"].predict(test_df.text)
bl_test = metrics(test_df.label_id, bl_pred)
maj_test = metrics(test_df.label_id, np.full(len(test_df), maj))

print("=== IndoBERT-lite", BEST, "— DATA UJI ===")
print(classification_report(y_test, y_pred, target_names=core.LABELS, digits=4))
final_table = pd.DataFrame({
    "Majority class": maj_test, BEST_BASELINE: bl_test, f"IndoBERT-lite ({BEST})": bert_test}).T
final_table = pd.concat([final_table[["accuracy", "macro_f1"]],
                         pd.DataFrame(final_table["per_class_f1"].tolist(), index=final_table.index)
                           .add_prefix("f1_")], axis=1)
final_table
""")

# =============================================================================
md("## 16. Confusion Matrix")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, (title, pred) in zip(axes, [(f"IndoBERT-lite ({BEST})", y_pred), (BEST_BASELINE, bl_pred)]):
    cm = confusion_matrix(test_df.label_id, pred, labels=[0, 1, 2])
    ConfusionMatrixDisplay(cm, display_labels=core.LABELS).plot(ax=ax, cmap="Reds", colorbar=False)
    ax.set_title(f"{title}\nData uji (n={len(test_df)})", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(ASSETS / "confusion_matrix_comparison.png", dpi=160); plt.show()

fig, ax = plt.subplots(figsize=(5, 4.4))
cm_bert = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
ConfusionMatrixDisplay(cm_bert, display_labels=core.LABELS).plot(ax=ax, cmap="Reds", colorbar=False)
ax.set_title(f"IndoBERT-lite — confusion matrix data uji\nMacro F1 {bert_test['macro_f1']:.3f} · "
             f"Accuracy {bert_test['accuracy']:.3f}", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(ASSETS / "confusion_matrix.png", dpi=160); plt.show()

cm_off = pd.DataFrame(cm_bert, index=core.LABELS, columns=core.LABELS)
pairs = [(core.LABELS[i], core.LABELS[j], int(cm_bert[i, j])) for i in range(3) for j in range(3) if i != j]
print("Pasangan yang paling sering tertukar (asli → prediksi):", sorted(pairs, key=lambda x: -x[2])[:3])
""")

# =============================================================================
md(r"""
## 17. Error Analysis

Analisis dilakukan dari dua sisi:
1. **Kuantitatif**: tingkat kesalahan per karakteristik komentar (pendek, mengandung negasi, terpotong, emoji, silver label ber-confidence rendah).
2. **Kualitatif**: membaca contoh prediksi benar dan salah untuk mencari pola sarkasme, slang, sentimen campuran, dan konteks.
""")
code(r"""
ana = test_df[["text", "label", "Confidence Score", "n_words", "n_tokens"]].copy()
ana["pred"] = [core.ID2LABEL[i] for i in y_pred]
ana["prob_pred"] = test_probs.max(1).round(3)
ana["salah"] = ana["label"] != ana["pred"]
neg_re = r"\b(tidak|tdk|bukan|belum|blm|jangan|jgn|gak|ga|nggak|enggak)\b"
flags = {
    "≤ 3 kata": ana.n_words <= 3,
    "mengandung negasi": ana.text.str.lower().str.contains(neg_re),
    f"terpotong (> {MAX_LEN} token)": ana.n_tokens > MAX_LEN,
    "mengandung emoji": ana.text.str.contains("|".join(core.EMOJI_MAP.values())),
    "silver label conf < 0.6": ana["Confidence Score"] < 0.6,
    "silver label conf ≥ 0.9": ana["Confidence Score"] >= 0.9,
}
err = pd.DataFrame({k: {"n": int(m.sum()), "error_rate_%": round(ana.loc[m, "salah"].mean() * 100, 1) if m.any() else None}
                    for k, m in flags.items()}).T
err.loc["SEMUA DATA UJI"] = [len(ana), round(ana.salah.mean() * 100, 1)]
err
""")
code(r"""
print("Distribusi prediksi untuk komentar ≤ 3 kata:", ana[ana.n_words <= 3]["pred"].value_counts().to_dict())
print("Distribusi label   untuk komentar ≤ 3 kata:", ana[ana.n_words <= 3]["label"].value_counts().to_dict())
print("\n=== CONTOH SALAH dengan keyakinan tinggi (paling informatif) ===")
display(ana[ana.salah].sort_values("prob_pred", ascending=False).head(12)[["text", "label", "pred", "prob_pred", "Confidence Score"]])
print("\n=== CONTOH SALAH per pasangan kelas ===")
for (a, b), g in ana[ana.salah].groupby(["label", "pred"]):
    print(f"\n--- asli {a} → prediksi {b} ({len(g)}) ---")
    for _, r in g.head(3).iterrows():
        print(f"  [p={r.prob_pred}, silver conf={r['Confidence Score']:.2f}] {r.text[:180]}")
print("\n=== CONTOH BENAR per kelas ===")
for l in core.LABELS:
    for _, r in ana[(~ana.salah) & (ana.label == l)].sort_values("prob_pred", ascending=False).head(2).iterrows():
        print(f"  [{l}, p={r.prob_pred}] {r.text[:180]}")
""")
md(r"""
**Kata yang berpengaruh (occlusion).** Untuk beberapa contoh, setiap kata dihapus satu per satu, lalu diukur seberapa besar peluang kelas yang diprediksi turun. Metode yang sama dipakai di aplikasi. Nilainya menggambarkan **perilaku model terhadap input tersebut**, bukan hubungan sebab-akibat dalam bahasa, dan dapat dipengaruhi interaksi antar-kata.
""")
code(r"""
def proba_fn(texts):
    enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        return torch.softmax(final_model(**enc).logits.float(), -1).cpu().numpy()

for t in ana[ana.salah].sort_values("prob_pred", ascending=False).text.head(2).tolist() + \
         ana[~ana.salah].sample(2, random_state=SEED).text.tolist():
    p = proba_fn([t])[0]
    print(f"\n{t[:160]}\n→ prediksi {core.ID2LABEL[int(p.argmax())]} ({p.max():.2f})")
    print(core.word_importance(t, proba_fn).round(3).to_string(index=False))
""")

# =============================================================================
md(r"""
## 18. Model Export
Disimpan: bobot model (safetensors), tokenizer, `config.json` (berisi `id2label`/`label2id`), `training_config.json` (termasuk `max_len` yang dibaca aplikasi), `eval_results.json` (dibaca halaman *Informasi Model* di aplikasi), tabel eksperimen, dan model card.
""")
code(r"""
EXPORT_DIR = OUTPUT_DIR / "mbg-indobert"
final_model.save_pretrained(EXPORT_DIR)  # default: safetensors
tokenizer.save_pretrained(EXPORT_DIR)

train_cfg = {k: v for k, v in results[BEST]["config"].items()}
train_cfg.update({"selected_experiment": BEST, "max_len": MAX_LEN, "environment": ENV,
                  "dataset_sha256": sha, "dataset_access_date": ACCESS_DATE,
                  "split": {"train": len(train_df), "val": len(val_df), "test": len(test_df), "seed": SEED}})
eval_results = {
    "test": {"indobert": bert_test, "baseline": {"name": BEST_BASELINE, **bl_test}, "majority": maj_test,
             "confusion_matrix": cm_bert.tolist(), "labels": core.LABELS, "n_test": len(test_df)},
    "validation_experiments": exp_table.reset_index().to_dict("records"),
}
(EXPORT_DIR / "training_config.json").write_text(json.dumps(train_cfg, indent=2, default=str))
(EXPORT_DIR / "eval_results.json").write_text(json.dumps(eval_results, indent=2, default=str))
for name, r in results.items():
    r["history"].to_csv(ASSETS / f"history_{name}.csv", index=False)
print(sorted(p.name for p in EXPORT_DIR.iterdir()))
""")
code(r"""
card = f'''---
language: id
license: mit
library_name: transformers
pipeline_tag: text-classification
base_model: {MODEL_NAME}
tags: [indonesian, sentiment-analysis, indobert, mbg]
---
# MBG Insight — IndoBERT-lite sentimen komentar MBG

Model ini di-fine-tune dari `{MODEL_NAME}` untuk mengklasifikasikan sentimen komentar YouTube berbahasa Indonesia tentang program Makan Bergizi Gratis ke kelas **Negatif / Netral / Positif**. Proyek Akhir I Cyber Academy Divisi AI, CPS Laboratory.

## Data
Indonesian YouTube Comments: MBG Program (dzikriraihan, Kaggle), berkas `comment_sentiment.csv`, diakses {ACCESS_DATE}. Setelah dedup tersisa {len(df):,} komentar, dibagi stratified 70/15/15 (seed {SEED}).
**Label dataset tampaknya dihasilkan model otomatis (ada kolom Confidence Score)**, sehingga metrik di bawah mengukur kesesuaian dengan label tersebut, bukan dengan anotasi manusia. Seluruh komentar berasal dari satu video YouTube.

## Hasil pada data uji (n={len(test_df)})
| Model | Accuracy | Macro F1 |
|---|---|---|
| IndoBERT-lite ({BEST}) | {bert_test["accuracy"]:.4f} | {bert_test["macro_f1"]:.4f} |
| {BEST_BASELINE} | {bl_test["accuracy"]:.4f} | {bl_test["macro_f1"]:.4f} |

F1 per kelas (IndoBERT): {bert_test["per_class_f1"]}

## Pelatihan
Konfigurasi terpilih berdasarkan Macro F1 validation: imbalance=`{train_cfg["imbalance"]}`, oversample={train_cfg["oversample"]}, lr={train_cfg["lr"]}, epoch terbaik={train_cfg["best_epoch"]}, max_len={MAX_LEN}, batch={train_cfg["batch_size"]}, weight decay={train_cfg["weight_decay"]}. Detail lengkap di `training_config.json` dan `eval_results.json`.

## Cara pakai
```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("REPO_ID")
model = AutoModelForSequenceClassification.from_pretrained("REPO_ID")
```
Gunakan normalisasi teks yang sama seperti pelatihan (`mbg_core.normalize_text` di repositori GitHub proyek).

## Keterbatasan
Sulit mengenali sarkasme, bahasa gaul baru, dan komentar bersentimen campuran. Hasil prediksi **tidak mewakili keseluruhan opini publik**.
'''
(EXPORT_DIR / "README.md").write_text(card)
print(card[:600])
""")

# =============================================================================
md(r"""
## 19. Hugging Face Upload
Token dibaca dari **Colab Secrets** (`HF_TOKEN`) dan tidak pernah dicetak atau ditulis ke notebook. Repositori dibuat **publik**. Setelah diunggah, model dimuat ulang langsung dari Hub ke objek baru, lalu prediksinya dibandingkan dengan model di memori untuk memastikan berkas yang diunggah lengkap dan benar.
""")
code(r"""
from huggingface_hub import HfApi
try:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
except Exception as e:
    # di luar Colab: set variabel lingkungan HF_TOKEN sebelum menjalankan
    print("Gagal membaca Colab Secret:", type(e).__name__, e)
assert os.environ.get("HF_TOKEN"), "HF_TOKEN belum ada: buat secret bernama HF_TOKEN dan aktifkan Notebook access"

api = HfApi()
HF_USER = api.whoami()["name"]
HF_REPO_ID = f"{HF_USER}/mbg-indobert"
card_text = (EXPORT_DIR / "README.md").read_text().replace("REPO_ID", HF_REPO_ID)
(EXPORT_DIR / "README.md").write_text(card_text)
api.create_repo(HF_REPO_ID, repo_type="model", private=False, exist_ok=True)
api.upload_folder(folder_path=str(EXPORT_DIR), repo_id=HF_REPO_ID,
                  commit_message=f"MBG Insight model ({BEST})")
print("Terunggah ke: https://huggingface.co/" + HF_REPO_ID)
""")
code(r"""
# Verifikasi: muat ulang dari Hub (tanpa token, sebagaimana aplikasi publik memuatnya)
token_backup = os.environ.pop("HF_TOKEN")
hub_tok = AutoTokenizer.from_pretrained(HF_REPO_ID, token=False)
hub_model = AutoModelForSequenceClassification.from_pretrained(HF_REPO_ID, token=False).to(DEVICE).eval()
os.environ["HF_TOKEN"] = token_backup
sample = test_df.text.head(64).tolist()
with torch.no_grad():
    enc = hub_tok(sample, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEVICE)
    hub_pred = hub_model(**enc).logits.argmax(-1).cpu().numpy()
print("id2label dari Hub:", hub_model.config.id2label)
print("Prediksi identik dengan model lokal:", (hub_pred == y_pred[:64]).mean() * 100, "%")
assert (hub_pred == y_pred[:64]).mean() >= 0.98
""")

# =============================================================================
md(r"""
## 20. Conclusion

Bagian ini merangkum jawaban atas rumusan masalah dari angka-angka yang **dihasilkan sel-sel di atas**. Sel berikut mencetak ringkasan otomatis. Narasi interpretasi ditulis setelah notebook dijalankan dan hasilnya diperiksa.
""")
code(r"""
print(f"RM1 — IndoBERT-lite ({BEST}) pada data uji: Macro F1 {bert_test['macro_f1']:.4f}, "
      f"Accuracy {bert_test['accuracy']:.4f}; baseline {BEST_BASELINE}: Macro F1 {bl_test['macro_f1']:.4f}, "
      f"Accuracy {bl_test['accuracy']:.4f}; selisih Macro F1 {bert_test['macro_f1'] - bl_test['macro_f1']:+.4f}.")
print(f"RM2 — strategi imbalance terbaik di validation (E0–E3): {best_imb}. Model akhir {BEST}; F1 Netral uji model akhir = {bert_test['per_class_f1']['Netral']:.4f}.")
print("Pasangan paling sering tertukar:", sorted(pairs, key=lambda x: -x[2])[:2])
""")
md(r"""
**Keterbatasan yang berlaku apa pun hasilnya:**
1. Label adalah *silver label* dari model otomatis yang tidak terdokumentasi. Skor mengukur kesesuaian dengan label tersebut.
2. Seluruh data berasal dari satu video YouTube, sehingga hasilnya tidak dapat digeneralisasi ke seluruh opini masyarakat Indonesia.
3. Kelas Netral di data uji hanya puluhan sampel, sehingga F1 Netral memiliki ketidakpastian besar.
4. Sebagian komentator muncul di train dan test (lihat Bagian 8).
5. Sarkasme, slang baru, dan sentimen campuran tetap sulit dikenali.

**Pengembangan lanjutan:** (1) audit dan relabel manual sebagian data untuk mendapatkan label emas; (2) memperluas data ke banyak video dan kanal; (3) membandingkan dengan IndoBERTweet atau IndoBERT-base, yang lebih besar tetapi berpotensi lebih paham bahasa media sosial.
""")

# =============================================================================
md(r"""
## 21. Tautan Proyek
- Postingan LinkedIn : *(isi tautan postingan setelah dipublikasikan)*
- Aplikasi Streamlit : *(isi setelah deploy)*
- Repositori GitHub : *(isi setelah repositori dibuat)*
- Hugging Face Hub : *(dicetak oleh sel Bagian 19)*
""")

nb = {"cells": cells, "metadata": {
    "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks" / "nama_nim.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("ditulis:", out, "| sel:", len(cells))
