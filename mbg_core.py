"""Logika inti MBG Insight yang tidak bergantung pada Streamlit maupun PyTorch.

Modul ini dipakai di dua tempat:
1. Notebook pelatihan (fungsi `normalize_text` disalin identik ke notebook).
2. Aplikasi Streamlit (`app.py`).

Dengan memisahkan logika murni dari UI, preprocessing saat pelatihan dan saat
inferensi dijamin sama, dan logika ini bisa diuji tanpa GPU atau model.
"""
from __future__ import annotations

import csv
import html
import io
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Label
# ---------------------------------------------------------------------------
# Label asli di comment_sentiment.csv berbahasa Inggris huruf kecil.
# Nama tampilan mengikuti istilah pada TUGAS_AKHIR.pdf.
RAW_TO_DISPLAY = {"negative": "Negatif", "neutral": "Netral", "positive": "Positif"}
LABELS = ["Negatif", "Netral", "Positif"]           # urutan id 0, 1, 2
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}

# ---------------------------------------------------------------------------
# Preprocessing (minimal, ramah BERT)
# ---------------------------------------------------------------------------
# Emoji yang paling sering muncul di dataset dipetakan ke nama deskriptifnya
# (mengikuti gaya nama emoji CLDR), bukan ke kata sentimen, agar tidak
# menyuntikkan label buatan sendiri. Tujuannya: vocab IndoBERT berbasis teks
# Indo4B, sehingga emoji berisiko menjadi [UNK] dan sinyalnya hilang.
EMOJI_MAP = {
    "😂": "wajah tertawa menangis",
    "🤣": "tertawa berguling",
    "❤": "hati merah",
    "👍": "jempol ke atas",
    "👎": "jempol ke bawah",
    "😅": "tertawa berkeringat",
    "🙏": "tangan menangkup",
    "😢": "wajah menangis",
    "😭": "menangis keras",
    "🎉": "terompet pesta",
    "😊": "wajah tersenyum",
    "🔥": "api",
    "😮": "wajah terkejut",
    "💪": "otot lengan",
    "🤔": "wajah berpikir",
    "👏": "tepuk tangan",
    "😡": "wajah marah",
    "😁": "wajah menyeringai",
    "🤲": "telapak tangan terbuka",
    "🇮🇩": "bendera indonesia",
}
_EMOJI_RE = re.compile("|".join(re.escape(k) for k in sorted(EMOJI_MAP, key=len, reverse=True)))
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@[\w.\-]+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_REPEAT_RE = re.compile(r"(.)\1{3,}")
_SPACE_RE = re.compile(r"\s+")
_SKIN_TONE_RE = re.compile("[\U0001F3FB-\U0001F3FF️‍]")


def normalize_text(text: object) -> str:
    """Normalisasi minimal untuk IndoBERT.

    Yang dilakukan:
    - decode entitas HTML (&quot; -> "), hapus tag HTML sisa,
    - normalisasi Unicode NFKC (huruf "fancy" -> huruf biasa),
    - URL dihapus, mention diganti "@user" (anonimisasi),
    - emoji yang sering muncul diganti nama deskriptifnya,
    - huruf berulang >= 4 dipangkas menjadi 3 ("mantapppppp" -> "mantappp"),
      sehingga penekanan tetap ada tetapi tokenisasi tidak meledak,
    - spasi berlebih dirapikan.

    Yang sengaja TIDAK dilakukan: lowercase (tokenizer uncased sudah
    melakukannya), stemming, penghapusan stopword (kata negasi seperti
    "tidak", "bukan", "belum", "jangan" adalah stopword), dan penghapusan
    tanda baca (tanda seru/tanya membawa sinyal sikap).
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = _HTML_TAG_RE.sub(" ", s)
    s = unicodedata.normalize("NFKC", s)
    s = _URL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" @user ", s)
    s = _SKIN_TONE_RE.sub("", s)
    s = _EMOJI_RE.sub(lambda m: f" {EMOJI_MAP[m.group(0)]} ", s)
    s = _REPEAT_RE.sub(r"\1\1\1", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


# ---------------------------------------------------------------------------
# Persiapan dataset (dipakai notebook dan skrip lokal)
# ---------------------------------------------------------------------------
TEXT_COL = "Cleaned Comment"
LABEL_COL = "Sentiment"
PII_COLS = ["Commenter Name", "Commenter ID", "Comment Link", "Comment ID"]


def prepare_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Membersihkan dataset sesuai ketentuan PDF Bagian 3.1.

    Urutan: validasi label -> normalisasi teks -> buang baris kosong ->
    buang duplikat (berdasarkan teks ternormalisasi). Kolom asli tidak
    diganti namanya; hasil disimpan di kolom baru `text` dan `label`.
    """
    log: dict = {"rows_raw": int(len(raw))}
    df = raw.copy()
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip().str.lower()
    invalid = ~df[LABEL_COL].isin(RAW_TO_DISPLAY)
    log["invalid_labels"] = int(invalid.sum())
    df = df[~invalid]
    df["text"] = df[TEXT_COL].map(normalize_text)
    empty = df["text"].str.len() == 0
    log["empty_after_normalize"] = int(empty.sum())
    df = df[~empty]
    dup = df.duplicated(subset="text", keep="first")
    log["duplicates_removed"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)
    df["label"] = df[LABEL_COL].map(RAW_TO_DISPLAY)
    df["label_id"] = df["label"].map(LABEL2ID).astype(int)
    log["rows_clean"] = int(len(df))
    return df, log


def stratified_split(df: pd.DataFrame, seed: int = 42, val_size: float = 0.15,
                     test_size: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split stratified 70/15/15 dalam dua tahap dengan seed tetap."""
    from sklearn.model_selection import train_test_split
    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label_id"],
                                       random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label_id"],
                                  random_state=seed)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


# ---------------------------------------------------------------------------
# Validasi input pengguna
# ---------------------------------------------------------------------------
MIN_WORDS_RELIABLE = 3
MAX_CHARS_INPUT = 5000


@dataclass
class InputCheck:
    ok: bool                 # boleh diprediksi?
    text: str                # teks setelah normalisasi
    level: str               # "error" | "warning" | "info" | "ok"
    message: str             # pesan untuk pengguna


def check_input(raw: object) -> InputCheck:
    """Memeriksa satu komentar sebelum diprediksi.

    Teks kosong atau hanya spasi ditolak. Teks yang sangat pendek atau sangat
    panjang tetap diprediksi, tetapi pengguna diberi peringatan.
    """
    if raw is None or not str(raw).strip():
        return InputCheck(False, "", "error",
                          "Komentar masih kosong. Tulis atau tempel satu komentar terlebih dahulu.")
    text = normalize_text(raw)
    if not text:
        return InputCheck(False, "", "error",
                          "Setelah dibersihkan, komentar tidak berisi teks yang bisa dianalisis.")
    if not re.search(r"[A-Za-z0-9]", text):
        return InputCheck(False, text, "error",
                          "Komentar hanya berisi simbol. Tambahkan kata agar bisa dianalisis.")
    n_words = len(text.split())
    if len(str(raw)) > MAX_CHARS_INPUT:
        return InputCheck(True, text, "warning",
                          f"Komentar sangat panjang ({len(str(raw)):,} karakter). Hanya bagian awal "
                          "sampai batas maksimal token model yang dianalisis.")
    if n_words < MIN_WORDS_RELIABLE:
        return InputCheck(True, text, "warning",
                          f"Komentar sangat pendek ({n_words} kata). Prediksi tetap ditampilkan, "
                          "tetapi konteksnya minim sehingga hasilnya kurang dapat diandalkan.")
    return InputCheck(True, text, "ok", "")


# ---------------------------------------------------------------------------
# Membaca CSV unggahan
# ---------------------------------------------------------------------------
class CsvError(ValueError):
    """Kesalahan yang pesannya aman ditampilkan ke pengguna."""


MAX_ROWS_BATCH = 5000


def read_uploaded_csv(data: bytes) -> pd.DataFrame:
    """Membaca CSV dari bytes dengan deteksi encoding dan pemisah.

    Melempar CsvError dengan pesan yang ramah bila berkas kosong, rusak,
    atau tidak dapat dibaca.
    """
    if not data or not data.strip():
        raise CsvError("Berkas CSV kosong.")
    head = data[:4096]
    control = sum(b < 9 or 13 < b < 32 for b in head)
    if b"\x00" in head or control / max(len(head), 1) > 0.05:
        raise CsvError("Berkas yang diunggah bukan CSV teks (terdeteksi sebagai berkas biner).")
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            sample = data[:8192].decode(enc)
            try:
                sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                sep = ","
            df = pd.read_csv(io.BytesIO(data), encoding=enc, sep=sep, engine="python",
                             on_bad_lines="skip", dtype=str)
            break
        except UnicodeDecodeError as e:
            last_err = e
            continue
        except pd.errors.EmptyDataError:
            raise CsvError("Berkas CSV kosong atau tidak memiliki header.")
        except Exception as e:  # format rusak
            last_err = e
            continue
    else:
        raise CsvError("Berkas tidak dapat dibaca sebagai CSV. Pastikan formatnya benar "
                       f"(detail: {type(last_err).__name__}).")
    if df.shape[1] == 0:
        raise CsvError("CSV tidak memiliki kolom.")
    if df.empty:
        raise CsvError("CSV hanya berisi header tanpa baris data.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def guess_text_column(df: pd.DataFrame) -> str | None:
    """Menebak kolom teks: prioritas nama umum, lalu kolom bertipe teks terpanjang."""
    preferred = ["Cleaned Comment", "comment", "Comment", "komentar", "Komentar", "text", "teks"]
    for name in preferred:
        if name in df.columns:
            return name
    best, best_len = None, 0.0
    for col in df.columns:
        lens = df[col].dropna().astype(str).str.len()
        if len(lens) and lens.mean() > best_len:
            best, best_len = col, lens.mean()
    return best


def prepare_batch(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, dict]:
    """Menyiapkan kolom teks untuk prediksi massal.

    Mengembalikan dataframe dengan kolom `_text` (ternormalisasi) dan
    `_valid`, serta ringkasan jumlah baris yang dilewati.
    """
    if column not in df.columns:
        raise CsvError(f"Kolom '{column}' tidak ditemukan di CSV.")
    out = df.copy()
    truncated = len(out) > MAX_ROWS_BATCH
    if truncated:
        out = out.iloc[:MAX_ROWS_BATCH].copy()
    out["_text"] = out[column].map(normalize_text)
    out["_valid"] = out["_text"].str.contains(r"[A-Za-z0-9]", regex=True, na=False)
    info = {
        "rows_total": int(len(df)),
        "rows_used": int(len(out)),
        "rows_truncated": truncated,
        "rows_invalid": int((~out["_valid"]).sum()),
    }
    if info["rows_invalid"] == info["rows_used"]:
        raise CsvError(f"Semua nilai di kolom '{column}' kosong atau tidak berisi teks.")
    return out, info


# ---------------------------------------------------------------------------
# Prediksi berkelompok (model disuntikkan agar bisa diuji tanpa torch)
# ---------------------------------------------------------------------------
ProbaFn = Callable[[Sequence[str]], np.ndarray]


def predict_in_batches(texts: Sequence[str], proba_fn: ProbaFn, batch_size: int = 32,
                       progress: Callable[[float], None] | None = None) -> np.ndarray:
    """Menjalankan proba_fn per potongan agar memori tetap kecil."""
    texts = list(texts)
    if not texts:
        return np.zeros((0, len(LABELS)))
    chunks = []
    for start in range(0, len(texts), batch_size):
        chunks.append(np.asarray(proba_fn(texts[start:start + batch_size])))
        if progress:
            progress(min(1.0, (start + batch_size) / len(texts)))
    return np.vstack(chunks)


def word_importance(text: str, proba_fn: ProbaFn, max_words: int = 40) -> pd.DataFrame:
    """Pengaruh kata dengan metode occlusion (hapus satu kata, ukur perubahan).

    Nilai positif berarti menghapus kata itu MENURUNKAN peluang kelas yang
    diprediksi, jadi kata itu mendukung prediksi. Ini indikasi korelatif
    terhadap perilaku model, bukan bukti sebab-akibat.
    """
    words = text.split()
    if len(words) < 2:
        return pd.DataFrame(columns=["kata", "pengaruh"])
    words = words[:max_words]
    base = np.asarray(proba_fn([" ".join(words)]))[0]
    cls = int(base.argmax())
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    probs = predict_in_batches(variants, proba_fn)
    delta = base[cls] - probs[:, cls]
    df = pd.DataFrame({"kata": words, "pengaruh": delta})
    return df.reindex(df["pengaruh"].abs().sort_values(ascending=False).index).head(10)


# ---------------------------------------------------------------------------
# Ringkasan untuk dashboard
# ---------------------------------------------------------------------------
_STOPWORDS_FOR_TERMS = set("""
yang dan di ke dari ini itu dengan untuk pada adalah ada juga saja aja kalau kalo
karena krn sudah udah sdh akan bisa jadi atau tapi tp kita kami saya aku gw gue
kamu anda dia mereka nya ya yg dgn utk dlm dalam oleh seperti lebih sangat banget
mau harus apa siapa bagaimana gimana kenapa knp lagi masih pak bu bang om mas the
""".split())
# Catatan: kata negasi (tidak, bukan, belum, jangan, gak) SENGAJA tidak masuk daftar.


def sentiment_summary(labels: Iterable[str]) -> pd.DataFrame:
    counts = Counter(labels)
    total = sum(counts.values()) or 1
    return pd.DataFrame({
        "Sentimen": LABELS,
        "Jumlah": [counts.get(l, 0) for l in LABELS],
        "Persentase": [round(100 * counts.get(l, 0) / total, 2) for l in LABELS],
    })


def top_terms(texts: Iterable[str], k: int = 10) -> list[tuple[str, int]]:
    counter: Counter = Counter()
    for t in texts:
        for w in re.findall(r"[a-zA-Z]{3,}", str(t).lower()):
            if w not in _STOPWORDS_FOR_TERMS:
                counter[w] += 1
    return counter.most_common(k)
