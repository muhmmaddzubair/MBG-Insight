"""MBG Insight — aplikasi Streamlit analisis sentimen komentar program MBG.

Model dimuat dari Hugging Face Hub (repo diatur lewat Streamlit Secrets atau
variabel lingkungan HF_REPO_ID). Tidak ada token yang dibutuhkan untuk repo
publik, dan tidak ada kredensial yang ditulis di kode ini.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import mbg_core as core

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
st.set_page_config(page_title="MBG Insight", page_icon="🍱", layout="wide")


def _setting(name: str, default: str | None = None) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # tidak ada secrets.toml saat dijalankan lokal
        pass
    return os.environ.get(name, default)


HF_REPO_ID = _setting("HF_REPO_ID")
DATASET_URL = "https://www.kaggle.com/datasets/dzikriraihan/indonesian-youtube-comments-mbg-program"
BASE_MODEL = "indobenchmark/indobert-lite-base-p1"
COLORS = {"Negatif": "#B3261E", "Netral": "#8A8F98", "Positif": "#1D6FA3"}
ASSETS = Path(__file__).parent / "assets"
EXAMPLES = [
    "Program MBG bagus untuk anak sekolah, semoga terus dilanjutkan dan diawasi dengan baik",
    "Anggarannya terlalu besar dan banyak kasus keracunan, lebih baik dihentikan saja",
    "Menu MBG di sekolah anak saya hari ini nasi, ayam, sayur, dan buah",
]

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1200px;}
      .mbg-hero h1 {font-size: 2rem; margin-bottom: .1rem;}
      .mbg-hero p {color: #5f6368; margin-top: 0;}
      .mbg-card {background: #fff; border: 1px solid #ececec; border-radius: 12px;
                 padding: 1rem 1.2rem; height: 100%;}
      .mbg-card .k {color: #5f6368; font-size: .85rem; margin-bottom: .2rem;}
      .mbg-card .v {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
      .mbg-card .s {color: #5f6368; font-size: .85rem;}
      .mbg-pill {display: inline-block; padding: .25rem .8rem; border-radius: 999px;
                 color: #fff; font-weight: 600; font-size: 1.05rem;}
      .mbg-note {background: #fdf3f2; border-left: 4px solid #B3261E; padding: .7rem 1rem;
                 border-radius: 6px; color: #3c4043; font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def card(col, label: str, value: str, sub: str = "", color: str | None = None) -> None:
    accent = f"border-top: 4px solid {color};" if color else ""
    col.markdown(f"<div class='mbg-card' style='{accent}'><div class='k'>{label}</div>"
                 f"<div class='v'>{value}</div><div class='s'>{sub}</div></div>",
                 unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pemuatan model (sekali per proses berkat cache_resource)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model dari Hugging Face Hub…")
def load_model(repo_id: str):
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id).eval()

    def _json(name: str) -> dict:
        try:
            return json.loads(Path(hf_hub_download(repo_id, name)).read_text())
        except Exception:
            return {}

    train_cfg, eval_res = _json("training_config.json"), _json("eval_results.json")
    max_len = int(train_cfg.get("max_len", 128))
    # Urutan label diambil dari config model, bukan diasumsikan.
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    if sorted(id2label.values()) != sorted(core.LABELS):
        raise ValueError(f"Label model tidak sesuai: {id2label}")
    return tokenizer, model, max_len, id2label, train_cfg, eval_res


def get_model():
    """Mengembalikan bundel model atau None dengan pesan ramah (tanpa traceback)."""
    if not HF_REPO_ID:
        st.error("Repositori model belum dikonfigurasi. Atur `HF_REPO_ID` di Streamlit Secrets "
                 "(contoh: `username/mbg-indobert`).")
        return None
    try:
        return load_model(HF_REPO_ID)
    except Exception as e:
        st.error("Model gagal dimuat dari Hugging Face Hub. Periksa koneksi atau nama repositori, "
                 "lalu muat ulang halaman.")
        st.caption(f"Detail teknis: {type(e).__name__}")
        return None


def make_proba_fn(bundle):
    import torch
    tokenizer, model, max_len, id2label, *_ = bundle
    order = [next(i for i, l in id2label.items() if l == lab) for lab in core.LABELS]

    def proba_fn(texts):
        enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True,
                        return_tensors="pt")
        with torch.inference_mode():
            probs = torch.softmax(model(**enc).logits, dim=-1).numpy()
        return probs[:, order]  # kolom selalu urutan core.LABELS
    return proba_fn


def n_tokens(bundle, text: str) -> int:
    return len(bundle[0](text, add_special_tokens=True)["input_ids"])


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------
st.markdown("<div class='mbg-hero'><h1>🍱 MBG Insight</h1>"
            "<p>Analisis sentimen komentar publik tentang program Makan Bergizi Gratis "
            "berbasis IndoBERT</p></div>", unsafe_allow_html=True)

page = st.sidebar.radio("Navigasi", ["Analisis Komentar", "Analisis Massal & Dashboard",
                                     "Informasi Model"])
st.sidebar.markdown("---")
st.sidebar.markdown(
    "<div class='mbg-note'>Hasil prediksi <b>tidak mewakili keseluruhan opini publik</b>. "
    "Model dilatih dari komentar satu video YouTube dengan label otomatis.</div>",
    unsafe_allow_html=True)
st.sidebar.caption("Proyek Akhir I · Cyber Academy Divisi AI · CPS Laboratory")


# ---------------- A. Analisis satu komentar ----------------
def page_single():
    st.subheader("Analisis satu komentar")
    ex = st.selectbox("Contoh komentar (opsional)", ["— tulis sendiri —"] + EXAMPLES)
    default = "" if ex.startswith("—") else ex
    text = st.text_area("Komentar", value=default, height=130,
                        placeholder="Tempel atau tulis komentar berbahasa Indonesia tentang MBG…")
    explain = st.checkbox("Tampilkan kata yang paling berpengaruh", value=True)
    if not st.button("Analisis", type="primary"):
        return
    check = core.check_input(text)
    if not check.ok:
        st.warning(check.message)
        return
    bundle = get_model()
    if bundle is None:
        return
    if check.level == "warning":
        st.warning(check.message)
    proba_fn = make_proba_fn(bundle)
    try:
        probs = proba_fn([check.text])[0]
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses komentar ({type(e).__name__}). Coba lagi.")
        return
    tok = n_tokens(bundle, check.text)
    if tok > bundle[2]:
        st.info(f"Komentar berisi {tok} token; hanya {bundle[2]} token pertama yang dianalisis.")

    label = core.LABELS[int(probs.argmax())]
    conf = float(probs.max())
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown("**Hasil prediksi**")
        st.markdown(f"<span class='mbg-pill' style='background:{COLORS[label]}'>{label}</span>",
                    unsafe_allow_html=True)
        st.metric("Tingkat keyakinan", f"{conf * 100:.1f}%")
        if conf < 0.6:
            st.caption("Keyakinan rendah: komentar mungkin ambigu, campuran, atau bernada sarkas.")
    with c2:
        fig = go.Figure(go.Bar(x=probs * 100, y=core.LABELS, orientation="h",
                               marker_color=[COLORS[l] for l in core.LABELS],
                               text=[f"{p * 100:.1f}%" for p in probs], textposition="outside",
                               hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.update_layout(title="Peluang setiap kelas", height=230, margin=dict(l=10, r=40, t=40, b=10),
                          xaxis=dict(range=[0, 110], title="%"), plot_bgcolor="white",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    if explain:
        imp = core.word_importance(check.text, proba_fn)
        if imp.empty:
            st.caption("Kata berpengaruh tidak ditampilkan untuk komentar satu kata.")
        else:
            imp = imp.sort_values("pengaruh")
            fig = px.bar(imp, x="pengaruh", y="kata", orientation="h",
                         color=np.where(imp["pengaruh"] > 0, f"mendukung {label}", f"melemahkan {label}"),
                         color_discrete_map={f"mendukung {label}": COLORS[label],
                                             f"melemahkan {label}": "#BDC1C6"})
            fig.update_layout(height=320, title="Kata paling berpengaruh (occlusion)", legend_title="",
                              plot_bgcolor="white", margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Diukur dengan menghapus kata satu per satu lalu melihat perubahan peluang. "
                       "Ini menggambarkan perilaku model, bukan bukti sebab-akibat.")


# ---------------- B + C. Analisis massal & dashboard ----------------
def page_batch():
    st.subheader("Analisis massal dari CSV")
    up = st.file_uploader("Unggah berkas CSV berisi komentar", type=["csv"])
    if up is None:
        st.caption(f"Maksimal {core.MAX_ROWS_BATCH:,} baris diproses per unggahan.")
        _dataset_stats()
        return
    try:
        df = core.read_uploaded_csv(up.getvalue())
    except core.CsvError as e:
        st.error(str(e))
        return
    guess = core.guess_text_column(df)
    col = st.selectbox("Kolom komentar", list(df.columns),
                       index=list(df.columns).index(guess) if guess in df.columns else 0)
    # Kolom identitas komentator tidak ditampilkan di pratinjau (data pribadi).
    st.dataframe(df.drop(columns=[c for c in core.PII_COLS if c in df.columns]).head(5),
                 use_container_width=True)
    if st.button("Jalankan analisis", type="primary"):
        try:
            prepared, info = core.prepare_batch(df, col)
        except core.CsvError as e:
            st.error(str(e))
            return
        bundle = get_model()
        if bundle is None:
            return
        bar = st.progress(0.0, text="Memprediksi…")
        valid = prepared[prepared["_valid"]]
        try:
            probs = core.predict_in_batches(valid["_text"].tolist(), make_proba_fn(bundle),
                                            batch_size=32, progress=lambda p: bar.progress(p))
        except Exception as e:
            st.error(f"Prediksi massal gagal ({type(e).__name__}). Coba dengan berkas lebih kecil.")
            return
        bar.empty()
        out = prepared.drop(columns=["_text", "_valid"]).copy()
        out["sentimen_prediksi"] = "Tidak dianalisis (kosong)"
        out.loc[valid.index, "sentimen_prediksi"] = [core.LABELS[i] for i in probs.argmax(1)]
        out.loc[valid.index, "keyakinan"] = probs.max(1).round(4)
        for j, lab in enumerate(core.LABELS):
            out.loc[valid.index, f"p_{lab.lower()}"] = probs[:, j].round(4)
        st.session_state["batch"] = {"df": out, "col": col, "info": info, "name": up.name}

    res = st.session_state.get("batch")
    if res and res["name"] == up.name:
        _dashboard(res)


def _dashboard(res):
    df, col, info = res["df"], res["col"], res["info"]
    if info["rows_truncated"]:
        st.warning(f"CSV berisi {info['rows_total']:,} baris; hanya {info['rows_used']:,} baris pertama "
                   "yang dianalisis.")
    if info["rows_invalid"]:
        st.info(f"{info['rows_invalid']} baris kosong atau tanpa teks dilewati.")
    analyzed = df[df["sentimen_prediksi"].isin(core.LABELS)]
    summ = core.sentiment_summary(analyzed["sentimen_prediksi"])

    st.markdown("#### Dashboard hasil unggahan Anda")
    cols = st.columns(4)
    card(cols[0], "Total komentar dianalisis", f"{len(analyzed):,}", res["name"])
    for c, (_, r) in zip(cols[1:], summ.iterrows()):
        card(c, r["Sentimen"], f"{r['Jumlah']:,}", f"{r['Persentase']:.1f}%", COLORS[r["Sentimen"]])

    g1, g2 = st.columns(2)
    with g1:
        fig = px.bar(summ, x="Sentimen", y="Jumlah", color="Sentimen", text="Jumlah",
                     color_discrete_map=COLORS, category_orders={"Sentimen": core.LABELS})
        fig.update_layout(title="Distribusi sentimen", showlegend=False, plot_bgcolor="white", height=330)
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        fig = px.pie(summ, names="Sentimen", values="Jumlah", hole=.55, color="Sentimen",
                     color_discrete_map=COLORS, category_orders={"Sentimen": core.LABELS})
        fig.update_traces(textinfo="label+percent", sort=False)
        fig.update_layout(title="Perbandingan proporsi", showlegend=False, height=330)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Kata yang sering muncul per sentimen")
    tcols = st.columns(3)
    for c, lab in zip(tcols, core.LABELS):
        terms = core.top_terms(analyzed.loc[analyzed["sentimen_prediksi"] == lab, col])
        c.markdown(f"**{lab}**")
        c.write(", ".join(f"{w} ({n})" for w, n in terms) if terms else "—")
    st.caption("Frekuensi kata, tanpa kata umum; kata negasi tetap dihitung.")

    st.markdown("#### Tabel komentar")
    f1, f2 = st.columns([2, 1])
    chosen = f1.multiselect("Filter sentimen", core.LABELS, default=core.LABELS)
    min_conf = f2.slider("Keyakinan minimum", 0.0, 1.0, 0.0, 0.05)
    view = analyzed[analyzed["sentimen_prediksi"].isin(chosen) & (analyzed["keyakinan"] >= min_conf)]
    view = view.sort_values("keyakinan", ascending=False)  # ide dari repo referensi notlnss
    st.dataframe(view[[col, "sentimen_prediksi", "keyakinan"] +
                      [f"p_{l.lower()}" for l in core.LABELS]],
                 use_container_width=True, height=360)
    export = df.drop(columns=[c for c in core.PII_COLS if c in df.columns])
    st.download_button("Unduh hasil (CSV)", export.to_csv(index=False).encode("utf-8-sig"),
                       file_name="mbg_insight_hasil.csv", mime="text/csv")


def _dataset_stats():
    path = ASSETS / "dataset_stats.json"
    if not path.exists():
        return
    stats = json.loads(path.read_text())
    st.markdown("#### Statistik dataset pelatihan (bukan hasil unggahan)")
    cols = st.columns(4)
    card(cols[0], "Komentar setelah pembersihan", f"{stats['cleaning_log']['rows_clean']:,}",
         f"dari {stats['cleaning_log']['rows_raw']:,} baris, {stats['unique_videos']} video")
    for c, lab in zip(cols[1:], core.LABELS):
        card(c, lab, f"{stats['clean_label_counts'][lab]:,}", f"{stats['clean_label_pct'][lab]:.1f}%",
             COLORS[lab])


# ---------------- D. Informasi model ----------------
def page_info():
    st.subheader("Informasi model")
    bundle = get_model()
    train_cfg, eval_res = (bundle[4], bundle[5]) if bundle else ({}, {})
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
**Model:** IndoBERT-lite hasil fine-tuning sendiri
**Model dasar:** `{BASE_MODEL}` (arsitektur ALBERT, ±11,7 juta parameter)
**Repositori model:** {f"[huggingface.co/{HF_REPO_ID}](https://huggingface.co/{HF_REPO_ID})" if HF_REPO_ID else "belum dikonfigurasi"}
**Versi:** {train_cfg.get("selected_experiment", "–")} · max_len {train_cfg.get("max_len", "–")}
""")
    with c2:
        st.markdown(f"""
**Dataset:** [Indonesian YouTube Comments: MBG Program]({DATASET_URL}) oleh dzikriraihan (Kaggle)
**Diakses:** {train_cfg.get("dataset_access_date", "–")}
**Kelas:** Negatif · Netral · Positif
""")
    st.markdown("#### Metode pelatihan")
    st.markdown(f"""
- Normalisasi teks minimal (entitas HTML, URL, mention dianonimkan, emoji dipetakan ke nama, huruf berulang dipangkas). **Tanpa** stemming atau penghapusan stopword, sehingga kata negasi tetap utuh.
- Dedup, lalu split stratified 70/15/15 dengan seed tetap. Data uji hanya dipakai sekali.
- Fine-tuning penuh dengan AdamW, scheduler linear + warmup, fp16, early stopping pada Macro F1 validation.
- Penanganan ketidakseimbangan kelas dibandingkan lewat eksperimen. Konfigurasi terpilih: imbalance=`{train_cfg.get("imbalance", "–")}`, oversample={train_cfg.get("oversample", "–")}, lr={train_cfg.get("lr", "–")}.
""")
    test = eval_res.get("test")
    st.markdown("#### Hasil evaluasi pada data uji")
    if not test:
        st.info("Hasil evaluasi belum tersedia di repositori model.")
    else:
        rows = [("IndoBERT-lite", test["indobert"]), (test["baseline"]["name"], test["baseline"]),
                ("Majority class", test["majority"])]
        tbl = pd.DataFrame([{"Model": n, "Accuracy": m["accuracy"], "Macro F1": m["macro_f1"],
                             **{f"F1 {k}": v for k, v in m["per_class_f1"].items()}} for n, m in rows])
        st.dataframe(tbl, use_container_width=True, hide_index=True)
        cm = np.array(test["confusion_matrix"])
        fig = px.imshow(cm, x=test["labels"], y=test["labels"], text_auto=True,
                        color_continuous_scale="Reds", labels=dict(x="Prediksi", y="Label asli"))
        fig.update_layout(title=f"Confusion matrix (n = {test['n_test']})", height=380,
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=False)
    st.markdown("#### Keterbatasan")
    st.markdown("""
- **Tidak mewakili opini publik.** Data berasal dari komentar **satu video YouTube**. Prediksi tidak boleh dibaca sebagai gambaran pendapat masyarakat Indonesia.
- **Label otomatis.** Label dataset tampaknya dihasilkan model lain (ada skor keyakinan), sehingga model ini ikut mewarisi kesalahannya.
- **Sarkasme dan bahasa gaul** sering salah dikenali, begitu pula komentar yang berisi kritik sekaligus dukungan.
- **Kelas Netral** paling sedikit datanya, sehingga paling sulit dikenali.
- Komentar sangat pendek minim konteks, dan komentar sangat panjang hanya dianalisis bagian awalnya.
""")


if page == "Analisis Komentar":
    page_single()
elif page == "Analisis Massal & Dashboard":
    page_batch()
else:
    page_info()
