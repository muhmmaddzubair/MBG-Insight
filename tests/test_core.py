"""Tes logika inti tanpa model (jalankan: pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mbg_core as core  # noqa: E402


# ---------------- normalize_text ----------------
def test_negation_words_preserved():
    out = core.normalize_text("MBG tidak bagus, bukan solusi, belum siap, jangan dilanjut")
    for w in ["tidak", "bukan", "belum", "jangan"]:
        assert w in out


def test_html_entities_and_tags():
    assert core.normalize_text("Bagus &quot;sekali&quot;<br>ya") == 'Bagus "sekali" ya'


def test_url_removed_mention_anonymized():
    out = core.normalize_text("cek https://contoh.com @budi123 setuju")
    assert "http" not in out and "budi123" not in out and "@user" in out


def test_emoji_mapped_and_repeat_capped():
    out = core.normalize_text("mantappppppp 👍👍 ❤️")
    assert "mantappp" in out and "mantapppp" not in out
    assert "jempol ke atas" in out and "hati merah" in out


def test_punctuation_kept():
    assert core.normalize_text("Serius?!") == "Serius?!"


def test_none_and_nan():
    assert core.normalize_text(None) == ""
    assert core.normalize_text(float("nan")) == ""


# ---------------- check_input ----------------
@pytest.mark.parametrize("raw", ["", "    ", "\n\t", None])
def test_empty_rejected(raw):
    r = core.check_input(raw)
    assert not r.ok and r.level == "error"


def test_symbols_only_rejected():
    r = core.check_input("!!! ??? ...")
    assert not r.ok


def test_one_word_warns_but_predicts():
    r = core.check_input("mantap")
    assert r.ok and r.level == "warning"


def test_very_long_warns_but_predicts():
    r = core.check_input("program makan gratis " * 2000)
    assert r.ok and r.level == "warning" and "panjang" in r.message


def test_normal_ok():
    r = core.check_input("Program MBG perlu diawasi supaya tepat sasaran")
    assert r.ok and r.level == "ok"


# ---------------- CSV ----------------
def test_empty_csv():
    with pytest.raises(core.CsvError):
        core.read_uploaded_csv(b"")


def test_header_only_csv():
    with pytest.raises(core.CsvError):
        core.read_uploaded_csv(b"komentar\n")


def test_latin1_and_semicolon():
    df = core.read_uploaded_csv("id;komentar\n1;caf\xe9 enak\n2;bagus\n".encode("latin-1"))
    assert list(df.columns) == ["id", "komentar"] and len(df) == 2


def test_utf8_bom():
    df = core.read_uploaded_csv("﻿komentar\nmbg bagus\n".encode("utf-8"))
    assert "komentar" in df.columns


def test_binary_garbage_fails_cleanly():
    with pytest.raises(core.CsvError):
        core.read_uploaded_csv(bytes(range(256)) * 4)


def test_guess_column():
    df = pd.DataFrame({"id": ["1", "2"], "Cleaned Comment": ["a b c", "d e f"]})
    assert core.guess_text_column(df) == "Cleaned Comment"


def test_prepare_batch_missing_column():
    with pytest.raises(core.CsvError):
        core.prepare_batch(pd.DataFrame({"a": ["x"]}), "b")


def test_prepare_batch_flags_empty_values():
    df = pd.DataFrame({"k": ["mbg bagus", None, "   ", "😂"]})
    out, info = core.prepare_batch(df, "k")
    assert info["rows_invalid"] == 2  # None dan spasi; emoji dipetakan jadi kata
    assert out["_valid"].tolist() == [True, False, False, True]


def test_prepare_batch_all_empty():
    with pytest.raises(core.CsvError):
        core.prepare_batch(pd.DataFrame({"k": [None, "  "]}), "k")


def test_prepare_batch_row_cap():
    df = pd.DataFrame({"k": ["teks"] * (core.MAX_ROWS_BATCH + 10)})
    out, info = core.prepare_batch(df, "k")
    assert info["rows_truncated"] and len(out) == core.MAX_ROWS_BATCH


# ---------------- inference helpers with a fake model ----------------
def fake_proba(texts):
    """Model palsu: kata 'bagus' -> Positif, 'buruk' -> Negatif, lainnya Netral."""
    rows = []
    for t in texts:
        if "bagus" in t:
            rows.append([0.1, 0.1, 0.8])
        elif "buruk" in t:
            rows.append([0.8, 0.1, 0.1])
        else:
            rows.append([0.2, 0.6, 0.2])
    return np.array(rows)


def test_predict_in_batches_shape_and_order():
    texts = ["bagus"] * 5 + ["buruk"] * 3 + ["biasa"] * 70
    p = core.predict_in_batches(texts, fake_proba, batch_size=16)
    assert p.shape == (78, 3)
    assert p[0].argmax() == 2 and p[5].argmax() == 0 and p[-1].argmax() == 1


def test_predict_in_batches_empty():
    assert core.predict_in_batches([], fake_proba).shape == (0, 3)


def test_word_importance_finds_key_word():
    df = core.word_importance("program ini bagus sekali", fake_proba)
    assert df.iloc[0]["kata"] == "bagus" and df.iloc[0]["pengaruh"] > 0


def test_word_importance_single_word():
    assert core.word_importance("bagus", fake_proba).empty


def test_summary_and_terms():
    s = core.sentiment_summary(["Negatif", "Negatif", "Positif"])
    assert s["Jumlah"].tolist() == [2, 0, 1] and abs(s["Persentase"].sum() - 100) < 0.01
    terms = dict(core.top_terms(["tidak setuju yang", "tidak bagus"]))
    assert terms["tidak"] == 2 and "yang" not in terms


def test_label_maps_consistent():
    assert [core.ID2LABEL[i] for i in range(3)] == core.LABELS
    assert set(core.RAW_TO_DISPLAY.values()) == set(core.LABELS)
