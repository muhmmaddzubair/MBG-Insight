import numpy as np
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


