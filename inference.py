"""Lapisan inferensi: memuat checkpoint .pth dan memprediksi kelas wine."""
import csv
import math

import torch

from model import build_from_state

FEATURE_LABELS = {
    "alcohol": "Alkohol", "malic_acid": "Asam malat", "ash": "Abu (ash)",
    "alcalinity_of_ash": "Alkalinitas abu", "magnesium": "Magnesium",
    "total_phenols": "Total fenol", "flavanoids": "Flavonoid",
    "nonflavanoid_phenols": "Fenol nonflavonoid", "proanthocyanins": "Proantosianin",
    "color_intensity": "Intensitas warna", "hue": "Hue (rona)",
    "od280/od315_of_diluted_wines": "OD280/OD315 anggur encer", "proline": "Prolin",
}


class InvalidInput(ValueError):
    """Masukan fitur tidak valid."""


class WinePredictor:
    def __init__(self, model_path: str, data_path: str):
        ck = torch.load(model_path, map_location="cpu", weights_only=True)
        self.feature_names = list(ck["feature_names"])
        self.class_names = list(ck["class_names"])
        self.meta = ck["meta"]
        self.variants = {
            key: {"label": v["label"], "k": v["k"], "metrics": v["metrics"],
                  "model": build_from_state(v["k"], v["state_dict"])}
            for key, v in ck["variants"].items()
        }
        with open(data_path, encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        self.rows = [[float(v) for v in r[:13]] for r in rows]
        self.y = [int(float(r[13])) for r in rows]
        self.X = torch.tensor(self.rows, dtype=torch.float32)
        self.test_idx = set(self.meta["test_idx"])
        cols = list(zip(*self.rows))
        self.stats = [{"min": min(c), "max": max(c), "mean": sum(c) / len(c)} for c in cols]
        with torch.no_grad():
            self.embeddings = {k: self.variants[k]["model"].embed(self.X).tolist() for k in ("pca2", "lda2")}

    # ------------------------------------------------------------------ skema untuk UI
    def _presets(self):
        """Sampel nyata yang paling dekat dengan rata-rata tiap kelas (dalam ruang terstandarisasi)."""
        std = [max(math.sqrt(sum((v - s["mean"]) ** 2 for v in col) / len(col)), 1e-9)
               for s, col in zip(self.stats, zip(*self.rows))]
        presets = []
        for c in range(len(self.class_names)):
            members = [r for r, y in zip(self.rows, self.y) if y == c]
            mean = [sum(col) / len(col) for col in zip(*members)]
            best = min(members, key=lambda r: sum(((a - b) / s) ** 2 for a, b, s in zip(r, mean, std)))
            presets.append([round(v, 3) for v in best])
        return presets

    def schema(self):
        return {
            "features": [{"name": n, "label": FEATURE_LABELS.get(n, n), "min": s["min"], "max": s["max"],
                          "mean": round(s["mean"], 3)} for n, s in zip(self.feature_names, self.stats)],
            "classes": self.class_names, "presets": self._presets(),
            "methods": [{"key": k, "label": v["label"], "k": v["k"],
                         "cv5": round(v["metrics"]["cv5_sklearn"], 3)} for k, v in self.variants.items()],
            "default_method": "lda2",
        }

    def embedding_payload(self):
        return {"classes": self.class_names, "y": self.y,
                "is_test": [i in self.test_idx for i in range(len(self.y))], **self.embeddings}

    # ---------------------------------------------------------------- validasi dan prediksi
    def parse(self, features):
        if isinstance(features, dict):
            missing = [n for n in self.feature_names if n not in features]
            if missing:
                raise InvalidInput("Fitur belum lengkap: " + ", ".join(missing))
            values = [features[n] for n in self.feature_names]
        elif isinstance(features, list):
            values = features
        else:
            raise InvalidInput("Kirim 'features' berupa objek (nama fitur) atau daftar 13 angka.")
        if len(values) != len(self.feature_names):
            raise InvalidInput(f"Dibutuhkan {len(self.feature_names)} fitur, diterima {len(values)}.")
        out = []
        for n, v in zip(self.feature_names, values):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise InvalidInput(f"Nilai '{n}' harus berupa angka.")
            if v < 0:
                raise InvalidInput(f"Nilai '{n}' tidak boleh negatif.")
            out.append(float(v))
        return out

    def predict(self, features, method: str = "lda2"):
        if method not in self.variants:
            raise InvalidInput("Metode tidak dikenal: " + str(method))
        values = self.parse(features)
        x = torch.tensor([values], dtype=torch.float32)
        comparison, chosen = [], None
        with torch.no_grad():
            for key, v in self.variants.items():
                probs = torch.softmax(v["model"](x), dim=1)[0].tolist()
                idx = max(range(len(probs)), key=probs.__getitem__)
                row = {"key": key, "label": v["label"], "k": v["k"], "index": idx,
                       "name": self.class_names[idx], "confidence": round(probs[idx], 4)}
                comparison.append(row)
                if key == method:
                    chosen = (row, probs)
            projection = {k: self.variants[k]["model"].embed(x)[0].tolist() for k in ("pca2", "lda2")}
        warnings = [f"{FEATURE_LABELS.get(n, n)} ({v:g}) di luar rentang data latih "
                    f"[{s['min']:g} - {s['max']:g}]; prediksi bisa kurang andal."
                    for n, v, s in zip(self.feature_names, values, self.stats)
                    if v < s["min"] or v > s["max"]]
        row, probs = chosen
        return {
            "method": method, "method_label": row["label"],
            "predicted": {"index": row["index"], "name": row["name"]},
            "probabilities": [{"name": n, "p": round(p, 4)} for n, p in zip(self.class_names, probs)],
            "comparison": comparison, "projection": projection, "warnings": warnings,
        }
