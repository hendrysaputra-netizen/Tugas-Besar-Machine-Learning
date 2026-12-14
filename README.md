# WineLab: Klasifikasi Wine dengan PCA, LDA, dan Logistic Regression (PyTorch)

Tugas Besar Machine Learning Part 3, Teknik Informatika, Universitas Indraprasta PGRI.
Penulis: Hendry Saputra Hasan (NPM 202343501412).

Aplikasi web yang memprediksi kelas wine (3 kultivar) dari 13 hasil analisis kimia. Proyek ini
**melanjutkan Tugas Besar Part 2** (reduksi dimensi PCA, t-SNE, LDA dan Logistic Regression pada dataset
Wine): pipeline Part 2 diimplementasikan ulang sebagai model PyTorch dan disimpan ke `models/wine_model.pth`
agar dapat dimuat langsung oleh aplikasi.

## Fitur

- Form 13 fitur kimia dengan tombol contoh per kelas dan pemeriksaan rentang nilai.
- Pilihan metode: tanpa reduksi, PCA 2 komponen, PCA variance 80%, PCA variance 95%, atau LDA 2 komponen.
- Probabilitas tiap kelas, perbandingan prediksi semua metode, dan peta data PCA/LDA 2D dengan posisi sampel pengguna.
- Halaman **Hasil Analisis (Part 2)**: kualitas pemisahan kelas, simulasi variance, dan verifikasi PyTorch vs scikit-learn.
- REST API dan 19 tes otomatis (pytest).

## Alur sistem

```mermaid
flowchart LR
    A[load_wine<br/>178 sampel, 13 fitur] --> B[ml/train_wine.py]
    B --> C[StandardScaler]
    C --> D{Reduksi dimensi}
    D -->|PCA / LDA / tanpa| E[Softmax Regression<br/>PyTorch]
    E --> F[(models/wine_model.pth)]
    B --> G[reports/<br/>tabel dan grafik]
    F --> H[inference.py]
    H --> I[Flask: UI + REST API]
    G --> I
```

## Metodologi

| Tahap | Penerapan |
|---|---|
| Data | `sklearn.datasets.load_wine`: 178 sampel, 13 fitur, 3 kelas (59 / 71 / 48) |
| Split | 70% latih (124) dan 30% uji (54), stratified, seed 42 (sama dengan Part 2) |
| Praproses | StandardScaler yang dipasang hanya pada data latih |
| Reduksi | PCA (2 komponen, variance 80% = 5 komponen, variance 95% = 10 komponen) dan LDA (2 komponen), semuanya dipasang pada data latih |
| Model | Logistic Regression multikelas di PyTorch (cross-entropy + L2, optimizer L-BFGS), setara `LogisticRegression(C=1)` |
| Verifikasi | Akurasi sama dengan scikit-learn di semua varian, selisih probabilitas maksimal kurang dari 0,002 |

## Hasil

| Varian | Dimensi | Akurasi uji | CV-5 |
|---|---|---|---|
| Tanpa reduksi | 13 | 98,1% | 98,3% |
| PCA 2 komponen | 2 | 94,4% | 95,5% |
| PCA variance 80% | 5 | 100,0% | 97,8% |
| PCA variance 95% | 10 | 98,1% | 98,3% |
| LDA 2 komponen | 2 | 98,1% | 98,3% |

Kualitas pemisahan kelas pada 2D (semua data):

| Metode | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|
| PCA | 0,526 | 0,639 | 298,0 |
| t-SNE | 0,563 | 0,562 | 544,7 |
| **LDA** | **0,663** | **0,448** | **577,9** |

LDA memisahkan kelas paling baik karena memakai label kelas. Akurasi uji 100% pada PCA 80% kemungkinan karena
pembagian data (hanya 54 sampel uji), jadi gunakan CV-5 sebagai pegangan. Analisis lengkap ada di halaman `/evaluasi`.

## Keterbatasan

- Dataset kecil (178 sampel), sehingga akurasi uji sangat sensitif terhadap pembagian data.
- t-SNE tidak punya `transform()` untuk data baru, jadi tidak tersedia untuk prediksi. Hasilnya juga stokastik
  dan dapat sedikit berbeda antar versi library (Colab vs komputer lokal).
- Prediksi hanya andal untuk nilai di dalam rentang data latih; aplikasi memberi peringatan di luar rentang.
- Aplikasi untuk keperluan belajar pada dataset klasik, bukan penentu mutu wine sebenarnya.

## Struktur proyek

```
app.py                 aplikasi Flask (UI + API)
inference.py           pemuat checkpoint dan prediksi
model.py               WinePipeline (scaler + proyeksi + Logistic Regression)
models/wine_model.pth  model hasil training (diunduh dari Colab)
data/wine.csv          dataset untuk visualisasi
ml/train_wine.py       training, verifikasi, pembuatan laporan
reports/               metrics.json dan grafik
templates/ static/     antarmuka pengguna
tests/                 pytest
train_colab.ipynb      notebook Google Colab
```

## Menjalankan aplikasi

```
python -m venv venv
venv\Scripts\activate          (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:5000. Menjalankan tes: `python -m pytest -q`.

## Melatih ulang model

Lewat Google Colab: unggah `train_colab.ipynb`, pilih Runtime > Run all, lalu `wine_model.pth` terunduh otomatis.
Lewat komputer sendiri: `python ml/train_wine.py` (butuh scikit-learn, pandas, matplotlib).
Timpa `models/wine_model.pth` dengan hasilnya.

## Contoh API

```
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" ^
     -d "{\"features\": [13.2,2.77,2.51,18.5,96,1.9,0.55,0.5,0.77,5.4,0.74,1.6,640], \"method\": \"lda2\"}"
```

`features` boleh berupa daftar 13 angka (urutan fitur dataset) atau objek dengan nama fitur.
Respons: `predicted`, `probabilities`, `comparison` (semua metode), `projection`, `warnings`.

## Sumber data

Wine Dataset (UCI Machine Learning Repository), dimuat lewat `sklearn.datasets.load_wine`.
