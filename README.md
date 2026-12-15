# INSIGHTLY – ML Analytics Dashboard (Streamlit)
Aplikasi web Supervised (Random Forest, Decision Tree, KNN, Logistic/Linear Regression) dan
Unsupervised Learning (K-Means, Agglomerative, DBSCAN, Gaussian Mixture) tanpa menulis kode.

## Menjalankan lokal
    pip install -r requirements.txt
    streamlit run app.py

## Penggunaan
1. Upload CSV (maks 5 MB, 5.000 baris, 30 variabel) – contoh: `sample_dataset.csv`
2. Supervised: pilih target (mis. `Segment`), prediktor, algoritma, split, lalu Jalankan.
3. Unsupervised: pilih fitur numerik (mis. Age, Annual Income, Spending Score), algoritma, Jalankan.
4. Results: ringkasan + download CSV.

## Deploy
Push ke GitHub → https://share.streamlit.io → pilih repo, main file `app.py`.

## Anggota & pembagian tugas
(isi nama anggota dan tugas masing-masing; ubah juga list `TEAM` di app.py)

## Struktur folder
- `app.py` – aplikasi utama
- `assets/` – gambar dari desain (ilustrasi, avatar, ikon, header) – **wajib ikut di-upload**
- `.streamlit/config.toml` – tema terang – **wajib ikut di-upload**
- `sample_dataset.csv`, `requirements.txt`
