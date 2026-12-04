# BAPENDA REVENUE ANALYTICS

Aplikasi web Data Mining dan Business Intelligence untuk **Badan Pendapatan Daerah (BAPENDA) Provinsi Lampung** menggunakan Python, Streamlit, dan Scikit-learn.

## Struktur Project

```text
bapenda-revenue-analytics/
├── app.py
├── requirements.txt
├── README.md
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Dataset.py
│   ├── 3_Preprocessing.py
│   ├── 4_KMeans_Clustering.py
│   ├── 5_Analisis_Cluster.py
│   ├── 6_Analisis_Pendapatan.py
│   ├── 7_Prediksi.py
│   ├── 8_Evaluasi.py
│   ├── 9_Laporan.py
│   └── 10_Riwayat.py
├── utils/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── clustering.py
│   ├── evaluation.py
│   ├── visualization.py
│   ├── prediction.py
│   ├── export.py
│   ├── sidebar.py
│   └── theme.py
└── data/
```

## Cara Menjalankan Secara Lokal

1. Pastikan virtual environment aktif dan library terpasang:
   ```bash
   .venv/bin/pip install -r requirements.txt
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   .venv/bin/streamlit run app.py
   ```
3. Buka `http://localhost:8501` di browser, lalu unggah dataset asli (CSV, Excel, atau JSON) pada menu **2_Dataset**.

