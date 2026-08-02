# 🩺 HemoClassifier CDSS
### Sistem Pendukung Keputusan Klinis (Clinical Decision Support System) untuk Klasifikasi Status Hemoglobin Berdasarkan Ambang Batas WHO & Machine Learning

![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Skripsi%20S1%20Ready-10B981?style=for-the-badge)

---

## 📌 Tentang Proyek
**HemoClassifier CDSS** adalah sebuah aplikasi web medis berbasis kecerdasan buatan (AI) dan *Machine Learning* yang dibangun sebagai tugas akhir / Skripsi S1. Aplikasi ini dirancang untuk membantu tenaga medis (Dokter dan Analis Laboratorium) dalam mengklasifikasi status hemoglobin pasien (**Normal, Anemia, atau Polisitemia**) secara otomatis, cepat, dan akurat berdasarkan data pemeriksaan Darah Lengkap (*Complete Blood Count / CBC*).

Aplikasi ini mengintegrasikan standar medis **Ambang Batas WHO (World Health Organization)** dengan model *Machine Learning* yang telah dilatih menggunakan **8.544 data rekam medis klinis**.

---

## 🌟 Fitur Utama (Enterprise & Clinical Grade)

1. 🔐 **Sistem Autentikasi Role-Based Access Control (RBAC)**
   * **Admin Sistem**: Akses penuh ke seluruh fitur (Eksplorasi Data, Pelatihan Model AI, Hyperparameter Grid Search, Dashboard Hasil, dan Prediksi).
   * **Tenaga Medis**: Akses klinis terfokus (Pemeriksaan Pasien Tunggal, Prediksi Massal via File, Validasi Klinis, dan Unduh Laporan Medis).

2. 📊 **Eksplorasi Data & Imputasi Otomatis (Data Explorer)**
   * Visualisasi interaktif distribusi parameter darah (Hb, MCV, MCH, MCHC, RBC, PCV).
   * **Imputasi Otomatis Rumus Hematologi**: Secara pintar menghitung nilai indeks eritrosit yang hilang (MCV, MCH, MCHC) menggunakan rumus patologi klinik standar.

3. 🤖 **Multi-Model Machine Learning Workbench**
   * Membandingkan 8 algoritma AI kelas atas:
     * *Random Forest Classifier*
     * *Support Vector Machine (SVM)*
     * *K-Nearest Neighbors (KNN)*
     * *Logistic Regression*
     * *Decision Tree*
     * *Naive Bayes*
     * *Multi-Layer Perceptron (MLP Neural Network)*
     * *Gradient Boosting*

4. 🔧 **Hyperparameter Grid Search & Radar Chart**
   * Optimasi model secara mendalam dengan visualisasi *Heatmap Validation* dan *Radar Performance Chart* (Accuracy, Precision, Recall, F1-Score, ROC-AUC).

5. 🩺 **Prediksi Pasien & Cetak Laporan Resmi WHO**
   * Prediksi pasien tunggal dengan indikator keyakinan model (*Confidence Score*).
   * **Validasi Klinis**: Dokter dapat memverifikasi hasil prediksi sebelum disimpan ke Rekam Medis.
   * **Cetak Laporan Resmi Laboratorium**: Menghasilkan laporan cetak / PDF berstandar rumah sakit lengkap dengan tanda tangan pemeriksa.

6. 📑 **Prediksi Massal & Analisis Gender (Batch Prediction)**
   * Upload file **Excel (.xlsx)** atau **CSV** berisi ratusan/ribuan data pasien sekaligus.
   * Menampilkan **3 Grafik Distribusi Diagnosis Berdampingan**:
     * 🌐 Keseluruhan Pasien
     * 👨 Distribusi Diagnosis Pasien Pria
     * 👩 Distribusi Diagnosis Pasien Wanita
   * Download hasil klasifikasi massal ke dalam format Excel maupun CSV.

---

## 🛠️ Teknologi yang Digunakan
* **Frontend / UI**: [Streamlit](https://streamlit.io/) (Vanilla CSS Glassmorphism & Modern Dark Theme)
* **Backend / Data Processing**: Python, Pandas, NumPy
* **Machine Learning**: Scikit-Learn
* **Visualisasi Data**: Plotly Express, Seaborn, Matplotlib
* **Database**: SQLite3 (`hemoglobin_classifier.db` — *self-contained & serverless*)

---

## 🚀 Cara Menjalankan secara Lokal (Local Setup)

1. **Clone Repositori ini:**
   ```bash
   git clone https://github.com/mlna222/hemoclassifier-skripsi.git
   cd hemoclassifier-skripsi
   ```

2. **Install Pustaka yang Dibutuhkan:**
   Pastikan Anda menggunakan Python 3.8 atau lebih baru, lalu jalankan:
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan Aplikasi:**
   ```bash
   streamlit run app.py
   ```
   Aplikasi akan otomatis terbuka di browser pada alamat `http://localhost:8501`.

---

## 📋 Akun Demo (Default Login)
Saat aplikasi pertama kali dijalankan, sistem akan otomatis membuat akun default berikut:
| Username | Password | Role / Peran | Hak Akses |
| :--- | :--- | :--- | :--- |
| `admin` | `admin123` | Admin Sistem | Akses Penuh (Training + Grid Search + Predict) |
| `medis` | `medis123` | Tenaga Medis | Akses Klinis (Pemeriksaan Pasien & Prediksi Massal) |

---

## 🎓 Kontribusi Akademik (Skripsi)
Proyek ini disusun sebagai bagian dari penelitian Skripsi S1 untuk membuktikan bahwa penerapan *Machine Learning* dan *Clinical Decision Support System (CDSS)* dapat meningkatkan efisiensi dan akurasi skrining anemia serta polisitemia di fasilitas pelayanan kesehatan.

*Dibuat dengan 💡 dan 🩺 untuk kemajuan informatika medis Indonesia.*
