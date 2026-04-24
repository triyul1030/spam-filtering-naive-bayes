# Deskripsi

Proyek ini merupakan implementasi **klasifikasi spam menggunakan algoritma Naive Bayes** dalam MATLAB/Octave. Sistem ini dilatih untuk mengklasifikasikan pesan SMS sebagai **spam** atau **ham** (bukan spam) berdasarkan fitur teks yang diekstrak dari dataset.

---

## Pipeline

1. **Pembacaan Dataset** — Membaca file `spam.csv` yang berisi label dan teks SMS.
2. **Preprocessing Teks** — Membersihkan data teks (lowercase, menghapus karakter khusus, normalisasi spasi).
3. **Ekstraksi Fitur** — Membuat kosakata unigram dan bigram, menghapus stop words, dan membangun matriks fitur.
4. **Normalisasi TF-IDF** — Memberi bobot pada kata berdasarkan frekuensi dokumen.
5. **Klasifikasi Naive Bayes** — Melatih model dengan smoothing Laplace.
6. **Evaluasi Model** — Menggunakan 5-fold cross-validation dengan metrik akurasi, precision, recall, dan F1-score.
7. **Visualisasi** — Menampilkan confusion matrix.

---

## Dataset

Dataset yang digunakan adalah **[SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)**
- **Format**: CSV (`spam.csv`)
- **Kolom**:
  - `v1`: Label (`ham` atau `spam`)
  - `v2`: Teks pesan SMS
- **Jumlah data**: ~5.500 pesan SMS

---

## Algoritma Naive Bayes

Model Naive Bayes yang digunakan adalah **Multinomial Naive Bayes** dengan asumsi independensi antar fitur.

### Rumus Klasifikasi:
```
P(Spam|X) ∝ P(Spam) × Π P(word_i|Spam)^count(word_i)
P(Ham|X)  ∝ P(Ham)  × Π P(word_i|Ham)^count(word_i)
```

Untuk stabilitas numerik, digunakan **log-likelihood**:
```
log P(Spam|X) = log(P(Spam)) + Σ count(word_i) × log(P(word_i|Spam))
```

### Laplace Smoothing:
```
P(word|class) = (count(word, class) + α) / (total_words_in_class + α × |V|)
```
dengan α = 1 (Laplace smoothing) untuk menghindari zero probability.

---
