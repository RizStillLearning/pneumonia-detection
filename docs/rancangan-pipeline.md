# Rancangan Pipeline Eksperimen

**Judul:** Klasifikasi Pneumonia dari Citra X-Ray Dada Berbasis CNN dengan Evaluasi Explainable AI (Grad-CAM) dan Bounding Box Radiolog
**Dataset:** RSNA Pneumonia Detection Challenge (Kaggle)
**Tanggal:** 13 Desember 2026 · **Status:** disetujui, diimplementasikan di `notebooks/klasifikasi_pneumonia.ipynb` dan `src/` (17 Desember 2026)

---

## 1. Tujuan

Proyek AOL ini membangun model CNN yang mendeteksi pneumonia (Lung Opacity) dari citra X-Ray dada dengan prioritas **Recall tinggi** (false negative sesedikit mungkin) pada data yang tidak seimbang. Lalu kita menguji **secara kuantitatif** apakah heatmap Grad-CAM menunjuk ke area yang ditandai radiolog melalui bounding box di dataset RSNA.

Yang membuat proyek ini berbeda dari klasifikasi biasa adalah bagian keduanya. Bounding box **tidak dipakai saat training**. Model hanya belajar dari label gambar (pneumonia atau tidak), lalu kita memeriksa apakah "perhatian" model kebetulan jatuh di area yang sama dengan anotasi dokter.

## 2. Pertanyaan penelitian

- **RQ1. Klasifikasi.** Seberapa baik DenseNet121 mendeteksi pneumonia di RSNA, dan berapa harga Recall ≥ 90% dalam bentuk Specificity dan Precision?
- **RQ2. Lokalisasi.** Apakah heatmap Grad-CAM jatuh di dalam bounding box radiolog **lebih sering dari baseline yang naif**, misalnya heatmap rata-rata semua kotak?
- **RQ3. Analisis.** Apakah kualitas lokalisasi berbeda antara True Positive dan False Negative, antara posisi foto AP dan PA, dan antara opacity kecil dan besar? Apakah model memakai jalan pintas (shortcut) dari posisi foto (AP/PA)?

## 3. Lingkup

**Goals**
- Satu model DenseNet121 yang dilatih ulang (fine-tuning) dari bobot ImageNet, dengan input 512 px.
- Threshold yang dipilih di data validasi untuk mencapai Recall ≥ 90%.
- Evaluasi Grad-CAM vs bounding box dengan tiga metrik (Pointing Game, Energy Ratio, IoU/Dice) dan dua baseline.
- Grad-CAM++ sebagai pembanding metode XAI. Biayanya murah karena hanya inference.

**Non-goals**
- Tidak membandingkan backbone (ResNet50 dll.) karena deadline dekat.
- Tidak membangun model deteksi objek (YOLO/Faster R-CNN).
- Tidak melakukan segmentasi paru dan tidak mencari hyperparameter (grid search).
- Tidak membuat submission ke Kaggle. Test set Kaggle tidak berlabel, jadi tidak dipakai.

**Anti-goals (eksperimen dianggap gagal walaupun kodenya jalan)**
- **Bounding box ikut dipakai saat training.** Ini membuat evaluasi Grad-CAM tidak bermakna.
- **Threshold atau model dipilih dengan melihat test set.** Ini adalah kebocoran data (leakage).
- **Grad-CAM diklaim "tepat sasaran" tanpa pembanding baseline.**

## 4. Batasan

- **Waktu:** deadline dekat, jadi anggarannya 1 kali training utama (+1 opsional).
- **Hardware:** target utama Google Colab (GPU T4, 2 core CPU). Notebook juga bisa berjalan di laptop/PC sendiri (RTX 5060 8 GB, Windows).
- **Format:** satu file `.ipynb`, karena harus diunggah ke Colab.
- **Environment:** conda `deep_learning` (Python 3.12, PyTorch 2.11 + CUDA 12.8, grad-cam 1.5.7). Sudah terpasang dan sudah diuji.
- **Kecepatan terukur:** DenseNet121 di 512 px, batch 16, AMP berjalan sekitar 200 ms/step dengan VRAM puncak 5,5 GB.
- **Lokasi file besar:** cache citra (6,5 GB) disimpan di disk sementara Colab (`/content/rsna_work`) atau `~/rsna_work` di komputer sendiri, di luar OneDrive.
- **Sesi Colab bisa terputus:** checkpoint disimpan ke Google Drive setiap epoch dan training bisa dilanjutkan.
- **CPU Colab terbatas:** augmentasi dikerjakan di GPU.

## 5. Pendekatan yang dipertimbangkan

| Keputusan | Opsi | Dipilih | Alasan |
|---|---|---|---|
| Ruang lingkup | A: 1 backbone, fokus evaluasi XAI · B: 2 backbone × 2 loss (4 run) | **A** (dipilih user) | Deadline dekat. Energi dicurahkan ke evaluasi Grad-CAM, yang menjadi pembeda proyek ini. |
| Backbone | DenseNet121 · ResNet50 | **DenseNet121** | Dipakai CheXNet (Rajpurkar dkk., 2017) untuk X-Ray dada, jadi mudah dijustifikasi di laporan. |
| Penanganan imbalance | (i) BCE + `pos_weight` + tuning threshold · (ii) Focal loss · (iii) Oversampling | **(i)** | Tuning threshold adalah cara yang langsung mengatur Recall. `pos_weight` cukup satu baris tanpa hyperparameter tambahan. Focal loss menambah γ yang perlu di-tune, dan oversampling mengulang citra positif (risiko overfit, epoch lebih lama). |
| Metode XAI | Grad-CAM saja · + Grad-CAM++ · + Score-CAM | **Grad-CAM + Grad-CAM++** | Keduanya cepat. Score-CAM butuh ratusan forward pass per citra. |

## 6. Dataset

> Angka di bawah sudah diverifikasi langsung dari file yang terunduh (15 Desember 2026).

| File | Isi |
|---|---|
| `stage_2_train_images/*.dcm` | 26.684 citra DICOM, semuanya 1024×1024, 8-bit, `MONOCHROME2`, JPEG Baseline; 1 citra per pasien |
| `stage_2_train_labels.csv` | 30.227 baris: `patientId, x, y, width, height, Target`. Satu baris per kotak; citra negatif punya 1 baris dengan koordinat kosong. |
| `stage_2_detailed_class_info.csv` | 30.227 baris: `patientId, class` (3 kelas). Menjadi 26.684 baris setelah duplikat dibuang. |
| `stage_2_test_images/` | 3.000 citra **tanpa label**, tidak dipakai |

Distribusi kelas (rasio negatif : positif = 3,44):
- **Lung Opacity** (positif): 6.012 (22,5%).
- **No Lung Opacity / Not Normal** (negatif): 11.821. Citra ini abnormal tapi tidak berlabel pneumonia, sehingga menjadi contoh negatif yang sulit.
- **Normal** (negatif): 8.851.

Kotak per citra positif: 1 kotak 2.614 · 2 kotak 3.266 · 3 kotak 119 · 4 kotak 13. Luas satu kotak terhadap luas citra: median 6,2% (persentil 5–95: 1,6%–17,3%).

Posisi foto (`ViewPosition`), indikasi kuat adanya potensi shortcut:

| Posisi | Jumlah citra | Positif | Tingkat positif |
|---|---|---|---|
| AP | 12.173 | 4.664 | 38,3% |
| PA | 14.511 | 1.348 | 9,3% |

Metadata lain dari header DICOM: `PatientSex` (M 15.166, F 11.518) dan `PatientAge` (median 49; ada 5 nilai > 100 yang tidak masuk akal).

## 7. Pipeline

```
 DICOM + CSV
     │
 [T1] Tabel metadata ──► [T2] EDA
     │
 [T3] Split 70/15/15 (stratified kelas-3 × AP/PA)
     │
 [T4] Cache citra 512 px (uint8 memmap)
     │
 [T5] Training DenseNet121 ──(best.pt, history)
     │
 [T6] Pilih threshold di VALIDASI (Recall ≥ 0,90)
     │
     ├──► [T7] Evaluasi klasifikasi di TEST ──► RQ1
     │
     └──► [T8] Grad-CAM / Grad-CAM++ di citra positif TEST
               vs bounding box + baseline ──► RQ2
                    │
               [T9] Analisis strata & visualisasi ──► RQ3
```

### T1 — Tabel metadata (satu baris per pasien)
- Kelompokkan `train_labels` per `patientId`. Hasilnya: `target`, `n_boxes`, `boxes` (daftar `x, y, w, h` dalam piksel 1024).
- Gabungkan dengan `detailed_class_info` setelah `drop_duplicates`, menghasilkan kolom `class3`.
- Baca header DICOM dengan `stop_before_pixels=True` untuk mengambil `ViewPosition`, `PatientSex`, dan `PatientAge`. Umur yang tidak masuk akal (> 100) dijadikan NaN. Kolom ini hanya dipakai untuk analisis.
- **Pemeriksaan wajib (assert):**
  - jumlah pasien unik sesuai;
  - `target == 1` ⇔ `class3 == "Lung Opacity"` ⇔ `n_boxes ≥ 1`;
  - semua citra berukuran 1024×1024 dengan `MONOCHROME2`.
- Simpan sebagai `outputs/metadata.csv`.

### T2 — EDA (untuk laporan)
- Distribusi 3 kelas dan rasio imbalance biner.
- Proporsi positif per `ViewPosition`. Ini indikasi awal adanya shortcut.
- Jumlah kotak per citra, distribusi luas kotak, dan heatmap posisi semua kotak.
- Contoh citra beserta bounding box-nya.

### T3 — Split
- Pembagian 70/15/15 untuk train/val/test (±18.680 / 4.000 / 4.000), stratified pada `class3 + ViewPosition`, `random_state = 42`.
- Karena satu citra mewakili satu pasien, tidak ada kebocoran antar-pasien.
- Simpan sebagai `outputs/splits.csv`. **Test set tidak disentuh sampai T7.**

### T4 — Preprocessing & cache
- Baca DICOM (sudah 8-bit), resize 1024 → 512 dengan `cv2.INTER_AREA`, lalu simpan ke satu file memmap `uint8 [N, 512, 512]` di folder cache (6,5 GB). Proses diparalelkan dengan multithreading, dan header DICOM dibaca sekaligus.
- Koordinat kotak dikali 0,5 agar sesuai skala 512.
- Saat dimuat: nilai piksel dibagi 255, diulang menjadi 3 channel, lalu dinormalisasi dengan mean/std ImageNet.

### T5 — Training
- **Model:** `torchvision.models.densenet121(weights=IMAGENET1K_V1)`. Lapisan `classifier` diganti dengan `Linear(1024, 1)`. Semua layer ikut dilatih.
- **Loss:** `BCEWithLogitsLoss(pos_weight = N_neg / N_pos)` dari data train (≈ 3,4).
- **Optimizer:** AdamW (lr 1e-4, weight decay 1e-4), warmup linear 1 epoch lalu cosine decay.
- **Batch dan presisi:** batch 16 dengan AMP fp16.
- **Durasi:** maksimal 15 epoch, early stopping dengan patience 4.
- **Augmentasi (train saja):** `RandomAffine` (rotasi ±10°, translasi ±5%, skala 0,9–1,1) dan ColorJitter brightness/contrast 0,1. **Tanpa horizontal flip**, supaya anatomi tetap realistis (jantung di kiri).
- **Pemilihan checkpoint:** berdasarkan **val AUPRC**, karena AUPRC lebih peka terhadap performa kelas minoritas daripada AUROC.
- **Log per epoch:** train loss, val loss, val AUROC, val AUPRC, dan val Recall@0,5. Disimpan ke `outputs/history.csv`; model terbaik ke `outputs/checkpoints/best.pt`.
- **Seed:** tetap (42).
- **Run 2 (opsional, jika waktu cukup):** identik tetapi **tanpa `pos_weight`**. Gunanya untuk menunjukkan efek penanganan imbalance terhadap Recall pada threshold 0,5.

### T6 — Pemilihan threshold (data validasi saja)
- **Threshold utama `t*`:** threshold **tertinggi** yang menghasilkan Recall validasi ≥ 0,90.
- **Pembanding:** `t = 0,5` dan threshold yang memaksimalkan F2.
- Simpan sebagai `outputs/threshold.json`. Threshold ini dipakai tanpa perubahan di test.

### T7 — Evaluasi klasifikasi (test) → RQ1
- **Metrik global:**
  - AUROC dan AUPRC. AUPRC dibandingkan dengan nilai acak, yaitu prevalensi ≈ 0,225.
  - Pada `t*`: Recall (Sensitivity), Specificity, Precision, NPV, F1, F2, dan confusion matrix.
- **Interval kepercayaan:** CI 95% dengan bootstrap 1.000 kali.
- **Analisis per kelompok:**
  - Recall untuk AP vs PA.
  - Tingkat false positive di kelas *Normal* vs *No Lung Opacity / Not Normal*.
- **Baseline metadata:** regresi logistik dengan input `ViewPosition` + jenis kelamin + umur (dilatih di train, diuji di test). AUROC-nya menunjukkan seberapa besar sinyal yang tersedia tanpa melihat citra sama sekali. CNN harus jauh di atasnya.

### T8 — Evaluasi Grad-CAM vs bounding box (test) → RQ2

**Subset.** Semua citra **positif** di test (±900 citra). CAM dihitung untuk logit positif (`BinaryClassifierOutputTarget(1)`), apa pun prediksinya. Setiap citra diberi label TP atau FN berdasarkan `t*`.

**Pengaturan CAM**
- Target: peta fitur blok konvolusi terakhir **setelah ReLU** (16×16), di-upsample ke 512×512 dan dinormalisasi 0–1 per citra. Versi awal rancangan memakai output norm5 sebelum ReLU; diubah karena rumus Grad-CAM++ mengasumsikan peta fitur tidak negatif.
- Metode: **Grad-CAM** (utama) dan **Grad-CAM++** (pembanding), ditulis langsung dari rumus. Grad-CAM dicocokkan dengan library `pytorch-grad-cam` di dalam notebook.
- Grad-CAM++ tidak memakai library karena `eps = 1e-6` di library lebih besar daripada kuadrat gradien DenseNet121 (median sekitar 4e-9 pada uji cepat), sehingga heatmap bergeser sampai 0,12.

**Ground truth.** Mask biner `M` berupa gabungan (union) semua kotak pada citra itu, dalam skala 512.

**Metrik per citra**

| Metrik | Definisi | Catatan |
|---|---|---|
| Pointing Game | 1 jika piksel dengan nilai CAM tertinggi berada di dalam `M` | Hasilnya hit rate (%) |
| Energy Ratio | Σ(CAM · M) / Σ(CAM) | Metrik utama. Bandingkan dengan luas M / luas citra. |
| IoU, Dice | CAM dibinerkan pada ≥ 0,5, lalu dibandingkan dengan `M` | Ditambah kurva IoU terhadap threshold 0,1–0,9 untuk menghindari cherry-picking threshold |

Jika CAM bernilai nol semua, Energy Ratio diberi nilai 0 dan jumlahnya dicatat.

**Baseline** (dihitung dengan metrik yang sama)
- **B1 Uniform:** peta rata. Pointing Game dan Energy Ratio-nya sama dengan luas M / luas citra.
- **B2 Prior:** rata-rata semua mask kotak di **train split**. Peta yang sama dipakai untuk semua citra. Kalau Grad-CAM tidak mengalahkan B2, berarti "perhatian" model tidak spesifik per citra.

**Uji statistik (berpasangan per citra)**
- Wilcoxon signed-rank untuk Energy Ratio dan IoU (Grad-CAM vs B2, Grad-CAM vs Grad-CAM++).
- McNemar untuk Pointing Game.
- Laporkan median dan IQR.

### T9 — Analisis & visualisasi → RQ3
- **Perbandingan per kelompok** (metrik T8):
  - TP vs FN;
  - AP vs PA;
  - 1 kotak vs ≥ 2 kotak (bilateral);
  - kuartil luas kotak.
- **Korelasi:** Spearman antara probabilitas model dan Energy Ratio.
- **Kualitatif:** grid overlay CAM + kotak untuk TP dengan skor tinggi dan rendah, FN, FP dari kelas *Normal*, dan FP dari kelas *Not Normal*.
- **Proxy shortcut (opsional):** fraksi energi CAM di pita tepi citra (10% terluar), tempat marker atau teks biasanya berada, dibandingkan antara AP dan PA.
- **Gambar untuk laporan:**
  - distribusi kelas;
  - kurva training;
  - kurva ROC dan PR beserta titik operasinya;
  - confusion matrix;
  - histogram Energy Ratio (Grad-CAM vs B1 vs B2);
  - grid overlay.

## 8. Struktur file

Struktur folder terbaru ada di [README.md](../README.md). Pipeline yang sama tersedia dalam dua bentuk:
- `notebooks/klasifikasi_pneumonia.ipynb`: seluruh langkah dalam satu file untuk Google Colab. Hasilnya disimpan di `hasil/`.
- `src/`: kode modular yang dijalankan dari command line. Hasilnya disimpan di `outputs/`.

Rancangan di atas ditulis untuk notebook versi pertama (`pneumonia_rsna_colab.ipynb`), yang sudah tidak dipakai. Perbedaan pada versi sekarang:
- Cache berupa file PNG di `~/rsna_png`, dan augmentasi memakai `torchvision.transforms.v2` di CPU.
- Learning rate memakai `CosineAnnealingLR` tanpa warmup.
- Grad-CAM dan Grad-CAM++ memakai library `pytorch-grad-cam`.
- Tanpa kurva IoU, analisis energi di tepi citra, NPV, dan threshold F2 maksimum.
- Skenario tanpa `pos_weight` dijalankan dengan `USE_POS_WEIGHT = False` di notebook, atau `--no-pos-weight` di `src/`.

## 9. Estimasi waktu komputasi

| Tahap | RTX 5060 (terukur) | Colab T4 (perkiraan, belum diukur) |
|---|---|---|
| T1 cache 26.684 DICOM | 1,5 menit | 5–15 menit |
| T5 training, maksimal 15 epoch | 205 ms/step, ±4,5 menit/epoch, ±70 menit | ±2–4 jam |
| T7–T9 evaluasi | beberapa menit | < 15 menit |

## 10. Risiko & keterbatasan (dibahas di laporan)

- **Bounding box itu kasar.** Kotak persegi menutupi opacity yang bentuknya tidak beraturan, jadi IoU secara alami rendah. Karena itu Energy Ratio dan Pointing Game dijadikan metrik utama.
- **Resolusi CAM 16×16 terbatas.** Opacity kecil sulit ditunjuk dengan presisi.
- **Satu run, satu seed.** CI bootstrap hanya mencakup variasi sampel test, tidak mencakup variasi training.
- **Label RSNA mengandung noise.** Ada variasi antar-radiolog.
- **Bukan validasi klinis.** Hasilnya tidak boleh diklaim siap dipakai di rumah sakit.

## 11. Keputusan yang diambil

**Oleh user**
- Satu backbone, karena deadline dekat.
- Satu file notebook untuk Google Colab, training dengan CUDA.

**Usulan perancang (bisa dikoreksi)**
- DenseNet121, input 512 px.
- BCE + `pos_weight` + threshold untuk Recall ≥ 0,90.
- Split 70/15/15.
- Checkpoint dipilih berdasarkan val AUPRC.
- Tanpa horizontal flip.
- Grad-CAM++ sebagai pembanding.
- Baseline B1/B2 dan baseline metadata.

## 12. Diserahkan ke implementasi
- Detail kode, nama fungsi, dan gaya plot.
- Nilai `num_workers` DataLoader.
- Cara menampilkan progress.
- Perbaikan kecil jika ternyata angka dataset (T1) berbeda dari dokumentasi, selama tidak mengubah desain di atas.
