# Klasifikasi Pneumonia dari X-Ray Dada dengan Evaluasi Grad-CAM

Proyek ini melatih DenseNet121 untuk mendeteksi pneumonia dari X-ray dada, lalu memeriksa apakah heatmap Grad-CAM menunjuk ke area yang sama dengan bounding box dari dokter radiologi. Model bisa dicoba lewat aplikasi Streamlit.

![Tampilan aplikasi](docs/tampilan-aplikasi.png)

Bounding box tidak dipakai saat training. Model hanya belajar dari label citra (pneumonia atau tidak), dan bounding box baru dipakai di akhir untuk menilai heatmap.

## Hasil

Semua nilai berasal dari 4.003 citra test. Threshold 0,285 dipilih pada data validation supaya Recall minimal 90%.

| Metrik klasifikasi | Nilai | Interval kepercayaan 95% |
|---|---|---|
| AUROC | 0,884 | 0,871 – 0,896 |
| AUPRC | 0,694 | 0,661 – 0,725 |
| Recall | 91,4% | 89,4% – 93,1% |
| Specificity | 67,3% | 65,7% – 68,9% |
| Precision | 44,8% | 42,7% – 47,1% |

Sebagai pembanding, regresi logistik yang hanya memakai posisi foto, jenis kelamin, dan umur mendapat AUROC 0,708.

| Metode heatmap | Pointing Game | Energy Ratio | IoU |
|---|---|---|---|
| Grad-CAM | 76,9% | 0,380 | 0,290 |
| Grad-CAM++ | 80,3% | 0,364 | 0,293 |
| Prior (rata-rata posisi kotak di data train) | 56,2% | 0,234 | 0,266 |
| Uniform (heatmap rata) | 11,3% | 0,088 | 0,088 |

Grad-CAM lebih baik daripada Prior pada Pointing Game dan Energy Ratio (p < 0,001), tetapi tidak berbeda signifikan pada IoU (p = 0,36).

## Menjalankan aplikasi

Proyek ini diuji dengan Python 3.12. Aplikasi bisa berjalan tanpa GPU.

```
git clone https://github.com/RizStillLearning/pneumonia-detection.git
cd pneumonia-detection
python -m venv venv
venv\Scripts\activate
pip install -r app/requirements.txt
streamlit run app/app.py
```

Di Linux atau macOS, ganti baris keempat dengan `source venv/bin/activate`. Aplikasi terbuka di http://localhost:8501. Penjelasan lebih lengkap ada di [app/README.md](app/README.md).

## Melatih dan mengevaluasi ulang

Training dan evaluasi membutuhkan GPU NVIDIA. Pasang PyTorch versi CUDA terlebih dahulu, lalu library lainnya:

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Siapkan akses dataset seperti dijelaskan di [data/README.md](data/README.md), kemudian jalankan dari folder utama proyek:

```
python -m src.train
python -m src.evaluate
python -m src.evaluate_gradcam
```

Pilihan tambahan untuk ketiga perintah:

- `--quick-test` memakai 1.500 citra dan 2 epoch untuk memastikan kode berjalan. Hasilnya tidak dipakai untuk laporan.
- `--no-pos-weight` menjalankan skenario tanpa penanganan data tidak seimbang. Hasilnya disimpan di `outputs_tanpa_pos_weight/`.

Perintah `src.train` tanpa pilihan tambahan akan menimpa model di `outputs/models/`. Pengaturan lain, seperti learning rate dan target Recall, ada di [config/config.yaml](config/config.yaml).

Model di repository ini dilatih dengan [notebooks/klasifikasi_pneumonia.ipynb](notebooks/klasifikasi_pneumonia.ipynb). Notebook itu berisi seluruh langkah yang sama dalam satu file, termasuk eksplorasi data, dan bisa dijalankan di Google Colab.

## Struktur folder

```
pneumonia-detection/
├── app/            aplikasi Streamlit
├── config/         pengaturan training dan evaluasi
├── data/           penjelasan dataset (citra tidak disertakan)
├── docs/           rancangan eksperimen dan gambar
├── notebooks/      notebook eksplorasi, training, dan evaluasi
├── outputs/
│   ├── models/     model terlatih dan threshold
│   ├── logs/       tabel hasil evaluasi
│   └── plots/      grafik dan contoh heatmap
├── report/         laporan dan slide presentasi
└── src/
    ├── data_loader.py         membaca dataset, membagi data, DataLoader
    ├── transforms.py          preprocessing dan augmentasi
    ├── model.py               arsitektur DenseNet121
    ├── train.py               training
    ├── evaluate.py            threshold dan metrik klasifikasi
    ├── gradcam.py             heatmap dan metrik lokalisasi
    ├── evaluate_gradcam.py    perbandingan heatmap dengan bounding box
    └── utils.py               membaca konfigurasi
```

## Keterbatasan

- Sekitar 33% citra tanpa pneumonia ikut ditandai positif. Sebagian besar berasal dari paru yang tidak normal karena penyebab lain.
- Recall pada foto PA (74,3%) jauh lebih rendah daripada foto AP (96,3%).
- Model hanya dilatih satu kali dengan satu seed dan belum diuji pada data dari rumah sakit lain.
- Aplikasi ini dibuat untuk pembelajaran dan tidak boleh dipakai untuk diagnosis.

## Tim

- [Nama anggota 1] – [NIM]
- [Nama anggota 2] – [NIM]
- [Nama anggota 3] – [NIM]

## Referensi

- Dataset: [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge)
- Huang et al. (2017). Densely Connected Convolutional Networks. CVPR.
- Rajpurkar et al. (2017). CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225.
- Selvaraju et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.
- Chattopadhay et al. (2018). Grad-CAM++: Generalized Gradient-based Visual Explanations for Deep Convolutional Networks. WACV.

Kode dirilis dengan lisensi [MIT](LICENSE). Dataset mengikuti aturan kompetisi di Kaggle.
