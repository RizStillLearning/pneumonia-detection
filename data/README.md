# Dataset

Proyek ini memakai [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) dari Kaggle. Citra tidak disertakan di repository karena ukurannya besar dan penggunaannya terikat aturan kompetisi di Kaggle.

## Cara mendapatkan dataset

1. Buat akun Kaggle, lalu setujui aturan di [halaman rules](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge/rules).
2. Buat API token di [halaman pengaturan Kaggle](https://www.kaggle.com/settings), lalu simpan di environment variable `KAGGLE_API_TOKEN` atau file `~/.kaggle/access_token`.
3. Jalankan `python -m src.train`. Dataset (sekitar 4 GB) diunduh otomatis ke folder cache `kagglehub`, dan citra PNG hasil konversi disimpan di `~/rsna_png`.

Kalau dataset sudah diunduh manual, ekstrak ke `data/raw/` dan ubah `config/config.yaml`:

```yaml
data:
  raw_dir: data/raw
  png_dir: data/processed
```

## Isi dataset

| File | Isi |
|---|---|
| `stage_2_train_images/` | 26.684 citra DICOM berukuran 1024x1024, satu citra per pasien |
| `stage_2_train_labels.csv` | Label dan koordinat bounding box, satu baris per kotak |
| `stage_2_detailed_class_info.csv` | Kelas citra dalam tiga kategori |
| `stage_2_test_images/` | 3.000 citra tanpa label, tidak dipakai |

| Kelas | Label | Jumlah |
|---|---|---|
| Lung Opacity | Positif | 6.012 (22,5%) |
| No Lung Opacity / Not Normal | Negatif | 11.821 (44,3%) |
| Normal | Negatif | 8.851 (33,2%) |

## Preprocessing

- Citra diperkecil menjadi 512x512 dan disimpan sebagai PNG.
- Posisi foto (AP atau PA), jenis kelamin, dan umur diambil dari file DICOM untuk analisis.
- Data dibagi menjadi 18.678 train, 4.003 validation, dan 4.003 test. Pembagian dibuat seimbang berdasarkan kelas dan posisi foto.
