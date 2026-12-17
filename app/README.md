# Aplikasi Deteksi Pneumonia

Aplikasi Streamlit untuk mencoba model pada satu foto X-ray dada.

## Cara menjalankan

Jalankan dari folder utama proyek, bukan dari dalam folder `app/`:

```
pip install -r app/requirements.txt
streamlit run app/app.py
```

Aplikasi memakai GPU jika tersedia. Jika tidak, aplikasi berjalan di CPU.

## Cara memakai

1. Unggah foto X-ray dada tampak depan dalam format PNG, JPG, atau DICOM (`.dcm`).
2. Baca hasilnya di sebelah kiri. Skor di atas batas berarti terindikasi pneumonia.
3. Lihat heatmap di sebelah kanan. Warna terang adalah area yang paling memengaruhi skor.
4. Ganti metode (Grad-CAM atau Grad-CAM++) dan atur ketebalan heatmap jika perlu.

File yang diunggah hanya diproses di memori dan tidak disimpan oleh aplikasi.

## Alur pemrosesan

1. File dibaca menjadi citra grayscale 8-bit.
2. Citra diubah menjadi 512x512 dan dinormalisasi, sama seperti data test.
3. DenseNet121 menghitung skor pneumonia.
4. Skor dibandingkan dengan threshold di `outputs/models/threshold.json`.
5. Heatmap dibuat dari lapisan konvolusi terakhir, lalu ditumpuk di atas citra asli.

## File yang dibutuhkan

| File | Isi |
|---|---|
| `outputs/models/best_model.pt` | Bobot model |
| `outputs/models/threshold.json` | Threshold hasil `src/evaluate.py` |
| `outputs/logs/metrik_test.csv` | Metrik yang ditampilkan di aplikasi |

## Batasan

- Aplikasi tidak memeriksa apakah foto yang diunggah benar-benar X-ray dada. Foto lain tetap mendapat skor, tetapi skornya tidak bermakna.
- Aplikasi ini dibuat untuk pembelajaran dan tidak menggantikan diagnosis dokter.
