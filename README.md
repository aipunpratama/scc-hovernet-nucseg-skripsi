# Pruning Terstruktur HoVer-Net pada NucSeg

Repositori ini berisi kode penelitian skripsi tentang **class-aware structured pruning pada encoder HoVer-Net**, dengan NucSeg sebagai dataset evaluasi. Eksperimen membandingkan model baseline tanpa pruning, magnitude-based pruning, dan class-aware pruning pada rasio 30%, 50%, dan 70%, termasuk fine-tuning dan evaluasi per kelas.

Repositori ini **bukan** salinan lengkap pipeline Histo-Miner. Kode segmenter MMSegmentation, analisis fitur jaringan, visualisasi QuPath, dan klasifikasi respons imunoterapi tidak termasuk ruang lingkup penelitian ini. Kode HoVer-Net yang diperlukan untuk training dan inferensi tetap disertakan.

## Isi repositori

- `scripts/kaggle/hovernet_class_aware_pruning.ipynb` — alur eksperimen Kaggle.
- `scripts/pruning/` — pruning magnitude/class-aware, fine-tuning, dan evaluasi.
- `scripts/dataset/create_patient_split.py` — membuat manifest split berdasarkan pasien.
- `scripts/audit_check.py` — memeriksa konsistensi konfigurasi pipeline pruning.
- `src/models/hover_net/` — kode HoVer-Net yang digunakan oleh eksperimen.
- `tests/` — pengujian metrik evaluasi.

## Data dan menjalankan eksperimen

Dataset tidak disertakan di GitHub. Unduh rilis NucSeg yang sesuai dari [Zenodo](https://zenodo.org/records/15973142) dan ikuti ketentuan lisensinya. Untuk membangun split lokal, letakkan data pada struktur yang diharapkan oleh `scripts/dataset/create_patient_split.py`, termasuk `Dataset/NucSeg_PatientID.csv`, lalu jalankan:

```bash
pip install numpy pandas
python scripts/dataset/create_patient_split.py
```

Skrip menghasilkan `train.txt`, `val.txt`, `test.txt`, dan `patient_split.json` di `Dataset/NucSeg/splits/`. Dataset dan berkas hasil eksperimen diabaikan oleh Git.

Untuk Kaggle, notebook meng-clone branch `main` langsung dari repo publik ini dan mengunduh bobot pretrained dari [GitHub Release `pretrained-weights-v1`](https://github.com/aipunpratama/scc-hovernet-nucseg-skripsi/releases/tag/pretrained-weights-v1). Aktifkan Internet agar kode dan bobot dapat diunduh. Tambahkan dataset NucSeg sebagai Kaggle Input privat (atau gunakan variabel opsional `NUCSEG_SPLITS_DIR` untuk mengarahkan manifest `splits/` dari dataset terpisah berukuran ~368 KB tanpa mengunggah ulang `NucSeg.zip`); bobot tidak perlu diunggah sebagai Kaggle Input. Notebook memverifikasi SHA-256 bobot dan jumlah patch split (`5056 / 1012 / 748`) sebelum training. Backbone ResNet-50 selalu digunakan; bobot pretrained ImageNet wajib untuk baseline final sesuai protokol penelitian. Aktifkan GPU Kaggle.

## Tes

```bash
pip install -r requirements-test.txt
```

Linux/macOS:

```bash
PYTHONPATH=src/models/hover_net python -m pytest
```

PowerShell:

```powershell
$env:PYTHONPATH = "src\models\hover_net"
python -m pytest
```

## Atribusi dan lisensi

`src/models/hover_net/` berisi fork SCC-HoVerNet yang sebelumnya digunakan oleh [Histo-Miner](https://github.com/bozeklab/histo-miner), dan berasal dari [upstream HoVer-Net](https://github.com/vqdang/hover_net). README serta lisensi asli HoVer-Net tetap disertakan di folder tersebut. Lisensi dan atribusi repositori ini tercantum di `LICENSE.md`. Dataset NucSeg memiliki ketentuan lisensi tersendiri. Jangan menganggap satu lisensi berlaku otomatis untuk semua komponen pihak ketiga.
