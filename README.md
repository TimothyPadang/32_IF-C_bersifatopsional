# Prediksi Harga Mobil Bekas di Indonesia Menggunakan Regresi Linear

Proyek Akhir **Praktikum Data Science — Kelas IF-C**  
**Kelompok 32 (`Bersifat Opsional`)**

Repositori ini berisi rangkaian analisis data dan pemodelan *machine learning* (regresi terawasi) untuk mengestimasi harga penawaran mobil bekas di Indonesia berdasarkan karakteristik dan kelengkapan fitur kendaraan. Seluruh alur pengerjaan disusun mengikuti kerangka kerja **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*) dengan penerapan *pipeline* bebas kebocoran data (*data leakage*).

---

## Daftar Isi

- [Latar Belakang dan Tujuan](#latar-belakang-dan-tujuan)
- [Dataset](#dataset)
- [Struktur Repositori](#struktur-repositori)
- [Metodologi dan Alur Pengerjaan](#metodologi-dan-alur-pengerjaan)
- [Hasil Pemodelan dan Evaluasi](#hasil-pemodelan-dan-evaluasi)
- [Keterbatasan Data dan Model](#keterbatasan-data-dan-model)
- [Cara Menjalankan Proyek](#cara-menjalankan-proyek)

---

## Latar Belakang dan Tujuan

Harga penawaran mobil bekas di Indonesia sangat bervariasi antar-*listing* karena dipengaruhi oleh merek, model, tahun produksi, jarak tempuh (*mileage*), jenis transmisi, serta kelengkapan fitur kendaraan. Variasi tersebut membuat penjual berisiko memasang harga yang kurang proporsional dan menyulitkan calon pembeli dalam menilai kewajaran suatu penawaran.

| Aspek | Rumusan |
|---|---|
| **Tujuan Bisnis** | Memberikan estimasi harga penawaran mobil bekas berdasarkan karakteristik kendaraan. |
| **Tujuan Data Mining** | Pemodelan regresi terawasi (*supervised regression*) dengan target `price (Rp)`. |
| **Pertanyaan Bisnis** | Seberapa baik karakteristik mobil yang tersedia dapat digunakan untuk memperkirakan harga penawaran mobil bekas? |
| **Model Pembanding** | *Ordinary Least Squares* (OLS) sebagai *baseline*, dibandingkan dengan **Ridge Regression (L2)** dan **Lasso Regression (L1)** melalui *5-fold cross-validation*. |

### Target Keberhasilan (Data Testing)

1. **MAPE** $\le 10\%$ (rata-rata persentase kesalahan prediksi tidak melebihi 10% dari harga aktual).
2. **$R^2$ Testing** $\ge 0{,}80$ (model mampu menjelaskan minimal 80% variasi harga pada data *testing*).
3. **Proporsi Prediksi dalam $\pm 10\%$** $\ge 70\%$ (minimal 70% observasi *testing* diprediksi dengan selisih maksimal 10% dari harga aktual).
4. **Metrik Pendukung:** MSE, RMSE, dan MAE dalam satuan Rupiah.

---

## Dataset

- **Sumber:** *Used Car Listings in Indonesia* (Kaggle — Lisensi CC0 1.0)
- **Lokasi File:** `Data/used_car.csv`
- **Dimensi:** `609` baris $\times$ `20` kolom (`0` *missing value*, `0` baris duplikat persis)

### Ringkasan Variabel

| Kelompok | Nama Kolom | Deskripsi | Peran dalam Pemodelan |
|---|---|---|---|
| **Target** | `price (Rp)` | Harga penawaran mobil bekas dalam Rupiah (Median: Rp177 juta; rentang Rp77 juta – Rp542 juta) | Variabel target ($y$) |
| **Potensi Leakage** | `instalment (Rp\|Monthly)` | Estimasi cicilan bulanan dalam Rupiah ($r \approx 0{,}999998$ terhadap harga; rasio konstan $\approx 0{,}02$) | **Dikeluarkan** untuk mencegah *data leakage* |
| **Identitas Model** | `car name` | Nama model dan kapasitas mesin (172 nilai unik) | **Diekstraksi** menjadi fitur `family` dan `engine` |
| **Numerik** | `year`, `mileage (km)` | Tahun produksi (`2010`–`2023`) dan angka jarak tempuh sesuai pencatatan CSV | Fitur prediktor numerik |
| **Kategorikal** | `brand`, `transmission` | Merek kendaraan (13 merek) dan tipe transmisi (`Automatic`, `Manual`) | Fitur prediktor kategorikal |
| **Kategorikal (Diuji)** | `location`, `plate type` | Lokasi listing (13 kategori termasuk `Unknown`) dan jenis pelat (`even plate`, `odd plate`) | **Dibuang** saat seleksi fitur berbasis CV MAE |
| **Fitur Biner (`0`/`1`)** | `rear camera`, `sun roof`, `auto retract mirror`, `electric parking brake`, `map navigator`, `vehicle stability control`, `keyless push start`, `sports mode`, `360 camera view`, `power sliding door`, `auto cruise control` | 11 indikator kelengkapan fitur kendaraan (`0` = Tidak tersedia, `1` = Tersedia) | Fitur prediktor biner |

---

## Struktur Repositori

```text
32_IF-C_bersifatopsional/
├── Data/
│   └── used_car.csv                                         # Dataset utama (609 listing mobil bekas)
├── Notebook/
│   ├── Prediksi_Harga_Mobil_Bekas_Regresi.ipynb             # Notebook pengerjaan awal
│   └── Prediksi_Harga_Mobil_Bekas_Regresi_Revisi.ipynb      # Notebook utama (versi revisi lengkap CRISP-DM)
└── README.md                                                # Dokumentasi proyek
```

> **Catatan:** Gunakan `Notebook/Prediksi_Harga_Mobil_Bekas_Regresi_Revisi.ipynb` sebagai acuan utama karena sudah memuat perumusan *Business Understanding* secara lengkap beserta seluruh tahapan *Data Understanding* hingga *Evaluation*.

---

## Metodologi dan Alur Pengerjaan

### 1. Business Understanding
Merumuskan masalah variasi harga *listing* mobil bekas, menetapkan tujuan bisnis dan data mining, mendefinisikan ambang keberhasilan pada data *testing*, serta mengidentifikasi batasan awal dataset.

### 2. Data Understanding & Exploratory Data Analysis (EDA)
- Menyusun *data dictionary* dan memetakan peran setiap kolom.
- Menganalisis representativitas sampel:
  - **Konsentrasi Merek:** Tiga merek teratas — Toyota (`28,08%`), Honda (`23,81%`), dan Daihatsu (`13,46%`) — mencakup `65,35%` dataset.
  - **Konsentrasi Geografis:** `81,28%` observasi berasal dari wilayah Jabodetabek, dan `8,54%` berstatus `Unknown`.
  - **Periode Produksi:** `61,08%` mobil terkonsentrasi pada tahun produksi `2017`–`2019`.
- Mengidentifikasi distribusi harga yang menceng ke kanan (*skewness* `1,452`) dengan `26` observasi (`4,27%`) melewati batas atas IQR (`Rp332.000.000`), yang setelah ditinjau merupakan kendaraan segmen menengah-atas yang valid (seperti Toyota Fortuner, BMW 320i, Mitsubishi Pajero Sport, dan Mazda CX-5).
- Mendeteksi korelasi hampir sempurna antara `instalment (Rp|Monthly)` dan `price (Rp)` ($r = 0{,}999998$).

### 3. Data Quality Audit
Melakukan audit terstruktur tanpa memodifikasi data mentah, meliputi pemeriksaan *missing values*, duplikasi baris persis, validasi konversi numerik, pemeriksaan teks mentah `mileage (km)`, audit *whitespace* dan kategori *placeholder* (`Unknown`), validasi domain biner `0/1`, serta validasi rentang logis nilai numerik.

### 4. Data Preparation
- **Rule-Based Cleaning:** Standarisasi teks kategorikal (*trim whitespace* & *lowercase*), mempertahankan kategori `unknown` pada lokasi agar tidak menambah bias geografis, serta mempertahankan *outlier* harga yang valid secara domain.
- **Train-Test Split:** Pembagian data `80%` *training* (`487` baris) dan `20%` *testing* (`122` baris) dengan `random_state=42` dilakukan **sebelum** perhitungan parameter imputasi, *scaling*, *encoding*, maupun seleksi fitur.
- **Feature Engineering:** Memecah kolom `car name` menjadi:
  - `family`: kata pertama nama mobil sebagai representasi keluarga model (`59` kategori unik pada data *training*).
  - `engine`: token numerik terakhir sebagai kapasitas mesin kendaraan (misalnya `1.2`, `1.5`, `2.4`).
- **Preprocessing Pipeline (`ColumnTransformer`):**
  - *Numerik* (`year`, `mileage (km)`, `engine`): `SimpleImputer(strategy="median")` + `StandardScaler()`.
  - *Kategorikal* (`brand`, `transmission`, `family`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", min_frequency=2)`.
  - *Biner* (11 fitur perlengkapan): `SimpleImputer(strategy="most_frequent")`.
- **Feature Selection:** Mengeluarkan `instalment (Rp|Monthly)` dan membandingkan kandidat himpunan fitur menggunakan *5-fold cross-validation* pada data *training*. Kombinasi **tanpa `plate type` dan `location`** dipilih karena menghasilkan CV MAE terendah (`Rp17.045.507`), menyisakan **17 fitur terpilih** (`72` fitur pasca-*preprocessing*).

### 5. Regression Modeling
Melatih dan membandingkan tiga algoritma regresi linear di dalam `Pipeline` terintegrasi menggunakan skema `5-Fold KFold` (`shuffle=True, random_state=42`):
1. **OLS (`LinearRegression`):** Model dasar tanpa regularisasi.
2. **Ridge Regression (`L2`):** Pencarian hiperparameter `alpha` pada 15 titik skala logaritmik ($10^{-2}$ hingga $10^{5}$) menggunakan `GridSearchCV`.
3. **Lasso Regression (`L1`):** Pencarian hiperparameter `alpha` berbasis estimasi $\alpha_{\max}$ dari data *training* menggunakan `GridSearchCV` (`max_iter=100000`).

### 6. Evaluasi dan Analisis Kesalahan
Mengukur performa akhir pada `122` observasi *testing*, menganalisis *generalization gap* antara *training* dan *testing*, memeriksa distribusi residual, membandingkan penyusutan koefisien antarmodel, serta menelaah kasus dengan *absolute error* terbesar.

---

## Hasil Pemodelan dan Evaluasi

Pemilihan model utama didasarkan pada **CV MSE terendah pada data *training*** agar data *testing* murni berfungsi sebagai pengukur generalisasi akhir:

| Model | Alpha Terbaik | CV RMSE (Rp) | Train RMSE (Rp) | Test MAE (Rp) | Test RMSE (Rp) | Train $R^2$ | Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ridge** *(Model Utama)* | `1.0000` | Rp25.759.104 | Rp19.080.853 | Rp15.408.410 | Rp26.040.246 | `0.9149` | `0.8674` |
| **Lasso** | `131,494.2530` | Rp27.300.641 | Rp20.622.445 | Rp17.473.423 | Rp27.600.386 | `0.9006` | `0.8511` |
| **OLS** *(Baseline)* | — | Rp32.159.112 | Rp18.071.855 | Rp13.750.612 | Rp23.815.919 | `0.9237` | `0.8891` |

### Temuan Utama Evaluasi
- **Pemilihan Model:** **Ridge Regression ($\alpha = 1{,}0$)** terpilih sebagai model utama karena memiliki rata-rata kesalahan validasi silang paling rendah dan paling stabil (`CV RMSE Rp25.759.104`), jauh lebih stabil dibandingkan OLS (`CV RMSE Rp32.159.112`) ketika menghadapi fitur *one-hot* yang saling berkorelasi (seperti `brand` dan `family`).
- **Performa Generalisasi:** Pada data *testing*, model Ridge menjelaskan sekitar **86,74% variasi harga** ($R^2 = 0{,}8674$, melampaui target $R^2 \ge 0{,}80$) dengan rata-rata selisih absolut (**MAE**) sebesar **Rp15.408.410** dan **RMSE** sebesar **Rp26.040.246**.
- **Efek Regularisasi Koefisien:** Ridge menyusutkan koefisien besar pada OLS secara proporsional (misalnya pada `family_pajero` dan `family_fortuner`), sedangkan Lasso menyederhanakan model dengan menekan **29 dari 72 koefisien** menjadi nol.
- **Analisis Kesalahan (*Error Analysis*):** Kesalahan prediksi terbesar pada data *testing* terjadi pada kombinasi merek dan keluarga model yang sangat jarang muncul pada data *training* (contoh: `Mazda CX-5 High 2.5` tahun 2014 dengan harga aktual Rp200.000.000 dan prediksi Rp329.849.282, yang hanya memiliki 2 sampel sejenis di data *training*).

---

## Keterbatasan Data dan Model

1. **Ukuran dan Bias Sampel:** Dataset hanya memuat 609 observasi dan didominasi oleh wilayah Jabodetabek (`81,28%`) serta merek populer (Toyota, Honda, Daihatsu = `65,35%`), sehingga belum mewakili seluruh pasar mobil bekas di Indonesia.
2. **Harga Penawaran (*Listing Price*):** Target `price (Rp)` merupakan harga yang ditawarkan pada iklan, bukan harga kesepakatan transaksi akhir.
3. **Ketiadaan Fitur Kondisi Fisik:** Informasi krusial seperti kondisi mesin/bodi, riwayat servis, bekas banjir/tabrakan, pajak kendaraan, jumlah pemilik sebelumnya, dan detail varian (*trim*) lengkap tidak tersedia dalam data.
4. **Format Pencatatan *Mileage*:** Nilai seperti `81.916` diproses sebagaimana tercatat pada file CSV asli karena dokumentasi sumber tidak mengonfirmasi konvensi pemisah titik secara eksplisit.
5. **Kategori Langka dan Asumsi Linearitas:** Kombinasi merek/model dengan jumlah sampel sangat sedikit menghasilkan estimasi yang kurang stabil, dan model regresi linear belum menangkap interaksi non-linear yang kompleks antarfitur.

---

## Cara Menjalankan Proyek

### 1. Prasyarat
Pastikan **Python 3.9+** serta Jupyter Notebook / JupyterLab (atau ekstensi Jupyter di VS Code) telah terpasang.

### 2. Clone Repositori
```bash
git clone https://github.com/TimothyPadang/32_IF-C_bersifatopsional.git
cd 32_IF-C_bersifatopsional
```

### 3. Instalasi Pustaka
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter ipython
```

### 4. Menjalankan Notebook
Buka dan jalankan seluruh *cell* secara berurutan dari atas ke bawah pada notebook utama:
```bash
jupyter notebook Notebook/Prediksi_Harga_Mobil_Bekas_Regresi_Revisi.ipynb
```
*(Notebook dilengkapi pencari jalur otomatis sehingga tetap dapat menemukan `Data/used_car.csv` baik dijalankan dari direktori utama proyek maupun dari dalam folder `Notebook/`).*
