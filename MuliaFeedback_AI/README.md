# MuliaFeedback AI — Prototipe Web

Prototipe aplikasi pengumpulan masukan dan analisis kepuasan pasien untuk RS Mulia Raya. Dibangun dengan Python dan Streamlit.

## Fitur

- Formulir masukan masyarakat tanpa meminta nama atau identitas pasien.
- Penilaian layanan skala 1–5.
- Klasifikasi sentimen komentar (Positif, Netral, Negatif).
- Dashboard admin: statistik, filter, grafik, daftar komentar, dan ekspor CSV.
- Validasi label sentimen oleh petugas.
- Model TF-IDF + Logistic Regression akan aktif setelah tersedia sekurang-kurangnya 5 komentar yang divalidasi manusia untuk setiap kelas sentimen.
- Database SQLite untuk uji coba lokal atau Supabase untuk penyimpanan online.

## A. Menjalankan di Windows

1. Instal Python 3.10 atau lebih baru.
2. Ekstrak folder proyek.
3. Buka folder `MuliaFeedback_AI`.
4. Klik dua kali `run_windows.bat`, atau jalankan perintah berikut melalui Command Prompt:

```bash
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

5. Browser akan membuka alamat lokal, biasanya `http://localhost:8501`.
6. Buka menu **Dashboard Admin** dan masuk menggunakan PIN awal `123456`.
7. Untuk melihat demonstrasi, tambahkan data simulasi dari bagian bawah Dashboard Admin.

**Penting:** segera ganti PIN awal sebelum aplikasi dibagikan ke orang lain. Untuk menjalankan secara lokal, salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`, lalu isi `ADMIN_PIN` yang kuat. Jangan unggah `secrets.toml` ke GitHub.

## B. Membuat aplikasi dapat diakses melalui internet

Aplikasi ini belum memiliki URL publik karena deployment memerlukan akun GitHub dan Streamlit Community Cloud milik pengelola. Cara publikasi:

1. Buat akun GitHub dan repositori baru.
2. Unggah seluruh isi folder proyek ke repositori tersebut. Jangan unggah `secrets.toml`, file database SQLite, atau data masukan pasien.
3. Buka `https://share.streamlit.io` dan masuk menggunakan GitHub.
4. Pilih **Create app**, lalu pilih repositori, branch (umumnya `main`), dan file utama `app.py`.
5. Sebelum menerima data sungguhan, siapkan database Supabase dan jalankan isi `schema_supabase.sql` melalui SQL Editor Supabase.
6. Di pengaturan aplikasi Streamlit Community Cloud, buka bagian **Secrets** dan isi:

```toml
ADMIN_PIN = "GANTI_DENGAN_PIN_KUAT"
SUPABASE_URL = "https://PROJECT_ID.supabase.co"
SUPABASE_SERVICE_ROLE_KEY = "ISI_SERVICE_ROLE_KEY"
```

7. Simpan Secrets dan deploy/reboot aplikasi. Sidebar akan menampilkan **Database online (Supabase)** bila konfigurasi berhasil.

Dokumentasi deployment resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app

## C. Penggunaan Supabase

- Buat project Supabase.
- Jalankan `schema_supabase.sql` di SQL Editor.
- Ambil Project URL dan service_role key dari pengaturan API project.
- Simpan keduanya hanya di Streamlit Secrets seperti contoh di atas.
- Jangan pernah memasukkan service_role key ke `app.py`, file HTML/JavaScript, browser, atau repositori publik.

Jika Supabase tidak dikonfigurasi, aplikasi otomatis menggunakan SQLite lokal (`muliafeedback.db`). Penyimpanan lokal cocok untuk demonstrasi di komputer. Pada layanan hosting, file lokal dapat hilang saat aplikasi dibangun ulang atau direstart; karena itu gunakan database online sebelum membuka formulir untuk masukan nyata.

## D. Alur penggunaan

1. Masyarakat membuka halaman **Kirim Masukan**.
2. Pengguna memilih jenis layanan, rating, menulis komentar umum, lalu menyetujui pernyataan penggunaan masukan.
3. Aplikasi mengklasifikasikan komentar secara otomatis.
4. Petugas masuk melalui **Dashboard Admin** untuk melihat ringkasan dan mengunduh data.
5. Petugas memvalidasi label sentimen komentar. Setelah tersedia minimal 5 label manusia untuk masing-masing kelas, sistem dapat melatih baseline TF-IDF + Logistic Regression.

## E. Batasan prototipe dan keamanan

- Data contoh yang disediakan dibuat secara simulasi; bukan data RS Mulia Raya atau pasien sungguhan.
- Versi awal menggunakan kamus sentimen sebagai baseline. Kamus dapat salah membaca konteks, ironi, negasi, atau bahasa lokal. Label perlu diperiksa manusia.
- Model TF-IDF + Logistic Regression adalah baseline Machine Learning, bukan Deep Learning. IndoBERT dapat diteliti sebagai pengembangan berikutnya setelah dataset berlabel mencukupi.
- Jangan meminta atau memasukkan nama, NIK, nomor rekam medis, nomor telepon, alamat, diagnosis, resep, foto, atau informasi kesehatan pribadi pasien.
- Sebelum dipakai masyarakat, rumah sakit perlu menyetujui isi formulir, tujuan pemrosesan, kebijakan privasi, akses admin, masa retensi, prosedur penghapusan, dan penanggung jawab data.
- PIN admin sederhana hanya pengaman prototipe, bukan pengganti autentikasi dan kontrol akses untuk sistem produksi.
- Jangan menggunakan hasil sentimen untuk diagnosis, triase, atau keputusan pelayanan klinis.
