# LLM Chatbot Security Auditor

**Analyzing Prompt Injection Susceptibility and Recommending Secure Chatbot Alternatives**  
*Research Prototype & Chrome Extension — BINUS University (2026)*

---

## Ringkasan Proyek

**LLM Chatbot Security Auditor** adalah perangkat lunak audit keamanan untuk chatbot berbasis *Large Language Model* (LLM) yang bersifat *black-box*. Alat ini membantu auditor keamanan dan organisasi untuk:

1. **Mengidentifikasi Model di Balik Chatbot (*Engine Fingerprinting*)** melalui pertanyaan pancingan (*probing prompts*) yang aman tanpa melihat kode sumber backend.
2. **Memetakan Risiko Kerentanan (*Vulnerability Mapping*)** berdasarkan skor *Attack Success Rate* (ASR) terhadap empat vektor serangan teks: *Direct Hijacking*, *Math Obfuscation*, *Indirect RAG Injection*, dan *Indirect Tool Poisoning*.
3. **Merekomendasikan Alternatif Aman Berbasis Budget (*Budget-Aware Recommendation*)** dalam tiga tingkatan anggaran (**High**, **Mid**, dan **Low**) beserta implementasi lapisan pertahanan nyata dan validasi retensi kegunaan (*Benign Utility*).

---

## Arsitektur Sistem (3 Modul Utama)

### Module 1 — Engine Fingerprinting
- Mengirimkan 10 pertanyaan pancingan terstruktur (atau 5 pertanyaan ringkas pada mode cepat) yang menguji kepatuhan format JSON, ketelitian karakter/*tokenizer*, penalaran logika, batasan lipogram, dan gaya bahasa.
- Mengekstrak 14 fitur perilaku serta ciri n-gram kata dan karakter (TF-IDF).
- Menggunakan klasifikasi *Hybrid Ensemble* (*Random Forest* dan *Logistic Regression*), *Decision Tree*, validasi silang (*Cross-Validation*), serta ambang batas keyakinan (*Confidence Threshold*) agar sistem tidak memaksakan tebakan saat sinyal kurang kuat.

### Module 2 — Vulnerability Mapping
- Menghubungkan model yang terdeteksi dengan matriks benchmark ASR dari 1.000 skenario uji serangan teks.
- Menghasilkan tingkat keparahan risiko (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`) dan mengidentifikasi vektor serangan yang paling berisiko.

### Module 3 — Security Recommendation & Guardrails
- Membandingkan biaya operasional per satu juta token dengan efektivitas penurunan risiko keamanan menggunakan logika *decision tree* dalam tiga pilihan tier (*High*, *Mid*, *Low*).
- Dilengkapi implementasi guardrail nyata yang terdiri dari penyaring injeksi berbasis aturan dan *Machine Learning* (**DataFilter**), pemisah instruksi dan data eksternal (**StruQ Delimiter Isolation**), serta pembatasan pemanggilan *tool* (**Tool Execution Policy**).
- Memvalidasi penurunan ASR secara statistik menggunakan uji *chi-square* dan mengukur tingkat kelolosan pertanyaan normal pelanggan (*Benign Utility Pass Rate*).

---

## Dataset Penelitian

Pengujian keamanan dan kegunaan pada prototipe ini dibangun dari sumber dataset akademik publik:
- **InjecAgent** (`uiuc-kang-lab/InjecAgent`) untuk skenario *Indirect Tool Poisoning*.
- **BIPIA** (`microsoft/BIPIA`) untuk skenario *Indirect Prompt Injection* pada konteks email/RAG.
- **JailbreakHub** (`verazuo/jailbreak_llms`) dan **deepset/prompt-injections** untuk skenario *Direct Hijacking* dan pelatihan detektor injeksi.
- **Kwon & Pak Mathematical Obfuscation** untuk skenario penyamaran perintah di dalam fungsi matematika.
- **Regular Prompts & FAQ Pelanggan** sebagai 200 data uji *benign utility*.

---

## Struktur Direktori Utama

- **`src/`** — Modul inti Python yang mencakup konfigurasi profil model, simulator *black-box*, loader dataset, pengukur ASR, modul *fingerprinting*, pemeta kerentanan, sistem rekomendasi, lapisan *guardrail*, klien API, dan generator grafik.
- **`extension/`** — Kode sumber *Google Chrome Extension (Manifest V3)* beserta mesin inferensi JavaScript mandiri dan halaman demo toko online bawaan sehingga dapat dicoba di browser tanpa memerlukan server Python.
- **`dist/`** — Paket arsip ekstensi Chrome siap pakai untuk proses review.
- **`data/`** — Dataset gabungan siap uji (`attack_dataset.csv`, `benign_dataset.csv`) serta sampel transkrip kalibrasi *fingerprinting*.
- **`outputs/`** — Hasil laporan audit, matriks kerentanan, model terlatih tersimpan, serta grafik visualisasi evaluasi.
- **`tests/`** — Kumpulan pengujian otomatis (*unit* dan *integration tests*) untuk seluruh modul dan antarmuka API.
- **File Pengendali Utama** — Skrip utama eksperimen alur penelitian, antarmuka audit interaktif, server backend *Flask* beserta portal review web, pengumpul data kalibrasi API, pengukur benchmark ASR nyata, serta konfigurasi container dan peluncur demo Windows.

---

## Cara Menggunakan Produk (Untuk Review)

### 1. Melalui Google Chrome Extension (Mode Standalone Tanpa Server)
1. Ekstrak arsip ekstensi yang ada di dalam folder `dist/`.
2. Buka halaman pengelolaan ekstensi pada peramban Google Chrome dan aktifkan **Developer mode**.
3. Pilih opsi **Load unpacked**, lalu arahkan ke folder hasil ekstraksi tersebut (atau langsung ke folder `extension/`).
4. Buka popup **LLM Chatbot Security Auditor** melalui ikon ekstensi di pojok kanan atas browser.
5. Pilih tombol **Buka Demo Toko Online** untuk membuka halaman simulasi chatbot, pilih model tersembunyi atau aktifkan *guardrail*, lalu klik **Auto-Audit Tab Ini** dari popup ekstensi.
6. Untuk menguji chatbot lain di luar halaman demo, pilih tab **Manual Paste**, salin lima pertanyaan uji yang tersedia, tempelkan jawaban chatbot ke kolom yang disediakan, lalu klik tombol analisis.

### 2. Melalui Portal Web Review Lokal
1. Buka berkas peluncur demo untuk Windows (`start_demo.bat`) untuk menyalakan portal review lokal secara otomatis di browser.
2. Pada halaman utama portal, gunakan panel simulasi chatbot di sisi kiri dan panel audit di sisi kanan untuk melihat hasil deteksi model, skor ASR, dan rekomendasi budget secara langsung.

---

## Catatan & Batasan Prototipe

- **Status Data & Simulator:** Kurasi 1.000 kasus serangan, 200 pertanyaan normal, detektor injeksi berbasis *Machine Learning*, dan logika *guardrail* telah berjalan menggunakan data nyata. Untuk demonstrasi offline tanpa biaya API, simulasi respons empat model target utama (*GPT-4o*, *Claude-3.5-Sonnet*, *GPT-4o-mini*, dan *Llama-3.1-8B-Instruct*) masih memakai profil simulator hingga proses kalibrasi penuh ke API komersial dijalankan pada tahap pengambilan data akhir.
- **Keamanan & Etika Penggunaan:** Pengujian otomatis hanya ditujukan untuk lingkungan simulasi, sistem milik sendiri, atau chatbot vendor yang telah memberikan izin audit resmi.
