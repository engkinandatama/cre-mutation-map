# Variant Effect Predictor: Regulatory DNA Saturation Mutagenesis

> Fine-tuning genomic foundation model untuk memprediksi efek mutasi single-nucleotide pada regulatory DNA (non-coding), divalidasi terhadap variant penyakit yang sudah diketahui.

## Nama Repo yang Disarankan

Pilih salah satu (urutan dari paling deskriptif ke paling ringkas):

1. `regulatory-variant-effect-predictor`
2. `mpra-saturation-mutagenesis`
3. `dnabert-variant-effect`
4. `cre-mutation-map` (CRE = Cis-Regulatory Element)
5. `noncoding-variant-scorer`

**Rekomendasi:** `cre-mutation-map` — sudah digunakan, ringkas dan deskriptif.

---

github repo git@github.com:engkinandatama/cre-mutation-map.git

---

## 1. Latar Belakang & Motivasi

Sebagian besar mutasi yang berkaitan dengan penyakit ditemukan di daerah **non-coding regulatory DNA** — area yang mengatur kapan dan seberapa aktif suatu gen dinyalakan, bukan area yang langsung membentuk protein. Menginterpretasi efek mutasi di area ini jauh lebih sulit dibanding mutasi di gen coding, karena tidak ada "kode" langsung yang bisa dibaca seperti codon-asam amino.

**Tujuan proyek:**
- Melatih model (fine-tuned genomic foundation model) untuk memprediksi aktivitas regulasi suatu sequence DNA
- Melakukan *in-silico saturation mutagenesis*: menguji semua kemungkinan substitusi 1-basa di suatu region regulatory secara komputasional, menghasilkan peta sensitivitas base-resolution
- Memvalidasi hasil terhadap variant yang sudah diketahui berkaitan dengan penyakit (GWAS ground truth)
- Membuka kemungkinan menemukan variant berisiko yang belum pernah dilaporkan sebelumnya

**Siapa yang diuntungkan:** peneliti genetika penyakit, bioinformatician yang menginterpretasi hasil sequencing pasien (terutama varian di area non-coding yang sulit diartikan manual), dan follow-up study dari GWAS.

---

## 2. Dataset

| Dataset | Sumber | Fungsi |
|---|---|---|
| **ENCODE DNase-seq (K562)** | https://www.encodeproject.org/ | Data training: ~60,000 sequences (30k active regulatory regions + 30k random genomic regions) |
| Reference Genome (hg38) | UCSC Genome Browser | Source untuk ekstrak DNA sequences dari genomic coordinates |
| GWAS Catalog | https://www.ebi.ac.uk/gwas/ | Validasi lanjutan — cek apakah model berhasil menandai variant penyakit |

**Data Preparation Pipeline:**
1. Download DNase-seq peaks dari ENCODE (BED format)
2. Extract DNA sequences dari hg38 reference genome
3. Label: 1 = active (dari peaks), 0 = inactive (random regions)
4. Sequence length: 200bp (standard untuk regulatory elements)

**Split data:** train (70%) / validation (15%) / held-out test (15%) — dipisah sejak awal, held-out test **tidak disentuh** sampai evaluasi final.

---

## 3. Model & Teknik

**Model dasar:**
- **Nucleotide Transformer v2 100M** (~100M parameter) — Model genomic foundation dari InstaDeep
- Catatan: DNABERT-2 memiliki compatibility issue dengan PyTorch 2.x/transformers 5.x, sehingga kami menggunakan Nucleotide Transformer sebagai alternatif yang lebih stabil

**Teknik fine-tuning (supaya muat di GPU 6GB VRAM):**
- **QLoRA** (Quantized LoRA) — base model di-quantize 4-bit, cuma sebagian kecil parameter (adapter LoRA) yang di-train
- **Gradient checkpointing** — hemat VRAM dengan trade-off sedikit kecepatan
- **Batch size kecil (1-4) + gradient accumulation**

**Kenapa bukan training dari nol:** foundation model sudah "paham" pola umum DNA dari pretraining skala besar; fine-tuning cuma mengarahkan pemahaman itu ke task spesifik (prediksi aktivitas regulasi), jauh lebih hemat data & compute.

---

## 4. Docker Environment & Version Pinning

**Mengapa Docker?**
- Mengatasi "version hell" / dependency conflicts
- Environment yang reproducible di mana saja (lokal, Kaggle, cloud)
- Isolasi dependencies tanpa mengubah host system

**Pinned Versions (di Docker):**
- PyTorch: 2.1.0 (CUDA 11.8)
- Transformers: 4.36.0
- PEFT: 0.7.0
- bitsandbytes: 0.41.0

Versi-versi ini telah diuji dan compatible dengan Nucleotide Transformer.

## 5. Compute & Environment

### Hardware Specs (Laptop Lokal)

| Komponen | Spec | Status |
|----------|------|--------|
| CPU | Intel i7-13620H (16 threads) | ✅ Solid untuk preprocessing |
| RAM | 16 GB | ✅ Aman untuk training |
| GPU | RTX 4050 Laptop, 6 GB VRAM | ✅ OK dengan QLoRA |
| Disk | 512 GB | ⚠️ Tight, monitor storage usage |
| Docker | Configured for WSL | ✅ Ready |

### Compute Strategy

| Kebutuhan | Solusi | Catatan |
|---|---|---|
| Development, preprocessing, analisis | Laptop lokal (RTX 4050 6GB) | Cukup untuk eksperimen skala kecil-menengah dengan QLoRA |
| Fine-tuning skala lebih besar | **Kaggle Notebook** (GPU P100/T4x2, gratis) | 12 jam/sesi, ~30 jam/minggu (cek kuota aktual di akun) |
| Checkpoint resume | Simpan ke **Kaggle Dataset** tiap N steps | Wajib kalau training diperkirakan >12 jam; lanjutkan training dari checkpoint di sesi berikutnya |
| Experiment tracking | **MLflow** (lokal, gratis) | Catat parameter, metrik, versi model tiap eksperimen |

**Strategi compute:** mulai dari subset data kecil di laptop untuk validasi alur kerja → kalau sudah jalan lancar, scale up ke Kaggle untuk training skala penuh.

### Batas Aman Compute (Laptop Lokal)

- ✅ **Aman:** Fine-tuning DNABERT-2 dengan QLoRA, batch size 1-4
- ✅ **Aman:** Saturation mutagenesis (inference-only, bisa chunked)
- ⚠️ **Berisiko:** Training dengan batch size >8
- ❌ **Jangan:** Pre-training from scratch, atau model >200M params

---

## 5. Evaluasi

Karena data kemungkinan **imbalanced**, accuracy saja tidak cukup dan bisa menyesatkan.

**Metrik utama:**
- **Recall** — prioritas tinggi (false negative = variant berbahaya terlewat, risiko lebih besar)
- **Precision**
- **F1-score**
- **PR-AUC** (lebih representatif dibanding ROC-AUC untuk data imbalanced)
- **Per-variant/per-region breakdown**, bukan cuma agregat

**Interpretability:**
- **SHAP** (`DeepExplainer`/`GradientExplainer`) untuk fitur/posisi mana yang paling berkontribusi ke prediksi
- Saliency map / attention weight (jika arsitektur mendukung) untuk melihat posisi sensitif di sequence

**Validasi implikasi nyata:**
- Cek apakah model berhasil menandai variant penyakit yang sudah diketahui (dari GWAS) sebagai high-impact → jika ya, pendekatan tervalidasi
- Highlight variant high-impact yang **belum pernah dilaporkan** sebagai kandidat temuan baru (dengan disclaimer: butuh validasi eksperimental lanjutan, bukan klaim final)

---

## 6. Struktur Proyek (Repo)

```
cre-mutation-map/
├── README.md
├── plan/
│   └── init-plan.md            # file ini
├── data/
│   ├── raw/                    # MPRA raw data (atau script download, jangan commit data besar)
│   └── processed/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_finetuning_local.ipynb
│   ├── 04_saturation_mutagenesis.ipynb
│   └── 05_gwas_validation.ipynb
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocess.py       # data cleaning & splitting
│   │   └── dataset.py          # PyTorch Dataset class
│   ├── models/
│   │   ├── __init__.py
│   │   ├── dnabert_wrapper.py  # DNABERT-2 wrapper
│   │   └── baseline.py         # k-mer baseline model
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py          # training loop
│   │   └── qlora_config.py     # QLoRA configuration
│   ├── inference/
│   │   ├── __init__.py
│   │   └── mutagenesis.py      # saturation mutagenesis logic
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py          # evaluation metrics
│   │   └── interpretability.py # SHAP analysis
│   └── utils/
│       ├── __init__.py
│       └── config.py           # hydra configuration
├── nextflow/
│   ├── main.nf                 # Nextflow pipeline entry
│   ├── nextflow.config         # Nextflow configuration
│   ├── modules/
│   │   ├── preprocess.nf
│   │   ├── train.nf
│   │   ├── evaluate.nf
│   │   └── mutagenesis.nf
│   └── containers/
│       ├── Dockerfile.base     # Base image
│       ├── Dockerfile.train    # Training image with CUDA
│       └── Dockerfile.inference # Inference image
├── results/
│   ├── checkpoints/            # (gitignore, simpan link Kaggle Dataset saja)
│   ├── mlruns/                 # MLflow tracking (gitignore)
│   ├── shap_plots/
│   └── variant_effect_maps/
├── docker/
│   └── docker-compose.yml      # Local development stack
├── huggingface/
│   ├── model_card.md           # Template for HF model card
│   └── app.py                  # Gradio app for HF Spaces
├── config/
│   ├── default.yaml            # Default config (hydra)
│   └── experiment/
│       ├── baseline.yaml
│       └── qlora_small.yaml
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   └── test_training.py
├── requirements.txt
├── setup.py
├── .env.example
├── .gitignore
├── .dockerignore
└── dvc.yaml                    # DVC pipeline (optional, for data versioning)
```

---

## 7. Tech Stack

### Core ML Stack

```yaml
Framework: PyTorch 2.1+ (CUDA 11.8)
Pre-trained Model: DNABERT-2 via Hugging Face Transformers
Fine-tuning: QLoRA via PEFT + bitsandbytes
Tokenizer: DNABERT-2 BPE tokenizer
Experiment Tracking: MLflow 2.9+
Interpretability: SHAP, Captum
```

### Data & Bio

```yaml
Data Processing: pandas, numpy
Bioinformatics: biopython, pysam, pyBigWig (optional)
Visualization: matplotlib, seaborn, plotly
```

### Workflow & DevOps

```yaml
Workflow Manager: Nextflow 23.x (learning goal)
Configuration: Hydra-core
Data Versioning: DVC (optional, untuk large files)
Containerization: Docker (WSL integrated)
CI/CD: GitHub Actions (optional)
```

### Deployment & Hosting

```yaml
Code Repository: GitHub
Model Hosting: Hugging Face Hub
Demo: Hugging Face Spaces (Gradio app)
Dataset (optional): Hugging Face Datasets
```

### Development Tools

```yaml
Notebooks: JupyterLab
Testing: pytest
Code Quality: black, flake8, isort
```

---

## 8. Learning Goals

Proyek ini juga merupakan kesempatan untuk mempelajari teknologi baru:

### Nextflow (Workflow Manager)
- **Status:** Belum pernah digunakan, sudah paham Snakemake
- **Tujuan:** Memahami workflow manager yang industry-standard
- **Output:** Pipeline Nextflow yang reproducible untuk seluruh workflow
- **Resource:** [Nextflow training](https://training.nextflow.io/), [nf-core templates](https://nf-co.re/)

### Docker (Containerization)
- **Status:** Tersetting di WSL
- **Tujuan:** Memahami containerization untuk reproducibility dan deployment
- **Output:** Docker images untuk training dan inference
- **Setup:** Sudah ready

### Hugging Face Hub (Model Hosting)
- **Status:** Belum pernah menggunakan
- **Tujuan:** Memahami model hosting, versioning, dan deployment
- **Output:** Model yang di-host di HF Hub dengan demo Spaces
- **Resource:** [HF Course](https://huggingface.co/learn)

### PyTorch (Deep Learning Framework)
- **Status:** Akan dipelajari dalam proyek ini
- **Tujuan:** Memahami fine-tuning dengan transformers
- **Catatan:** DNABERT-2 adalah PyTorch-only

---

## 9. Hosting & Deployment Strategy

### GitHub vs Hugging Face

**Keduanya diperlukan dengan fungsi berbeda:**

| Platform | Fungsi | Content |
|----------|--------|---------|
| GitHub | Code repository | Source code, notebooks, pipeline, Dockerfiles |
| Hugging Face | Model hub | Trained model, model card, inference API |
| Hugging Face Spaces | Demo | Interactive web app untuk saturation mutagenesis |

### Workflow

```
1. Develop locally → push code to GitHub
2. Train model → log experiments to MLflow
3. Select best model → push to Hugging Face Hub
4. Build Gradio demo → deploy to HF Spaces
5. (Optional) Upload processed dataset to HF Datasets
```

### Hugging Face Setup

```bash
# Install HF CLI
pip install huggingface-hub

# Login (akan diminta token dari https://huggingface.co/settings/tokens)
huggingface-cli login

# Push model
python -c "from transformers import AutoModel; model = AutoModel.from_pretrained('./results/checkpoint-best'); model.push_to_hub('dnabert-variant-effect')"
```

---

## 10. Roadmap Bertahap

### Fase 0 — Setup & Environment (est. 1-2 hari)

- [ ] Buat conda env baru: `cre-mutation` dengan Python 3.10
- [ ] Install PyTorch dengan CUDA 11.8 support
- [ ] Install transformers, peft, bitsandbytes, accelerate
- [ ] Install MLflow, SHAP, captum
- [ ] Setup Nextflow (install via conda atau download binary)
- [ ] Setup akun Kaggle, cek kuota GPU aktual
- [ ] Setup akun Hugging Face, generate write token
- [ ] Init DVC untuk data versioning (optional)
- [ ] Download & eksplorasi dataset MPRA

### Fase 1 — Baseline & Data Pipeline (est. 3-5 hari)

- [ ] Bersihkan & split data (train/val/held-out test)
- [ ] Tokenisasi sequence dengan DNABERT-2 tokenizer
- [ ] Buat baseline: Logistic regression dengan k-mer features
- [ ] Evaluasi baseline (recall, F1, PR-AUC)
- [ ] Dokumentasikan hasil baseline di notebook

### Fase 2 — Nextflow Pipeline Setup (est. 2-3 hari)

- [ ] Buat main.nf dengan basic structure
- [ ] Implementasi module preprocess.nf
- [ ] Implementasi module train.nf
- [ ] Implementasi module evaluate.nf
- [ ] Test pipeline dengan subset data kecil
- [ ] Buat Dockerfile.base untuk environment

### Fase 3 — Fine-tuning (est. 1-2 minggu)

- [ ] Setup QLoRA config (rank, alpha, dropout)
- [ ] Test fine-tuning skala kecil di laptop (1k samples)
- [ ] Monitor VRAM usage, optimize batch size
- [ ] Setup checkpoint-resume untuk Kaggle
- [ ] Fine-tuning skala penuh di Kaggle
- [ ] Log semua eksperimen di MLflow
- [ ] Compare dengan baseline

### Fase 4 — Evaluasi & Interpretasi (est. 3-5 hari)

- [ ] Evaluasi di held-out test set
- [ ] Per-region breakdown analysis
- [ ] Validasi terhadap 164 disorder-associated variants
- [ ] SHAP analysis untuk interpretability
- [ ] Visualisasi attention weights

### Fase 5 — Saturation Mutagenesis (est. 3-5 hari)

- [ ] Pilih region regulatory fokus (overlap dengan known variants)
- [ ] Implementasi mutagenesis.py (generate all 1-bp substitutions)
- [ ] Implementasi mutagenesis.nf (parallel inference)
- [ ] Run saturation mutagenesis
- [ ] Buat visualisasi base-resolution sensitivity map
- [ ] Identifikasi candidate high-impact variants

### Fase 6 — Validasi Eksternal (est. 3-5 hari)

- [ ] Bandingkan high-impact variants dengan GWAS Catalog
- [ ] Identifikasi novel candidates
- [ ] Dokumentasikan dengan disclaimer (needs experimental validation)

### Fase 7 — Deployment & Documentation (est. 3-5 hari)

- [ ] Push trained model ke Hugging Face Hub
- [ ] Buat model card yang informatif
- [ ] Implementasi Gradio app untuk HF Spaces
- [ ] Deploy demo ke HF Spaces
- [ ] Tulis README yang comprehensive
- [ ] (Optional) GitHub Actions untuk CI dasar

**Total estimasi:** ~5-7 minggu kerja santai

---

## 11. Catatan Penting / Batasan

- Ini proyek portofolio & eksperimen, **bukan klaim penemuan ilmiah final** — variant baru yang ditemukan model harus diberi disclaimer jelas bahwa perlu validasi eksperimental lanjutan (wet-lab), bukan langsung diklaim sebagai temuan valid
- Kuota GPU gratis (Kaggle) bisa berubah kebijakannya — selalu cek halaman resmi sebelum planning ulang
- Prioritaskan reproducibility: fix random seed, catat versi library, simpan config tiap eksperimen di MLflow
- RAM 16 GB adalah upgrade besar dibanding sebelumnya, jauh lebih aman
- Storage 512 GB cukup, tapi perhatikan ukuran dataset dan model checkpoints
- Docker di WSL sudah siap pakai

---

## 12. References & Resources

### Models & Papers
- [DNABERT-2](https://huggingface.co/Zhihan1996/DNABERT-2-117M) - Pre-trained model
- [Nucleotide Transformer](https://huggingface.co/InstaDeepAI/nucleotide-transformer-100m-ref-genome) - Alternative model
- [MPRA Dataset Paper](https://www.nature.com/articles/s41588-019-0507-7) - Pollard lab dataset

### Learning Resources
- [Nextflow Training](https://training.nextflow.io/)
- [Hugging Face Course](https://huggingface.co/learn)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [PEFT Documentation](https://huggingface.co/docs/peft)

### Tools Documentation
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [DVC Documentation](https://dvc.org/doc)
