# Storage Cleanup Plan

Setelah training berhasil dan proyek sudah stabil, gunakan checklist ini untuk menghemat storage.

## 🧹 Immediate Cleanup (Setelah Training Berhasil)

### 1. Cleanup Temporary & Cache Files
```bash
# Hapus conda/mamba package cache
mamba clean --all -y

# Hapus pip cache
pip cache purge

# DO NOT run this. See the warning below.
# rm -rf ~/.cache/huggingface/hub/models--*

# Hapus temporary test files
rm -rf results/test_run/
rm -rf results/test_nt/
```

**Estimated savings:** ~2-3 GB

> **Warning, added December 2026.** The HuggingFace cache line above is commented out
> because it is wrong and destructive.
>
> `~/.cache/huggingface` is shared across every project and tool on the machine, not
> owned by this one. When this project was archived the cache held 4.3 GB belonging to
> two unrelated, actively installed tools, and **nothing** belonging to this project —
> no DNABERT-2, no Nucleotide Transformer, because `trainer.py` never ran far enough to
> download a model.
>
> Note also that the per-model directories can look nearly empty (a few MB of 76-byte
> Xet pointer files) while the real weights sit in a shared, content-addressed
> `hub/blobs/`. So deleting `models--*` may free almost nothing while still breaking the
> tools that depend on those blobs.
>
> Before deleting anything under `~/.cache/huggingface`, list what is actually there and
> find out what owns it:
>
> ```bash
> du -sh ~/.cache/huggingface/hub/* | sort -h
> ls ~/.cache/huggingface/hub | grep '^models--'
> ```
>
> Clearing a cache entry is recoverable — it re-downloads — but it is still someone
> else's bandwidth bill. Never clear it blind as part of archiving an unrelated project.

### 2. Docker Cleanup
```bash
# Hapus dangling images
docker image prune -f

# Hapus build cache
docker builder prune -f

# Hapus unused containers
docker container prune -f

# (Optional) Hapus unused volumes
docker volume prune -f
```

**Estimated savings:** ~1-2 GB

### 3. Data Cleanup
```bash
# Hapus file .gz setelah extracted
rm data/raw/*.gz

# (Optional) Compress hg38.fa jika tidak digunakan lagi
gzip data/raw/hg38.fa
# Catatan: File ini butuh untuk re-generate ENCODE data
```

**Estimated savings:** ~1 GB (compressed hg38)

### 4. Remove Test Scripts
```bash
# Hapus test scripts yang sudah tidak dipakai
rm scripts/test_trainer.py
rm scripts/test_trainer_simple.py
rm scripts/test_nucleotide_transformer.py
```

**Estimated savings:** ~50 KB (negligible)

---

## 📦 Archive or Move to External Storage

### Data yang Bisa Di-archive:
- `data/raw/hg38.fa` (3.1 GB) - Move ke external drive jika sudah tidak generate data baru
- `data/raw/encode_k562.csv` (13 MB) - Backup tapi tetap di local
- `results/checkpoints/` - Model checkpoints yang tidak final

### Cara Archive:
```bash
# Buat archive folder
mkdir -p ~/external_backup/cre-mutation-map

# Move hg38 ke external
mv data/raw/hg38.fa ~/external_backup/cre-mutation-map/

# Symlink jika masih butuh akses
ln -s ~/external_backup/cre-mutation-map/hg38.fa data/raw/hg38.fa
```

---

## 🚫 DO NOT Delete

File-file ini **JANGAN** dihapus:
- `data/raw/encode_k562.csv` - Dataset utama
- `results/final_model/` - Model yang sudah trained
- `results/baseline_encode.json` - Baseline metrics
- `docker/Dockerfile` - Environment definition
- `src/` - Source code
- `config/` - Configuration files

---

## 💾 Storage Summary (Before Cleanup)

| Item | Size | Keep? |
|------|------|-------|
| hg38.fa | 3.1 GB | Archive |
| Docker images | ~5-6 GB | Keep (1 final image) |
| Conda cache | ~2 GB | Delete |
| HuggingFace cache | ~1 GB (was 4.3 GB) | **Keep** — shared, owned by other tools |
| Results/checkpoints | Variable | Keep final only |
| **Total recoverable** | **~5-8 GB** | |

---

## ⚡ One-Command Cleanup Script

```bash
#!/bin/bash
# Quick cleanup script - run after training is stable

echo "🧹 Starting cleanup..."

# Cache cleanup
echo "Cleaning conda cache..."
mamba clean --all -y

echo "Cleaning pip cache..."
pip cache purge

# Docker cleanup
echo "Cleaning Docker..."
docker image prune -f
docker builder prune -f
docker container prune -f

# Remove test files
echo "Removing test scripts..."
rm -f scripts/test_*.py

echo "✅ Cleanup complete!"
echo "Run 'du -sh data/ results/ ~/.cache/huggingface' to check savings."
```

Save script ini sebagai `scripts/cleanup.sh` dan jalankan:
```bash
chmod +x scripts/cleanup.sh
./scripts/cleanup.sh
```

---

## 📊 Expected Final Storage Usage

After cleanup:
- Project files: ~500 MB
- Docker image (1 final): ~5 GB
- Data (if archived): ~50 MB (just CSV)
- **Total: ~5.5 GB** (down from ~15+ GB)
