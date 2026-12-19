# CRE Mutation Map

> Regulatory variant effect prediction from genomic foundation models. **Archived December 2026.**

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: archived](https://img.shields.io/badge/status-archived-lightgrey.svg)](docs/HANDOFF.md)

---

## Read this first

This project is archived and **no model was ever trained**. It is published because the
audit that stopped it produced a result worth keeping, and because the scaffolding is
reusable.

An audit in December 2026 found two defects that invalidated the original plan:

1. **The dataset measures CTCF binding, not DNase accessibility.** The ENCODE accession used
   (`ENCFF396BZQ`) is CTCF ChIP-seq, verified by md5 against the ENCODE portal. The original
   documentation described it as DNase-seq throughout.
2. **The negative control made the task close to trivial.** Negatives were uniformly random
   genomic windows, so the classes differ mostly in base composition. GC content *alone*
   separates them at ROC-AUC 0.748; the full k-mer baseline reaches 0.783. The model had
   almost nothing to learn beyond counting G and C.

Fine-tuning on this data would have produced a more accurate GC detector, and the planned
saturation-mutagenesis map would have reported that G→A and C→T substitutions matter
everywhere — a uniform map carrying no positional information.

The project stopped before any GPU time was spent and before anything was published or
deployed.

### Documentation

| Document | What it covers |
|---|---|
| [`docs/HANDOFF.md`](docs/HANDOFF.md) | What runs, what is broken, what was decided and why. **Start here.** |
| [`docs/DATA.md`](docs/DATA.md) | Data provenance, checksums, the defect quantified, and how to rebuild correctly |
| [`docs/PROPOSAL.md`](docs/PROPOSAL.md) | A research plan that is actually defensible, with two independent aims |
| [`plan/init-plan.md`](plan/init-plan.md) | The original plan, kept unedited as a historical record. Its dataset description is wrong — see `docs/DATA.md`. |

**If you are resuming this work, do not start by fixing the broken code.** The broken code is
not the problem. `docs/HANDOFF.md` §6 gives the right order.

---

## What the project was trying to do

Most disease-associated variants fall in non-coding regulatory DNA, where effects are far
harder to interpret than in coding sequence — there is no codon table to read. The plan was
to fine-tune a genomic foundation model to predict regulatory activity from sequence, run
in-silico saturation mutagenesis to build base-resolution sensitivity maps, and validate
against known disease variants.

The question is sound. The execution had the defects above, and the framing also had a
positioning problem: long-context models such as Enformer already perform this task with
196 kb of input context and have been benchmarked against MPRA saturation-mutagenesis data.
A 200 bp single-cell-line model cannot compete on the same ground.

[`docs/PROPOSAL.md`](docs/PROPOSAL.md) reframes it into two questions that *are* answerable
on a laptop GPU: how much reported performance in this subfield is an artifact of
negative-set construction, and how much CTCF variant-effect signal is recoverable from local
sequence alone.

---

## Results

One baseline run, on the defective dataset. Reported here only so the artifact is visible.

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| GC content alone (1 feature) | — | — | — | **0.748** |
| k-mer baseline (k=6, 4,096 features) | 0.649 | 0.756 | 0.698 | **0.783** |
| Nucleotide Transformer + QLoRA | never trained | | | |

The full k-mer feature set buys 0.035 AUC over counting G and C. That gap is the finding.

Note that ROC-AUC is reported because that is what the baseline script wrote; PR-AUC would
have been the appropriate primary metric for imbalanced data, as the project's own plan had
already noted. See [`docs/HANDOFF.md`](docs/HANDOFF.md) §3.7.

---

## Repository contents

```
cre-mutation-map/
├── docs/                 # Audit, data provenance, research plan  ← the useful part
├── src/
│   ├── data/            # Preprocessing, PyTorch Dataset          (works)
│   ├── models/          # k-mer baseline, DNABERT wrapper         (baseline works)
│   ├── training/        # train_baseline.py works; trainer.py does not
│   ├── inference/       # EMPTY — saturation mutagenesis never written
│   └── evaluation/      # EMPTY — metrics and SHAP never written
├── scripts/             # Data preparation, dummy data generator
├── nextflow/            # Pipeline skeleton (does not compile)
├── config/              # Hydra configuration
├── docker/              # Dockerfile for the training environment
├── huggingface/         # Gradio stub — returns a hardcoded score, do not deploy
├── notebooks/           # 01_data_exploration.ipynb
├── tests/               # 13 test functions
└── plan/                # Original plan, unedited
```

688 lines of Python, of which the two directories holding the project's intended
contribution are empty.

---

## Running what works

Data is not in version control and was deleted at archival.
[`docs/DATA.md`](docs/DATA.md) §6 has the rebuild procedure, including the assay-verification
step that would have prevented defect 1.

```bash
docker build -t cre-mutation-train:latest -f docker/Dockerfile .
```

The baseline, once data exists:

```bash
python src/training/train_baseline.py \
    --input data/raw/encode_k562.csv \
    --output results/baseline_encode.json \
    --subset 5000
```

Report the GC-only floor next to any number this produces. That single habit is what the
archived version of this project lacked.

`src/training/trainer.py` raises `NameError` on first run — `AutoModel` is used but never
imported. `nextflow/main.nf` fails to compile. Both are diagnosed in
[`docs/HANDOFF.md`](docs/HANDOFF.md) §3.

---

## Hardware this was scoped for

Intel i7-13620H (16 threads), 16 GB RAM, RTX 4050 Laptop (6 GB VRAM), 512 GB storage.

The work does not need more than this. Sequences are 200 bp, roughly 34 tokens under a 6-mer
tokenizer, so `config/default.yaml`'s `max_length: 512` wastes about 15× the necessary
compute; at 64 tokens, batch sizes of 16–32 fit in 6 GB under QLoRA and a full fine-tune is
hours rather than days. Saturation mutagenesis is 600 forward passes per 200 bp region —
minutes, not a reason to reach for a cluster. See [`docs/PROPOSAL.md`](docs/PROPOSAL.md) §5.

---

## Key technologies

PyTorch, Hugging Face Transformers, PEFT/QLoRA, Hydra, Nextflow DSL2, Docker, pytest.
Pinned versions in [`plan/init-plan.md`](plan/init-plan.md) §4 were current in July 2026 and
should be revisited rather than trusted.

## Citation

```bibtex
@software{cre_mutation_map,
  author = {engkinandatama},
  title  = {CRE Mutation Map: an archived regulatory variant effect predictor,
            with an audit of negative-control construction},
  year   = {2026},
  url    = {https://github.com/engkinandatama/cre-mutation-map},
  note   = {Archived; no trained model. See docs/DATA.md for the dataset defect.}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- ENCODE Consortium and the Snyder lab — experiment [`ENCSR000EGM`](https://www.encodeproject.org/experiments/ENCSR000EGM/)
- [Nucleotide Transformer](https://huggingface.co/InstaDeepAI/nucleotide-transformer-100m-ref-genome) (InstaDeep)
- [DNABERT-2](https://huggingface.co/Zhihan1996/DNABERT-2-117M) (Zhou et al., 2023)
- UCSC Genome Browser — hg38 reference
- [gkmSVM](https://search.r-project.org/CRAN/refmans/gkmSVM/html/genNullSeqs.html) — the reference implementation for matched negative sets

## Contact

[@engkinandatama](https://github.com/engkinandatama) · [Issues](https://github.com/engkinandatama/cre-mutation-map/issues)
