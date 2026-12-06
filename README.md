# G37: Out-of-Distribution (OOD) Detection for News Topic Classification

Reproducible codebase for **Layer-Aware Score Fusion (LASF)** and **Meta-LASF** using `RoBERTa-base` under same-domain category shift on AG News and 20 Newsgroups.

## Repository Structure
- `data/splits/`: Deterministic JSON split files enforcing strict zero-leakage (held-out OOD labels never seen during training or tuning).
- `src/`: Scripts for dataset preparation (`01_prepare_splits.py`), multi-seed fine-tuning (`02_train_roberta.py`), baselines (`03_baselines.py`), and LASF + novelties (`04_lasf_novelty.py`).
- `outputs/tables/` & `outputs/figures/`: Observed experimental metrics, statistical bootstrap intervals, and publication figures.