# Submission Checklist

Date: 2026-02-27

| Check | Status | Evidence |
| --- | --- | --- |
| Anonymous README/docs in main scope | PASS | `README.md`, `docs/ANONYMIZATION.md` |
| Main pipeline isolated | PASS | `configs/main/`, `scripts/main/` |
| Supplementary and legacy separation | PASS | `supplementary/ablation/`, `supplementary/legacy/` |
| Preprocessing notebook present and clean | PASS | `notebooks/preprocess.ipynb` (no outputs) |
| Data templates and schema only (no real data) | PASS | `data_templates/*.csv`, `data_templates/split_schema.md` |
| Ignore policy for heavy/local artifacts | PASS | `.gitignore` includes `dataset/`, `output/`, `outputs*/`, checkpoints, logs, media, `*.pdf` |
| Main-path Python static checks | PASS | `python3 -m py_compile` on `src/{train,eval,infer,gradcam}.py` and `scripts/main/*.py` |
| Main command interfaces resolve | PASS | `python3 -m src.train --help`, `python3 -m src.infer --help`, `python3 -m src.eval --help` |
| No personal path/name tokens in main scope | PASS | `rg` scan on `README.md docs scripts/main notebooks configs/main src data_templates` |
| No legacy platform/user tokens in repo text | PASS | full scan for concrete usernames, concrete cluster hosts, and emails (excluding heavy artifact dirs) |
| No git operations performed | PASS | Manual process constraint respected |

Notes:
- Local heavy folders (`dataset/`, `output/`, `outputs/`, `logs/`, `supplementary/legacy/outputs_legacy/`, `supplementary/legacy/artifacts/`) remain on disk by design and are excluded from submission scope via `.gitignore`.
