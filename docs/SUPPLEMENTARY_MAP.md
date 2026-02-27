# Supplementary Map

## Main submission paths

- `src/`
- `configs/main/`
- `scripts/main/`
- `notebooks/preprocess.ipynb`
- `data_templates/`
- `docs/`

## Supplementary paths

### Ablation

- `configs/supplementary/ablation/`: non-main experiment configs
- `scripts/supplementary/ablation/`: ablation/analysis utilities
- `supplementary/ablation/tables/`: extended result tables
- `supplementary/ablation/configs/`: mirrored ablation configs
- `supplementary/ablation/scripts/`: mirrored ablation scripts

### Legacy

- `scripts/supplementary/legacy/cluster_legacy/`: cluster/orchestration scripts from legacy workflow
- `supplementary/legacy/cluster_legacy/`: mirrored legacy scripts
- `supplementary/legacy/cluster/`: moved legacy docs and cluster scripts
- `supplementary/legacy/assets/`: legacy pretrained model assets
- `supplementary/legacy/artifacts/`: local legacy artifacts kept on disk but excluded by `.gitignore`
- `supplementary/legacy/outputs_legacy/`: legacy run outputs kept on disk but excluded by `.gitignore`

These paths are retained for traceability but are not required to reproduce the main paper pipeline.
