# Anonymization Notes

This repository was sanitized for anonymous submission.

## What was sanitized

- Personal usernames and home-directory paths
- Cluster-specific absolute paths
- Non-anonymous labels in main documentation
- Notebook metadata and outputs in `notebooks/preprocess.ipynb`

## Replacement policy

Absolute paths were replaced with placeholders where applicable:
- `$PROJECT_ROOT`
- `$DATA_ROOT`
- `$TORCH_HOME`
- `$VENV_PATH`

## Validation command

```bash
HOME_PATH_REGEX='/(home|Users)/[^[:space:]]+'
CLUSTER_PATH_REGEX='/<cluster_root>/[^[:space:]]+'
IDENTITY_REGEX='(<username>|<fullname>|<lab_name>)'
rg -n "$HOME_PATH_REGEX|$CLUSTER_PATH_REGEX|$IDENTITY_REGEX" \
  README.md docs scripts/main notebooks src configs/main data_templates

# Full-repository public scan (excluding heavy local artifacts):
rg -n "legacy_platform_token|/Users/|/project/|<username>|<cluster_host>|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}" \
  . --hidden -g '!.git/**' -g '!dataset/**' -g '!output/**' -g '!outputs/**' -g '!logs/**' \
  -g '!supplementary/legacy/outputs_legacy/**' -g '!supplementary/legacy/artifacts/**'
```

Expected: no matches in main submission paths.
