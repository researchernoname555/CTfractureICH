from __future__ import annotations

import argparse
import csv
from pathlib import Path


def classify(path: Path) -> tuple[str, str]:
    s = str(path)
    if s.startswith("configs/main/"):
        return "config", "main"
    if s.startswith("configs/supplementary/"):
        return "config", "supplementary"
    if s.startswith("scripts/main/"):
        return "script", "main"
    if s.startswith("scripts/supplementary/"):
        return "script", "supplementary"
    if s.startswith("supplementary/"):
        return "supplementary", "supplementary"
    if s.startswith("src/"):
        return "source", "core"
    if s.startswith("docs/"):
        return "doc", "main"
    if s.startswith("notebooks/"):
        return "notebook", "main"
    if s.startswith("data_templates/"):
        return "data_template", "main"
    if s.startswith("output/") or s.startswith("dataset/"):
        return "artifact", "heavy_local"
    if s.startswith("supplementary/legacy/outputs_legacy/"):
        return "artifact", "heavy_local"
    if s.startswith("supplementary/legacy/artifacts/"):
        return "artifact", "heavy_local"
    return "other", "other"


def main() -> None:
    p = argparse.ArgumentParser(description="Build deterministic project manifest.")
    p.add_argument("--root", type=str, default=".")
    p.add_argument("--out", type=str, default="docs/manifest_inventory.csv")
    args = p.parse_args()

    root = Path(args.root).resolve()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    skip_prefixes = {
        "dataset",
        "output",
        "logs",
        "artifacts",
        "__pycache__",
    }

    rows = []
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(root)
        if rel.name == ".last_cluster_sync":
            continue
        parts = rel.parts
        if any(part in skip_prefixes for part in parts):
            continue
        if any(part.startswith("outputs") for part in parts):
            continue
        ftype, scope = classify(rel)
        rows.append((str(rel), ftype, scope, fp.stat().st_size))

    # High-level heavy artifact indicators (directory-level, deterministic).
    for heavy in ["dataset", "output", "outputs", "logs", "supplementary/legacy/outputs_legacy", "supplementary/legacy/artifacts"]:
        p = root / heavy
        if p.exists():
            rows.append((f"{heavy}/", "artifact_dir", "heavy_local", 0))

    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "type", "scope", "size_bytes"])
        w.writerows(rows)

    print(f"wrote manifest: {out}")


if __name__ == "__main__":
    main()
