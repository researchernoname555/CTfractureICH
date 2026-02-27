from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


def _candidate_filenames(patient: int, slice_number: int) -> Iterable[str]:
    patient_ids = [str(patient), f"{patient:03d}", f"{patient:04d}"]
    filenames = []
    for pid in patient_ids:
        filenames.extend(
            [
                f"{pid}_{slice_number:03d}.jpg",
                f"{pid}_{slice_number:04d}.jpg",
                f"{pid}_{slice_number}.jpg",
            ]
        )
    return [
        *filenames,
        f"{slice_number:03d}.jpg",
        f"{slice_number:04d}.jpg",
        f"{slice_number}.jpg",
        f"slice_{slice_number:03d}.jpg",
        f"slice_{slice_number:04d}.jpg",
        f"slice_{slice_number}.jpg",
    ]

def try_resolve_slice_path(root_dir: str | Path, patient: int, slice_number: int) -> Path | None:
    root_dir = Path(root_dir)
    candidate_dirs = [root_dir / str(patient), root_dir / f"{patient:03d}", root_dir / f"{patient:04d}"]
    patient_dir = None
    for cdir in candidate_dirs:
        if cdir.exists():
            patient_dir = cdir
            break
    if patient_dir is None:
        return None

    for fname in _candidate_filenames(patient, slice_number):
        candidate = patient_dir / fname
        if candidate.exists():
            return candidate

    files = sorted([p for p in patient_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    matches = []
    slice_str = str(slice_number)
    for p in files:
        digits = re.findall(r"\d+", p.name)
        for d in digits:
            if int(d) == slice_number or d == slice_str or d.lstrip("0") == slice_str:
                matches.append(p)
                break
    if matches:
        return sorted(matches, key=lambda x: x.name)[0]

    if matches:
        return sorted(matches, key=lambda x: x.name)[0]

    return None


def resolve_slice_path(root_dir: str | Path, patient: int, slice_number: int) -> Path:
    path = try_resolve_slice_path(root_dir, patient, slice_number)
    if path is None:
        root_dir = Path(root_dir)
        patient_dir = root_dir / str(patient)
        files = sorted([p for p in patient_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if patient_dir.exists() else []
        sample = ", ".join([p.name for p in files[:5]])
        raise FileNotFoundError(
            f"Could not resolve slice {slice_number} for patient {patient} in {patient_dir}. "
            f"Tried patterns: {', '.join(_candidate_filenames(patient, slice_number))}. "
            f"Sample files: {sample}"
        )
    return path
