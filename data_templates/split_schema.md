# Split CSV Schema

Required columns:

- `PatientNumber` (int)
- `SliceNumber` (int)
- `Fracture_Yes_No` (0/1)

Optional columns:

- hemorrhage subtype indicators for auxiliary analyses

Notes:

- `PatientNumber` + `SliceNumber` uniquely identifies a sample.
- Main configs expect `label_col: Fracture_Yes_No`.
