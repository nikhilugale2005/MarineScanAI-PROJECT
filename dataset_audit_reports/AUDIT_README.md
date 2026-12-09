# Dataset audit outputs

Generated at (UTC): 2026-12-07T11:15:34.271023+00:00

## What was inspected

The audit recursively inventoried regular files below `.\datasets` without
following symbolic links. When available, image files under `.\drishti_dataset`
were added as an external comparator only; they are outside the configured
datasets root. The audit hashed physical files, decoded candidate images one
at a time, parsed recognized annotations and metadata, streamed ZIP/TAR.GZ
members without extracting them, and compared exact and perceptual image hashes.

## Reproduce

From the project root, using the existing virtual environment:

```powershell
.venv\Scripts\python.exe scripts\dataset_audit\audit_all_datasets.py
```

Optional paths:

```powershell
.venv\Scripts\python.exe scripts\dataset_audit\audit_all_datasets.py --datasets-root datasets --output-dir dataset_audit_reports
```

The script uses Python standard-library modules plus Pillow and PyYAML when
available. Pillow is required for image inspection. A SQLite cache at
`.\dataset_audit_reports\.audit_cache.sqlite3` allows unchanged files to reuse their
SHA-256 and image metadata on reruns. Delete only that cache file if a fresh
recalculation is required; source data is never changed.

## Checks and limitations

- File signature checks and Pillow decoding were attempted for image candidates.
- SHA-256 and CRC32 are computed for physical files; ZIP members are streamed
  for CRC validation and TAR.GZ members are streamed in place.
- ZIP extraction comparison uses normalized member paths, sizes, and CRCs.
- RAR inspection requires an external RAR-compatible parser. If unavailable,
  the script reports that limitation and does not claim archive integrity.
- Candidate visual duplicates use 64-bit dHash with Hamming distance <= 5.
  These are review candidates, not definitive duplicates.
- Mask discovery and stem pairing are heuristic. Human verification is
  required to establish modality and semantic meaning.
- Missing source licenses, CRS definitions, class-name mappings, or sensor
  synchronization information are reported as unknown rather than inferred.

## Outputs

- `DATASET_AUDIT_REPORT.md`
- `DATASET_INVENTORY.csv`
- `DATASET_AUDIT.json`
- `DATASET_FILE_MANIFEST.csv`
- `DATASET_DUPLICATES_REPORT.md`
- `ALGORITHM_COMPATIBILITY_MATRIX.csv`
- `DATASET_STRUCTURE.txt`
- `AUDIT_README.md`

Errors, unsupported formats, and skipped symlinks are retained in the JSON
report. Review the report's limitations before using the findings to plan
training, fusion, or geospatial work.
