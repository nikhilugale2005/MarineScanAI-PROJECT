# Phase 9 - Database, Security and Reliability Report

## Status

Database artifact lifecycle safeguards improved and tested.

## Work completed

- Added `scan_artifact_paths()`.
- Added `delete_scan_and_unreferenced_artifacts()`.
- Updated the UI history deletion path.
- Artifact deletion is restricted to `results/inspection_history`.
- Files outside that root are never removed.
- Files referenced by another scan are preserved.

## Tests

Added tests for:

- unreferenced inside-root cleanup;
- shared artifact preservation;
- outside-root preservation.

## Remaining limitations

- No authentication or multi-user audit service.
- SQLite remains host-local.
- No external object store or backup scheduler.
