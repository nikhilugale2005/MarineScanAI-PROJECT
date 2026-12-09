# MarineScanAI - Phase 0 Bugs and Risks

## Status labels

- **VERIFIED** - Direct source/report/test evidence.
- **NOT VERIFIED** - No evidence establishes or disproves it.
- **FAILED** - Current behavior or claim is demonstrably invalid or mismatched.
- **NEEDS INVESTIGATION** - Additional evidence or root-cause analysis is required.

## Critical

| Risk | Status | Evidence |
|---|---|---|
| YOLO evaluation does not match current checkpoint | FAILED | Saved report hash `3d02be38`, current artifact/run hash `e09286d2` |
| U-Net over-segmentation | FAILED | Precision 0.043013, Dice 0.080727, IoU 0.042061 |
| Autoencoder called an anomaly model without anomaly labels | FAILED claim risk | Only reconstruction MSE and validation percentile threshold |
| Camera test treated as four-class generalization | FAILED risk | Marseille lacks animal/plant support |
| SubPipe camera segmentation used as sonar masks | FAILED if performed | Camera Cam0 masks have no HF/LF stem matches |

## High

| Risk | Status | Details |
|---|---|---|
| DRISHTI leakage risk | NEEDS INVESTIGATION | Stem overlap train/val/test and DRISHTI/SubPipe timestamps |
| Synthetic ghost-net split overlap | NEEDS INVESTIGATION | 120 synthetic stems occur across all three splits |
| Autoencoder checkpoint training provenance | NEEDS INVESTIGATION | Script exists; complete epoch/checkpoint provenance is incomplete |
| U-Net threshold/hyperparameters | NEEDS INVESTIGATION | 0.50 test evaluation with no internal validation split |
| Camera models weak on validation | VERIFIED | Low val metrics and class support issues |
| SeaClear2.0 class mapping | NOT VERIFIED | IDs 0-3 lack local class-name mapping |
| History deletion leaves artifact files | VERIFIED behavior | Database delete explicitly retains files |
| Live Docker deployment | NOT VERIFIED | Dockerfile inspected, build not run |

## Medium

| Risk | Status | Details |
|---|---|---|
| Optional models load on demand | VERIFIED | camera/U-Net caches reduce startup memory |
| Heavy app startup requires baseline artifacts | VERIFIED | missing YOLO/AE/threshold stops app |
| Session batch data not durable | VERIFIED | batch staging and queue state are session/temp based |
| SQLite external deployment is ephemeral | VERIFIED/DEPLOYMENT LIMITATION | local file database, no shared service |
| Background batch worker absent | VERIFIED | synchronous chunk processing |
| Legacy navigation branches remain | VERIFIED | `Image Inspection` and `Reconstruction Analysis` are code-only legacy branches |
| No batch cleanup worker | NEEDS INVESTIGATION | explicit cleanup exists; abandoned workspace cleanup not guaranteed |
| Orphaned history artifacts | NEEDS INVESTIGATION | deletion policy deliberately retains files |
| Reviewer event history is application-level only | VERIFIED | Decision/note changes now append reviewer identity and UTC time; the SQLite log is not tamper-proof |

## Security and error handling

### VERIFIED protections

- ZIP member traversal checks.
- Supported image suffix whitelist.
- Per-image bytes, expanded bytes, upload bytes, pixel count, and image count limits.
- SHA-256 exact deduplication.
- PIL decoding validation.
- SQLite parameterized queries.
- WAL and foreign-key enforcement.
- Independent YOLO/autoencoder exception handling.
- Checkpoint/output overwrite refusal.

### Remaining protections needed

- Authentication is opt-in and must be enabled/configured for any networked deployment; authorized users currently share one data scope.
- No production encryption at rest.
- No secret logging system was identified, but `.env` and Streamlit secrets are ignored.
- No antivirus/malware scan.
- No shared database or object storage.
- No formal audit trail for reviewer identity.

## Known implementation bugs from earlier reports

The earlier technical report mentioned stale single-image state beside a newly uploaded image. The current source has a stale-result clearing mechanism in the legacy branch and AppTest coverage, but **NOT VERIFIED** as fixed across every rerun/browser interaction.

Earlier batch reports also stated that the current primary YOLO checkpoint hash matched an evaluation; that was stale for the current checkout. Current direct hashes prove mismatch.

## Performance risks

- 100/500/1,000-image memory and throughput are not measured.
- Optional neural networks are cached and only requested models should run.
- Full batch processing is synchronous per chunk.
- Matplotlib/Plotly and repeated Streamlit reruns can increase memory usage.
- 6 GB RTX 3060 Laptop GPU is documented by request context but is not verified in repository configuration/tests.

## Deployment risks

- Docker build not executed.
- Docker has CPU PyTorch and mounts baseline models.
- Streamlit Community Cloud local disk is ephemeral.
- Dataset and generated artifacts are excluded by Git.
- Required model artifacts must be supplied separately.

## Priority bug fixes for approval

1. Correct YOLO evaluation provenance and regenerate report.
2. Reproduce and root-cause U-Net false positives.
3. Add an explicit training/checkpoint manifest schema.
4. Reconcile camera validation and test coverage.
5. Add safe batch/artifact cleanup and stale-reference tests.
6. Verify Docker and live Streamlit startup.
7. Add DRISHTI/DRISHTI-SubPipe leakage report.
8. Add no-fusion/no-SLAM disclaimers and preserve them in UI.
