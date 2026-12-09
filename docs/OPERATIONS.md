# Operations and deployment

## Supported operating mode

The default setup is a single trusted workstation. Start the app from the project root with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app binds to `127.0.0.1` by default, keeping unauthenticated local mode on the operator's machine. The Dockerfile explicitly overrides the bind address inside its container; the example in `README.md` publishes that port only on `127.0.0.1`.

## Require organization sign-in

For a network-accessible deployment, configure an OpenID Connect (OIDC) provider and require sign-in. Create `.streamlit/secrets.toml` locally or through the deployment secret manager; do not commit it:

```toml
[auth]
redirect_uri = "https://marine-scan.example.org/oauth2callback"
cookie_secret = "generate-a-long-random-secret"
client_id = "your-client-id"
client_secret = "your-client-secret"
server_metadata_url = "https://your-identity-provider/.well-known/openid-configuration"
```

Set these deployment environment variables:

```text
MARINESCANAI_AUTH_REQUIRED=true
MARINESCANAI_ALLOWED_EMAILS=operator@example.org,reviewer@example.org
```

The allowlist is case-insensitive and must contain at least one address. Users who authenticate successfully but are absent from the allowlist are denied access. The OIDC redirect URI must match the actual HTTPS address and the provider registration. Streamlit authentication also requires the `Authlib` dependency, included through `streamlit[auth]` in the project requirements.

For a managed host or container behind a trusted HTTPS ingress, set `STREAMLIT_SERVER_ADDRESS=0.0.0.0` (or the platform's equivalent) so the ingress can reach the app. Keep OIDC required and the allowlist configured before doing so.

All permitted users share the same project records, scan history, and local database. This is suitable only for a trusted team on one controlled host. It is not tenant isolation or role-based access control. A multi-site or multi-customer service needs separate authorization scopes and a shared database/object store designed for that deployment.

Without `MARINESCANAI_AUTH_REQUIRED=true`, the app runs in local workstation mode and labels reviewer changes as `local-user`. Do not expose that mode to a network.

## Human decision records

Changes to a review status or its notes are appended to the `review_events` table in the SQLite database. The Inspection Queue, Inspection History, and single-image workflow show the decision history with the reviewer identity and UTC time. No event is added when a reviewer saves an unchanged decision. This is an application history, not a tamper-proof compliance ledger; protect the database and its backups with host-level access controls.

## Backups and recovery

The database and its referenced evidence files are both needed to restore a review. Keep protected backups of `marinescanai.db` and `results/inspection_history/` together, and regularly test restoration into a separate copy before relying on them. Stop the app while copying evidence files so a concurrent scan cannot leave a partially copied artifact set. Preserve the database's `-wal`/`-shm` files if copying the live database at the filesystem level; a SQLite online backup is preferred for live snapshots.

Keep backups encrypted at rest and apply the retention period required by your organization. Scan files and reviewer notes can contain operationally sensitive information.

## Model and field-use boundary

The application is an evidence-review aid. It does not provide a calibrated hazard probability, autonomous navigation, seabed depth from sonar intensity, or a safety decision. Have a qualified reviewer inspect every output. Use field data from the target sensors and survey sites to establish detection performance before operational reliance. YOLO and autoencoder evaluation hashes now match their configured runtime checkpoints. The DRISHTI test split has prior diagnostic use and is not an independent field holdout; the autoencoder has no anomaly labels; the U-Net, camera models, and modality classifier retain the evaluation limits documented in `README.md` and `MODEL_AUDIT.md`.

## Release checklist

- Run `python scripts/operational_check.py` and resolve all blockers.
- Configure OIDC, HTTPS, and the reviewer allowlist before enabling network access.
- Supply model artifacts from a controlled, hash-verified release package.
- Confirm the model manifest and evaluation hashes refer to the exact runtime artifacts.
- Test database migration and backup restoration against a copy of production data.
- Measure batch throughput and peak memory on the actual target hardware.
- Confirm local data and model licenses permit the intended use and redistribution.
- Keep a qualified human reviewer responsible for operational decisions.
