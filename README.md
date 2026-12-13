# OBSCURA: Seeing what others miss

Obscura keeps its original vanilla HTML frontend and adds a read-only research API for saved quantum experiments. No model is trained when the site is opened.

## Local full-stack run

From this project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m backend.import_research
$env:OBSCURA_RF_V2_ARCHIVE = "$env:USERPROFILE\Downloads\OBSCURA_RF_V2.zip"
.\.venv\Scripts\python.exe -c "import sys, sklearn; print(sys.executable); print(sklearn.__version__)"
$env:PORT = "43173"
.\.venv\Scripts\python.exe server.py
```

With port 43173 free, this launches the compatible local app at `http://127.0.0.1:43173/`. Open the exact URL printed by this process and keep the browser on that origin. If 43173 is occupied, the server chooses the next free port and prints it. An older process on 4173 may be running another Python environment. With the local blank `runtime-config.js`, frontend API requests use the page's own origin, so opening a stale 4173 tab will contact that stale server. Do not infer the active origin from a port number: check the process command and `/api/transactions/models`. The local WSGI server binds only to loopback. The frontend routes remain hash-based (`#intel`, `#lab`, `#arena`, `#tx`, `#res`, `#quantum`). Intelligence Lab and Model Arena share a browser-session dataset registration; only encoded feature angles and eligible feature names are stored by the API for 30 minutes. Circuit preview requests identify a registered sample and feature selection, and the backend builds the returned gates from its stored angles. Mapped RF V2 records are sent only when evaluation is requested.

The Quantum Research API remains GET-only and read-only. It serves overview, phases, experiments, details, comparisons, report summaries, and `/healthz`. Separate Swipe Lab and Circuit Studio endpoints support RF V2, educational simulation, and circuit previews. The importer reads fixed Phase 2.5—5 artifact paths and writes the generated snapshot at `backend/data/quantum_research.json`. RF V2 inference requires the checksum-verified archive, Python 3.11, and scikit-learn 1.6.1; without them the UI reports the model unavailable and does not fall back to simulation.

Run checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/backend -v
.\.venv\Scripts\python.exe -m unittest discover -s tests/frontend -v
.\.venv\Scripts\python.exe -m compileall -q backend server.py tests
node scripts/check_frontend.mjs
node --check scripts/build_frontend.mjs
```

## Production architecture

Keep the existing frontend on Vercel as a static site and host the WSGI API as a separate Render Python web service. The API catalogue remains read-only; RF V2 inference uses the pinned scikit-learn runtime and the verified archive supplied through `OBSCURA_RF_V2_ARCHIVE`.

Render's free web instances can sleep after 15 idle minutes and can take about a minute to wake, so the included `render.yaml` selects the paid Starter plan. Render documents paid web services from US$7/month and says they do not spin down. This is a deployment recommendation, not a quote or purchase. Vercel also supports Python WSGI functions, but its Python runtime is documented as Beta; the separate service keeps the existing static deployment intact and makes the current WSGI launch path easier to operate. Actual production latency and cold-start behavior have not been measured.

### Deployment sequence

1. Push this project to the Git provider connected to Render. In Render, create a Blueprint from the repository and review `render.yaml`. The service installs `requirements.txt`, starts `server:application` with Gunicorn, and checks `/healthz`.
2. Set Render environment variable `OBSCURA_ALLOWED_ORIGINS` to a comma-separated exact list of production frontend origins, for example `https://your-project.vercel.app,https://www.example.com`. Do not include paths or a trailing slash. Render supplies `PORT`.
3. Deploy the API and verify its `/healthz` plus `/api/quantum/overview` endpoints. Record the service's HTTPS origin.
4. In Vercel project settings, set `OBSCURA_API_BASE_URL` to that HTTPS origin (origin only, no path, credentials, query, or trailing slash). Set the production environment and any preview environment separately as needed.
5. Set the Vercel Build Command to `node scripts/build_frontend.mjs` and Output Directory to `public`. The build writes `public/runtime-config.js`; the script fails if the API origin is unset or malformed.
6. Deploy the Vercel frontend, then verify the served `runtime-config.js`, dashboard data, browser network requests, and Render CORS response. Update the Render origin allowlist whenever the production domain changes.

Required configuration:

| Service | Variable | Purpose |
| --- | --- | --- |
| Render API | `OBSCURA_ALLOWED_ORIGINS` | Exact Vercel production/preview origins allowed by CORS |
| Vercel frontend build | `OBSCURA_API_BASE_URL` | HTTPS API origin embedded in generated runtime config |
| Render runtime | `PORT` | Supplied by Render; no manual value needed |

No API credentials or frontend secrets are used. CORS is not authentication: the research API is public and read-only, as there was no existing app authentication to preserve. Do not place secrets in `OBSCURA_API_BASE_URL`.

The production Render runtime installs the pinned QSVC CPU stack from the root `requirements.txt`; when the ignored local `obscura_quantum/.venv` is absent, the QSVC worker uses the service Python. The verified QSVC model, preprocessor, mapping and metadata are kept in `obscura_quantum/artifacts/`; generated arrays and local virtual environments are excluded. The RF V2 ZIP remains outside Git. `OBSCURA_RF_V2_ARCHIVE` must point to a copy accessible on the Render service filesystem; a path on a developer's computer will not work in production. Until that artifact is securely supplied to the service, RF V2 correctly reports unavailable.

## Hosting comparison and limits

| Option | Compatibility | CORS / operations | Assessment |
| --- | --- | --- | --- |
| Vercel Python Function | Current official docs say WSGI is supported; Python runtime is Beta | Same-site deployment can avoid CORS; function bundle/exclusions and production build need Vercel verification | Technically viable, but changes the established static-only project path and remains Beta |
| Vercel frontend + Render API | Native WSGI process under Gunicorn; provided Blueprint is a deploy template, not an executed cloud test | Requires an exact CORS allowlist and two deployment settings; paid service avoids free-tier sleeping | Recommended for operational simplicity and preserving the static frontend |

The Render deployment has not been created. This project has not been deployed or published. Verify the provider build and live CORS behavior before calling production readiness complete.

## Swipe Lab (internal educational simulation)

Open `/#swipe` in the running site. The synthetic virtual card submits to the backend; no real payment is attempted. Educational Simulation remains the default and is labeled **Educational Fraud Simulation: Demonstration Only**. Optional RF V2 results are labeled separately and are shown only when the checksum-verified model loads in a compatible backend environment.

Transaction routes include `POST /api/transactions/simulate` for Educational Simulation and `POST /api/transactions/rf-v2` for the separately selected RF V2 model, plus `GET /api/transactions/models`, session history, lookup, replay, and reset. The browser supplies a session token and an `Idempotency-Key`; RF V2 maintains separate per-card histories inside each demo session. The archive's bundled `card_state.pkl` is not loaded. State is memory-only and cleared on reset, expiry, or server restart. The educational rules remain the default and never substitute silently for RF V2.

RF V2 requires all 12 fields from the archive's raw input contract and a compatible installed Python environment. Configure `OBSCURA_RF_V2_ARCHIVE` to the verified archive and run the service using the existing isolated environment that matches the artifact, for example:

```powershell
$env:OBSCURA_RF_V2_ARCHIVE = "C:\path\to\OBSCURA_RF_V2.zip"
.\.venv\Scripts\python.exe server.py
```

The verified archive SHA-256 is `1150de99e356755213f05dd8a4ff28b0fcf73a5cd185fafab955aa7b3522de20`. Incompatible environments report RF V2 unavailable. Dataset inference accepts numeric synthetic card IDs and explicit `SYNTH_CARD_…` fixture IDs; readable fixture IDs are deterministically namespaced to numeric synthetic history keys before they reach the saved scorer. Arbitrary strings and real card data remain rejected. This runtime does not have SHAP installed, so it returns the genuine RF V2 prediction and model score without SHAP feature contributions. Do not enter real customer or card data.

Quantum Lab keeps three experiences distinct. **Verified research circuits** reproduce the five archived four-qubit configurations from manual angles and show ideal CPU statevector probabilities; they are not live transaction inference. **Build and simulate your own circuit** lets a user choose qubits, gates, layers, topology, and angles for an independent ideal CPU statevector experiment; it is not fraud detection, QSVC inference, or a frozen result. In Transactions, **Circuit used by the saved fraud model** is the verified circuit preview returned alongside saved QSVC inference, using that transaction's actual preprocessed angles. A separate dataset circuit explorer can preview uploaded-feature encodings, but it is not the saved QSVC inference circuit.

The Model Arena can run the frozen Phase 2.5 QSVC using `POST /api/qsvc/predict`. It builds the saved model's four historical behavioral features locally from transaction timestamps, card identifiers and amounts; those raw fields and labels are not sent for QSVC inference. The isolated `obscura_quantum/.venv` runtime loads the integrity-checked QSVC and saved preprocessor, applies the frozen ZZFeatureMap with Aer statevector simulation, and uses the validation-selected threshold. Returned SVC margins are not calibrated probabilities. Ground-truth metrics are computed in the browser only when valid labels are available. This is CPU simulation, not QPU execution, retraining, or evidence of quantum advantage. Dataset history before the first uploaded row is unavailable and treated as empty.

The saved QSVC worker requires the already-prepared isolated runtime (scikit-learn 1.6.1, Qiskit 1.4.2, Aer 0.17.0 and Qiskit Machine Learning 0.8.2). If it is outside the default `obscura_quantum/.venv` path, set `OBSCURA_QSVC_PYTHON` to that environment's Python executable before starting `server.py`. If the runtime or verified artifacts are missing, the endpoint fails closed with an unavailable response.

The Intelligence Lab's separate `POST /api/quantum-kernel/fit` experiment remains a fresh per-upload fit on user-selected encoded features. It trains a new SVC for that temporary experiment and must not be confused with the saved QSVC inference path above.

## Research interpretation

Phase 4.1 comparisons use the frozen chronological 100k test window and distinguish the original RBF baseline from the matched RBF baseline. Phase 5 uses validation data only; test metrics remain null and the site states Validation result only — future evaluation pending. Cross-window scores are not presented as paired comparisons. Simulator results are classical simulations and do not demonstrate quantum advantage.

## Existing product limits

- The Quantum Lab circuit explorer runs an ideal CPU statevector simulation for supported circuits; no quantum hardware or live QSVC inference is connected. The legacy circuit playback remains visualization-only.
- RF V2 runs only when its verified archive and compatible Python environment are available; otherwise the UI reports it unavailable.
- Saved QSVC inference uses the frozen Phase 2.5 model on the CPU when its verified artifact and runtime are available. It returns decision margins, not probabilities, and does not establish quantum advantage. The separate Intelligence Lab kernel experiment fits a temporary model and remains distinct.
- Model Arena keeps experiment-results JSON import separate from transaction CSV upload. Transaction rows are parsed locally; encoded feature angles are registered for circuit exploration, while mapped RF V2 fields and optional labels are sent only when inference is requested. The API response contains masked identifiers and prediction results rather than raw rows. Dataset sessions are process-memory state and expire after 30 minutes or a server restart.
