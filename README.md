# OBSCURA: Seeing what others miss

Static frontend (one HTML file, no framework, no build step, no backend).

## Layout
```
obscura/
  public/index.html    the whole app (HTML, CSS, JS)
  public/favicon.svg
  .gitignore
  README.md
```

## Run locally
```
cd obscura
npx serve public          # http://localhost:3000
# or: python3 -m http.server 4173 --directory public
```

## Deploy to Vercel
Settings (Add New > Project > import the Git repo):
- Framework Preset: Other
- Root Directory: the folder that contains `public/` (repo root if you push `obscura/` as the repo)
- Build Command: leave empty (turn Override on, keep it blank)
- Install Command: leave empty
- Output Directory: `public`
- Environment Variables: none

CLI alternative: `npx vercel --prod` from the `obscura` folder, with the same settings.

## Routing
Navigation uses URL hashes (`/#intel`, `/#lab`, `/#arena`, `/#tx`, `/#res`), so every
view opens directly and survives refresh without rewrites.

## Not connected (by design, shown honestly in the UI)
- Training / PCA / quantum kernel fitting: needs a Python backend (scikit-learn, Qiskit)
- Circuit execution: the Quantum Lab only plays back circuit structure visually
- Model Arena and measurement histogram: show data only from JSON files you load
- Transaction scoring: no model attached
Datasets are parsed in the browser and are never uploaded.
