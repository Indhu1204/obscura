"""Export/validate JSON and CSV registry for later website integration."""
from pathlib import Path
from experiment_registry import ExperimentRegistry
ROOT=Path(__file__).resolve().parents[1]/'results'
r=ExperimentRegistry(ROOT)
r.export()
print(f'Exported {len(r.records)} records to {r.path} and {r.csv_path}')

