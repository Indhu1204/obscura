from pathlib import Path
import sys
HERE=Path(__file__).resolve().parents[1]
QROOT=HERE.parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(QROOT/'src'))
