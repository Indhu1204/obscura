from pathlib import Path
import sys
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
sys.path.insert(0,str(HERE/'src'))
sys.path.insert(0,str(ROOT/'src'))
