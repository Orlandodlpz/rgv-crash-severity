"""Records-only XGBoost (E1 and its ablations). Same as
`python src/train_gbdt.py --model xgb ...`; kept so earlier commands still work.

Usage (from the repo root):
    python src/train_xgb.py --name "E1 XGBoost records-only"
    python src/train_xgb.py --name "E1 no location" --no-location
    python src/train_xgb.py --name "RQ2 no roadway" --drop-groups roadway
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_gbdt import main  # noqa: E402

if __name__ == "__main__":
    main(default_model="xgb")
