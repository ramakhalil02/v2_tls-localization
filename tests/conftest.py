import sys
from pathlib import Path

# Allows `pytest` without installing the package (pip install -e . also works).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
