"""Run from a checkout without installing the Windows-only root project."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from segformer.cli import main

if __name__ == "__main__":
    main()
