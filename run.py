"""Entry point: python run.py <command>  (see src/mmrag/cli.py for the list)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
from mmrag.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
