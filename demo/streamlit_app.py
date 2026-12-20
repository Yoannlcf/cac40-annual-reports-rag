"""Entry point of the online demo (Streamlit Community Cloud).

Streamlit Cloud installs the requirements.txt found next to the entry
file: demo/requirements.txt is small (no PyTorch, no models), because
the demo has no database and only shows the saved evaluation answers.
This file just runs the real app from the project root.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "streamlit_app.py"), run_name="__main__")
