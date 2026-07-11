from pathlib import Path
import runpy
import sys

GLANCE_ROOT = Path(__file__).resolve().parents[1]
if str(GLANCE_ROOT) not in sys.path:
    sys.path.insert(0, str(GLANCE_ROOT))

runpy.run_module("actionable_tabglance.run_actionable_tabglance", run_name="__main__")
