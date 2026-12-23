"""`python -m nastran_viewer <deck or saved sweep>`"""
import sys
from pathlib import Path

from . import show

if len(sys.argv) != 2:
    sys.exit("Usage: python -m nastran_viewer <deck.bdf | folder from save_sweep()>")
if Path(sys.argv[1]).is_dir():
    show(sys.argv[1])
else:
    import _nastran_rs

    show(_nastran_rs.run_bdf_file(sys.argv[1]))
