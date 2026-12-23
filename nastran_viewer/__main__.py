"""`python -m nastran_viewer <deck or sweep folder>`"""
import sys
from pathlib import Path

from . import show, show_sweep

if len(sys.argv) != 2:
    sys.exit("Usage: python -m nastran_viewer <deck.bdf | folder saved by material-sweep --out>")
if Path(sys.argv[1]).is_dir():
    show_sweep(sys.argv[1])
else:
    import _nastran_rs

    show(_nastran_rs.run_bdf_file(sys.argv[1]))
