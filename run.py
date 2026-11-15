import sys

from iem_measure.crash import run_guarded
from iem_measure.app import main

if __name__ == "__main__":
    sys.exit(run_guarded(main))
