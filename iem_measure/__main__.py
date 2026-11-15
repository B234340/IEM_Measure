import sys

from .app import main
from .crash import run_guarded

sys.exit(run_guarded(main))
