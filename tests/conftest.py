import os
import sys
import tempfile

# make the project importable without installing it
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# writable matplotlib config dir: avoids the "~/.matplotlib not writable" warning on
# read-only HOME (CI, sandboxes)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig_tests"))
