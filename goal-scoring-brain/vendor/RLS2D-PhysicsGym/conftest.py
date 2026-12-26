"""Make the repository importable when running a bare ``pytest`` from the root."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
