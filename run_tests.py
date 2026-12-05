import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
try:
    import pytest
except ImportError:
    print("Install pytest to run tests: pip install pytest")
    raise SystemExit(1)
raise SystemExit(pytest.main(["-q", str(Path(__file__).parent / "tests")]))
