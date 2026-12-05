"""Minimal test runner for machines without pytest: python tests/run_tests.py"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_dimred
import test_milestone1
import test_svm

failed = 0
for t in (test_milestone1, test_svm, test_dimred):
    for name in sorted(n for n in dir(t) if n.startswith("test_")):
        try:
            getattr(t, name)(); print(f"PASS  {name}")
        except Exception:
            failed += 1; print(f"FAIL  {name}"); traceback.print_exc()
print(f"\n{'ALL TESTS PASSED' if not failed else str(failed) + ' FAILED'}")
sys.exit(1 if failed else 0)
