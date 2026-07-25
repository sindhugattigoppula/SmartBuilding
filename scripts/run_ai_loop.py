"""
run_ai_loop.py
The AI-controlled run — this is the actual PoC. Produces the data the
dashboard compares against run_baseline.py's output.

Usage:
    set PYTHONPATH=%PYTHONPATH%;.        (Windows)
    python scripts/run_ai_loop.py
"""

from src.orchestrator.control_loop import ClosedLoopController
from src.utils.config import DEFAULT_CONFIG


def main():
    controller = ClosedLoopController(DEFAULT_CONFIG, run_name="ai_run")
    controller.run(decision_every_n_snapshots=4)


if __name__ == "__main__":
    main()
