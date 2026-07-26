"""
run_ai_loop.py
AI-controlled closed-loop run.
"""

import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.orchestrator.control_loop import ClosedLoopController
from src.utils.config import DEFAULT_CONFIG


def main():
    controller = ClosedLoopController(DEFAULT_CONFIG, run_name="ai_run")
    controller.run(decision_every_n_snapshots=1)


if __name__ == "__main__":
    main()
