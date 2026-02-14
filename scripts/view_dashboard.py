#!/usr/bin/env python3
"""Launch the TruLens evaluation dashboard.

Opens the Streamlit-based TruLens dashboard to visualize evaluation
results, compare app versions, and inspect individual traces.

Usage:
    python scripts/view_dashboard.py
    python scripts/view_dashboard.py --port 8502
    python scripts/view_dashboard.py --force
    python scripts/view_dashboard.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trulens.core import TruSession
from trulens.dashboard import run_dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port for the Streamlit dashboard (default: auto-select)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Kill any existing dashboard before launching",
    )
    args = parser.parse_args()

    session = TruSession()
    logger.info("Launching TruLens dashboard...")

    kwargs = {"session": session}
    if args.port is not None:
        kwargs["port"] = args.port
    if args.force:
        kwargs["force"] = True

    run_dashboard(**kwargs)

    port = args.port or 8501
    logger.info("Dashboard running at http://localhost:%d", port)
    logger.info("Press Ctrl+C to stop.")

    try:
        import time
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down dashboard...")
        from trulens.dashboard import stop_dashboard
        stop_dashboard(session=session)


if __name__ == "__main__":
    main()
