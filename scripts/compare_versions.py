#!/usr/bin/env python3
"""Compare evaluation results across app versions.

Displays the TruLens leaderboard showing aggregate metric scores
for different app versions, and optionally exports results to CSV.

Usage:
    python scripts/compare_versions.py
    python scripts/compare_versions.py --export results.csv
    python scripts/compare_versions.py --app-name my_rag_app
    python scripts/compare_versions.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trulens.core import TruSession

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
        "--app-name",
        type=str,
        default=None,
        help="Filter results to a specific app name",
    )
    parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Export leaderboard to a CSV file",
    )
    args = parser.parse_args()

    session = TruSession()

    # Get leaderboard
    logger.info("Fetching leaderboard...")
    leaderboard = session.get_leaderboard()

    if leaderboard.empty:
        logger.warning("No evaluation data found. Run an evaluation first.")
        sys.exit(0)

    print("\n" + "=" * 70)
    print("APPLICATION LEADERBOARD")
    print("=" * 70)
    print(leaderboard.to_string())
    print("=" * 70)

    # Get detailed records
    logger.info("Fetching detailed records...")
    records_df, feedback_cols = session.get_records_and_feedback(
        app_name=args.app_name,
    )

    print(f"\nTotal records: {len(records_df)}")
    print(f"Feedback columns: {', '.join(feedback_cols)}")

    if feedback_cols:
        print("\nFeedback Score Summary:")
        print("-" * 50)
        for col in feedback_cols:
            if col in records_df.columns:
                scores = records_df[col].dropna()
                if not scores.empty:
                    print(
                        f"  {col}: "
                        f"mean={scores.mean():.3f}, "
                        f"min={scores.min():.3f}, "
                        f"max={scores.max():.3f}, "
                        f"count={len(scores)}"
                    )

    if args.export:
        records_df.to_csv(args.export, index=False)
        logger.info("Results exported to %s", args.export)

    print()


if __name__ == "__main__":
    main()
