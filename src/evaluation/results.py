"""Evaluation results retrieval and display.

Provides utilities for waiting on feedback evaluation completion,
retrieving results as DataFrames, and launching the TruLens dashboard.
"""

import logging
from typing import Optional

import pandas as pd
from trulens.core import TruSession
from trulens.dashboard import run_dashboard

logger = logging.getLogger(__name__)


class ResultsRetriever:
    """Retrieves and displays evaluation results from a TruLens session.

    Handles waiting for asynchronous feedback evaluation to complete,
    fetching results as pandas DataFrames, and launching the interactive
    Streamlit dashboard.

    Example:
        >>> retriever = ResultsRetriever(session)
        >>> df = retriever.get_leaderboard()
        >>> retriever.launch_dashboard(port=8501)
    """

    def __init__(self, session: TruSession) -> None:
        """Initialize the results retriever.

        Args:
            session: Active TruLens session with recorded evaluation data.
        """
        self.session = session

    def retrieve_feedback_results(
        self, recording, timeout: float = 180
    ) -> pd.DataFrame:
        """Wait for and retrieve feedback results from a recording.

        Blocks until all feedback evaluations complete or timeout is reached.

        Args:
            recording: Recording context from a TruChain execution.
            timeout: Maximum seconds to wait for feedback completion.

        Returns:
            DataFrame with records as rows and feedback scores as columns.
        """
        logger.info(
            "Waiting for feedback results (timeout=%ds)...", timeout
        )
        results = recording.retrieve_feedback_results(timeout=timeout)
        logger.info("Retrieved feedback results: %d rows", len(results))
        return results

    def get_records_and_feedback(
        self,
        app_name: Optional[str] = None,
    ) -> pd.DataFrame:
        """Get all records and feedback scores for an application.

        Args:
            app_name: Optional application name to filter results.

        Returns:
            DataFrame containing records with their feedback scores.
        """
        logger.info("Fetching records and feedback data...")
        records_df, feedback_cols = self.session.get_records_and_feedback(
            app_name=app_name
        )
        logger.info(
            "Retrieved %d records with %d feedback columns",
            len(records_df),
            len(feedback_cols),
        )
        return records_df

    def get_leaderboard(self) -> pd.DataFrame:
        """Get the application leaderboard comparing versions by aggregate scores.

        Returns:
            DataFrame with app versions as rows and aggregate metric
            scores as columns.
        """
        logger.info("Generating leaderboard...")
        leaderboard = self.session.get_leaderboard()
        logger.info("Leaderboard contains %d entries", len(leaderboard))
        return leaderboard

    def launch_dashboard(
        self,
        port: Optional[int] = None,
        force: bool = False,
    ) -> None:
        """Launch the TruLens Streamlit dashboard.

        Starts a Streamlit process that serves the interactive evaluation
        dashboard for inspecting traces, comparing app versions, and
        drilling into individual records.

        Args:
            port: Port to serve the dashboard on (default: auto-select).
            force: Whether to kill any existing dashboard process first.
        """
        logger.info("Launching TruLens dashboard...")
        kwargs = {"session": self.session}
        if port is not None:
            kwargs["port"] = port
        if force:
            kwargs["force"] = True

        run_dashboard(**kwargs)
        dashboard_port = port or 8501
        logger.info("Dashboard running at http://localhost:%d", dashboard_port)
