#!/usr/bin/env python3
"""Run the full RAG evaluation pipeline.

Executes all 7 steps of the TruLens RAG evaluation workflow:
1. Initialize TruLens session
2. Configure feedback provider
3. Define RAG Triad feedback functions
4. Wrap LangChain app with TruChain
5. Record application traces
6. Retrieve evaluation results
7. View results in dashboard

Usage:
    python scripts/run_evaluation.py --config config/default.yaml
    python scripts/run_evaluation.py --config config/default.yaml --no-dashboard
    python scripts/run_evaluation.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trulens.core import TruSession
from trulens.apps.langchain import TruChain

from src.providers.feedback_provider import FeedbackProviderFactory
from src.evaluation.feedback_functions import RAGTriadFeedback
from src.evaluation.results import ResultsRetriever
from src.rag_chain.chain_builder import RAGChainBuilder
from src.utils.config import load_config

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
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--queries",
        nargs="*",
        help="Override test queries from config (space-separated)",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Skip launching the Streamlit dashboard",
    )
    parser.add_argument(
        "--documents",
        type=str,
        nargs="*",
        help="Paths to text files to use as knowledge base documents",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # ── Step 1: Initialize TruLens Session ──────────────────────────
    logger.info("Step 1: Initializing TruLens session...")
    session = TruSession()
    session.reset_database()  # Clean slate for reproducibility
    logger.info("TruLens session initialized")

    # ── Step 2: Configure Feedback Provider ─────────────────────────
    logger.info("Step 2: Configuring feedback provider...")
    provider = FeedbackProviderFactory.create(config["provider"])

    # ── Step 3: Define RAG Triad Feedback Functions ─────────────────
    logger.info("Step 3: Defining RAG Triad feedback functions...")
    triad = RAGTriadFeedback(provider, config["feedback"])
    feedbacks = triad.build()

    # ── Build the RAG chain (application under test) ────────────────
    logger.info("Building RAG chain...")
    chain_config = config.get("rag_chain", {})
    builder = RAGChainBuilder(chain_config)

    if args.documents:
        for doc_path in args.documents:
            with open(doc_path) as f:
                builder.add_texts([f.read()])
    else:
        # Use example documents for demonstration
        builder.add_texts(_get_example_documents())

    chain = builder.build()

    # ── Step 4: Wrap LangChain App With TruChain ────────────────────
    logger.info("Step 4: Wrapping LangChain app with TruChain...")
    app_config = config["app"]
    tru_chain = TruChain(
        chain,
        app_name=app_config.get("app_name", "rag_evaluation_app"),
        app_version=app_config.get("app_version", "v1"),
        feedbacks=feedbacks,
        metadata=app_config.get("metadata", {}),
    )

    # ── Step 5: Record Application Traces ───────────────────────────
    eval_config = config.get("evaluation", {})
    queries = args.queries or eval_config.get("test_queries", [
        "What is retrieval-augmented generation?",
        "How does RAG improve LLM accuracy?",
        "What are the limitations of RAG?",
    ])

    logger.info("Step 5: Recording %d application traces...", len(queries))
    with tru_chain as recording:
        for i, query in enumerate(queries, 1):
            logger.info("  Query %d/%d: %s", i, len(queries), query)
            response = chain.invoke(query)
            logger.info("  Response: %s", response[:200])

    # ── Step 6: Retrieve Evaluation Results ─────────────────────────
    logger.info("Step 6: Retrieving evaluation results...")
    retriever = ResultsRetriever(session)
    timeout = eval_config.get("feedback_timeout", 180)
    results_df = retriever.retrieve_feedback_results(recording, timeout=timeout)

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print(results_df.to_string())
    print("=" * 70 + "\n")

    # Print leaderboard
    leaderboard = retriever.get_leaderboard()
    print("LEADERBOARD")
    print("-" * 70)
    print(leaderboard.to_string())
    print("-" * 70 + "\n")

    # ── Step 7: View Results in Dashboard ───────────────────────────
    if not args.no_dashboard:
        logger.info("Step 7: Launching TruLens dashboard...")
        dashboard_config = config.get("dashboard", {})
        retriever.launch_dashboard(
            port=dashboard_config.get("port"),
            force=dashboard_config.get("force", False),
        )
        logger.info("Dashboard launched. Press Ctrl+C to stop.")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Shutting down dashboard...")
    else:
        logger.info("Step 7: Skipping dashboard (--no-dashboard flag)")

    logger.info("Evaluation pipeline completed successfully!")


def _get_example_documents():
    """Return example documents about RAG for demonstration purposes."""
    return [
        """Retrieval-Augmented Generation (RAG) is a technique that combines
        information retrieval with text generation. In a RAG system, when a user
        asks a question, the system first retrieves relevant documents from a
        knowledge base, then uses these documents as context for a large language
        model (LLM) to generate an answer. This approach helps reduce
        hallucinations and grounds the LLM's responses in factual information.""",

        """RAG improves LLM accuracy by providing relevant context from a curated
        knowledge base. Without RAG, LLMs rely solely on their training data,
        which may be outdated or incomplete. By retrieving up-to-date documents
        at query time, RAG ensures the model has access to the most relevant and
        current information. This leads to more accurate, factual, and
        trustworthy responses.""",

        """The limitations of RAG include dependency on retrieval quality, where
        poor retrieval leads to poor generation. If the retriever fails to find
        relevant documents, the LLM may still hallucinate or provide incorrect
        answers. Other challenges include managing large knowledge bases,
        handling conflicting information across documents, latency from the
        retrieval step, and the cost of maintaining embeddings and vector stores.
        Additionally, RAG systems can struggle with multi-hop reasoning that
        requires synthesizing information across many documents.""",

        """The RAG Triad is an evaluation framework consisting of three metrics:
        Context Relevance, Groundedness, and Answer Relevance. Context Relevance
        measures how relevant the retrieved documents are to the query.
        Groundedness checks whether the generated answer is supported by the
        retrieved context. Answer Relevance evaluates if the response actually
        addresses the user's question. Together, these metrics provide a
        comprehensive assessment of RAG pipeline quality.""",

        """TruLens is an open-source library for evaluating and tracking LLM
        applications. It provides feedback functions that act as LLM-as-judge
        evaluators, automatically scoring outputs on criteria like relevance,
        groundedness, and harmfulness. TruLens integrates with popular frameworks
        like LangChain, LlamaIndex, and LangGraph through wrapper classes
        (TruChain, TruLlama, TruGraph) that instrument applications for
        automatic tracing and evaluation.""",
    ]


if __name__ == "__main__":
    main()
