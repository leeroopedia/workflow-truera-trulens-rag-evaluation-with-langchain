"""RAG Triad feedback function definitions.

Configures the three core feedback functions that form the RAG Triad:
  - Context Relevance: How relevant is each retrieved chunk to the query?
  - Groundedness: Is the answer supported by the retrieved evidence?
  - Answer Relevance: Does the answer address the original question?

Each function uses Selectors to extract data from specific OTEL span attributes
produced during LangChain chain execution.
"""

import logging
from typing import Any, Dict, List

import numpy as np
from trulens.core import Feedback, Select
from trulens.providers.openai import OpenAI

logger = logging.getLogger(__name__)


class RAGTriadFeedback:
    """Configures the RAG Triad evaluation feedback functions.

    The RAG Triad consists of three complementary metrics that together
    provide a comprehensive view of RAG pipeline quality:

    1. **Context Relevance** - Are the retrieved documents relevant to the query?
    2. **Groundedness** - Is the generated answer grounded in the retrieved context?
    3. **Answer Relevance** - Does the final answer actually address the question?

    Example:
        >>> provider = OpenAI(model_engine="gpt-4o-mini")
        >>> triad = RAGTriadFeedback(provider, feedback_config)
        >>> feedbacks = triad.build()
    """

    def __init__(
        self, provider: OpenAI, feedback_config: Dict[str, Any]
    ) -> None:
        """Initialize RAG Triad feedback builder.

        Args:
            provider: Configured feedback provider with evaluation methods.
            feedback_config: Dictionary of feedback settings from config file.
                Expected keys: context_relevance, groundedness, answer_relevance.
        """
        self.provider = provider
        self.config = feedback_config

    def build(self) -> List[Feedback]:
        """Build all enabled RAG Triad feedback functions.

        Returns:
            List of configured Feedback instances ready to attach to a TruChain.
        """
        feedbacks: List[Feedback] = []

        cr_config = self.config.get("context_relevance", {})
        if cr_config.get("enabled", True):
            feedbacks.append(self._build_context_relevance(cr_config))
            logger.info("Context relevance feedback enabled")

        gr_config = self.config.get("groundedness", {})
        if gr_config.get("enabled", True):
            feedbacks.append(self._build_groundedness(gr_config))
            logger.info("Groundedness feedback enabled")

        ar_config = self.config.get("answer_relevance", {})
        if ar_config.get("enabled", True):
            feedbacks.append(self._build_answer_relevance(ar_config))
            logger.info("Answer relevance feedback enabled")

        logger.info("Built %d feedback functions", len(feedbacks))
        return feedbacks

    def _build_context_relevance(
        self, config: Dict[str, Any]
    ) -> Feedback:
        """Build context relevance feedback function.

        Measures how relevant each retrieved context chunk is to the
        user's query. Uses aggregation (default: mean) across all chunks.

        Args:
            config: Context relevance settings (use_cot_reasons, aggregation).

        Returns:
            Configured Feedback instance for context relevance.
        """
        use_cot = config.get("use_cot_reasons", True)
        agg_name = config.get("aggregation", "mean")
        agg_fn = _get_aggregation_function(agg_name)

        if use_cot:
            imp = self.provider.context_relevance_with_cot_reasons
        else:
            imp = self.provider.context_relevance

        f_context_relevance = (
            Feedback(imp, name="Context Relevance", agg=agg_fn)
            .on_input()
            .on(Select.RecordCalls.first.invoke.rets.context)
        )

        return f_context_relevance

    def _build_groundedness(self, config: Dict[str, Any]) -> Feedback:
        """Build groundedness feedback function.

        Evaluates whether the generated answer is supported by (grounded in)
        the retrieved context. Uses chain-of-thought reasoning by default
        to provide explanations alongside scores.

        Args:
            config: Groundedness settings (use_cot_reasons).

        Returns:
            Configured Feedback instance for groundedness.
        """
        f_groundedness = (
            Feedback(
                self.provider.groundedness_measure_with_cot_reasons,
                name="Groundedness",
            )
            .on(Select.RecordCalls.first.invoke.rets.context)
            .on_output()
        )

        return f_groundedness

    def _build_answer_relevance(self, config: Dict[str, Any]) -> Feedback:
        """Build answer relevance feedback function.

        Measures whether the final answer addresses the original user question.
        Compares the input query against the generated response.

        Args:
            config: Answer relevance settings (use_cot_reasons).

        Returns:
            Configured Feedback instance for answer relevance.
        """
        use_cot = config.get("use_cot_reasons", True)

        if use_cot:
            imp = self.provider.relevance_with_cot_reasons
        else:
            imp = self.provider.relevance

        f_answer_relevance = (
            Feedback(imp, name="Answer Relevance")
            .on_input()
            .on_output()
        )

        return f_answer_relevance


def _get_aggregation_function(name: str):
    """Map aggregation name to numpy function.

    Args:
        name: Aggregation method name ("mean", "min", "max").

    Returns:
        Corresponding numpy aggregation function.

    Raises:
        ValueError: If the aggregation name is not recognized.
    """
    mapping = {
        "mean": np.mean,
        "min": np.min,
        "max": np.max,
    }
    if name not in mapping:
        raise ValueError(
            f"Unknown aggregation '{name}'. Supported: {list(mapping.keys())}"
        )
    return mapping[name]
