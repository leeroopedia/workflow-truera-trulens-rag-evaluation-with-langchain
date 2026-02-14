"""Feedback provider factory for configuring LLM-as-judge evaluators.

Supports OpenAI, Azure OpenAI, and LiteLLM feedback providers.
The provider wraps an LLM endpoint and exposes evaluation methods
such as context_relevance, relevance, and groundedness.
"""

import logging
from typing import Any, Dict, Optional

from trulens.providers.openai import OpenAI

logger = logging.getLogger(__name__)


class FeedbackProviderFactory:
    """Factory for creating feedback provider instances.

    Constructs the appropriate TruLens feedback provider based on
    configuration, handling model engine selection and rate limiting.

    Example:
        >>> provider = FeedbackProviderFactory.create({"type": "openai", "model_engine": "gpt-4o-mini"})
        >>> score = provider.context_relevance(question="What is RAG?", context="RAG is...")
    """

    @staticmethod
    def create(provider_config: Dict[str, Any]) -> OpenAI:
        """Create a feedback provider from configuration.

        Args:
            provider_config: Dictionary with provider settings. Required key:
                - type: Provider type ("openai", "azure_openai")
                Optional keys:
                - model_engine: LLM model name (default: "gpt-4o-mini")
                - rpm: Rate limit in requests per minute

        Returns:
            Configured feedback provider instance.

        Raises:
            ValueError: If the provider type is not supported.
        """
        provider_type = provider_config.get("type", "openai")
        model_engine = provider_config.get("model_engine", "gpt-4o-mini")
        rpm = provider_config.get("rpm")

        logger.info(
            "Creating %s feedback provider with model=%s",
            provider_type,
            model_engine,
        )

        if provider_type == "openai":
            return _create_openai_provider(model_engine, rpm)
        elif provider_type == "azure_openai":
            return _create_azure_provider(provider_config)
        else:
            raise ValueError(
                f"Unsupported provider type: {provider_type}. "
                "Supported types: openai, azure_openai"
            )


def _create_openai_provider(
    model_engine: str, rpm: Optional[int] = None
) -> OpenAI:
    """Create an OpenAI feedback provider.

    Args:
        model_engine: OpenAI model name (e.g., "gpt-4o-mini", "gpt-4o").
        rpm: Optional rate limit in requests per minute.

    Returns:
        Configured OpenAI provider instance.
    """
    kwargs: Dict[str, Any] = {"model_engine": model_engine}
    if rpm is not None:
        kwargs["rpm"] = rpm

    provider = OpenAI(**kwargs)
    logger.info("OpenAI provider initialized (model=%s)", model_engine)
    return provider


def _create_azure_provider(provider_config: Dict[str, Any]) -> OpenAI:
    """Create an Azure OpenAI feedback provider.

    Args:
        provider_config: Configuration dictionary containing Azure-specific
            settings (deployment_name, endpoint, api_version, etc.).

    Returns:
        Configured Azure OpenAI provider instance.
    """
    from trulens.providers.openai import AzureOpenAI

    deployment_name = provider_config.get("deployment_name", "gpt-4o-mini")
    provider = AzureOpenAI(deployment_name=deployment_name)
    logger.info("Azure OpenAI provider initialized (deployment=%s)", deployment_name)
    return provider
