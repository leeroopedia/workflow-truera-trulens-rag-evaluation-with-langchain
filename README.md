# RAG Evaluation with TruLens and LangChain

> Evaluate Retrieval-Augmented Generation pipelines using the RAG Triad metrics (context relevance, groundedness, answer relevance) with TruLens and LangChain.

## Overview

### What is this?

This workflow evaluates the quality of a Retrieval-Augmented Generation (RAG) system built with LangChain. It uses TruLens to automatically score each query-response cycle on three dimensions: whether the retrieved documents are relevant, whether the answer is grounded in those documents, and whether the answer actually addresses the question. Results are stored in a database and visualized through an interactive dashboard.

### Why use this?

RAG systems can fail silently — retrieving irrelevant context, hallucinating beyond the evidence, or generating answers that don't address the question. Without systematic evaluation, these failures go undetected. This workflow automates quality measurement using LLM-as-judge feedback functions, replacing manual spot-checking with reproducible, quantitative evaluation across every query.

### When to use this?

Use this workflow when you have a LangChain-based RAG pipeline and need to:
- Measure retrieval and generation quality systematically
- Compare different RAG configurations (models, chunk sizes, retrieval parameters)
- Track quality over time as you iterate on your pipeline
- Identify specific failure modes (poor retrieval vs. poor generation)

**Example use cases:**
- Evaluating a customer support RAG chatbot before deployment
- Comparing GPT-4o vs. GPT-4o-mini as the generation model
- Testing different chunk sizes and retrieval strategies
- Running regression tests after updating the knowledge base

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (for both the RAG chain and TruLens evaluation)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-truera-trulens-rag-evaluation-with-langchain.git
cd workflow-truera-trulens-rag-evaluation-with-langchain
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="your-openai-api-key"
```

### Basic Usage

```bash
# Run the full evaluation pipeline with example documents
python scripts/run_evaluation.py --config config/default.yaml --no-dashboard

# Run with the interactive dashboard
python scripts/run_evaluation.py --config config/default.yaml

# Run the minimal quickstart example
python examples/quickstart.py
```

---

## Project Structure

```
workflow-truera-trulens-rag-evaluation-with-langchain/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Evaluation configuration (models, metrics, queries)
├── src/
│   ├── __init__.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── feedback_functions.py  # RAG Triad feedback function definitions
│   │   └── results.py            # Result retrieval and dashboard launcher
│   ├── providers/
│   │   ├── __init__.py
│   │   └── feedback_provider.py   # LLM-as-judge provider factory (OpenAI, Azure)
│   ├── rag_chain/
│   │   ├── __init__.py
│   │   └── chain_builder.py       # LangChain RAG pipeline construction
│   └── utils/
│       ├── __init__.py
│       └── config.py              # YAML configuration loader
├── scripts/
│   ├── run_evaluation.py          # Main entry point: full 7-step pipeline
│   ├── view_dashboard.py          # Launch the TruLens dashboard standalone
│   └── compare_versions.py        # Compare evaluation results across versions
└── examples/
    └── quickstart.py              # Self-contained minimal example
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized around the evaluation lifecycle: defining what to measure (`evaluation/`), configuring the judge (`providers/`), building the system under test (`rag_chain/`), and running experiments (`scripts/`). This separation allows you to swap out the RAG chain while keeping the evaluation logic unchanged, or add new feedback functions without touching the pipeline orchestration.

---

## Configuration

All settings are managed through `config/default.yaml`. Create copies for different experiments:

```bash
cp config/default.yaml config/experiment_gpt4o.yaml
# Edit the copy with your experimental settings
python scripts/run_evaluation.py --config config/experiment_gpt4o.yaml
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `provider.type` | Feedback provider (`openai`, `azure_openai`) | `openai` |
| `provider.model_engine` | LLM model for evaluation | `gpt-4o-mini` |
| `feedback.context_relevance.enabled` | Enable context relevance metric | `true` |
| `feedback.groundedness.enabled` | Enable groundedness metric | `true` |
| `feedback.answer_relevance.enabled` | Enable answer relevance metric | `true` |
| `feedback.context_relevance.use_cot_reasons` | Include chain-of-thought reasoning | `true` |
| `feedback.context_relevance.aggregation` | Aggregation across chunks (`mean`, `min`, `max`) | `mean` |
| `app.app_name` | Application name for grouping experiments | `rag_evaluation_app` |
| `app.app_version` | Version tag for comparisons | `v1` |
| `rag_chain.llm_model` | Generation LLM model | `gpt-4o-mini` |
| `rag_chain.retrieval_k` | Number of documents to retrieve | `4` |
| `evaluation.test_queries` | List of queries to evaluate | *(see config)* |
| `evaluation.feedback_timeout` | Max seconds to wait for results | `180` |
| `dashboard.port` | Streamlit dashboard port | `8501` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 7 sequential steps:

**Step 1 — Initialize TruLens Session**
Creates a `TruSession` that manages the database, trace collection, and feedback evaluation. By default, uses a local SQLite database.

**Step 2 — Configure Feedback Provider**
Sets up an LLM-as-judge (e.g., OpenAI GPT-4o-mini) that will score your RAG pipeline's outputs.

**Step 3 — Define RAG Triad Feedback Functions**
Configures the three core metrics:
- **Context Relevance**: Are the retrieved documents relevant to the query?
- **Groundedness**: Is the answer supported by the retrieved context?
- **Answer Relevance**: Does the answer address the original question?

**Step 4 — Wrap LangChain App with TruChain**
Wraps your LangChain chain with `TruChain`, which automatically instruments all components (retrievers, LLMs, tools) for tracing.

**Step 5 — Record Application Traces**
Runs your test queries through the instrumented chain. Each invocation is captured as a complete trace with nested spans.

**Step 6 — Retrieve Evaluation Results**
Waits for asynchronous feedback evaluation to complete and retrieves scores as a pandas DataFrame.

**Step 7 — View Results in Dashboard**
Launches the TruLens Streamlit dashboard for visual inspection of traces, comparison of app versions, and drill-down into individual records.

### Using Your Own Documents

```bash
# Pass text files as knowledge base documents
python scripts/run_evaluation.py --config config/default.yaml \
    --documents path/to/doc1.txt path/to/doc2.txt
```

### Custom Test Queries

```bash
# Override test queries from command line
python scripts/run_evaluation.py --config config/default.yaml \
    --queries "What is RAG?" "How does retrieval work?"
```

### Comparing Versions

Run evaluations with different configurations, changing `app.app_version` in your config:

```bash
# Run version 1
python scripts/run_evaluation.py --config config/v1.yaml --no-dashboard

# Run version 2
python scripts/run_evaluation.py --config config/v2.yaml --no-dashboard

# Compare results
python scripts/compare_versions.py
python scripts/compare_versions.py --export comparison.csv
```

### Viewing the Dashboard

```bash
# Launch standalone dashboard (connects to existing database)
python scripts/view_dashboard.py --port 8501

# Force restart if dashboard is already running
python scripts/view_dashboard.py --force
```

---

## The RAG Triad

The RAG Triad is a framework for evaluating RAG systems along three complementary dimensions:

```
                    ┌─────────────┐
         Query ───▶│  Retriever   │───▶ Context
                    └─────────────┘        │
                          │                │
                  Context Relevance    Groundedness
                   (Query↔Context)   (Context↔Answer)
                          │                │
                    ┌─────────────┐        │
         Query ───▶│  Generator   │◀───────┘
                    └─────────────┘
                          │
                   Answer Relevance
                    (Query↔Answer)
                          │
                          ▼
                       Answer
```

| Metric | Measures | Catches |
|--------|----------|---------|
| **Context Relevance** | Retrieved docs vs. query | Poor retrieval, irrelevant chunks |
| **Groundedness** | Answer vs. retrieved context | Hallucination, fabricated claims |
| **Answer Relevance** | Answer vs. original query | Off-topic responses, tangential answers |

---

## References

- [TruLens Documentation](https://www.trulens.org/getting_started/)
- [TruLens GitHub Repository](https://github.com/truera/trulens)
- [RAG Triad Concepts](https://www.trulens.org/getting_started/core_concepts/rag_triad/)
- [LangChain Integration Guide](https://www.trulens.org/component_guides/instrumentation/langchain/)

---

## License

This project is provided under the MIT License.
