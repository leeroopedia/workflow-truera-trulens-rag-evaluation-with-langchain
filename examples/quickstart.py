#!/usr/bin/env python3
"""Minimal quickstart example for RAG evaluation with TruLens and LangChain.

This self-contained script demonstrates the complete 7-step workflow
in the simplest possible way, without requiring configuration files
or the full project structure.

Prerequisites:
    pip install trulens-core trulens-apps-langchain trulens-providers-openai \
                trulens-dashboard langchain-openai langchain-community \
                faiss-cpu langchain-text-splitters

    export OPENAI_API_KEY="your-key-here"

Usage:
    python examples/quickstart.py
"""

import numpy as np
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from trulens.core import Feedback, TruSession, Select
from trulens.apps.langchain import TruChain
from trulens.providers.openai import OpenAI as TruOpenAI
from trulens.dashboard import run_dashboard


def main():
    # ── Step 1: Initialize TruLens Session ──────────────────────────
    session = TruSession()
    session.reset_database()

    # ── Step 2: Configure Feedback Provider ─────────────────────────
    provider = TruOpenAI(model_engine="gpt-4o-mini")

    # ── Step 3: Define RAG Triad Feedback Functions ─────────────────
    # Context Relevance
    f_context_relevance = (
        Feedback(
            provider.context_relevance_with_cot_reasons,
            name="Context Relevance",
            agg=np.mean,
        )
        .on_input()
        .on(Select.RecordCalls.first.invoke.rets.context)
    )

    # Groundedness
    f_groundedness = (
        Feedback(
            provider.groundedness_measure_with_cot_reasons,
            name="Groundedness",
        )
        .on(Select.RecordCalls.first.invoke.rets.context)
        .on_output()
    )

    # Answer Relevance
    f_answer_relevance = (
        Feedback(
            provider.relevance_with_cot_reasons,
            name="Answer Relevance",
        )
        .on_input()
        .on_output()
    )

    feedbacks = [f_context_relevance, f_groundedness, f_answer_relevance]

    # ── Build a simple RAG chain ────────────────────────────────────
    docs = [
        Document(page_content="RAG combines retrieval with generation to ground LLM responses in facts."),
        Document(page_content="The RAG Triad evaluates context relevance, groundedness, and answer relevance."),
        Document(page_content="TruLens provides LLM-as-judge feedback functions for automated evaluation."),
    ]

    vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings(model="text-embedding-3-small"))
    retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

    prompt = ChatPromptTemplate.from_template(
        "Answer based on this context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def format_docs(docs):
        return "\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # ── Step 4: Wrap with TruChain ──────────────────────────────────
    tru_chain = TruChain(
        chain,
        app_name="quickstart_rag",
        app_version="v1",
        feedbacks=feedbacks,
    )

    # ── Step 5: Record Application Traces ───────────────────────────
    with tru_chain as recording:
        chain.invoke("What is the RAG Triad?")

    # ── Step 6: Retrieve Evaluation Results ─────────────────────────
    results = recording.retrieve_feedback_results(timeout=120)
    print("\nEvaluation Results:")
    print(results)

    # ── Step 7: View Dashboard ──────────────────────────────────────
    print("\nLaunching dashboard at http://localhost:8501 ...")
    run_dashboard(session=session)


if __name__ == "__main__":
    main()
