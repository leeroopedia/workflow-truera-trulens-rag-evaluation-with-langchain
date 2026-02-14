"""LangChain RAG chain builder.

Constructs a Retrieval-Augmented Generation chain using LangChain
components: a vector store retriever, prompt template, and LLM.
This serves as the application under evaluation.
"""

import logging
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

DEFAULT_RAG_PROMPT = """Answer the question based only on the following context:

{context}

Question: {question}

Answer:"""


class RAGChainBuilder:
    """Builds a LangChain RAG pipeline for evaluation.

    Creates a retrieval-augmented generation chain with configurable
    LLM, embedding model, and retrieval parameters. The chain can
    be wrapped with TruChain for evaluation.

    Example:
        >>> builder = RAGChainBuilder(chain_config)
        >>> builder.add_documents(documents)
        >>> chain = builder.build()
        >>> result = chain.invoke("What is RAG?")
    """

    def __init__(self, chain_config: Dict[str, Any]) -> None:
        """Initialize the chain builder.

        Args:
            chain_config: Configuration dictionary with keys:
                - llm_model: OpenAI model name (default: "gpt-4o-mini")
                - llm_temperature: Generation temperature (default: 0.0)
                - embedding_model: Embedding model name
                - retrieval_k: Number of documents to retrieve
                - chunk_size: Text splitter chunk size
                - chunk_overlap: Text splitter chunk overlap
        """
        self.llm_model = chain_config.get("llm_model", "gpt-4o-mini")
        self.llm_temperature = chain_config.get("llm_temperature", 0.0)
        self.embedding_model = chain_config.get(
            "embedding_model", "text-embedding-3-small"
        )
        self.retrieval_k = chain_config.get("retrieval_k", 4)
        self.chunk_size = chain_config.get("chunk_size", 1000)
        self.chunk_overlap = chain_config.get("chunk_overlap", 200)
        self._vectorstore = None
        self._documents: List[Document] = []

    def add_documents(self, documents: List[Document]) -> "RAGChainBuilder":
        """Add documents to the knowledge base.

        Args:
            documents: List of LangChain Document objects to index.

        Returns:
            Self for method chaining.
        """
        self._documents.extend(documents)
        logger.info("Added %d documents (total: %d)", len(documents), len(self._documents))
        return self

    def add_texts(self, texts: List[str]) -> "RAGChainBuilder":
        """Add raw text strings as documents.

        Splits texts into chunks using RecursiveCharacterTextSplitter
        before adding to the knowledge base.

        Args:
            texts: List of text strings to process and index.

        Returns:
            Self for method chaining.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        docs = splitter.create_documents(texts)
        logger.info("Split %d texts into %d chunks", len(texts), len(docs))
        return self.add_documents(docs)

    def build(self, prompt_template: Optional[str] = None):
        """Build the RAG chain.

        Constructs a LangChain LCEL chain with retriever, prompt, LLM,
        and output parser. The chain accepts a string question and
        returns a string answer.

        Args:
            prompt_template: Optional custom prompt template string.
                Must include {context} and {question} placeholders.

        Returns:
            A LangChain Runnable chain ready for invocation.

        Raises:
            ValueError: If no documents have been added.
        """
        if not self._documents:
            raise ValueError(
                "No documents added. Call add_documents() or add_texts() first."
            )

        # Build vector store
        logger.info(
            "Building FAISS vector store with %d documents...",
            len(self._documents),
        )
        embeddings = OpenAIEmbeddings(model=self.embedding_model)
        self._vectorstore = FAISS.from_documents(self._documents, embeddings)
        retriever = self._vectorstore.as_retriever(
            search_kwargs={"k": self.retrieval_k}
        )

        # Build LLM
        llm = ChatOpenAI(
            model=self.llm_model,
            temperature=self.llm_temperature,
        )

        # Build prompt
        template = prompt_template or DEFAULT_RAG_PROMPT
        prompt = ChatPromptTemplate.from_template(template)

        # Assemble chain
        def format_docs(docs: List[Document]) -> str:
            return "\n\n".join(doc.page_content for doc in docs)

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        logger.info("RAG chain built successfully")
        return chain
