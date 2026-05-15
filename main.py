import argparse
import os
import sys
from pathlib import Path

import chromadb
from openai import RateLimitError
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pypdf import PdfReader


def load_pdf_documents(pdf_path: str):
    reader = PdfReader(pdf_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()

        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={"source": pdf_path, "page": page_number},
                )
            )

    return documents


def split_documents(documents, chunk_size: int, chunk_overlap: int):
    if chunk_overlap >= chunk_size:
        raise ValueError("--chunk-overlap must be smaller than --chunk-size.")

    chunks = []
    step = chunk_size - chunk_overlap

    for document in documents:
        text = document.page_content
        for start in range(0, len(text), step):
            chunk_text = text[start : start + chunk_size].strip()
            if not chunk_text:
                continue

            metadata = dict(document.metadata)
            metadata["chunk_start"] = start
            chunks.append(Document(page_content=chunk_text, metadata=metadata))

            if start + chunk_size >= len(text):
                break

    return chunks


def build_vector_store(chunks, persist_directory: str, embedding_model: str):
    embeddings_model = OpenAIEmbeddings(model=embedding_model)
    embeddings = embeddings_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    client = chromadb.PersistentClient(path=persist_directory)
    collection_name = "academic_paper_chunks"
    existing_collection_names = {
        collection.name for collection in client.list_collections()
    }
    if collection_name in existing_collection_names:
        client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(name=collection_name)

    ids = [
        f"{chunk.metadata.get('page', 'unknown')}-{chunk.metadata['chunk_start']}"
        for chunk in chunks
    ]

    collection.add(
        ids=ids,
        documents=[chunk.page_content for chunk in chunks],
        embeddings=embeddings,
        metadatas=[chunk.metadata for chunk in chunks],
    )

    return {"collection": collection, "embeddings_model": embeddings_model}


def retrieve_context(vectorstore, query: str, k: int = 4):
    query_embedding = vectorstore["embeddings_model"].embed_query(query)
    results = vectorstore["collection"].query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas"],
    )

    return [
        Document(page_content=text, metadata=metadata)
        for text, metadata in zip(results["documents"][0], results["metadatas"][0])
    ]


def answer_from_context(context_documents, prompt: str, chat_model: str):
    model = ChatOpenAI(model=chat_model)
    context = "\n\n".join(
        f"Source page {document.metadata.get('page', 'unknown')}:\n"
        f"{document.page_content}"
        for document in context_documents
    )

    response = model.invoke(
        [
            (
                "system",
                "You summarize academic papers using only the provided excerpts.",
            ),
            (
                "human",
                f"{prompt}\n\nRetrieved excerpts:\n{context}",
            ),
        ]
    )

    return response.content


def summarize_academic_content(
    pdf_path: str,
    persist_directory: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    chat_model: str,
):
    print(f"Loading PDF: {pdf_path}")
    documents = load_pdf_documents(pdf_path)
    print(f"Loaded {len(documents)} document(s)")

    chunks = split_documents(
        documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    print(f"Split into {len(chunks)} chunks")

    vectorstore = build_vector_store(
        chunks,
        persist_directory=persist_directory,
        embedding_model=embedding_model,
    )
    print(f"Embeddings created and stored in '{persist_directory}'")

    prompt = (
        "Read the retrieved academic paper excerpts and summarize the following:\n"
        "1. The main idea or hypothesis.\n"
        "2. The most important results.\n"
        "3. The key conclusion or implication.\n"
        "Please write a clear, concise summary in academic style."
    )

    context_documents = retrieve_context(vectorstore, prompt)
    return answer_from_context(context_documents, prompt, chat_model=chat_model)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize academic PDF content using LangChain and OpenAI."
    )
    parser.add_argument(
        "--pdf-path",
        "-p",
        type=str,
        help="Path to the academic PDF file. Can also be set with PDF_PATH.",
    )
    parser.add_argument(
        "--openai-api-key",
        "-k",
        type=str,
        help="OpenAI API key. Can also be set with OPENAI_API_KEY.",
    )
    parser.add_argument(
        "--persist-dir",
        "-d",
        default="./chroma_store",
        help="Directory where Chroma will persist vector embeddings.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Maximum size of text chunks for embedding.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Overlap size between text chunks.",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        help="OpenAI embedding model to use.",
    )
    parser.add_argument(
        "--chat-model",
        default=os.getenv("CHAT_MODEL", "gpt-3.5-turbo"),
        help="OpenAI chat model to use.",
    )
    return parser.parse_args()


def get_config():
    load_dotenv()
    args = parse_args()

    pdf_path = args.pdf_path or os.getenv("PDF_PATH")
    if not pdf_path:
        raise ValueError(
            "Please provide --pdf-path or set the PDF_PATH environment variable."
        )

    pdf_path = str(Path(pdf_path).expanduser())
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    openai_api_key = args.openai_api_key or os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        raise ValueError(
            "Please provide --openai-api-key or set the OPENAI_API_KEY environment variable."
        )

    os.environ["OPENAI_API_KEY"] = openai_api_key

    return {
        "pdf_path": pdf_path,
        "persist_dir": args.persist_dir,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "embedding_model": args.embedding_model,
        "chat_model": args.chat_model,
    }


if __name__ == "__main__":
    try:
        config = get_config()
        summary = summarize_academic_content(
            pdf_path=config["pdf_path"],
            persist_directory=config["persist_dir"],
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            embedding_model=config["embedding_model"],
            chat_model=config["chat_model"],
        )
    except RateLimitError as exc:
        print(
            "\nOpenAI API quota/rate-limit error.\n"
            "Your API key is valid enough to reach OpenAI, but the account has "
            "no available quota for this request. Check your OpenAI billing, "
            "usage limits, or project budget, then run the script again.\n"
            "Tip: this project now defaults to text-embedding-3-small to reduce "
            "embedding cost.",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    print("\n=== Academic Summary ===\n")
    print(summary)
