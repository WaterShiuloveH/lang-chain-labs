import os
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI


def load_pdf_documents(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def build_vector_store(chunks, persist_directory="./chroma_store"):
    embeddings = OpenAIEmbeddings()
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )


def create_retrieval_qa(vectorstore):
    model = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    return RetrievalQA.from_chain_type(
        llm=model,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
    )


def summarize_academic_content(pdf_path: str):
    print(f"Loading PDF: {pdf_path}")
    documents = load_pdf_documents(pdf_path)
    print(f"Loaded {len(documents)} document(s)")

    chunks = split_documents(documents)
    print(f"Split into {len(chunks)} chunks")

    vectorstore = build_vector_store(chunks)
    vectorstore.persist()
    print("Embeddings created and stored")

    qa_chain = create_retrieval_qa(vectorstore)
    prompt = (
        "Read the retrieved academic paper excerpts and summarize the following:\n"
        "1. The main idea or hypothesis.\n"
        "2. The most important results.\n"
        "3. The key conclusion or implication.\n"
        "Please write a clear, concise summary in academic style."
    )

    result = qa_chain.run(prompt)
    return result


if __name__ == "__main__":
    pdf_path = os.getenv("PDF_PATH")
    if not pdf_path:
        raise ValueError("Please set the PDF_PATH environment variable to the academic PDF file path.")

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Please set the OPENAI_API_KEY environment variable.")

    summary = summarize_academic_content(pdf_path)
    print("\n=== Academic Summary ===\n")
    print(summary)
