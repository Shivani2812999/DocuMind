import os
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import (
    TextLoader,
    DirectoryLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

# HuggingFace embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

# Load environment variables
load_dotenv()


def load_documents(docs_path='docs'):
    """Load all text files from the specified directory"""

    print(f"Loading documents from {docs_path}...")

    # Check if directory exists
    if not os.path.exists(docs_path):
        print(f"Directory '{docs_path}' does not exist.")
        return []

    # Load text files
    loader = DirectoryLoader(
        docs_path,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={
            "encoding": "utf-8",
            "autodetect_encoding": True
        }
    )

    documents = loader.load()

    print(f"Loaded {len(documents)} documents.")

    if len(documents) == 0:
        print("No documents found.")
        return []

    # Print document names
    for i, doc in enumerate(documents):
        print(f"{i + 1}. {doc.metadata['source']}")

    return documents


def create_chunks(documents):
    """Split documents into chunks"""

    print("\nSplitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " ", ""],
        chunk_size=500,
        chunk_overlap=50
    )

    split_docs = text_splitter.split_documents(documents)

    print(f"Created {len(split_docs)} chunks.")

    return split_docs


def create_vector_store(split_docs):
    """Create embeddings and store in ChromaDB"""

    print("\nLoading HuggingFace embedding model...")

    # Free local embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Creating ChromaDB vector store...")

    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory="chroma_db",
        collection_metadata={"hnsw:space": "cosine"}
    )

    print("ChromaDB created successfully!")

    return vectorstore


def main():
    print("Starting the ingestion pipeline...\n")

    # Step 1: Load documents
    documents = load_documents("docs")

    if not documents:
        return

    # Step 2: Create chunks
    split_docs = create_chunks(documents)

    # Step 3: Create vector database
    create_vector_store(split_docs)

    print("\nIngestion pipeline completed successfully!")


if __name__ == "__main__":
    main()