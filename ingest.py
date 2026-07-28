import os
import glob
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
# Vector store persisted as JSON via LangChain's InMemoryVectorStore —
# right-sized for a small corpus, no native DB dependency.
DB_PATH = os.path.join(BASE_DIR, "vector_store.json")


def load_documents():
    """
    Load the knowledge base into LangChain Document objects.
    Only the policy PDFs are embedded 
    """
    documents = []

    # 1. Unstructured policy PDFs -> semantic retrieval.
    pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))
    for pdf_file in pdf_files:
        print(f"Loading {os.path.basename(pdf_file)}...")
        try:
            loader = PyPDFLoader(pdf_file)
            documents.extend(loader.load())
        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")

    # 2. Student records (dummy_student_data.xlsx) are INTENTIONALLY not
    #    embedded. Names, IDs, and phone numbers need exact-match lookup,
    #    not semantic similarity — embedding them risks returning the wrong
    #    student's contact. They're served by retrieve_structured.py as a
    #    dataframe lookup, which also keeps minors' PII out of the vector
    #    store and out of the LLM prompt entirely.

    return documents


def split_documents(documents):
    """
    Chunk documents so each retrieved piece is focused enough to be relevant
    but large enough to preserve context. Overlap prevents losing meaning at
    chunk boundaries.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks


def create_vector_store(chunks):
    """
    Embed chunks and persist them. Batches requests and backs off on failure
    to respect the Gemini embedding API's rate limit.
    """
    print("Creating and saving vector store...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    db = InMemoryVectorStore(embedding=embeddings)

    batch_size = 90  # tuned against Gemini's per-minute limit (validated separately)
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        print(f"Adding batch {i // batch_size + 1} ({len(batch)} chunks)...", flush=True)
        try:
            db.add_documents(batch)
            if i + batch_size < len(chunks):
                print("Sleeping 60s to respect API rate limits...", flush=True)
                time.sleep(60)
        except Exception as e:
            print(f"Error on batch: {e}", flush=True)
            print("Retrying after 60 seconds...", flush=True)
            time.sleep(60)
            db.add_documents(batch)

    db.dump(DB_PATH)
    print(f"Successfully saved chunks to {DB_PATH}.", flush=True)


if __name__ == "__main__":
    docs = load_documents()
    chunks = split_documents(docs)
    create_vector_store(chunks)