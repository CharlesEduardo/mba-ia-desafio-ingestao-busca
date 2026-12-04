import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PDF_PATH = os.getenv("PDF_PATH")
DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME")
EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Lotes pequenos e pausas para respeitar os limites do plano gratuito do Gemini.
BATCH_SIZE = 5
PAUSE_BETWEEN_BATCHES = 15
RATE_LIMIT_WAIT = 60
MAX_ATTEMPTS = 3


def check_env():
    required = {
        "PDF_PATH": PDF_PATH,
        "DATABASE_URL": DATABASE_URL,
        "PG_VECTOR_COLLECTION_NAME": COLLECTION_NAME,
        "GOOGLE_EMBEDDING_MODEL": EMBEDDING_MODEL,
        "GOOGLE_API_KEY": os.getenv("GOOGLE_API_KEY"),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise RuntimeError(f"Variáveis de ambiente ausentes: {', '.join(missing)}")


def resolve_pdf_path():
    # PDF_PATH relativo é resolvido a partir da raiz do projeto, não de src/.
    path = Path(PDF_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"PDF não encontrado: {path}")
    return path


def load_and_split(pdf_path):
    docs = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)

    # Remove metadados vazios antes de gravar no JSONB.
    return [
        Document(
            page_content=chunk.page_content,
            metadata={k: v for k, v in chunk.metadata.items() if v not in ("", None)},
        )
        for chunk in chunks
    ]


def is_rate_limit(error):
    message = str(error)
    return "429" in message or "RESOURCE_EXHAUSTED" in message


def add_batch(store, batch, batch_ids):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            store.add_documents(batch, ids=batch_ids)
            return
        except Exception as error:
            if not is_rate_limit(error) or attempt == MAX_ATTEMPTS:
                raise
            print(f"Limite de requisições atingido, aguardando {RATE_LIMIT_WAIT}s "
                  f"(tentativa {attempt}/{MAX_ATTEMPTS})...")
            time.sleep(RATE_LIMIT_WAIT)


def ingest_pdf():
    check_env()
    pdf_path = resolve_pdf_path()

    chunks = load_and_split(pdf_path)
    if not chunks:
        raise RuntimeError(f"Nenhum chunk gerado a partir de {pdf_path}")
    print(f"PDF: {pdf_path.name} | chunks gerados: {len(chunks)}")

    # IDs fixos: reexecutar a ingestão atualiza os registros em vez de duplicá-los.
    ids = [f"doc-{i}" for i in range(len(chunks))]

    store = PGVector(
        embeddings=GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL),
        connection=DATABASE_URL,
        collection_name=COLLECTION_NAME,
        use_jsonb=True,
    )

    total_batches = -(-len(chunks) // BATCH_SIZE)
    for number, start in enumerate(range(0, len(chunks), BATCH_SIZE), start=1):
        add_batch(store, chunks[start:start + BATCH_SIZE], ids[start:start + BATCH_SIZE])
        print(f"Lote {number}/{total_batches} inserido.")
        if number < total_batches:
            time.sleep(PAUSE_BETWEEN_BATCHES)

    print(f"Ingestão concluída: {len(chunks)} chunks na collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    try:
        ingest_pdf()
    except Exception as error:
        print(f"Erro na ingestão: {error}", file=sys.stderr)
        sys.exit(1)
