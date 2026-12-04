"""Testes de src/ingest.py com dublês.

Não leem o PDF real, não chamam a API Gemini e não conectam ao PostgreSQL:
PyPDFLoader, embeddings, PGVector e time.sleep são substituídos, o .env não é
carregado e qualquer conexão de rede é bloqueada.

Execução, na raiz do repositório:
    venv/bin/python -B -m unittest discover -s tests -p 'test_ingest.py'
"""

import contextlib
import io
import os
import socket
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


# --- Proteções aplicadas antes de importar o módulo testado ---------------

def _blocked_network(*args, **kwargs):
    raise RuntimeError("Acesso à rede bloqueado nos testes")


socket.socket.connect = _blocked_network
socket.create_connection = _blocked_network

import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *args, **kwargs: False  # o .env real nunca é lido

FAKE_ENV = {
    "PDF_PATH": "ficticio.pdf",
    "DATABASE_URL": "postgresql+psycopg://fake:fake@host-invalido:1/fake",
    "PG_VECTOR_COLLECTION_NAME": "collection_fake",
    "GOOGLE_EMBEDDING_MODEL": "modelo-fake",
    "GOOGLE_API_KEY": "chave-fake",
}
os.environ.update(FAKE_ENV)

from langchain_core.documents import Document  # noqa: E402

import ingest  # noqa: E402


# --- Dados fictícios -------------------------------------------------------

def fake_pages():
    """Duas páginas fictícias (9000 caracteres) com metadados vazios."""
    text = " ".join(
        f"empresa{i:04d} faturamento R${i * 1000} fundada {1900 + i % 120}."
        for i in range(400)
    )
    empty_metadata = {"source": "ficticio.pdf", "author": "", "title": None}
    return [
        Document(page_content=text[:6000], metadata={**empty_metadata, "page": 0}),
        Document(page_content=text[6000:9000], metadata={**empty_metadata, "page": 1}),
    ]


def split_fake_pages():
    loader = mock.MagicMock()
    loader.return_value.load.return_value = fake_pages()
    with mock.patch.object(ingest, "PyPDFLoader", loader):
        return ingest.load_and_split("ficticio.pdf")


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


# --- Carregamento, divisão e metadados ------------------------------------

class TestLoadAndSplit(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.chunks = split_fake_pages()

    def test_divide_documento_em_varios_chunks(self):
        self.assertGreater(len(self.chunks), 2)

    def test_chunks_tem_no_maximo_1000_caracteres(self):
        self.assertLessEqual(max(len(c.page_content) for c in self.chunks), 1000)

    def test_chunks_consecutivos_se_sobrepoem_ate_150(self):
        overlaps = []
        for current, following in zip(self.chunks, self.chunks[1:]):
            if current.metadata["page"] != following.metadata["page"]:
                continue
            start = current.page_content.find(following.page_content[:40])
            self.assertGreaterEqual(start, 0, "chunk seguinte não começa dentro do anterior")
            overlaps.append(len(current.page_content) - start)
        self.assertTrue(overlaps)
        for overlap in overlaps:
            self.assertGreater(overlap, 0)
            self.assertLessEqual(overlap, 150)

    def test_parametros_de_chunk(self):
        self.assertEqual(ingest.CHUNK_SIZE, 1000)
        self.assertEqual(ingest.CHUNK_OVERLAP, 150)

    def test_metadados_vazios_removidos(self):
        for chunk in self.chunks:
            self.assertNotIn("author", chunk.metadata)
            self.assertNotIn("title", chunk.metadata)
            self.assertEqual(chunk.metadata["source"], "ficticio.pdf")

    def test_metadado_page_zero_preservado(self):
        self.assertEqual(self.chunks[0].metadata.get("page"), 0)


# --- Variáveis de ambiente e caminho do PDF -------------------------------

class TestConfiguracao(unittest.TestCase):

    def test_check_env_acusa_variavel_ausente(self):
        with mock.patch.object(ingest, "PDF_PATH", None):
            with self.assertRaisesRegex(RuntimeError, "PDF_PATH"):
                ingest.check_env()

    def test_pdf_path_relativo_resolvido_a_partir_da_raiz(self):
        # Usa um arquivo existente do projeto só para is_file(); o conteúdo não é lido.
        with mock.patch.object(ingest, "PDF_PATH", "src/ingest.py"):
            self.assertEqual(ingest.resolve_pdf_path(), PROJECT_ROOT / "src" / "ingest.py")

    def test_pdf_inexistente_gera_file_not_found(self):
        with mock.patch.object(ingest, "PDF_PATH", "nao_existe.pdf"):
            with self.assertRaises(FileNotFoundError):
                ingest.resolve_pdf_path()


# --- Fluxo completo: lotes, IDs e PGVector --------------------------------

class TestIngestPdf(unittest.TestCase):

    TOTAL_CHUNKS = 12

    @classmethod
    def setUpClass(cls):
        chunks = [Document(page_content=f"chunk {i}", metadata={}) for i in range(cls.TOTAL_CHUNKS)]
        cls.store = mock.MagicMock()
        with mock.patch.object(ingest, "load_and_split", return_value=chunks), \
                mock.patch.object(ingest, "resolve_pdf_path", return_value=Path("/fake/ficticio.pdf")), \
                mock.patch.object(ingest, "GoogleGenerativeAIEmbeddings"), \
                mock.patch.object(ingest, "PGVector", return_value=cls.store) as pgvector, \
                mock.patch.object(ingest.time, "sleep") as sleep, \
                quiet():
            ingest.ingest_pdf()
        cls.pgvector = pgvector
        cls.sleep = sleep
        cls.calls = cls.store.add_documents.call_args_list

    def test_todos_os_chunks_enviados(self):
        self.assertEqual(sum(len(c.args[0]) for c in self.calls), self.TOTAL_CHUNKS)

    def test_lotes_de_no_maximo_5(self):
        self.assertEqual(len(self.calls), 3)
        for call in self.calls:
            self.assertLessEqual(len(call.args[0]), 5)

    def test_ids_fixos_sequenciais(self):
        ids = [i for call in self.calls for i in call.kwargs["ids"]]
        self.assertEqual(ids, [f"doc-{i}" for i in range(self.TOTAL_CHUNKS)])

    def test_pgvector_configurado(self):
        kwargs = self.pgvector.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], ingest.COLLECTION_NAME)
        self.assertEqual(kwargs["connection"], ingest.DATABASE_URL)
        self.assertIs(kwargs["use_jsonb"], True)

    def test_pausa_somente_entre_lotes(self):
        self.assertEqual(self.sleep.call_count, len(self.calls) - 1)


# --- Tratamento de erros e rate limit -------------------------------------

class TestAddBatch(unittest.TestCase):

    def test_rate_limit_tenta_novamente_e_conclui(self):
        store = mock.MagicMock()
        store.add_documents.side_effect = [Exception("429 RESOURCE_EXHAUSTED"), Exception("429"), None]
        with mock.patch.object(ingest.time, "sleep") as sleep, quiet():
            ingest.add_batch(store, ["x"], ["doc-0"])
        self.assertEqual(store.add_documents.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_rate_limit_esgotado_levanta_erro(self):
        store = mock.MagicMock()
        store.add_documents.side_effect = Exception("429 RESOURCE_EXHAUSTED")
        with mock.patch.object(ingest.time, "sleep"), quiet():
            with self.assertRaises(Exception):
                ingest.add_batch(store, ["x"], ["doc-0"])
        self.assertEqual(store.add_documents.call_count, ingest.MAX_ATTEMPTS)

    def test_outro_erro_falha_sem_retry(self):
        store = mock.MagicMock()
        store.add_documents.side_effect = ValueError("dimensão inválida")
        with mock.patch.object(ingest.time, "sleep") as sleep:
            with self.assertRaises(ValueError):
                ingest.add_batch(store, ["x"], ["doc-0"])
        self.assertEqual(store.add_documents.call_count, 1)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
