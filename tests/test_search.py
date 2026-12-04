"""Testes de src/search.py com dublês.

Não chamam a API Gemini e não conectam ao PostgreSQL: PGVector, embeddings e
LLM são substituídos, o .env não é carregado e qualquer conexão de rede é
bloqueada.

Execução, na raiz do repositório:
    venv/bin/python -B -m unittest discover -s tests -p 'test_search.py'
"""

import contextlib
import importlib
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
    "DATABASE_URL": "postgresql+psycopg://fake:fake@host-invalido:1/fake",
    "PG_VECTOR_COLLECTION_NAME": "collection_fake",
    "GOOGLE_EMBEDDING_MODEL": "modelo-embedding-fake",
    "GOOGLE_CHAT_MODEL": "modelo-chat-fake",
    "GOOGLE_API_KEY": "chave-fake",
}

from langchain_core.documents import Document  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import search  # noqa: E402

QUESTION = "Qual o faturamento da Empresa Fictícia 2?"
FALLBACK = "Não tenho informações necessárias para responder sua pergunta."


def fake_results(total):
    return [
        (Document(page_content=f"Empresa Fictícia {i} faturou R$ {i} milhões."), 0.1 * i)
        for i in range(total)
    ]


class SearchTestCase(unittest.TestCase):
    """Ambiente fictício e cache de store/LLM limpo em cada teste."""

    def setUp(self):
        env = mock.patch.dict(os.environ, FAKE_ENV)
        env.start()
        self.addCleanup(env.stop)
        search._store = None
        search._llm = None
        self.addCleanup(setattr, search, "_store", None)
        self.addCleanup(setattr, search, "_llm", None)

    def use_fakes(self, results, reply="RESPOSTA-FAKE"):
        store = mock.MagicMock()
        store.similarity_search_with_score.return_value = results
        llm = mock.MagicMock()
        llm.invoke.return_value = AIMessage(content=reply)
        for name, value in (("get_store", store), ("get_llm", llm)):
            patcher = mock.patch.object(search, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return store, llm

    def sent_prompt(self, llm):
        messages = llm.invoke.call_args.args[0]
        return messages[0].content


# --- Importação sem efeitos -----------------------------------------------

class TestImportacao(SearchTestCase):

    def test_importar_nao_cria_pgvector_embeddings_nem_llm(self):
        try:
            with mock.patch("langchain_postgres.PGVector") as pgvector, \
                    mock.patch("langchain_google_genai.GoogleGenerativeAIEmbeddings") as embeddings, \
                    mock.patch("langchain_google_genai.ChatGoogleGenerativeAI") as chat:
                importlib.reload(search)
                pgvector.assert_not_called()
                embeddings.assert_not_called()
                chat.assert_not_called()
                self.assertIsNone(search._store)
                self.assertIsNone(search._llm)
        finally:
            importlib.reload(search)  # restaura as classes reais no módulo

    def test_modelo_de_chat_nao_fixado_no_codigo(self):
        source = (PROJECT_ROOT / "src" / "search.py").read_text(encoding="utf-8")
        self.assertNotIn("gemini", source.lower())
        self.assertIn('"GOOGLE_CHAT_MODEL"', source)


# --- Busca, contexto e resposta -------------------------------------------

class TestBusca(SearchTestCase):

    def test_busca_usa_a_pergunta_do_usuario_com_k_10(self):
        store, _ = self.use_fakes(fake_results(10))
        search.search_prompt(QUESTION)
        store.similarity_search_with_score.assert_called_once_with(QUESTION, k=10)

    def test_contexto_contem_os_10_documentos_recuperados(self):
        results = fake_results(10)
        _, llm = self.use_fakes(results)
        search.search_prompt(QUESTION)
        prompt = self.sent_prompt(llm)
        textos = [doc.page_content for doc, _ in results]
        self.assertIn("CONTEXTO:\n" + "\n\n".join(textos) + "\n", prompt)

    def test_contexto_com_menos_de_10_resultados(self):
        results = fake_results(3)
        _, llm = self.use_fakes(results)
        search.search_prompt(QUESTION)
        prompt = self.sent_prompt(llm)
        for doc, _ in results:
            self.assertIn(doc.page_content, prompt)

    def test_prompt_contem_pergunta_e_regras_de_restricao(self):
        _, llm = self.use_fakes(fake_results(10))
        search.search_prompt(QUESTION)
        prompt = self.sent_prompt(llm)
        self.assertIn(f"PERGUNTA DO USUÁRIO:\n{QUESTION}\n", prompt)
        self.assertIn("- Responda somente com base no CONTEXTO.", prompt)
        self.assertIn(f'"{FALLBACK}"', prompt)
        self.assertIn("- Nunca invente ou use conhecimento externo.", prompt)
        self.assertTrue(prompt.rstrip().endswith('RESPONDA A "PERGUNTA DO USUÁRIO"'))

    def test_retorna_a_resposta_como_string(self):
        self.use_fakes(fake_results(10), reply="O faturamento foi de 2 milhões.")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            resposta = search.search_prompt(QUESTION)
        self.assertEqual(resposta, "O faturamento foi de 2 milhões.")
        self.assertIsInstance(resposta, str)
        self.assertEqual(out.getvalue(), "", "a busca não deve imprimir a resposta")

    def test_resposta_em_partes_vira_string(self):
        _, llm = self.use_fakes(fake_results(1))
        llm.invoke.return_value = AIMessage(content=[{"type": "text", "text": "Parte 1. "}, "Parte 2."])
        self.assertEqual(search.search_prompt(QUESTION), "Parte 1. Parte 2.")


# --- Configuração do store e do LLM ---------------------------------------

class TestConfiguracao(SearchTestCase):

    def test_llm_usa_modelo_da_variavel_google_chat_model(self):
        with mock.patch.object(search, "ChatGoogleGenerativeAI") as chat:
            search.get_llm()
        self.assertEqual(chat.call_args.kwargs["model"], "modelo-chat-fake")
        self.assertEqual(chat.call_args.kwargs["google_api_key"], "chave-fake")

    def test_sem_google_chat_model_gera_erro_claro(self):
        os.environ.pop("GOOGLE_CHAT_MODEL")
        with mock.patch.object(search, "ChatGoogleGenerativeAI") as chat:
            with self.assertRaisesRegex(RuntimeError, "GOOGLE_CHAT_MODEL"):
                search.get_llm()
        chat.assert_not_called()

    def test_store_configurado_pelo_ambiente(self):
        with mock.patch.object(search, "GoogleGenerativeAIEmbeddings") as embeddings, \
                mock.patch.object(search, "PGVector") as pgvector:
            search.get_store()
        embeddings.assert_called_once_with(model="modelo-embedding-fake")
        kwargs = pgvector.call_args.kwargs
        self.assertEqual(kwargs["connection"], FAKE_ENV["DATABASE_URL"])
        self.assertEqual(kwargs["collection_name"], "collection_fake")
        self.assertIs(kwargs["use_jsonb"], True)

    def test_store_e_llm_criados_uma_unica_vez(self):
        with mock.patch.object(search, "GoogleGenerativeAIEmbeddings"), \
                mock.patch.object(search, "PGVector") as pgvector, \
                mock.patch.object(search, "ChatGoogleGenerativeAI") as chat:
            self.assertIs(search.get_store(), search.get_store())
            self.assertIs(search.get_llm(), search.get_llm())
        self.assertEqual(pgvector.call_count, 1)
        self.assertEqual(chat.call_count, 1)


# --- Contrato com o chat.py do template (search_prompt sem pergunta) ------

class TestContratoChat(SearchTestCase):

    def test_sem_pergunta_retorna_funcao_que_responde(self):
        store, _ = self.use_fakes(fake_results(10), reply="RESPOSTA-FAKE")
        chain = search.search_prompt()
        self.assertTrue(callable(chain))
        store.similarity_search_with_score.assert_not_called()
        self.assertEqual(chain(QUESTION), "RESPOSTA-FAKE")
        store.similarity_search_with_score.assert_called_once_with(QUESTION, k=10)

    def test_sem_pergunta_e_falha_de_inicializacao_retorna_none(self):
        failing = mock.patch.object(search, "get_store", side_effect=RuntimeError("Variável de ambiente ausente: DATABASE_URL"))
        with failing, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertIsNone(search.search_prompt())
        self.assertIn("DATABASE_URL", err.getvalue())


if __name__ == "__main__":
    unittest.main()
