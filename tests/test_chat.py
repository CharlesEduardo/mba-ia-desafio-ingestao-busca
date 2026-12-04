"""Testes de src/chat.py com dublês.

Não chamam a API Gemini e não conectam ao PostgreSQL: search_prompt é
substituído, as entradas do usuário são simuladas, o .env não é carregado e
qualquer conexão de rede é bloqueada.

Execução, na raiz do repositório:
    venv/bin/python -B -m unittest discover -s tests -p 'test_chat.py'
"""

import contextlib
import importlib
import io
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

import chat  # noqa: E402
import search  # noqa: E402


class ChatTestCase(unittest.TestCase):

    def run_chat(self, inputs, answers=None, chain=None):
        """Executa chat.main() com entradas simuladas.

        `inputs`: textos digitados ou exceções (EOFError, KeyboardInterrupt).
        Retorna (código, stdout, stderr, chain, search_prompt, input).
        """
        if chain is None:
            chain = mock.Mock(side_effect=answers or [])
        with mock.patch.object(chat, "search_prompt", return_value=chain) as prompt, \
                mock.patch("builtins.input", side_effect=inputs) as fake_input, \
                contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = chat.main()
        return code, out.getvalue(), err.getvalue(), chain, prompt, fake_input


# --- Importação sem efeitos -----------------------------------------------

class TestImportacao(unittest.TestCase):

    def test_importar_chat_nao_inicializa_busca(self):
        search._store = None
        search._llm = None
        with mock.patch.object(search, "search_prompt") as prompt, \
                mock.patch.object(search, "get_store") as get_store, \
                mock.patch.object(search, "get_llm") as get_llm:
            importlib.reload(chat)
            prompt.assert_not_called()
            get_store.assert_not_called()
            get_llm.assert_not_called()
        importlib.reload(chat)  # volta a apontar para o search_prompt real
        self.assertIsNone(search._store)
        self.assertIsNone(search._llm)


# --- Fluxo de perguntas e respostas ---------------------------------------

class TestConversa(ChatTestCase):

    def test_varias_perguntas_na_mesma_execucao(self):
        code, out, _, chain, _, _ = self.run_chat(
            ["Pergunta 1", "Pergunta 2", "sair"], answers=["Resposta 1", "Resposta 2"])
        self.assertEqual(code, 0)
        self.assertEqual(chain.call_args_list, [mock.call("Pergunta 1"), mock.call("Pergunta 2")])
        self.assertIn("RESPOSTA: Resposta 1", out)
        self.assertIn("RESPOSTA: Resposta 2", out)
        self.assertLess(out.index("RESPOSTA: Resposta 1"), out.index("RESPOSTA: Resposta 2"))

    def test_formato_pergunta_e_resposta(self):
        _, out, _, _, _, fake_input = self.run_chat(["Qual o faturamento?", "sair"], answers=["10 milhões."])
        self.assertTrue(all(c.args == ("\nPERGUNTA: ",) for c in fake_input.call_args_list))
        self.assertIn("Faça sua pergunta", out)
        self.assertIn("\nRESPOSTA: 10 milhões.\n", out)

    def test_pergunta_vazia_e_ignorada(self):
        _, _, _, chain, _, fake_input = self.run_chat(["", "   ", "Pergunta", "sair"], answers=["ok"])
        chain.assert_called_once_with("Pergunta")
        self.assertEqual(fake_input.call_count, 4)

    def test_espacos_da_pergunta_removidos(self):
        _, _, _, chain, _, _ = self.run_chat(["  Pergunta com espaços  ", "sair"], answers=["ok"])
        chain.assert_called_once_with("Pergunta com espaços")

    def test_erro_ao_responder_nao_encerra_o_chat(self):
        chain = mock.Mock(side_effect=[RuntimeError("503 UNAVAILABLE"), "Resposta 2"])
        code, out, err, chain, _, _ = self.run_chat(["Pergunta 1", "Pergunta 2", "sair"], chain=chain)
        self.assertEqual(code, 0)
        self.assertEqual(chain.call_count, 2)
        self.assertIn("503 UNAVAILABLE", err)
        self.assertNotIn("Traceback", err)
        self.assertIn("RESPOSTA: Resposta 2", out)


# --- Encerramento ----------------------------------------------------------

class TestEncerramento(ChatTestCase):

    def assert_encerramento_limpo(self, code, out, err):
        self.assertEqual(code, 0)
        self.assertIn("Chat encerrado.", out)
        self.assertNotIn("Traceback", out + err)

    def test_comando_sair(self):
        code, out, err, chain, _, _ = self.run_chat(["sair"])
        self.assert_encerramento_limpo(code, out, err)
        chain.assert_not_called()

    def test_comando_sair_maiusculo_e_com_espacos(self):
        code, out, err, chain, _, _ = self.run_chat(["  SAIR  "])
        self.assert_encerramento_limpo(code, out, err)
        chain.assert_not_called()

    def test_eof(self):
        code, out, err, chain, _, _ = self.run_chat(["Pergunta", EOFError()], answers=["ok"])
        self.assert_encerramento_limpo(code, out, err)
        chain.assert_called_once_with("Pergunta")

    def test_ctrl_c_ao_digitar(self):
        code, out, err, chain, _, _ = self.run_chat([KeyboardInterrupt()])
        self.assert_encerramento_limpo(code, out, err)
        chain.assert_not_called()

    def test_ctrl_c_durante_a_resposta(self):
        chain = mock.Mock(side_effect=KeyboardInterrupt())
        code, out, err, chain, _, fake_input = self.run_chat(["Pergunta", "não deve ser lida"], chain=chain)
        self.assert_encerramento_limpo(code, out, err)
        self.assertEqual(fake_input.call_count, 1)
        self.assertNotIn("RESPOSTA:", out)


# --- Integração com search_prompt() ---------------------------------------

class TestIntegracaoSearchPrompt(ChatTestCase):

    def test_search_prompt_chamado_uma_vez_sem_argumentos(self):
        _, _, _, _, prompt, _ = self.run_chat(["P1", "P2", "sair"], answers=["R1", "R2"])
        prompt.assert_called_once_with()

    def test_falha_de_inicializacao_encerra_sem_ler_perguntas(self):
        with mock.patch.object(chat, "search_prompt", return_value=None), \
                mock.patch("builtins.input") as fake_input, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = chat.main()
        self.assertEqual(code, 1)
        fake_input.assert_not_called()
        self.assertIn("Não foi possível iniciar o chat", out.getvalue())

    def test_usa_a_funcao_retornada_pelo_search_prompt_real(self):
        # search_prompt real, com store e LLM falsos: valida o contrato D10 de ponta a ponta.
        store = mock.MagicMock()
        store.similarity_search_with_score.return_value = []
        llm = mock.MagicMock()
        llm.invoke.return_value = mock.Mock(content="Resposta do LLM falso")
        with mock.patch.object(search, "get_store", return_value=store), \
                mock.patch.object(search, "get_llm", return_value=llm), \
                mock.patch("builtins.input", side_effect=["Pergunta real", "sair"]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = chat.main()
        self.assertEqual(code, 0)
        store.similarity_search_with_score.assert_called_once_with("Pergunta real", k=10)
        self.assertIn("RESPOSTA: Resposta do LLM falso", out.getvalue())


if __name__ == "__main__":
    unittest.main()
