import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

TOP_K = 10

# Criados sob demanda: importar este módulo não conecta ao banco nem à API.
_store = None
_llm = None


def _get_env(name):
    load_dotenv()
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Variável de ambiente ausente: {name}")
    return value


def get_store():
    global _store
    if _store is None:
        _store = PGVector(
            embeddings=GoogleGenerativeAIEmbeddings(model=_get_env("GOOGLE_EMBEDDING_MODEL")),
            connection=_get_env("DATABASE_URL"),
            collection_name=_get_env("PG_VECTOR_COLLECTION_NAME"),
            use_jsonb=True,
        )
    return _store


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model=_get_env("GOOGLE_CHAT_MODEL"),
            google_api_key=_get_env("GOOGLE_API_KEY"),
        )
    return _llm


def build_prompt(question, results):
    contexto = "\n\n".join(doc.page_content for doc, _ in results)
    return PROMPT_TEMPLATE.format(contexto=contexto, pergunta=question)


def _message_text(message):
    content = message.content
    if isinstance(content, str):
        return content
    # Alguns modelos devolvem o conteúdo em partes.
    return "".join(part if isinstance(part, str) else part.get("text", "") for part in content)


def answer(question):
    results = get_store().similarity_search_with_score(question, k=TOP_K)
    prompt = build_prompt(question, results)
    resposta = get_llm().invoke([HumanMessage(content=prompt)])
    return _message_text(resposta)


def search_prompt(question=None):
    """Com pergunta, retorna a resposta (str).

    Sem pergunta, inicializa banco e LLM e retorna a função `answer`
    (contrato do chat.py do template); em falha de inicialização, retorna None.
    """
    if question is not None:
        return answer(question)
    try:
        get_store()
        get_llm()
    except Exception as error:
        print(f"Erro ao inicializar a busca: {error}", file=sys.stderr)
        return None
    return answer


# Teste manual
if __name__ == "__main__":
    pergunta = input("Digite sua pergunta: ")
    print(search_prompt(pergunta))
