import sys

from search import search_prompt

EXIT_COMMAND = "sair"


def main():
    # search_prompt() sem pergunta inicializa banco e LLM e devolve a função
    # que responde; nada disso acontece na importação deste módulo.
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return 1

    print(f"Faça sua pergunta (digite '{EXIT_COMMAND}' ou Ctrl+C para encerrar):")

    while True:
        try:
            pergunta = input("\nPERGUNTA: ").strip()
            if not pergunta:
                continue
            if pergunta.lower() == EXIT_COMMAND:
                break
            resposta = chain(pergunta)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        except Exception as error:
            print(f"Erro ao responder a pergunta: {error}", file=sys.stderr)
            continue

        print(f"RESPOSTA: {resposta}")

    print("Chat encerrado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
