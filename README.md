# Desafio MBA Engenharia de Software com IA - Full Cycle

## Ingestão e Busca Semântica com LangChain e PostgreSQL

## 1. Visão geral

Este projeto lê um PDF, divide o conteúdo em trechos (chunks), gera embeddings para cada trecho e os grava no PostgreSQL com a extensão pgVector. Depois, um chat no terminal responde perguntas usando **somente** o conteúdo do PDF: quando a resposta não está no documento, o chat responde `Não tenho informações necessárias para responder sua pergunta.`

Funcionalidades:

- **Ingestão** (`src/ingest.py`): PDF → chunks de 1000 caracteres com sobreposição de 150 → embeddings → PostgreSQL/pgVector.
- **Busca** (`src/search.py`): vetoriza a pergunta, recupera os 10 trechos mais relevantes e monta o prompt para o modelo de chat.
- **Chat** (`src/chat.py`): interface de linha de comando no formato `PERGUNTA:` / `RESPOSTA:`, com várias perguntas por execução.

## 2. Arquitetura e tecnologias

| Item | Uso |
|---|---|
| Python | linguagem (testado com 3.13.5) |
| LangChain 0.3 | carregamento do PDF, divisão em chunks, integração com embeddings, LLM e banco vetorial |
| Google Gemini (`langchain-google-genai`) | embeddings (`gemini-embedding-001`, 3072 dimensões) e chat (`gemini-3.5-flash-lite`) |
| PostgreSQL 17 + pgVector (`pgvector/pgvector:pg17`) | armazenamento e busca vetorial (`langchain-postgres` / `PGVector`) |
| Docker Compose | execução do banco |

Fluxo:

```
Ingestão:  document.pdf → PyPDFLoader → RecursiveCharacterTextSplitter (1000/150)
           → GoogleGenerativeAIEmbeddings → PGVector (lotes de 5, IDs doc-0, doc-1, …)

Busca:     pergunta → embedding → similarity_search_with_score(pergunta, k=10)
           → prompt com o CONTEXTO recuperado → ChatGoogleGenerativeAI → resposta
```

O prompt usado na busca é o definido no enunciado do desafio (`PROMPT_TEMPLATE` em `src/search.py`).

## 3. Pré-requisitos

- **Python 3.11 ou superior**, com o módulo `venv` (a dependência `numpy==2.3.2` exige 3.11+; o projeto foi testado com 3.13.5).
- **Git**.
- **Docker** e o plugin **Docker Compose** (`docker compose`). O usuário precisa ter permissão para usar o Docker (veja a seção 10).
- **Chave da API do Google Gemini** (Google AI Studio).
- Acesso à internet para instalar as dependências e chamar a API.
- Porta **5432** livre na máquina (usada pelo PostgreSQL).

## 4. Instalação do ambiente

Todos os comandos deste README devem ser executados na **raiz do repositório**.

```bash
git clone https://github.com/CharlesEduardo/mba-ia-desafio-ingestao-busca.git
cd mba-ia-desafio-ingestao-busca

python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

**Debian/Ubuntu:** se `python3 -m venv venv` mostrar o erro `ensurepip is not available`, o módulo `venv` do Python do sistema não está completo. Instale o pacote correspondente à versão exibida por `python3 --version` e crie o ambiente de novo. Por exemplo, para Python 3.13:

```bash
sudo apt install python3.13-venv
rm -rf venv
python3 -m venv venv
```

Esse é um problema de configuração do Python no sistema, não das dependências do projeto: o `requirements.txt` instala de forma isolada e completa em um ambiente virtual novo.

## 5. Configuração das variáveis de ambiente

Copie o modelo e preencha a chave da API:

```bash
cp .env.example .env
```

O arquivo `.env.example` é a referência das variáveis e já traz valores de exemplo compatíveis com o `docker-compose.yml`. Só a `GOOGLE_API_KEY` precisa obrigatoriamente ser preenchida. O `.env` não é versionado (está no `.gitignore`).

| Variável | Finalidade |
|---|---|
| `GOOGLE_API_KEY` | autenticação com a API do Google |
| `GOOGLE_EMBEDDING_MODEL` | modelo para geração de embeddings |
| `GOOGLE_CHAT_MODEL` | modelo de chat que gera as respostas |
| `DATABASE_URL` | conexão com o PostgreSQL (driver `psycopg`) |
| `PG_VECTOR_COLLECTION_NAME` | nome da coleção vetorial |
| `PDF_PATH` | caminho do documento de entrada; caminho relativo é resolvido a partir da raiz do projeto |

`OPENAI_API_KEY` e `OPENAI_EMBEDDING_MODEL` aparecem no `.env.example` por herança do template, mas **não são usadas** pelo código.

> **Atenção:** a dimensão dos vetores depende do modelo de embedding. Se você trocar `GOOGLE_EMBEDDING_MODEL` depois de uma ingestão, apague a coleção existente (ou o volume do banco) e refaça a ingestão (veja a seção 10).

## 6. Inicialização da infraestrutura

```bash
docker compose up -d
```

O `docker-compose.yml` sobe dois serviços:

- `postgres` (contêiner `postgres_rag`): PostgreSQL 17 com pgVector, usuário `postgres`, senha `postgres`, banco `rag`, porta `5432`, dados no volume `postgres_data`. Essas credenciais são apenas para desenvolvimento local.
- `bootstrap_vector_ext`: executa uma única vez, quando o banco fica saudável, o comando `CREATE EXTENSION IF NOT EXISTS vector;` e termina.

Não há configuração de conexão a fazer: o `DATABASE_URL` do `.env.example` já corresponde a esses valores.

Verifique se o banco está pronto:

```bash
docker compose ps -a
```

Resultado esperado: `postgres_rag` com status `Up (healthy)` e o serviço `bootstrap_vector_ext` com `Exited (0)`.

Confira a extensão `vector`:

```bash
docker exec postgres_rag psql -U postgres -d rag -c "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"
```

Resultado esperado: uma linha com `vector` (no ambiente de desenvolvimento, versão `0.8.7`).

## 7. Ingestão dos documentos

```bash
python src/ingest.py
```

O script não recebe argumentos; usa as variáveis do `.env`. Ele carrega o PDF, gera os chunks, cria os embeddings em lotes de 5 (com pausa de 15 s entre lotes, para respeitar o limite de requisições do plano gratuito) e grava tudo na coleção configurada. Com o `document.pdf` deste repositório, a execução leva alguns minutos.

Saída obtida na execução de referência:

```
PDF: document.pdf | chunks gerados: 67
Lote 1/14 inserido.
...
Lote 14/14 inserido.
Ingestão concluída: 67 chunks na collection 'mba-ia-desafio-1'.
```

Comportamento:

- Se a API responder com limite de requisições (429 / `RESOURCE_EXHAUSTED`), o script espera 60 s e tenta de novo, até 3 vezes; se as tentativas se esgotarem, termina com erro (código 1), sem descartar o lote em silêncio.
- Em qualquer falha (variável ausente, PDF não encontrado, erro de API ou de banco), mostra `Erro na ingestão: …` e termina com código 1.
- Os registros têm IDs fixos (`doc-0`, `doc-1`, …): reexecutar a ingestão deve atualizar os registros em vez de duplicá-los. Esse comportamento é coberto pelos testes automatizados, mas **não foi testado na prática** com o banco real.

## 8. Busca e interação com o modelo

### Chat (interface principal)

```bash
python src/chat.py
```

Digite uma pergunta após `PERGUNTA:` e pressione Enter. O chat aceita várias perguntas na mesma execução e termina com `sair`, Ctrl+C ou Ctrl+D (fim de entrada).

Exemplo de sessão (perguntas da validação de referência):

```
Faça sua pergunta (digite 'sair' ou Ctrl+C para encerrar):

PERGUNTA: Qual o faturamento da empresa Magna Tecnologia LTDA?
RESPOSTA: R$ 13.839.404,83

PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.

PERGUNTA: sair
Chat encerrado.
```

A redação das respostas pode variar entre execuções, porque é gerada pelo modelo; o dado esperado na primeira pergunta é `R$ 13.839.404,83`.

Se a inicialização falhar (por exemplo, variável ausente ou banco indisponível), o chat mostra `Não foi possível iniciar o chat. Verifique os erros de inicialização.` e termina com código 1. Um erro ao responder uma pergunta (por exemplo, falha temporária da API) é exibido e o chat continua aguardando a próxima pergunta.

### Busca de uma pergunta (teste manual)

```bash
python src/search.py
```

Pede uma única pergunta (`Digite sua pergunta:`), imprime a resposta e termina.

Execute os dois scripts como mostrado acima, a partir da raiz do repositório. Não use `python -m src.chat`: o `chat.py` importa o `search.py` a partir da pasta `src/`.

## 9. Testes e validação

### Testes automatizados

```bash
python -m unittest discover -s tests -v
```

Resultado esperado: `Ran 45 tests` e `OK` (17 de ingestão, 14 de busca, 14 de chat).

Os testes usam apenas a biblioteca padrão (`unittest`) e substituem por dublês o carregador de PDF, os embeddings, o `PGVector`, o modelo de chat e a entrada do usuário. Eles **não** chamam a API, **não** acessam o banco, **não** leem o `.env` e bloqueiam conexões de rede. Por isso, verificam a lógica do código (chunks, sobreposição, lotes, IDs, uso da pergunta na busca, `k=10`, montagem do contexto, formato do chat, encerramento), mas **não** verificam a qualidade das respostas do modelo nem o comportamento real do banco.

### Instalação limpa

O `requirements.txt` foi validado em um ambiente virtual novo: instalação sem erros, `pip check` sem conflitos e os 45 testes aprovados.

### Validação integrada

A execução real (banco + API) foi feita no ambiente de desenvolvimento:

| Etapa | Resultado |
|---|---|
| `docker compose up -d` | `postgres_rag` saudável; extensão `vector` 0.8.7 criada |
| `python src/ingest.py` | 67 chunks → 67 registros na coleção, IDs `doc-0` a `doc-66`, vetores de 3072 dimensões, código de saída 0 |
| `python src/search.py` | pergunta sobre a Magna Tecnologia LTDA → `R$ 13.839.404,83`; pergunta fora do contexto → resposta padrão |
| `python src/chat.py` | as mesmas duas perguntas na mesma execução; encerramento com `sair`, código de saída 0 |

Essa validação depende de serviços externos (API do Gemini, cota da chave, Docker) e não é repetida pelos testes automatizados.

## 10. Solução de problemas

| Sintoma | Causa provável e solução |
|---|---|
| `ensurepip is not available` ao criar o venv | Falta o pacote `python3.X-venv` (Debian/Ubuntu). Veja a seção 4. |
| `ModuleNotFoundError` ao executar os scripts | Ambiente virtual não ativado ou dependências não instaladas: `source venv/bin/activate` e `python -m pip install -r requirements.txt`. |
| `permission denied while trying to connect to the docker API` | O usuário não está no grupo `docker`: `sudo usermod -aG docker $USER`. O grupo só vale em uma sessão nova: reinicie a sessão (ou a máquina), ou use `newgrp docker` no terminal. |
| `docker compose up -d` falha com porta 5432 em uso ou nome `postgres_rag` já em uso | Outro PostgreSQL ou outra cópia deste projeto já usa a porta 5432 ou o nome do contêiner. Pare o outro serviço/contêiner antes de `docker compose up -d`. |
| `Variáveis de ambiente ausentes: …` (ingestão) ou `Variável de ambiente ausente: …` (busca/chat) | Falta a variável indicada no `.env`. Compare com o `.env.example`. |
| `PDF não encontrado: …` | `PDF_PATH` incorreto. Caminho relativo é resolvido a partir da raiz do projeto. |
| `Não foi possível iniciar o chat. Verifique os erros de inicialização.` | Veja a mensagem `Erro ao inicializar a busca: …` exibida antes; normalmente variável ausente ou banco fora do ar (`docker compose ps -a`). |
| Erro de conexão com o banco | Contêiner parado ou `DATABASE_URL` diferente do `docker-compose.yml`. Rode `docker compose up -d` e confira a variável. |
| Extensão `vector` ausente | Veja `docker compose logs bootstrap_vector_ext`; o log esperado é `CREATE EXTENSION`. Rode `docker compose up -d` novamente. |
| `429` / `RESOURCE_EXHAUSTED` | Limite de requisições da API. A ingestão tenta de novo automaticamente; se esgotar, aguarde e execute novamente. |
| `503` / `UNAVAILABLE` | Sobrecarga temporária da API. No chat, a pergunta pode ser repetida; o chat continua em execução. |
| Erro de dimensão do vetor na ingestão ou na busca | O modelo de embedding mudou depois da primeira ingestão. Apague a coleção e refaça a ingestão. Para recriar o banco do zero: `docker compose down -v` (**apaga todos os dados do volume**), depois `docker compose up -d` e `python src/ingest.py`. |
| Erro da API indicando modelo inexistente ou indisponível | O nome em `GOOGLE_EMBEDDING_MODEL` ou `GOOGLE_CHAT_MODEL` não está disponível para a sua chave. Consulte a lista de modelos na documentação do Gemini. |

## 11. Estrutura do projeto e limitações conhecidas

```
├── docker-compose.yml        # PostgreSQL 17 + pgVector e criação da extensão vector
├── requirements.txt          # dependências com versões fixas
├── .env.example              # modelo das variáveis de ambiente
├── document.pdf              # documento usado na ingestão (34 páginas, tabela de empresas)
├── README.md
├── src/
│   ├── ingest.py             # ingestão do PDF
│   ├── search.py             # busca vetorial + prompt + modelo de chat
│   └── chat.py               # interface de linha de comando
└── tests/                    # testes automatizados (unittest, com dublês)
    ├── test_ingest.py
    ├── test_search.py
    └── test_chat.py
```

### Diferenças em relação ao template do desafio

- **`docker-compose.yml`:** o `command` do serviço `bootstrap_vector_ext` foi corrigido. No template, o comando em texto era dividido pelo Compose em vários argumentos e o `sh -c` executava apenas `PGPASSWORD=postgres`: o contêiner terminava com código 0, mas o `psql` nunca rodava e a extensão `vector` não era criada. Agora o comando é passado como um único item de lista, com o mesmo texto. O serviço `postgres`, o volume e as credenciais não mudaram.
- **`search_prompt()` em `src/search.py`:** com uma pergunta, `search_prompt(pergunta)` retorna a resposta como texto; sem argumentos, `search_prompt()` inicializa o banco e o modelo e retorna uma função que recebe a pergunta e retorna a resposta (ou `None` se a inicialização falhar). Isso mantém o padrão do `chat.py` do template (`chain = search_prompt()`).
- **`GOOGLE_CHAT_MODEL`:** nova variável; o modelo de chat não fica fixo no código.
- Importar `src/search.py` ou `src/chat.py` não conecta ao banco nem à API: o banco vetorial, os embeddings e o modelo de chat são criados apenas no primeiro uso.

### Limitações conhecidas

- A busca não aplica limiar de similaridade: os 10 trechos mais próximos sempre são enviados ao modelo. A recusa de perguntas fora do contexto depende das regras do prompt e do comportamento do modelo.
- O PDF é uma tabela; a extração de texto pode desalinhar nomes e valores em alguns trechos, o que afeta a recuperação.
- A reexecução da ingestão sem duplicar registros não foi testada na prática (apenas pelos testes automatizados).
- O nome do contêiner (`postgres_rag`) e a porta (`5432`) são fixos no `docker-compose.yml`: não é possível rodar duas cópias do projeto ao mesmo tempo sem alterá-lo.
- Os limites de requisições do plano gratuito do Gemini podem tornar a ingestão mais lenta ou interrompê-la.
- O projeto foi testado com Python 3.13.5 em Linux (Debian).
