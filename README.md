# Poker AI Assistant

Assistente desktop em Python para análise e estudo de **Texas Hold'em Poker** em tempo real. Captura prints da tela (ignorando a própria janela no Windows), lê cartas, apostas e botões com visão multimodal + OpenCV, calcula probabilidades exatas com **Monte Carlo**, aplica régua matemática multiway (**Fair Share**, **Pot Odds**, **Implied Odds**, **MDF** e **Equity 1v1**), aprende continuamente com o histórico em **SQLite** e recomenda a melhor jogada em português direto (`APOSTE`, `AUMENTE`, `PAGUE`, `PASSE`, `FUJA`).

---

## Arquitetura do Pipeline

```text
Print da Tela (invisível via WDA_EXCLUDEFROMCAPTURE)
   │
   ▼
OpenCV (faixa de zoom 2.5x nas cartas + botões Passo/Pago + contagem de ativos)
   │
   ▼
Visão Multimodal (qwen.qwen3-vl-235b-a22b-instruct) ──► JSON validado
   │
   ▼
Templates Locais (poker_ai/trainer.py) ──► verificação rápida das cartas do herói
   │
   ▼
Motor Matemático Monte Carlo (poker_ai/poker_engine.py)
   ├── Equity Multiway & Equity 1v1
   ├── Probabilidade de Mãos Futuras até o River
   ├── Outs reais (sem falsos outs do bordo) & Draws
   └── Pot Odds, EV do Call, MDF, SPR e Implied Odds
   │
   ▼
SQLite + Aprendizado Contínuo (poker_ai/database.py + trainer.py)
   ├── Ranges pré-flop (169 mãos canônicas / Score de Chen)
   ├── Perfil histórico dos oponentes (VPIP, agressão, aposta média)
   └── Política aprendida (Q-score por estado abstrato estilo CFR)
   │
   ▼
Estrategista GPT (openai.gpt-oss-120b) ──► Jogada clara + fallback matemático
```

---

## Estrutura de Pastas

```text
poker/
├── app.py                   # Interface gráfica desktop minimalista (Tkinter)
├── README.md                # Documentação do projeto
├── requirements.txt         # Dependências Python
├── .env.example             # Modelo de configuração (sem credenciais reais)
├── .gitignore               # Ignora .env, capturas, templates e banco local
├── poker_ai/                # Pacote principal
│   ├── __init__.py
│   ├── config.py            # Carregamento de .env, endpoints e modelos
│   ├── capture.py           # Captura, exclusão Win32, zoom OpenCV e contagem de oponentes
│   ├── vision.py            # Extração estruturada do estado da mesa via VLM
│   ├── poker_engine.py      # Avaliador 5–7 cartas, Monte Carlo e régua de viabilidade
│   ├── database.py          # SQLite: ranges, mãos, oponentes, resultados e política
│   ├── strategist.py        # Recomendação GPT + travas teóricas + fallback
│   ├── trainer.py           # Treinamento contínuo com capturas e templates de cartas
│   └── agent.py             # Orquestrador ponta-a-ponta com renderização progressiva
└── scripts/
    ├── __init__.py
    └── demo_table.py        # Gerador de mesas fictícias para testes offline
```

---

## Regra de Viabilidade (Quando Vale Tentar?)

Em mesas com **3 ou mais jogadores (multiway)**, a chance de vitória quase nunca passa de `50%` porque a **Cota Justa (*Fair Share*)** cai para `100% / jogadores` (ex.: em mesa com 6 jogadores, a média justa é **`16,7%`**).

Por isso o sistema usa `evaluate_viability()` inspirado em *Modern Poker Theory* (Michael Acevedo) e *The Theory of Poker* (David Sklansky):

| Situação | Mínimo Viável | Decisão |
| :--- | :--- | :--- |
| **Pré-flop Tier S** (`AA`, `KK`, `QQ`, `AKs`, `AKo`) | Sempre viável | **`★ FORTE (AUMENTE)`** para isolar e explorar a equity 1v1 (`65%–85%`). |
| **Com aposta para pagar (`to_call > 0`)** | $\text{Pot Odds} = \frac{\text{call}}{\text{pote} + \text{call}}$ *(+ bônus de Implied Odds se flop/turn com 8+ outs e stack profundo)* | `< mínimo` → **`FUJA`** · `≥ mínimo` → **`PAGUE`** · `≥ max(Pot Odds + 14%, Fair Share × 1.38)` → **`AUMENTE`**. |
| **Grátis para passar (`to_call == 0`)** | `56%` no 1v1 ou `max(Fair Share × 1.35, 22%)` multiway | `≥ faixa` → **`APOSTE` (por valor)** · `9+ outs` no flop/turn → **`SEMI-BLEFE / PASSE`** · abaixo → **`PASSE`**. |

---

## Como Configurar e Executar

### 1. Pré-requisitos
- Python **3.10+** (testado em Python 3.12 no Windows)
- Chave de API compatível com OpenAI (por padrão **AWS Bedrock Mantle**, mas funciona com qualquer provedor OpenAI-compatible via `BEDROCK_BASE_URL`).

### 2. Instalação
```bash
git clone https://github.com/Kayke-Queiroz/Poker.git
cd Poker
pip install -r requirements.txt
```

### 3. Variáveis de Ambiente
Copie `.env.example` para `.env` e preencha sua chave:
```bash
copy .env.example .env
```

```env
bedrock_key=SUA_CHAVE_AQUI
BEDROCK_REGION=sa-east-1
BEDROCK_BASE_URL=https://bedrock-mantle.sa-east-1.api.aws/v1
VISION_MODEL=qwen.qwen3-vl-235b-a22b-instruct
STRATEGY_MODEL=openai.gpt-oss-120b
```

> Nunca suba o arquivo `.env` nem suas capturas privadas para o repositório — ambos já estão bloqueados no `.gitignore`.

### 4. Executar a Interface
```bash
python app.py
```

- **Capturar (`F9`)**: tira print ignorando a própria interface e exibe mão + probabilidades progressivamente antes mesmo do modelo de estratégia finalizar.
- **Auto**: captura automaticamente quando a tela muda.
- **Topo**: mantém o overlay sempre visível.
- **⚙ Opções & Histórico**: permite definir região (`ROI`), trocar modelos de visão/estratégia, carregar prints, rodar a demo fictícia, **Treinar IA com Capturas**, marcar a última mão como **Ganhei / Perdi** e consultar o histórico SQLite.

### 5. Gerar Cenários Fictícios de Teste
```bash
python scripts/demo_table.py
```

---

## Treinamento Contínuo com Suas Capturas

No menu **⚙ Opções → Treinar IA com Capturas**, o módulo `poker_ai/trainer.py`:
1. Remove eventuais nomes falsos da UI salvos como oponentes (`Passo`, `Pago`, `Desisto`, `Apostar`).
2. Infere automaticamente vitórias e derrotas (`WIN`/`LOSS`/`EVEN`) comparando a evolução do `hero_stack` entre mãos consecutivas da mesma escala monetária.
3. Atualiza a tabela `learned_policy` (Q-score por estado abstrato `street | força relativa | nº oponentes | custo`).
4. Extrai e consolida templates reais dos cantos das cartas do herói em `training_data/card_templates/` via Pillow/OpenCV (compatível com caminhos Unicode no Windows).

---

## Aviso de Uso

Este projeto foi desenvolvido **exclusivamente para estudo, análise matemática e partidas fictícias/simuladas**. Ele **não realiza cliques automáticos** e não deve ser utilizado para violar os Termos de Serviço de plataformas comerciais de poker.
