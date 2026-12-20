# Poker AI Assistant

A desktop Python assistant for real-time **Texas Hold'em Poker** analysis and study. It captures screen screenshots (excluding its own window on Windows), reads cards, bets, and action buttons using multimodal vision + OpenCV, computes probabilities via **Monte Carlo simulation**, applies a multiway viability rule (**Fair Share**, **Pot Odds**, **Implied Odds**, **MDF**, and **1v1 Equity**), continuously learns from past hands in **SQLite**, and recommends clear actions in plain Portuguese (`APOSTE`, `AUMENTE`, `PAGUE`, `PASSE`, `FUJA`).

---

## Pipeline Architecture

```text
Screen Capture (excluded from screenshots via WDA_EXCLUDEFROMCAPTURE)
   │
   ▼
OpenCV (2.5x zoom strip on cards + Check/Call buttons + active opponent count)
   │
   ▼
Multimodal Vision (qwen.qwen3-vl-235b-a22b-instruct) ──► Validated JSON
   │
   ▼
Local Card Templates (poker_ai/trainer.py) ──► fast hero card verification
   │
   ▼
Monte Carlo Math Engine (poker_ai/poker_engine.py)
   ├── Multiway Equity & 1v1 Equity
   ├── Future Hand Probabilities through the River
   ├── True Outs (excluding board-only improvements) & Draws
   └── Pot Odds, EV of Call, MDF, SPR & Implied Odds
   │
   ▼
SQLite + Continuous Learning (poker_ai/database.py + trainer.py)
   ├── Preflop ranges (169 canonical hands / Chen score)
   ├── Historical opponent profiles (VPIP, aggression, average bet)
   └── Learned policy (Q-score per CFR-inspired abstract state)
   │
   ▼
GPT Strategist (openai.gpt-oss-120b) ──► Clear action + math fallback
```

---

## Project Structure

```text
poker/
├── app.py                   # Minimalist desktop GUI (Tkinter)
├── README.md                # Project documentation
├── requirements.txt         # Python dependencies
├── .env.example             # Configuration template (no real credentials)
├── .gitignore               # Ignores .env, captures, templates, and local DB
├── poker_ai/                # Core package
│   ├── __init__.py
│   ├── config.py            # .env loading, endpoints, and default models
│   ├── capture.py           # Capture, Win32 exclusion, OpenCV zoom & opponent count
│   ├── vision.py            # Structured table state extraction via VLM
│   ├── poker_engine.py      # 5–7 card evaluator, Monte Carlo & viability rules
│   ├── database.py          # SQLite: ranges, hands, opponents, outcomes & policy
│   ├── strategist.py        # GPT recommendation + theoretical guards + fallback
│   ├── trainer.py           # Continuous training from captures & card templates
│   └── agent.py             # End-to-end orchestrator with progressive UI updates
└── scripts/
    ├── __init__.py
    └── demo_table.py        # Synthetic poker table generator for offline tests
```

---

## Viability Rule (When Is a Hand Worth Playing?)

In **multiway pots (3+ players)**, raw winning equity rarely exceeds `50%` because the **Fair Share** drops to `100% / players` (e.g., in a 6-player pot, fair share is **`16.7%`**).

For this reason, the engine uses `evaluate_viability()` inspired by *Modern Poker Theory* (Michael Acevedo) and *The Theory of Poker* (David Sklansky):

| Situation | Minimum Viable | Decision |
| :--- | :--- | :--- |
| **Preflop Tier S** (`AA`, `KK`, `QQ`, `AKs`, `AKo`) | Always viable | **Strong — Raise** to isolate and realize 1v1 equity (`65%–85%`). |
| **Facing a bet (`to_call > 0`)** | $\text{Pot Odds} = \frac{\text{call}}{\text{pot} + \text{call}}$ *(+ conservative Implied Odds bonus on flop/turn with 8+ outs and deep stack)* | `< min` → **Fold** · `>= min` → **Call** · `>= max(Pot Odds + 14%, Fair Share × 1.38)` → **Raise**. |
| **Free to check (`to_call == 0`)** | `56%` heads-up or `max(Fair Share × 1.35, 22%)` multiway | `>= threshold` → **Bet (for value)** · `9+ outs` on flop/turn → **Semi-bluff / Check** · below → **Check**. |

---

## Setup & Usage

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.12 on Windows)
- An OpenAI-compatible API key (**AWS Bedrock Mantle** by default, or any compatible provider via `BEDROCK_BASE_URL`).

### 2. Installation
```bash
git clone https://github.com/Kayke-Queiroz/Poker.git
cd Poker
pip install -r requirements.txt
```

### 3. Environment Variables
Copy `.env.example` to `.env` and fill in your key:
```bash
copy .env.example .env
```

```env
bedrock_key=YOUR_KEY_HERE
BEDROCK_REGION=sa-east-1
BEDROCK_BASE_URL=https://bedrock-mantle.sa-east-1.api.aws/v1
VISION_MODEL=qwen.qwen3-vl-235b-a22b-instruct
STRATEGY_MODEL=openai.gpt-oss-120b
```

> Never commit `.env` or private screenshots — both are already ignored in `.gitignore`.

### 4. Run the Desktop App
```bash
python app.py
```

- **Capture (`F9`)**: takes a screenshot ignoring the app window and progressively displays your cards and probabilities before the strategy model finishes.
- **Auto**: automatically captures whenever the screen changes.
- **Top**: keeps the overlay window always on top.
- **⚙ Options & History**: set a capture region (`ROI`), switch vision/strategy models, load saved screenshots, run the synthetic demo, click **Train AI from Captures**, mark the last hand as **Won / Lost**, and inspect the SQLite history.

### 5. Generate Synthetic Demo Tables
```bash
python scripts/demo_table.py
```

---

## Continuous Training from Captures

From **⚙ Options → Train AI from Captures**, `poker_ai/trainer.py`:
1. Cleans bogus UI labels previously recorded as opponent names (`Passo`, `Pago`, `Desisto`, `Apostar`).
2. Automatically infers hand outcomes (`WIN`/`LOSS`/`EVEN`) from `hero_stack` changes between consecutive hands of the same stake scale.
3. Rebuilds `learned_policy` (Q-score per abstract state: `street | edge | opponents | cost`).
4. Extracts and saves real hero card corner templates in `training_data/card_templates/` via Pillow/OpenCV (Unicode-safe on Windows).

---

## Disclaimer

This project is intended **strictly for study, mathematical analysis, and simulated/play-money games**. It does **not** perform automated mouse clicks and must not be used to violate the Terms of Service of commercial poker platforms.
