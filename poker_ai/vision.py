"""Extração estruturada do estado da mesa de poker a partir de prints via Bedrock Mantle Vision."""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI
from PIL import Image

from poker_ai.capture import (
    count_active_opponents_cv,
    extract_cards_zoom_strip,
    image_to_base64_jpeg,
    prepare_image,
)
from poker_ai.poker_engine import infer_street, normalize_cards

IGNORED_PLAYER_NAMES = frozenset({
    "passo", "pago", "desisto", "apostar", "aposto", "aumento", "ausente",
    "check", "call", "fold", "raise", "bet", "all-in", "allin", "lugar vazio",
    "villain", "hero", "voce", "você", "pote", "pot",
})

VISION_SYSTEM_PROMPT = """Leitor óptico RIGOROSO de Texas Hold'em (ex: PokerStars). Responda SOMENTE JSON válido (sem markdown).
Quando receber 2 imagens: Imagem 1 é a mesa completa (para pote, stack do herói na parte inferior e apostas); Imagem 2 é o ZOOM contendo as cartas ampliadas (topo/meio) e os botões de ação do canto inferior direito (faixa de baixo).
REGRAS CRÍTICAS:
1. Conte PRIMEIRO quantas cartas brancas físicas existem no centro (`board_count`: 0, 3, 4 ou 5). `board_cards` DEVE ter EXATAMENTE `board_count` itens. Nunca invente cartas.
2. COR E NAIPE NO CANTO SUPERIOR ESQUERDO DE CADA CARTA:
   - Se a letra/número e o símbolo são VERMELHOS -> só pode ser `h` (♥ copas, topo arredondado com 2 curvas) ou `d` (♦ ouros, losango pontudo). NUNCA `s` ou `c`!
   - Se a letra/número e o símbolo são PRETOS -> só pode ser `s` (♠ espadas, ponta para cima + haste) ou `c` (♣ paus, 3 bolinhas/trevo). NUNCA `h` ou `d`!
   - Ignore as cores da ilustração central de J, Q, K.
3. BOTÕES DE AÇÃO NA FAIXA INFERIOR DA IMAGEM 2 (ZOOM) / CANTO INFERIOR DIREITO (CRÍTICO):
   - Leia os botões vermelhos/cinzas na faixa inferior da Imagem 2 ("Desisto", "Passo", "Pago X", "Aposto X", "Aumento para X").
   - Se existe botão "Passo" ou "Check": `can_check` = true e `to_call` = 0.0 (o botão "Aposto X" / "Bet X" é aposta opcional, NÃO é `to_call`).
   - `to_call` só é > 0 se existir botão "Pago X" ou "Call X" nessa faixa de botões; use EXCLUSIVAMENTE o número X desse botão (NUNCA leia o stack abaixo da placa azul "Pago" de um adversário na Imagem 1 como `to_call`).
4. `hero_stack` é o número logo abaixo do nome do jogador na parte inferior central. `players_active` é APENAS o número de adversários com 2 retângulos vermelhos (versos de carta) visíveis acima do nome (ignore assentos escuros, vazios, "Ausente" ou "Desisto").
5. Em português, ponto é separador de milhar ("1.323" = 1323, "19.800" = 19800).
6. `opponent_bets` deve ser lista de objetos com o NOME REAL do jogador (nunca "Passo", "Pago", "Desisto" ou "Apostar"): [{"player":"NomeReal","action":"bet|raise|call|check|fold|all-in","amount":0.0}].
Esquema:
{"board_count":0,"hero_cards":["2c","7d"],"board_cards":[],"can_check":true,"pot":0.0,"to_call":0.0,"hero_bet":0.0,"hero_stack":0.0,"players_active":1,"opponent_bets":[],"hero_position":"BTN","confidence":0.95,"notes":""}"""


def _extract_json_block(text: str) -> dict[str, Any]:
    """Extrai objeto JSON mesmo se o modelo envolver em ```json ... ```."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    raw = re.sub(r"[^\d.,-]", "", str(val)).strip()
    if not raw:
        return default
    # Trata separador de milhar brasileiro como "1.545" ou "50.363"
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", raw):
        raw = raw.replace(".", "")
    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+,\d+", raw):
        raw = raw.replace(".", "").replace(",", ".")
    else:
        raw = raw.replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        return default


class VisionExtractor:
    """Chama modelo multimodal no Bedrock Mantle para converter imagem em estado estruturado."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
        self.model = model

    def extract_table_state(self, img: Image.Image, model_override: str | None = None) -> dict[str, Any]:
        """Envia mesa + faixa com zoom das cartas em uma única chamada ao modelo de visão."""
        prepared = prepare_image(img, max_width=960)
        b64_main = image_to_base64_jpeg(prepared, quality=85, subsampling=0)
        zoom_strip = extract_cards_zoom_strip(img, max_width=960)
        chosen_model = (model_override or self.model).strip()

        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Use a imagem 2 (zoom das cartas, se presente) para ler `board_count`, ranks e naipes exatos, "
                    "e a imagem 1 para `pot`, `hero_stack`, `opponent_bets` e botões (`Passo` vs `Pago X`). Retorne JSON."
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_main}"},
            },
        ]
        if zoom_strip is not None:
            b64_zoom = image_to_base64_jpeg(zoom_strip, quality=92, subsampling=0)
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_zoom}"},
                }
            )

        resp = self.client.chat.completions.create(
            model=chosen_model,
            temperature=0.0,
            max_tokens=450,
            messages=[
                {"role": "system", "content": VISION_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

        raw_text = resp.choices[0].message.content or "{}"
        parsed = _extract_json_block(raw_text)

        hero_cards = normalize_cards(parsed.get("hero_cards"))[:2]
        board_cards = normalize_cards(parsed.get("board_cards"), exclude=set(hero_cards))[:5]
        raw_count = parsed.get("board_count")
        if isinstance(raw_count, int) and raw_count in (0, 3, 4, 5):
            board_cards = board_cards[:raw_count]

        pot_val = _to_float(parsed.get("pot"), 0.0)
        raw_bets = parsed.get("opponent_bets") or []
        clean_bets: list[dict[str, Any]] = []
        if isinstance(raw_bets, list):
            for entry in raw_bets:
                if not isinstance(entry, dict):
                    continue
                raw_player = str(entry.get("player") or "").strip()
                # Remove sufixo de posição como "Carlos_TAG (MP)" para unificar perfil no SQLite
                player = re.sub(r"\s*\([A-Za-z0-9+_-]{1,5}\)\s*$", "", raw_player).strip() or raw_player
                if not player or player.lower() in IGNORED_PLAYER_NAMES:
                    continue
                action = str(entry.get("action") or "bet").strip().lower()
                if action in ("passo", "check"):
                    action, amount = "check", 0.0
                elif action in ("desisto", "fold"):
                    action, amount = "fold", 0.0
                else:
                    if action in ("pago", "call"):
                        action = "call"
                    elif action in ("aposto", "apostar", "bet"):
                        action = "bet"
                    elif action in ("aumento", "raise"):
                        action = "raise"
                    amount = _to_float(entry.get("amount"), 0.0)
                    # Descarta valores absurdos (ex: stack do adversário lido no lugar de call)
                    if action == "call" and pot_val > 0 and amount > pot_val * 4.0:
                        amount = 0.0
                clean_bets.append({"player": player, "action": action, "amount": amount})

        try:
            vlm_players = max(1, int(parsed.get("players_active") or max(1, len(clean_bets))))
        except (TypeError, ValueError):
            vlm_players = max(1, len(clean_bets) or 1)

        cv_opponents = count_active_opponents_cv(img)
        if cv_opponents is not None and vlm_players >= cv_opponents + 2:
            players_active = cv_opponents
        else:
            players_active = vlm_players

        hero_stack_raw = parsed.get("hero_stack")
        hero_stack = _to_float(hero_stack_raw, 0.0) if hero_stack_raw is not None else None
        can_check = bool(parsed.get("can_check", False))
        to_call = 0.0 if can_check else _to_float(parsed.get("to_call"), 0.0)

        return {
            "hero_cards": hero_cards,
            "board_cards": board_cards,
            "street": infer_street(board_cards),
            "can_check": can_check,
            "pot": pot_val,
            "to_call": to_call,
            "hero_bet": _to_float(parsed.get("hero_bet"), 0.0),
            "hero_stack": hero_stack,
            "players_active": players_active,
            "cv_opponents": cv_opponents,
            "opponent_bets": clean_bets,
            "hero_position": str(parsed.get("hero_position") or "").strip(),
            "confidence": _to_float(parsed.get("confidence"), 0.8),
            "notes": str(parsed.get("notes") or "").strip(),
            "vision_model": chosen_model,
        }
