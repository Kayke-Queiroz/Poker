"""Estrategista de Poker baseado em GPT (Bedrock Mantle) alimentado por Monte Carlo e SQLite."""

from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

STRATEGY_SYSTEM_PROMPT = """Você é um treinador de Texas Hold'em baseado em Modern Poker Theory (Acevedo) e The Theory of Poker (Sklansky).
Você receberá dados EXATOS do motor Monte Carlo (Equity multiway, Equity 1v1, Média Justa da Mesa / Fair Share, Implied Odds, MDF, Outs reais), a regra de viabilidade (`viabilidade`), range pré-flop, histórico dos oponentes e experiência aprendida das partidas anteriores.

Regras:
1. NUNCA contradiga ou recalcule as probabilidades fornecidas.
2. Respeite `viabilidade`:
   - Se `to_call == 0` ou `can_check == true`, NUNCA recomende `FOLD`. Se `equity_pct >= value_bet_pct` (especialmente no River ou mão dominante!), recomende `RAISE` (aposta por valor!) em vez de dar check passivo.
   - Em mesa multiway (3+ jogadores), não exija 50% de vitória! Compare a equity com `min_viable_pct` (Pot Odds / Implied Odds) e com `fair_share_pct` (100% / jogadores).
   - No pré-flop com mão Tier S (AA, KK, QQ, AKs, AKo), recomende `RAISE` para isolar, mesmo contra vários jogadores.
3. Considere `experiencia_aprendida` (mãos parecidas anteriores) e perfil dos oponentes.
4. Escreva `summary` e `reasoning` em português simples e direto ao ponto (sem jargões desnecessários).
5. Responda EXCLUSIVAMENTE em JSON válido (use aspas duplas e não deixe vírgula sobrando no final):
{
  "action": "FOLD | CHECK | CALL | RAISE | ALL-IN",
  "sizing": "ex: 2.5x, 60% do pote, All-in, ou N/A",
  "confidence": 0.0,
  "summary": "1 frase curta com a ordem clara (Aposte, Aumente, Pague, Passe ou Fuja) e o motivo",
  "reasoning": "2 a 4 frases simples conectando chance de vitória, mínimo viável e valor/risco",
  "warnings": []
}"""


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    # Sanitização leve: remove vírgulas pendentes antes de } ou ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Tenta novamente escapando quebras de linha literais dentro de strings JSON
        sanitized = cleaned.replace("\r\n", " ").replace("\n", " ")
        return json.loads(sanitized)


def _heuristic_fallback(
    equity_pct: float,
    pot_odds_pct: float,
    to_call: float,
    pot: float,
    outs: int,
    viability: dict[str, Any] | None = None,
    reason_prefix: str = "",
) -> dict[str, Any]:
    """Decisão matemática de segurança baseada na régua multiway de viabilidade."""
    if viability:
        intent = viability.get("recommended_intent", "CHECK")
        min_v = viability.get("min_viable_pct", pot_odds_pct)
        if intent == "RAISE":
            if to_call <= 0:
                action, sizing, label_pt = "RAISE", f"{round(max(0.01, pot * 0.6), 2)} (60% do pote)", "Aposte"
            else:
                action, sizing, label_pt = "RAISE", f"{round(max(to_call * 2.5, pot * 0.75), 2)} (2.5x)", "Aumente"
        elif intent == "CALL":
            action, sizing, label_pt = "CALL", f"{to_call}", "Pague"
        elif intent == "FOLD" and to_call > 0:
            action, sizing, label_pt = "FOLD", "N/A", "Fuja"
        else:
            action, sizing, label_pt = "CHECK", "N/A", "Passe"
        summary = f"{label_pt} — {viability.get('rule_summary', '')}"
        reasoning = f"{reason_prefix}{viability.get('rule_summary', '')}".strip()
        min_display = min_v
    else:
        if to_call <= 0:
            if equity_pct >= 56.0:
                action, sizing, label_pt = "RAISE", f"{round(max(0.01, pot * 0.6), 2)} (60% do pote)", "Aposte"
            else:
                action, sizing, label_pt = "CHECK", "N/A", "Passe"
        else:
            if equity_pct >= pot_odds_pct + 15.0:
                action, sizing, label_pt = "RAISE", f"{round(to_call * 2.5, 2)} (2.5x)", "Aumente"
            elif equity_pct >= pot_odds_pct:
                action, sizing, label_pt = "CALL", f"{to_call}", "Pague"
            else:
                action, sizing, label_pt = "FOLD", "N/A", "Fuja"
        min_display = pot_odds_pct
        summary = f"{label_pt} — sua chance é {equity_pct}% contra mínimo de {min_display}%."
        reasoning = f"{reason_prefix}Chance estimada {equity_pct}% vs mínimo {min_display}% (outs reais: {outs}).".strip()

    return {
        "action": action,
        "sizing": sizing,
        "confidence": 0.75,
        "summary": summary,
        "reasoning": reasoning,
        "warnings": ["Decisão calculada pela regra matemática multiway."],
        "strategy_model": "heuristic-fallback",
    }


class PokerStrategist:
    """Consulta o modelo GPT (`openai.gpt-oss-120b` por padrão) no Bedrock Mantle."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)
        self.model = model

    def recommend_play(
        self,
        *,
        table_state: dict[str, Any],
        sim_data: dict[str, Any],
        metrics: dict[str, Any],
        preflop_info: dict[str, Any] | None,
        opponent_profiles: list[dict[str, Any]],
        viability: dict[str, Any] | None = None,
        learned_policy: list[dict[str, Any]] | None = None,
        similar_experiences: list[dict[str, Any]] | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        chosen_model = (model_override or self.model).strip()

        context_payload = {
            "mesa": {
                "street": sim_data["street"],
                "hero_cards": sim_data["hero_cards"],
                "board_cards": sim_data["board_cards"],
                "hero_position": table_state.get("hero_position") or "Desconhecida",
                "can_check": bool(table_state.get("can_check", metrics["to_call"] <= 0)),
                "pot": metrics["pot"],
                "to_call": metrics["to_call"],
                "hero_stack": table_state.get("hero_stack"),
                "players_active": sim_data["num_opponents"],
                "opponent_bets": table_state.get("opponent_bets", []),
            },
            "matematica_monte_carlo": {
                "current_hand": sim_data["current_hand"],
                "win_pct": sim_data["win_pct"],
                "tie_pct": sim_data["tie_pct"],
                "equity_pct": sim_data["equity_pct"],
                "hu_equity_pct": sim_data.get("hu_equity_pct", sim_data["equity_pct"]),
                "fair_share_pct": sim_data.get("fair_share_pct"),
                "pot_odds_pct": metrics["pot_odds_pct"],
                "mdf_pct": metrics.get("mdf_pct"),
                "implied_odds_bonus_pct": metrics.get("implied_odds_bonus_pct", 0.0),
                "ev_call": metrics["ev_call"],
                "spr": metrics["spr"],
                "outs": sim_data["outs"],
                "draws": sim_data["draws"],
                "future_hand_probs_pct": {
                    k: v for k, v in sim_data["future_hand_probs"].items() if v >= 0.5
                },
            },
            "viabilidade": viability,
            "banco_preflop": preflop_info,
            "historico_oponentes": opponent_profiles,
            "experiencia_aprendida": {
                "politica_estado": learned_policy or [],
                "maos_parecidas": similar_experiences or [],
            },
        }

        try:
            req_kwargs: dict[str, Any] = {
                "model": chosen_model,
                "temperature": 0.15,
                "max_tokens": 700,
                "messages": [
                    {"role": "system", "content": STRATEGY_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Analise este cenário de poker e retorne sua recomendação em JSON:\n"
                            + json.dumps(context_payload, ensure_ascii=False, separators=(",", ":"))
                        ),
                    },
                ],
            }
            if chosen_model.startswith("openai.gpt-oss"):
                req_kwargs["reasoning_effort"] = "low"

            resp = self.client.chat.completions.create(**req_kwargs)
            raw_text = resp.choices[0].message.content or ""
            parsed = _extract_json(raw_text)
            action = str(parsed.get("action") or "CHECK").strip().upper()
            valid_actions = {"FOLD", "CHECK", "CALL", "RAISE", "ALL-IN"}
            if action not in valid_actions:
                for cand in valid_actions:
                    if cand in action:
                        action = cand
                        break
                else:
                    action = "CHECK"

            sizing = str(parsed.get("sizing") or "N/A")
            summary = str(parsed.get("summary") or f"Recomendação: {action}")
            warnings = list(parsed.get("warnings") or [])

            can_check = bool(table_state.get("can_check")) or metrics["to_call"] <= 0.0
            if action == "FOLD" and can_check:
                action = "CHECK"
                sizing = "N/A"
                summary = "Passe — não há custo para continuar na mão."
                warnings.append("FOLD bloqueado automaticamente porque é possível passar de graça.")
            # Value bet guard: no river com mão dominante e check grátis, não deixa dinheiro na mesa
            if (
                action == "CHECK"
                and can_check
                and sim_data["street"] == "river"
                and sim_data["equity_pct"] >= 75.0
            ):
                action = "RAISE"
                sizing = f"{round(max(0.01, metrics['pot'] * 0.6), 2)} (60% do pote)"
                summary = f"Aposte por valor — {sim_data['equity_pct']}% de chance de vencer no river!"
                warnings.append("Convertido de PASSE para APOSTE por valor (equity dominante no river).")
            # Pré-flop premium guard: nunca folda Tier S (AA, KK, QQ, AKs, AKo)
            if (
                action == "FOLD"
                and sim_data["street"] == "preflop"
                and (preflop_info or {}).get("tier") == "S"
            ):
                action = "RAISE"
                sizing = f"{round(max(metrics['to_call'] * 2.5, metrics['pot'] * 1.0), 2)} (2.5x–3x)"
                summary = "Aumente — mão premium (Tier S) para isolar adversários."
                warnings.append("FOLD bloqueado automaticamente em mão premium pré-flop (Tier S).")

            return {
                "action": action,
                "sizing": sizing,
                "confidence": float(parsed.get("confidence") or 0.8),
                "summary": summary,
                "reasoning": str(parsed.get("reasoning") or ""),
                "warnings": warnings,
                "strategy_model": chosen_model,
            }
        except Exception as exc:
            return _heuristic_fallback(
                equity_pct=sim_data["equity_pct"],
                pot_odds_pct=metrics["pot_odds_pct"],
                to_call=metrics["to_call"],
                pot=metrics["pot"],
                outs=sim_data["outs"],
                viability=viability,
                reason_prefix=f"[Fallback após erro no modelo {chosen_model}: {exc}] ",
            )
