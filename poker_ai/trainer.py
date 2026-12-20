"""Aprendizado contínuo com as capturas da partida: resultados, política Q-score e templates de cartas."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from poker_ai.capture import extract_hero_card_corners
from poker_ai.database import PokerDatabase
from poker_ai.poker_engine import normalize_card


def make_state_key(
    street: str,
    equity_pct: float,
    fair_share_pct: float,
    num_opponents: int,
    pot_odds_pct: float,
    to_call: float,
) -> str:
    """Abstração compacta de estado inspirada em CFR para agrupar situações parecidas."""
    ratio = (equity_pct / fair_share_pct) if fair_share_pct > 0 else 1.0
    if ratio >= 1.55:
        edge_bucket = "strong"
    elif ratio >= 1.05:
        edge_bucket = "above_avg"
    elif ratio >= 0.70:
        edge_bucket = "marginal"
    else:
        edge_bucket = "weak"

    if num_opponents <= 1:
        opp_bucket = "hu"
    elif num_opponents <= 3:
        opp_bucket = "mid"
    else:
        opp_bucket = "mw"

    if to_call <= 0:
        odds_bucket = "free"
    elif pot_odds_pct <= 25:
        odds_bucket = "cheap"
    elif pot_odds_pct <= 38:
        odds_bucket = "medium"
    else:
        odds_bucket = "expensive"

    return f"{street}|{edge_bucket}|{opp_bucket}|{odds_bucket}"


def _same_currency_scale(s1: float | None, s2: float | None) -> bool:
    """Evita comparar stacks de mesas diferentes (ex: fichas fictícias 50.000 vs Zoom US$ 5.10)."""
    if s1 is None or s2 is None or s1 <= 0 or s2 <= 0:
        return False
    ratio = max(s1, s2) / min(s1, s2)
    return ratio <= 4.0


class PokerTrainer:
    """Treina localmente com os prints e histórico salvo em `poker_agent.db`."""

    def __init__(self, db: PokerDatabase, training_dir: Path | str | None = None) -> None:
        self.db = db
        self.training_dir = Path(training_dir) if training_dir else db.db_path.parent / "training_data"
        self.templates_dir = self.training_dir / "card_templates"
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self._template_cache: dict[str, np.ndarray] = {}
        self._load_template_cache()

    def _load_template_cache(self) -> None:
        self._template_cache.clear()
        for row in self.db.get_card_templates():
            tp = Path(row["template_path"])
            if tp.exists():
                try:
                    rgb = np.asarray(Image.open(tp).convert("RGB"))
                    self._template_cache[row["card"]] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                except Exception:
                    continue

    def _infer_outcomes(self, hands: list[dict[str, Any]]) -> int:
        """Agrupa snapshots da mesma mão e infere WIN/LOSS/EVEN pela variação do hero_stack."""
        if not hands:
            return 0

        # Agrupa snapshots consecutivos com mesmas cartas do herói (evolução preflop->flop->turn->river)
        groups: list[list[dict[str, Any]]] = []
        street_order = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}
        for h in hands:
            if not groups:
                groups.append([h])
                continue
            prev = groups[-1][-1]
            same_hero = h["hero_cards"] == prev["hero_cards"]
            advancing = street_order.get(h["street"], 0) >= street_order.get(prev["street"], 0)
            same_scale = _same_currency_scale(prev.get("hero_stack"), h.get("hero_stack"))
            if same_hero and advancing and same_scale and h["street"] != prev["street"]:
                groups[-1].append(h)
            else:
                groups.append([h])

        inferred = 0
        for idx in range(len(groups) - 1):
            curr_group = groups[idx]
            next_first = groups[idx + 1][0]
            start_stack = curr_group[0].get("hero_stack")
            next_stack = next_first.get("hero_stack")
            if not _same_currency_scale(start_stack, next_stack):
                continue

            delta = round(float(next_stack) - float(start_stack), 4)
            # Só considera resultado real se não foi sobrescrito manualmente
            if delta > 0.0001:
                outcome = "WIN"
            elif delta < -0.0001:
                outcome = "LOSS"
            else:
                outcome = "EVEN"

            for h in curr_group:
                if h.get("source") == "manual":
                    continue
                self.db.set_hand_outcome(h["id"], outcome, delta_stack=delta, source="auto_stack")
                inferred += 1

        return inferred

    def _rebuild_policy(self) -> int:
        """Recalcula a tabela Q-score por estado abstrato + ação usando os resultados gravados."""
        hands = self.db.get_all_hands_chronological()
        stats: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: {"samples": 0, "wins": 0, "losses": 0, "delta_sum": 0.0, "norm_sum": 0.0}
        )

        for h in hands:
            outcome = h.get("outcome")
            if outcome not in ("WIN", "LOSS", "EVEN"):
                continue
            opps = max(1, int(h.get("num_opponents") or 1))
            fair = 100.0 / (opps + 1)
            sk = make_state_key(
                street=str(h["street"]),
                equity_pct=float(h["equity_pct"] or 0.0),
                fair_share_pct=fair,
                num_opponents=opps,
                pot_odds_pct=float(h["pot_odds_pct"] or 0.0),
                to_call=float(h["to_call"] or 0.0),
            )
            action = str(h["recommended_action"] or "CHECK").upper()
            st = stats[(sk, action)]
            st["samples"] += 1
            delta = float(h.get("delta_stack") or 0.0)
            st["delta_sum"] += delta

            pot = max(0.01, float(h.get("pot") or 0.01))
            if outcome == "WIN":
                st["wins"] += 1
                reward = min(3.0, max(0.3, delta / pot)) if delta > 0 else 1.0
            elif outcome == "LOSS":
                st["losses"] += 1
                reward = max(-3.0, min(-0.3, delta / pot)) if delta < 0 else -1.0
            else:
                reward = 0.0
            st["norm_sum"] += reward

        rows: list[tuple[str, str, int, int, float, float]] = []
        distinct_states: set[str] = set()
        for (sk, act), st in stats.items():
            samples = int(st["samples"])
            wins = int(st["wins"])
            avg_delta = st["delta_sum"] / samples
            # Suavização leve (prior=0, força=2) para evitar overfitting em 1 mão só
            q_score = st["norm_sum"] / (samples + 2.0)
            rows.append((sk, act, samples, wins, avg_delta, q_score))
            distinct_states.add(sk)

        self.db.save_learned_policy(rows)
        return len(distinct_states)

    def _build_card_templates(self, hands: list[dict[str, Any]]) -> int:
        """Extrai e consolida templates médios dos cantos das cartas do herói a partir dos prints reais."""
        buckets: dict[str, list[np.ndarray]] = defaultdict(list)

        for h in hands:
            img_path = h.get("image_path")
            if not img_path:
                continue
            p = Path(img_path)
            if not p.exists():
                continue
            # Ignora demos sintéticas para não poluir os templates do baralho real
            if "demo_screens" in str(p):
                continue
            raw_cards = (h.get("hero_cards") or "").split()
            if len(raw_cards) != 2:
                continue
            try:
                img = Image.open(p).convert("RGB")
                corners = extract_hero_card_corners(img)
            except Exception:
                continue
            if len(corners) != 2:
                continue
            for card_str, corner_pil in zip(raw_cards, corners):
                norm = normalize_card(card_str)
                if not norm:
                    continue
                bgr = cv2.cvtColor(np.asarray(corner_pil), cv2.COLOR_RGB2BGR)
                buckets[norm].append(bgr.astype(np.float32))

        saved = 0
        for card, arrs in buckets.items():
            # Usa mediana pixel-a-pixel quando há >=2 amostras (remove ruído de animação/mouse)
            if len(arrs) >= 2:
                stacked = np.stack(arrs[:12], axis=0)
                tpl = np.median(stacked, axis=0).astype(np.uint8)
            else:
                tpl = arrs[0].astype(np.uint8)
            out_path = self.templates_dir / f"{card}.png"
            # Pillow lida corretamente com caminhos Unicode no Windows (ex: "Área de Trabalho")
            Image.fromarray(cv2.cvtColor(tpl, cv2.COLOR_BGR2RGB)).save(out_path, format="PNG")
            self.db.upsert_card_template(card, len(arrs), str(out_path))
            saved += 1

        self._load_template_cache()
        return saved

    def train_from_captures(self) -> dict[str, Any]:
        """Executa o pipeline completo de treinamento a partir das capturas e histórico."""
        bogus_removed = self.db.purge_bogus_opponents()
        hands = self.db.get_all_hands_chronological()
        outcomes_inferred = self._infer_outcomes(hands)
        policy_states = self._rebuild_policy()
        templates_learned = self._build_card_templates(hands)
        return {
            "hands_processed": len(hands),
            "bogus_opponents_removed": bogus_removed,
            "outcomes_inferred": outcomes_inferred,
            "policy_states": policy_states,
            "templates_learned": templates_learned,
        }

    def incremental_update(self) -> dict[str, int]:
        """Atualização leve ao final de cada mão salva (sem reprocessar templates de disco)."""
        hands = self.db.get_all_hands_chronological()
        outcomes_inferred = self._infer_outcomes(hands[-10:])
        policy_states = self._rebuild_policy()
        return {"outcomes_inferred": outcomes_inferred, "policy_states": policy_states}

    def verify_hero_cards_with_templates(
        self,
        pil_img: Image.Image,
        hero_cards: list[str],
    ) -> tuple[list[str], list[str]]:
        """Verifica rapidamente (<15ms) as 2 cartas do herói usando os templates aprendidos."""
        if len(hero_cards) != 2 or len(self._template_cache) < 4:
            return hero_cards, []

        corners = extract_hero_card_corners(pil_img)
        if len(corners) != 2:
            return hero_cards, []

        corrected = list(hero_cards)
        notes: list[str] = []

        for idx, (card, corner_pil) in enumerate(zip(hero_cards, corners)):
            curr = cv2.cvtColor(np.asarray(corner_pil), cv2.COLOR_RGB2BGR)
            scores: list[tuple[float, str]] = []
            for tpl_card, tpl_img in self._template_cache.items():
                if tpl_img.shape != curr.shape:
                    continue
                res = cv2.matchTemplate(curr, tpl_img, cv2.TM_CCOEFF_NORMED)
                scores.append((float(res[0, 0]), tpl_card))
            if len(scores) < 2:
                continue
            scores.sort(key=lambda x: x[0], reverse=True)
            best_score, best_card = scores[0]
            second_score = scores[1][0]
            # Só corrige quando há confiança altíssima e margem clara, sem duplicar a outra carta do herói
            other = corrected[1 - idx]
            if (
                best_card != card
                and best_card != other
                and best_score >= 0.92
                and (best_score - second_score) >= 0.08
                and best_card[0] == card[0]
            ):
                corrected[idx] = best_card
                notes.append(f"Template corrigiu {card}->{best_card} ({best_score:.2f})")

        return corrected, notes
