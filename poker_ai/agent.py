"""Orquestrador principal do Agente de IA para Poker."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from poker_ai.capture import grab_screen, save_capture
from poker_ai.config import Settings, load_settings
from poker_ai.database import PokerDatabase
from poker_ai.poker_engine import (
    calculate_betting_metrics,
    calculate_probabilities,
    canonical_hand_key,
    evaluate_viability,
)
from poker_ai.strategist import PokerStrategist
from poker_ai.trainer import PokerTrainer, make_state_key
from poker_ai.vision import VisionExtractor


class PokerAgent:
    """Pipeline completo: Print -> Visão -> Template Check -> Monte Carlo -> SQLite/Trainer -> GPT."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        if not self.settings.api_key:
            raise ValueError("Chave 'bedrock_key' não encontrada no .env")

        self.db = PokerDatabase(self.settings.db_path)
        self.trainer = PokerTrainer(self.db)
        self.vision = VisionExtractor(
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            model=self.settings.vision_model,
        )
        self.strategist = PokerStrategist(
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            model=self.settings.strategy_model,
        )

    def analyze_image(
        self,
        image_or_path: Image.Image | Path | str,
        *,
        image_label_path: str | None = None,
        vision_model: str | None = None,
        strategy_model: str | None = None,
        simulations: int | None = None,
        save_to_db: bool = True,
        on_partial: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Analisa uma imagem PIL ou caminho de arquivo e retorna diagnóstico completo."""
        t_start = time.perf_counter()
        if isinstance(image_or_path, (str, Path)):
            path_obj = Path(image_or_path)
            img = Image.open(path_obj).convert("RGB")
            stored_path = image_label_path or str(path_obj)
        else:
            img = image_or_path.convert("RGB")
            stored_path = image_label_path

        table_state = self.vision.extract_table_state(img, model_override=vision_model)
        hero_cards = table_state["hero_cards"]
        board_cards = table_state["board_cards"]

        if len(hero_cards) == 2:
            fixed_hero, tpl_notes = self.trainer.verify_hero_cards_with_templates(img, hero_cards)
            if tpl_notes:
                hero_cards = fixed_hero
                table_state["hero_cards"] = hero_cards
                table_state["notes"] = (table_state.get("notes", "") + " | " + "; ".join(tpl_notes)).strip(" |")

        if len(hero_cards) != 2:
            return {
                "ok": False,
                "error": (
                    f"Não foi possível identificar as 2 cartas do herói no print "
                    f"(detectado: {hero_cards}). Ajuste a região ou o contraste da mesa."
                ),
                "image_path": stored_path,
                "table_state": table_state,
            }

        sim_res = calculate_probabilities(
            hero_cards=hero_cards,
            board_cards=board_cards,
            num_opponents=table_state["players_active"],
            simulations=simulations or self.settings.default_simulations,
        )
        sim_dict = asdict(sim_res)

        metrics = calculate_betting_metrics(
            equity_pct=sim_res.equity_pct,
            pot=table_state["pot"],
            to_call=table_state["to_call"],
            hero_stack=table_state.get("hero_stack"),
            street=sim_res.street,
            outs=sim_res.outs,
        )

        hand_key = canonical_hand_key(hero_cards)
        preflop_info = self.db.get_preflop_info(hand_key)
        viability = evaluate_viability(sim_res, metrics, preflop_info=preflop_info)

        state_key = make_state_key(
            street=sim_res.street,
            equity_pct=sim_res.equity_pct,
            fair_share_pct=sim_res.fair_share_pct,
            num_opponents=sim_res.num_opponents,
            pot_odds_pct=metrics["pot_odds_pct"],
            to_call=metrics["to_call"],
        )
        learned_policy = self.db.get_policy_recommendation(state_key)
        similar_experiences = self.db.get_similar_experiences(
            street=sim_res.street,
            equity_pct=sim_res.equity_pct,
            num_opponents=sim_res.num_opponents,
            limit=3,
        )

        opp_names = [b["player"] for b in table_state.get("opponent_bets", []) if b.get("player")]
        opp_profiles = self.db.get_opponent_summaries(opp_names) if opp_names else []

        if on_partial is not None:
            on_partial(
                {
                    "ok": True,
                    "partial": True,
                    "hand_key": hand_key,
                    "image_path": stored_path,
                    "table_state": table_state,
                    "simulation": sim_dict,
                    "metrics": metrics,
                    "viability": viability,
                    "preflop_info": preflop_info,
                    "opponent_profiles": opp_profiles,
                    "partial_seconds": round(time.perf_counter() - t_start, 2),
                }
            )

        recommendation = self.strategist.recommend_play(
            table_state=table_state,
            sim_data=sim_dict,
            metrics=metrics,
            preflop_info=preflop_info,
            opponent_profiles=opp_profiles,
            viability=viability,
            learned_policy=learned_policy,
            similar_experiences=similar_experiences,
            model_override=strategy_model,
        )

        hand_id = None
        if save_to_db:
            hand_id = self.db.save_hand_analysis(
                image_path=stored_path,
                street=sim_res.street,
                hero_cards=sim_res.hero_cards,
                board_cards=sim_res.board_cards,
                pot=metrics["pot"],
                to_call=metrics["to_call"],
                hero_stack=table_state.get("hero_stack"),
                num_opponents=sim_res.num_opponents,
                equity_pct=sim_res.equity_pct,
                pot_odds_pct=metrics["pot_odds_pct"],
                ev_call=metrics["ev_call"],
                future_probs=sim_res.future_hand_probs,
                recommended_action=recommendation["action"],
                suggested_sizing=recommendation["sizing"],
                reasoning=recommendation["reasoning"],
                raw_vision=table_state,
                opponent_bets=table_state.get("opponent_bets"),
            )
            if opp_names:
                opp_profiles = self.db.get_opponent_summaries(opp_names)
            self.trainer.incremental_update()

        return {
            "ok": True,
            "hand_id": hand_id,
            "hand_key": hand_key,
            "image_path": stored_path,
            "table_state": table_state,
            "simulation": sim_dict,
            "metrics": metrics,
            "viability": viability,
            "preflop_info": preflop_info,
            "opponent_profiles": opp_profiles,
            "recommendation": recommendation,
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        }

    def capture_and_analyze(
        self,
        region: tuple[int, int, int, int] | None = None,
        *,
        vision_model: str | None = None,
        strategy_model: str | None = None,
        simulations: int | None = None,
    ) -> dict[str, Any]:
        """Tira print da tela (ou região), salva em captures/ e executa análise completa."""
        img = grab_screen(region=region)
        saved_path = save_capture(img, self.settings.captures_dir, prefix="poker")
        return self.analyze_image(
            img,
            image_label_path=str(saved_path),
            vision_model=vision_model,
            strategy_model=strategy_model,
            simulations=simulations,
        )
