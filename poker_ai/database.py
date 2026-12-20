"""Persistência SQLite para ranges pré-flop (169 mãos), histórico de mãos e perfil de oponentes."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from poker_ai.poker_engine import RANKS, chen_score


def _tier_from_chen(score: float, hand_key: str) -> tuple[str, float, str]:
    """Classifica uma mão canônica em Tier S/A/B/C/D, equity estimada HU e guia posicional."""
    # Pares altos e conectores premium recebem ajuste fino
    if score >= 14 or hand_key in ("AA", "KK", "QQ", "AKs", "AKo"):
        tier = "S"
        base_eq = min(85.0, 58.0 + score * 1.35)
        rec = "Raise / 3-Bet de qualquer posição (UTG ao BTN)"
    elif score >= 10:
        tier = "A"
        base_eq = min(72.0, 50.0 + score * 1.35)
        rec = "Open Raise de todas as posições; Call ou 3-Bet vs early position"
    elif score >= 8:
        tier = "B"
        base_eq = min(64.0, 44.0 + score * 1.4)
        rec = "Open Raise de MP/CO/BTN; Call seletivo em posição"
    elif score >= 6:
        tier = "C"
        base_eq = min(56.0, 39.0 + score * 1.5)
        rec = "Jogar preferencialmente de CO/BTN/SB ou defender BB barato"
    else:
        tier = "D"
        base_eq = max(31.0, min(49.0, 32.0 + score * 1.6))
        rec = "Fold na maioria dos cenários; apenas steal no BTN/SB ou check no BB"
    return tier, round(base_eq, 1), rec


def _generate_169_hands() -> list[tuple[str, float, str, float, str]]:
    """Gera todas as 169 combinações canônicas do Texas Hold'em com score de Chen."""
    rows: list[tuple[str, float, str, float, str]] = []
    # RANKS está em ordem crescente '2'..'A'
    for i in range(len(RANKS) - 1, -1, -1):
        for j in range(i, -1, -1):
            r_high, r_low = RANKS[i], RANKS[j]
            if i == j:
                key = f"{r_high}{r_low}"
                sample = [f"{r_high}s", f"{r_low}h"]
                score = chen_score(sample)
                tier, eq, rec = _tier_from_chen(score, key)
                rows.append((key, score, tier, eq, rec))
            else:
                for suffix, suits in (("s", ("s", "s")), ("o", ("s", "h"))):
                    key = f"{r_high}{r_low}{suffix}"
                    sample = [f"{r_high}{suits[0]}", f"{r_low}{suits[1]}"]
                    score = chen_score(sample)
                    tier, eq, rec = _tier_from_chen(score, key)
                    rows.append((key, score, tier, eq, rec))
    return rows


class PokerDatabase:
    """Camada SQLite thread-safe para consultas rápidas do agente de poker."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS preflop_ranges (
                    hand_key TEXT PRIMARY KEY,
                    chen_score REAL NOT NULL,
                    tier TEXT NOT NULL,
                    approx_hu_equity REAL NOT NULL,
                    position_guide TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    image_path TEXT,
                    street TEXT NOT NULL,
                    hero_cards TEXT NOT NULL,
                    board_cards TEXT NOT NULL,
                    pot REAL NOT NULL,
                    to_call REAL NOT NULL,
                    hero_stack REAL,
                    num_opponents INTEGER NOT NULL,
                    equity_pct REAL NOT NULL,
                    pot_odds_pct REAL NOT NULL,
                    ev_call REAL NOT NULL,
                    future_probs_json TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    suggested_sizing TEXT,
                    reasoning TEXT NOT NULL,
                    raw_vision_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS opponent_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hand_id INTEGER NOT NULL,
                    player_name TEXT NOT NULL,
                    street TEXT NOT NULL,
                    action TEXT NOT NULL,
                    amount REAL NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (hand_id) REFERENCES hands(id)
                );

                CREATE TABLE IF NOT EXISTS opponent_profiles (
                    player_name TEXT PRIMARY KEY,
                    hands_seen INTEGER NOT NULL DEFAULT 0,
                    vpip_actions INTEGER NOT NULL DEFAULT 0,
                    aggressive_actions INTEGER NOT NULL DEFAULT 0,
                    passive_actions INTEGER NOT NULL DEFAULT 0,
                    fold_actions INTEGER NOT NULL DEFAULT 0,
                    avg_bet REAL NOT NULL DEFAULT 0.0,
                    style_tag TEXT NOT NULL DEFAULT 'Desconhecido',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hand_outcomes (
                    hand_id INTEGER PRIMARY KEY,
                    outcome TEXT NOT NULL,
                    delta_stack REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL DEFAULT 'auto_stack',
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (hand_id) REFERENCES hands(id)
                );

                CREATE TABLE IF NOT EXISTS learned_policy (
                    state_key TEXT NOT NULL,
                    action TEXT NOT NULL,
                    samples INTEGER NOT NULL DEFAULT 0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    avg_delta REAL NOT NULL DEFAULT 0.0,
                    q_score REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (state_key, action)
                );

                CREATE TABLE IF NOT EXISTS card_templates (
                    card TEXT PRIMARY KEY,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    template_path TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM preflop_ranges").fetchone()[0]
            if count < 169:
                rows = _generate_169_hands()
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO preflop_ranges
                    (hand_key, chen_score, tier, approx_hu_equity, position_guide)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    def get_preflop_info(self, hand_key: str) -> dict[str, Any] | None:
        """Retorna estatísticas pré-flop da mão canônica (ex: 'AKs', 'QQ')."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM preflop_ranges WHERE hand_key = ?", (hand_key,)
            ).fetchone()
            return dict(row) if row else None

    def save_hand_analysis(
        self,
        *,
        image_path: str | None,
        street: str,
        hero_cards: list[str],
        board_cards: list[str],
        pot: float,
        to_call: float,
        hero_stack: float | None,
        num_opponents: int,
        equity_pct: float,
        pot_odds_pct: float,
        ev_call: float,
        future_probs: dict[str, float],
        recommended_action: str,
        suggested_sizing: str,
        reasoning: str,
        raw_vision: dict[str, Any],
        opponent_bets: list[dict[str, Any]] | None = None,
    ) -> int:
        """Grava a mão analisada e atualiza ações/perfis dos adversários."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hands (
                    created_at, image_path, street, hero_cards, board_cards,
                    pot, to_call, hero_stack, num_opponents,
                    equity_pct, pot_odds_pct, ev_call,
                    future_probs_json, recommended_action, suggested_sizing,
                    reasoning, raw_vision_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    image_path,
                    street,
                    " ".join(hero_cards),
                    " ".join(board_cards),
                    float(pot),
                    float(to_call),
                    float(hero_stack) if hero_stack is not None else None,
                    int(num_opponents),
                    float(equity_pct),
                    float(pot_odds_pct),
                    float(ev_call),
                    json.dumps(future_probs, ensure_ascii=False),
                    recommended_action,
                    suggested_sizing,
                    reasoning,
                    json.dumps(raw_vision, ensure_ascii=False),
                ),
            )
            hand_id = int(cur.lastrowid)
            if opponent_bets:
                self._record_opponents_tx(conn, hand_id, street, opponent_bets, now)
            return hand_id

    def _record_opponents_tx(
        self,
        conn: sqlite3.Connection,
        hand_id: int,
        street: str,
        opponent_bets: list[dict[str, Any]],
        now: str,
    ) -> None:
        for item in opponent_bets:
            name = str(item.get("player") or "").strip()
            if not name:
                continue
            action = str(item.get("action") or "unknown").strip().lower()
            try:
                amount = float(item.get("amount") or 0.0)
            except (TypeError, ValueError):
                amount = 0.0

            conn.execute(
                """
                INSERT INTO opponent_actions (hand_id, player_name, street, action, amount, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (hand_id, name, street, action, amount, now),
            )

            prof = conn.execute(
                "SELECT * FROM opponent_profiles WHERE player_name = ?", (name,)
            ).fetchone()

            is_agg = 1 if action in ("bet", "raise", "all-in", "allin", "3bet") else 0
            is_pass = 1 if action in ("call", "check", "limp") else 0
            is_fold = 1 if action == "fold" else 0
            is_vpip = 1 if (is_agg or action in ("call", "limp")) else 0

            if prof is None:
                hands_seen = 1
                vpip_actions = is_vpip
                agg_actions = is_agg
                pass_actions = is_pass
                fold_actions = is_fold
                avg_bet = amount if amount > 0 else 0.0
            else:
                hands_seen = prof["hands_seen"] + 1
                vpip_actions = prof["vpip_actions"] + is_vpip
                agg_actions = prof["aggressive_actions"] + is_agg
                pass_actions = prof["passive_actions"] + is_pass
                fold_actions = prof["fold_actions"] + is_fold
                prev_total = prof["avg_bet"] * prof["hands_seen"]
                avg_bet = (prev_total + amount) / hands_seen

            vpip_rate = vpip_actions / hands_seen
            agg_ratio = agg_actions / max(1, agg_actions + pass_actions)
            if hands_seen < 2:
                style = "Amostra Pequena"
            elif vpip_rate >= 0.45 and agg_ratio >= 0.5:
                style = "Loose-Aggressive (LAG)"
            elif vpip_rate >= 0.45:
                style = "Loose-Passive (Calling Station)"
            elif agg_ratio >= 0.5:
                style = "Tight-Aggressive (TAG)"
            else:
                style = "Tight-Passive (Nit)"

            conn.execute(
                """
                INSERT OR REPLACE INTO opponent_profiles (
                    player_name, hands_seen, vpip_actions, aggressive_actions,
                    passive_actions, fold_actions, avg_bet, style_tag, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    hands_seen,
                    vpip_actions,
                    agg_actions,
                    pass_actions,
                    fold_actions,
                    round(avg_bet, 2),
                    style,
                    now,
                ),
            )

    def get_opponent_summaries(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        """Retorna perfis consolidados dos adversários."""
        with self._connect() as conn:
            if names:
                placeholders = ",".join("?" for _ in names)
                rows = conn.execute(
                    f"SELECT * FROM opponent_profiles WHERE player_name IN ({placeholders})",
                    names,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM opponent_profiles ORDER BY hands_seen DESC LIMIT 20"
                ).fetchall()
            results: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                seen = max(1, d["hands_seen"])
                d["vpip_pct"] = round((d["vpip_actions"] / seen) * 100.0, 1)
                d["aggression_pct"] = round(
                    (d["aggressive_actions"] / max(1, d["aggressive_actions"] + d["passive_actions"])) * 100.0,
                    1,
                )
                results.append(d)
            return results

    def get_recent_hands(self, limit: int = 20) -> list[dict[str, Any]]:
        """Lista as análises mais recentes registradas no banco."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.id, h.created_at, h.street, h.hero_cards, h.board_cards,
                       h.pot, h.to_call, h.hero_stack, h.num_opponents,
                       h.equity_pct, h.pot_odds_pct, h.ev_call,
                       h.recommended_action, h.suggested_sizing, h.reasoning,
                       o.outcome, o.delta_stack
                FROM hands h
                LEFT JOIN hand_outcomes o ON o.hand_id = h.id
                ORDER BY h.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def purge_bogus_opponents(self) -> int:
        """Remove botões/status da UI (Passo, Pago, Desisto, Apostar...) salvos como oponentes."""
        bogus = (
            "passo", "pago", "desisto", "apostar", "aposto", "aumento",
            "ausente", "check", "call", "fold", "raise", "bet",
            "all-in", "allin", "lugar vazio", "villain", "hero",
        )
        placeholders = ",".join("?" for _ in bogus)
        with self._connect() as conn:
            cur1 = conn.execute(
                f"DELETE FROM opponent_profiles WHERE lower(player_name) IN ({placeholders})",
                bogus,
            )
            conn.execute(
                f"DELETE FROM opponent_actions WHERE lower(player_name) IN ({placeholders})",
                bogus,
            )
            return int(cur1.rowcount or 0)

    def get_all_hands_chronological(self) -> list[dict[str, Any]]:
        """Retorna todas as mãos em ordem cronológica para aprendizado."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.id, h.created_at, h.image_path, h.street, h.hero_cards,
                       h.board_cards, h.pot, h.to_call, h.hero_stack, h.num_opponents,
                       h.equity_pct, h.pot_odds_pct, h.ev_call,
                       h.recommended_action, h.suggested_sizing, h.raw_vision_json,
                       o.outcome, o.delta_stack, o.source
                FROM hands h
                LEFT JOIN hand_outcomes o ON o.hand_id = h.id
                ORDER BY h.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def set_hand_outcome(
        self,
        hand_id: int,
        outcome: str,
        delta_stack: float = 0.0,
        source: str = "manual",
    ) -> None:
        """Registra o desfecho de uma mão (auto_stack ou marcação manual do usuário)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hand_outcomes (hand_id, outcome, delta_stack, source, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(hand_id), outcome.upper(), round(float(delta_stack), 4), source, now),
            )

    def save_learned_policy(self, rows: list[tuple[str, str, int, int, float, float]]) -> None:
        """Atualiza a tabela de política aprendida (Q-score por estado + ação)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM learned_policy")
            conn.executemany(
                """
                INSERT OR REPLACE INTO learned_policy
                (state_key, action, samples, wins, avg_delta, q_score, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [(sk, act, smp, w, round(avg_d, 4), round(q, 4), now) for sk, act, smp, w, avg_d, q in rows],
            )

    def get_policy_recommendation(self, state_key: str) -> list[dict[str, Any]]:
        """Retorna histórico de desempenho das ações aprendidas para um estado."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT state_key, action, samples, wins, avg_delta, q_score
                FROM learned_policy
                WHERE state_key = ?
                ORDER BY q_score DESC, samples DESC
                """,
                (state_key,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_similar_experiences(
        self,
        street: str,
        equity_pct: float,
        num_opponents: int,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Busca mãos passadas com resultado conhecido parecidas com a situação atual."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT h.id, h.street, h.hero_cards, h.board_cards, h.num_opponents,
                       h.equity_pct, h.pot_odds_pct, h.recommended_action,
                       o.outcome, o.delta_stack
                FROM hands h
                JOIN hand_outcomes o ON o.hand_id = h.id
                WHERE h.street = ? AND o.outcome IN ('WIN', 'LOSS', 'EVEN')
                ORDER BY (abs(h.equity_pct - ?) + abs(h.num_opponents - ?) * 8.0) ASC, h.id DESC
                LIMIT ?
                """,
                (street, float(equity_pct), int(num_opponents), int(limit)),
            ).fetchall()
            return [dict(r) for r in rows]

    def upsert_card_template(self, card: str, sample_count: int, template_path: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO card_templates (card, sample_count, template_path, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (card, int(sample_count), str(template_path), now),
            )

    def get_card_templates(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM card_templates ORDER BY card ASC").fetchall()
            return [dict(r) for r in rows]

    def get_training_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            total_hands = conn.execute("SELECT COUNT(*) FROM hands").fetchone()[0]
            outcomes = conn.execute("SELECT COUNT(*) FROM hand_outcomes").fetchone()[0]
            wins = conn.execute("SELECT COUNT(*) FROM hand_outcomes WHERE outcome = 'WIN'").fetchone()[0]
            losses = conn.execute("SELECT COUNT(*) FROM hand_outcomes WHERE outcome = 'LOSS'").fetchone()[0]
            states = conn.execute("SELECT COUNT(DISTINCT state_key) FROM learned_policy").fetchone()[0]
            templates = conn.execute("SELECT COUNT(*) FROM card_templates").fetchone()[0]
            return {
                "total_hands": int(total_hands),
                "outcomes_count": int(outcomes),
                "wins": int(wins),
                "losses": int(losses),
                "policy_states": int(states),
                "templates_count": int(templates),
            }
