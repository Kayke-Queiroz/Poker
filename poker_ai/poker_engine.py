"""Motor matemático determinístico e Monte Carlo para Texas Hold'em."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

RANKS = "23456789TJQKA"
SUITS = "cdhs"
RANK_TO_VAL = {r: idx + 2 for idx, r in enumerate(RANKS)}
VAL_TO_RANK = {idx + 2: r for idx, r in enumerate(RANKS)}

HAND_CATEGORIES: tuple[str, ...] = (
    "High Card",
    "Pair",
    "Two Pair",
    "Three of a Kind",
    "Straight",
    "Flush",
    "Full House",
    "Four of a Kind",
    "Straight Flush",
    "Royal Flush",
)

SUIT_ALIASES = {
    "♠": "s",
    "♤": "s",
    "S": "s",
    "s": "s",
    "♥": "h",
    "♡": "h",
    "H": "h",
    "h": "h",
    "♦": "d",
    "♢": "d",
    "D": "d",
    "d": "d",
    "♣": "c",
    "♧": "c",
    "C": "c",
    "c": "c",
}

FULL_DECK: tuple[str, ...] = tuple(f"{r}{s}" for r in RANKS for s in SUITS)


def normalize_card(raw: str) -> str | None:
    """Normaliza representações como '10♠', 'Ah', 'k d', 'AS' para 'Th', 'Ah', 'Kd', 'As'."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace(" ", "").replace("-", "")
    if not cleaned:
        return None

    suit_char = cleaned[-1]
    suit = SUIT_ALIASES.get(suit_char)
    if suit is None:
        return None

    rank_part = cleaned[:-1].upper()
    if rank_part == "10":
        rank_part = "T"
    elif rank_part in ("1", "Á"):
        rank_part = "A"

    if len(rank_part) != 1 or rank_part not in RANK_TO_VAL:
        return None
    return f"{rank_part}{suit}"


def normalize_cards(cards: Iterable[str] | None, exclude: set[str] | None = None) -> list[str]:
    """Normaliza e remove duplicatas preservando a ordem."""
    if not cards:
        return []
    seen = set(exclude or ())
    out: list[str] = []
    for item in cards:
        norm = normalize_card(item)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def canonical_hand_key(hero_cards: list[str]) -> str:
    """Converte duas cartas ('As', 'Kh') em chave canônica ('AKo', 'AKs', 'AA')."""
    if len(hero_cards) != 2:
        raise ValueError(f"Esperado 2 cartas do herói, recebido: {hero_cards}")
    c1, c2 = hero_cards[0], hero_cards[1]
    r1, s1 = c1[0], c1[1]
    r2, s2 = c2[0], c2[1]
    v1, v2 = RANK_TO_VAL[r1], RANK_TO_VAL[r2]
    if v1 < v2:
        r1, r2 = r2, r1
    if r1 == r2:
        return f"{r1}{r2}"
    suited = "s" if s1 == s2 else "o"
    return f"{r1}{r2}{suited}"


def chen_score(hero_cards: list[str]) -> float:
    """Calcula a força pré-flop pela fórmula clássica de Bill Chen (escala ~ -1 a 20)."""
    if len(hero_cards) != 2:
        return 0.0
    c1, c2 = hero_cards[0], hero_cards[1]
    v1, v2 = RANK_TO_VAL[c1[0]], RANK_TO_VAL[c2[0]]
    suited = c1[1] == c2[1]
    high, low = max(v1, v2), min(v1, v2)

    base_map = {14: 10.0, 13: 8.0, 12: 7.0, 11: 6.0}
    score = base_map.get(high, high / 2.0)

    if high == low:
        score = max(5.0, score * 2.0)
        if high == 5:
            score += 1.0  # ajuste tradicional para 55
    else:
        if suited:
            score += 2.0
        gap = high - low - 1
        if gap == 1:
            score -= 1.0
        elif gap == 2:
            score -= 2.0
        elif gap == 3:
            score -= 4.0
        elif gap >= 4:
            score -= 5.0
        if gap in (0, 1) and high < 12:
            score += 1.0

    # Arredondamento padrão para cima (meios pontos)
    return float(int(score + 0.5) if score > 0 else round(score, 1))


def _straight_high(unique_vals_desc: list[int]) -> int:
    """Retorna a maior carta de um straight ou 0 se não houver sequência."""
    if len(unique_vals_desc) < 5:
        return 0
    val_set = set(unique_vals_desc)
    # Verifica sequências de A-high (14) até 6-high (6)
    for top in range(14, 5, -1):
        if all((top - offset) in val_set for offset in range(5)):
            return top
    # Wheel straight: A-2-3-4-5
    if {14, 2, 3, 4, 5}.issubset(val_set):
        return 5
    return 0


def evaluate_5cards(cards: Iterable[str]) -> tuple[int, tuple[int, ...]]:
    """Avalia exatamente 5 cartas retornando (categoria 0..9, tiebreakers)."""
    card_list = list(cards)
    if len(card_list) != 5:
        raise ValueError(f"evaluate_5cards requer 5 cartas, recebido {len(card_list)}")

    vals = sorted((RANK_TO_VAL[c[0]] for c in card_list), reverse=True)
    suits = [c[1] for c in card_list]
    is_flush = len(set(suits)) == 1

    unique_vals = sorted(set(vals), reverse=True)
    straight_top = _straight_high(unique_vals)

    if is_flush and straight_top:
        if straight_top == 14:
            return 9, (14,)
        return 8, (straight_top,)

    counts = Counter(vals)
    # Ordena por (frequência desc, valor desc)
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)
    freq_pattern = tuple(freq for _, freq in groups)
    ordered_vals = tuple(val for val, _ in groups)

    if freq_pattern == (4, 1):
        return 7, ordered_vals
    if freq_pattern == (3, 2):
        return 6, ordered_vals
    if is_flush:
        return 5, tuple(vals)
    if straight_top:
        return 4, (straight_top,)
    if freq_pattern == (3, 1, 1):
        return 3, ordered_vals
    if freq_pattern == (2, 2, 1):
        return 2, ordered_vals
    if freq_pattern == (2, 1, 1, 1):
        return 1, ordered_vals
    return 0, tuple(vals)


def evaluate_hand(cards: Iterable[str]) -> tuple[int, tuple[int, ...]]:
    """Avalia de 5 a 7 cartas encontrando a melhor combinação de 5 cartas."""
    card_list = list(cards)
    n = len(card_list)
    if n < 5:
        raise ValueError(f"evaluate_hand requer pelo menos 5 cartas, recebido {n}")
    if n == 5:
        return evaluate_5cards(card_list)

    # Caminho rápido para 6 ou 7 cartas usando avaliação direta de grupos + flush/straight
    vals = [RANK_TO_VAL[c[0]] for c in card_list]
    suits = [c[1] for c in card_list]

    suit_groups: dict[str, list[int]] = {}
    for v, s in zip(vals, suits):
        suit_groups.setdefault(s, []).append(v)

    best_flush_vals: list[int] | None = None
    for s_vals in suit_groups.values():
        if len(s_vals) >= 5:
            s_sorted = sorted(s_vals, reverse=True)
            sf_top = _straight_high(sorted(set(s_sorted), reverse=True))
            if sf_top:
                return (9, (14,)) if sf_top == 14 else (8, (sf_top,))
            best_flush_vals = s_sorted[:5]

    counts = Counter(vals)
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)

    # Quadra
    if groups[0][1] == 4:
        quad_val = groups[0][0]
        kicker = max(v for v in vals if v != quad_val)
        return 7, (quad_val, kicker)

    # Full House (pode haver duas trincas em 7 cartas)
    trips = [v for v, c in groups if c == 3]
    pairs = [v for v, c in groups if c == 2]
    if trips:
        top_trip = trips[0]
        pair_candidates = [v for v in trips[1:]] + pairs
        if pair_candidates:
            return 6, (top_trip, max(pair_candidates))

    # Flush
    if best_flush_vals is not None:
        return 5, tuple(best_flush_vals)

    # Straight
    unique_desc = sorted(counts.keys(), reverse=True)
    st_top = _straight_high(unique_desc)
    if st_top:
        return 4, (st_top,)

    # Trinca
    if trips:
        top_trip = trips[0]
        kickers = [v for v in sorted(vals, reverse=True) if v != top_trip][:2]
        return 3, (top_trip, *kickers)

    # Dois Pares
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        kicker = max(v for v in vals if v not in (p1, p2))
        return 2, (p1, p2, kicker)

    # Um Par
    if len(pairs) == 1:
        p1 = pairs[0]
        kickers = [v for v in sorted(vals, reverse=True) if v != p1][:3]
        return 1, (p1, *kickers)

    # High Card
    return 0, tuple(sorted(vals, reverse=True)[:5])


def describe_current_hand(hero_cards: list[str], board_cards: list[str]) -> str:
    """Retorna o nome legível da mão atual (inclusive pré-flop)."""
    combined = hero_cards + board_cards
    if len(combined) < 5:
        if len(hero_cards) == 2:
            if hero_cards[0][0] == hero_cards[1][0]:
                return f"Pocket Pair ({hero_cards[0][0]}{hero_cards[1][0]})"
            key = canonical_hand_key(hero_cards)
            return f"High Card ({key})"
        return "Desconhecida"
    cat, _ = evaluate_hand(combined)
    return HAND_CATEGORIES[cat]


def detect_draws_and_outs(hero_cards: list[str], board_cards: list[str]) -> dict:
    """Calcula outs exatos para melhorar a categoria na próxima carta (flop/turn)."""
    if len(hero_cards) != 2 or len(board_cards) not in (3, 4):
        return {"outs": 0, "improving_cards": [], "draws": []}

    known = set(hero_cards + board_cards)
    remaining = [c for c in FULL_DECK if c not in known]
    current_cat, _ = evaluate_hand(hero_cards + board_cards)
    # Se já existe board com 5 cartas após próxima carta (turn->river), compara também contra board puro
    improving_cards: list[str] = []
    for next_card in remaining:
        new_board = board_cards + [next_card]
        new_cat, _ = evaluate_hand(hero_cards + new_board)
        if new_cat <= current_cat:
            continue
        # Ignora cartas que apenas pareiam/melhoram o bordo sozinho sem envolver melhora real do herói
        if len(new_board) >= 5:
            board_only_cat, _ = evaluate_hand(new_board)
            if new_cat <= board_only_cat:
                continue
        else:
            board_ranks = {c[0] for c in board_cards}
            hero_ranks = {c[0] for c in hero_cards}
            # No flop (3->4), se a nova carta só dobra/trinca o board e não bate com o herói nem completa flush/straight
            if next_card[0] in board_ranks and next_card[0] not in hero_ranks and new_cat < 4:
                continue
        improving_cards.append(next_card)

    # Identificação descritiva de draws clássicos
    draws: list[str] = []
    all_cards = hero_cards + board_cards
    suit_counts = Counter(c[1] for c in all_cards)
    for suit, cnt in suit_counts.items():
        if cnt == 4 and any(c[1] == suit for c in hero_cards):
            draws.append("Flush Draw (9 outs aprox.)")
            break

    # Verifica straight draw (OESD / Gutshot) olhando quantos ranks únicos completam straight
    vals_set = {RANK_TO_VAL[c[0]] for c in all_cards}
    straight_completers = 0
    for r_val in range(2, 15):
        if r_val not in vals_set and _straight_high(sorted(vals_set | {r_val}, reverse=True)) > 0:
            if current_cat < 4:
                straight_completers += 1
    if straight_completers >= 2:
        draws.append("Open-Ended Straight Draw (~8 outs)")
    elif straight_completers == 1:
        draws.append("Gutshot Straight Draw (~4 outs)")

    # Overcards ao bordo no flop/turn
    if board_cards:
        max_board = max(RANK_TO_VAL[c[0]] for c in board_cards)
        overcards = [c for c in hero_cards if RANK_TO_VAL[c[0]] > max_board]
        if len(overcards) == 2 and current_cat == 0:
            draws.append("Duas Overcards")
        elif len(overcards) == 1 and current_cat == 0:
            draws.append("Uma Overcard")

    return {
        "outs": len(improving_cards),
        "improving_cards": improving_cards[:12],
        "draws": draws,
    }


@dataclass
class SimulationResult:
    hero_cards: list[str]
    board_cards: list[str]
    street: str
    num_opponents: int
    simulations: int
    win_pct: float
    tie_pct: float
    equity_pct: float
    hu_equity_pct: float
    fair_share_pct: float
    edge_ratio: float
    current_hand: str
    future_hand_probs: dict[str, float]
    outs: int
    draws: list[str]


def infer_street(board_cards: list[str]) -> str:
    """Infere a street pelo número de cartas comunitárias visíveis."""
    n = len(board_cards)
    if n == 0:
        return "preflop"
    if n == 3:
        return "flop"
    if n == 4:
        return "turn"
    if n >= 5:
        return "river"
    return f"partial_{n}"


def calculate_probabilities(
    hero_cards: Iterable[str],
    board_cards: Iterable[str] | None = None,
    num_opponents: int = 1,
    simulations: int = 2500,
    seed: int | None = None,
) -> SimulationResult:
    """Executa Monte Carlo para estimar equity e distribuição de mãos futuras até o river."""
    hero = normalize_cards(hero_cards)
    board = normalize_cards(board_cards, exclude=set(hero))

    if len(hero) != 2:
        raise ValueError(f"É necessário informar 2 cartas válidas para o herói. Recebido: {hero}")

    opponents = max(1, min(int(num_opponents), 8))
    sims = max(200, int(simulations))
    rng = random.Random(seed)

    known = set(hero) | set(board)
    deck = [c for c in FULL_DECK if c not in known]
    board_needed = max(0, 5 - len(board))
    cards_to_draw = board_needed + (opponents * 2)

    wins = 0
    ties = 0
    hu_wins = 0
    hu_ties = 0
    cat_counts = [0] * len(HAND_CATEGORIES)

    for _ in range(sims):
        drawn = rng.sample(deck, cards_to_draw)
        full_board = board + drawn[:board_needed]
        hero_score = evaluate_hand(hero + full_board)
        cat_counts[hero_score[0]] += 1

        opp_offset = board_needed
        best_opp: tuple[int, tuple[int, ...]] | None = None
        for idx in range(opponents):
            o_cards = drawn[opp_offset + idx * 2 : opp_offset + (idx + 1) * 2]
            o_score = evaluate_hand(o_cards + full_board)
            if idx == 0:
                if hero_score > o_score:
                    hu_wins += 1
                elif hero_score == o_score:
                    hu_ties += 1
            if best_opp is None or o_score > best_opp:
                best_opp = o_score

        if best_opp is not None:
            if hero_score > best_opp:
                wins += 1
            elif hero_score == best_opp:
                ties += 1

    win_pct = round((wins / sims) * 100.0, 2)
    tie_pct = round((ties / sims) * 100.0, 2)
    equity_pct = round(((wins + ties * 0.5) / sims) * 100.0, 2)
    hu_equity_pct = round(((hu_wins + hu_ties * 0.5) / sims) * 100.0, 2)
    fair_share_pct = round(100.0 / (opponents + 1), 2)
    edge_ratio = round(equity_pct / fair_share_pct, 2) if fair_share_pct > 0 else 0.0

    future_probs = {
        name: round((cat_counts[idx] / sims) * 100.0, 2)
        for idx, name in enumerate(HAND_CATEGORIES)
    }

    draw_info = detect_draws_and_outs(hero, board)

    return SimulationResult(
        hero_cards=hero,
        board_cards=board,
        street=infer_street(board),
        num_opponents=opponents,
        simulations=sims,
        win_pct=win_pct,
        tie_pct=tie_pct,
        equity_pct=equity_pct,
        hu_equity_pct=hu_equity_pct,
        fair_share_pct=fair_share_pct,
        edge_ratio=edge_ratio,
        current_hand=describe_current_hand(hero, board),
        future_hand_probs=future_probs,
        outs=draw_info["outs"],
        draws=draw_info["draws"],
    )


def calculate_betting_metrics(
    equity_pct: float,
    pot: float,
    to_call: float,
    hero_stack: float | None = None,
    *,
    street: str = "",
    outs: int = 0,
) -> dict:
    """Calcula Pot Odds, EV do call, MDF, Implied Odds conservador e Stack-to-Pot Ratio (SPR)."""
    pot_val = max(0.0, float(pot or 0.0))
    call_val = max(0.0, float(to_call or 0.0))
    eq = max(0.0, min(100.0, float(equity_pct))) / 100.0

    spr = None
    if hero_stack is not None and pot_val > 0:
        spr = round(max(0.0, float(hero_stack)) / pot_val, 2)

    if call_val <= 0.0:
        pot_odds_pct = 0.0
        mdf_pct = 100.0
        ev_call = pot_val * eq
        profitable = True
    else:
        total_pot_after_call = pot_val + call_val
        pot_odds_pct = round((call_val / total_pot_after_call) * 100.0, 2) if total_pot_after_call > 0 else 0.0
        mdf_pct = round((pot_val / total_pot_after_call) * 100.0, 2) if total_pot_after_call > 0 else 0.0
        ev_call = round(eq * pot_val - (1.0 - eq) * call_val, 2)
        profitable = (eq * 100.0) >= pot_odds_pct

    # Bônus conservador de Implied Odds para draws fortes no flop/turn com stack profundo
    implied_bonus = 0.0
    if street in ("flop", "turn") and outs >= 8 and (spr is None or spr >= 3.0):
        implied_bonus = round(min(7.5, outs * 0.55), 2)

    return {
        "pot": round(pot_val, 2),
        "to_call": round(call_val, 2),
        "pot_odds_pct": pot_odds_pct,
        "mdf_pct": mdf_pct,
        "implied_odds_bonus_pct": implied_bonus,
        "ev_call": round(ev_call, 2),
        "spr": spr,
        "is_profitable_call": profitable,
    }


def evaluate_viability(
    sim_res: SimulationResult | dict,
    metrics: dict,
    preflop_info: dict | None = None,
) -> dict:
    """Define a régua matemática multiway: acima de quantos % vale pagar, apostar ou aumentar."""
    if isinstance(sim_res, dict):
        street = sim_res["street"]
        eq = float(sim_res["equity_pct"])
        hu_eq = float(sim_res.get("hu_equity_pct", eq))
        fair = float(sim_res.get("fair_share_pct", round(100.0 / (sim_res["num_opponents"] + 1), 2)))
        opps = int(sim_res["num_opponents"])
        outs = int(sim_res.get("outs", 0))
    else:
        street = sim_res.street
        eq = float(sim_res.equity_pct)
        hu_eq = float(sim_res.hu_equity_pct)
        fair = float(sim_res.fair_share_pct)
        opps = int(sim_res.num_opponents)
        outs = int(sim_res.outs)

    pot = float(metrics.get("pot") or 0.0)
    to_call = float(metrics.get("to_call") or 0.0)
    pot_odds = float(metrics.get("pot_odds_pct") or 0.0)
    implied_bonus = float(metrics.get("implied_odds_bonus_pct") or 0.0)
    effective_eq = round(min(99.0, eq + implied_bonus), 2)
    edge_ratio = round(eq / fair, 2) if fair > 0 else 0.0
    tier = (preflop_info or {}).get("tier")

    if to_call > 0:
        min_viable_pct = round(pot_odds, 2)
        value_bet_pct = round(max(pot_odds + 14.0, fair * 1.38), 2)
        # Exceção teórica pré-flop: mãos premium isolam para 1-2 oponentes (onde HU equity é 65-85%)
        if street == "preflop" and (tier == "S" or (tier == "A" and pot > 0 and to_call <= pot * 1.5)):
            verdict = "FORTE"
            recommended_intent = "RAISE"
            is_viable = True
            rule_summary = (
                f"Mão premium pré-flop (Tier {tier}): mesmo em mesa com {opps + 1} jogadores "
                f"(média {fair:.0f}%), tem {hu_eq:.0f}% no 1v1 — ideal AUMENTAR para isolar."
            )
        elif effective_eq >= value_bet_pct:
            verdict = "FORTE"
            recommended_intent = "RAISE"
            is_viable = True
            rule_summary = (
                f"Acima da faixa de valor ({value_bet_pct:.1f}%): equity efetiva {effective_eq:.1f}% "
                f"(média justa {fair:.1f}%) — viável AUMENTAR."
            )
        elif effective_eq >= min_viable_pct:
            verdict = "VIÁVEL"
            recommended_intent = "CALL"
            is_viable = True
            bonus_txt = f" (+{implied_bonus:.1f}% implied)" if implied_bonus > 0 else ""
            rule_summary = (
                f"Acima do mínimo viável ({min_viable_pct:.1f}%): {eq:.1f}%{bonus_txt} = {effective_eq:.1f}% "
                f"— viável PAGAR."
            )
        else:
            verdict = "FRACA"
            recommended_intent = "FOLD"
            is_viable = False
            rule_summary = (
                f"Abaixo do mínimo viável ({min_viable_pct:.1f}%): {effective_eq:.1f}% não paga o custo "
                f"— melhor FUJA."
            )
    else:
        min_viable_pct = round(56.0 if opps == 1 else max(fair * 1.35, 22.0), 2)
        value_bet_pct = min_viable_pct
        if eq >= value_bet_pct:
            verdict = "FORTE"
            recommended_intent = "RAISE"
            is_viable = True
            rule_summary = (
                f"Valor acima de {value_bet_pct:.1f}% (média mesa {fair:.1f}%): "
                f"com {eq:.1f}%, vale APOSTAR para extrair valor."
            )
        elif street in ("flop", "turn") and outs >= 9:
            verdict = "SEMI-BLEFE"
            recommended_intent = "CHECK"
            is_viable = True
            rule_summary = (
                f"Grátis para ver próxima carta com {outs} outs reais — PASSE ou considere semi-blefe."
            )
        else:
            verdict = "GRÁTIS"
            recommended_intent = "CHECK"
            is_viable = True
            rule_summary = (
                f"Sem custo para continuar: abaixo da faixa de aposta ({value_bet_pct:.1f}%) — apenas PASSE."
            )

    return {
        "verdict": verdict,
        "recommended_intent": recommended_intent,
        "is_viable": is_viable,
        "min_viable_pct": min_viable_pct,
        "value_bet_pct": value_bet_pct,
        "effective_equity_pct": effective_eq,
        "margin_pct": round(effective_eq - min_viable_pct, 2),
        "fair_share_pct": fair,
        "hu_equity_pct": hu_eq,
        "edge_ratio": edge_ratio,
        "rule_summary": rule_summary,
    }
