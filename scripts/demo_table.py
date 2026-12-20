"""Gerador de prints sintéticos de mesas fictícias de poker para testes locais."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from poker_ai.config import load_settings

SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
SUIT_COLOR = {
    "s": (24, 28, 36),
    "c": (24, 28, 36),
    "h": (205, 36, 48),
    "d": (205, 36, 48),
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _draw_card(draw: ImageDraw.ImageDraw, x: int, y: int, card: str, w: int = 84, h: int = 118) -> None:
    rank = "10" if card[0] == "T" else card[0]
    suit = card[1]
    sym = SUIT_SYMBOL[suit]
    color = SUIT_COLOR[suit]

    # Sombra + carta branca arredondada
    draw.rounded_rectangle((x + 4, y + 5, x + w + 4, y + h + 5), radius=10, fill=(12, 22, 18))
    draw.rounded_rectangle((x, y, x + w, y + h), radius=10, fill=(248, 250, 252), outline=(190, 200, 210), width=2)

    f_rank = _load_font(26, bold=True)
    f_suit = _load_font(38, bold=True)
    f_small = _load_font(18, bold=True)

    draw.text((x + 9, y + 6), rank, fill=color, font=f_rank)
    draw.text((x + 11, y + 32), sym, fill=color, font=f_small)
    draw.text((x + w // 2 - 14, y + h // 2 - 14), sym, fill=color, font=f_suit)


def _draw_card_back(draw: ImageDraw.ImageDraw, x: int, y: int, w: int = 60, h: int = 84) -> None:
    draw.rounded_rectangle((x, y, x + w, y + h), radius=8, fill=(32, 68, 128), outline=(220, 230, 245), width=2)
    draw.rounded_rectangle((x + 6, y + 6, x + w - 6, y + h - 6), radius=5, outline=(120, 165, 235), width=1)


def render_poker_table(
    out_path: Path,
    *,
    title: str,
    hero_cards: list[str],
    board_cards: list[str],
    pot: float,
    to_call: float,
    hero_stack: float,
    hero_position: str,
    opponents: list[dict],
) -> Path:
    """Desenha uma mesa de poker 1280x720 com alto contraste para leitura pelo modelo de visão."""
    w, h = 1280, 720
    img = Image.new("RGB", (w, h), (16, 20, 28))
    draw = ImageDraw.Draw(img)

    # Feltro oval da mesa
    draw.ellipse((110, 90, 1170, 620), fill=(18, 92, 58), outline=(92, 62, 34), width=18)
    draw.ellipse((140, 118, 1140, 592), outline=(34, 124, 80), width=3)

    f_title = _load_font(20, bold=True)
    f_med = _load_font(22, bold=True)
    f_small = _load_font(18, bold=False)

    draw.text((28, 20), title, fill=(210, 222, 235), font=f_title)

    # Oponentes no topo e laterais
    opp_coords = [(210, 80), (540, 55), (870, 80)]
    for idx, opp in enumerate(opponents[:3]):
        ox, oy = opp_coords[idx]
        draw.rounded_rectangle((ox, oy, ox + 210, oy + 86), radius=12, fill=(26, 34, 46), outline=(74, 92, 118), width=2)
        _draw_card_back(draw, ox + 140, oy + 10, w=28, h=40)
        _draw_card_back(draw, ox + 172, oy + 10, w=28, h=40)
        draw.text((ox + 12, oy + 10), f"{opp['name']} ({opp['pos']})", fill=(235, 240, 248), font=f_small)
        draw.text((ox + 12, oy + 34), f"Stack: ${opp['stack']:.0f}", fill=(160, 185, 210), font=f_small)
        action_txt = f"{opp['action'].upper()} ${opp['bet']:.0f}" if opp.get("bet", 0) > 0 else opp["action"].upper()
        badge_col = (245, 180, 60) if opp.get("bet", 0) > 0 else (140, 165, 190)
        draw.text((ox + 12, oy + 58), action_txt, fill=badge_col, font=f_small)

    # Pote central
    draw.rounded_rectangle((515, 210, 765, 252), radius=12, fill=(14, 24, 20), outline=(235, 195, 75), width=2)
    draw.text((545, 219), f"POT: ${pot:.0f}", fill=(250, 215, 95), font=f_med)

    # Cartas comunitárias (mesa)
    if board_cards:
        start_x = 640 - (len(board_cards) * 96 - 12) // 2
        for idx, card in enumerate(board_cards):
            _draw_card(draw, start_x + idx * 96, 278, card)
    else:
        draw.rounded_rectangle((460, 295, 820, 365), radius=10, outline=(46, 138, 92), width=2)
        draw.text((525, 318), "PRE-FLOP (SEM MESA)", fill=(165, 225, 190), font=f_med)

    # Painel do Herói na parte inferior
    draw.rounded_rectangle((420, 520, 860, 675), radius=16, fill=(22, 30, 42), outline=(65, 165, 245), width=2)
    _draw_card(draw, 445, 536, hero_cards[0])
    _draw_card(draw, 540, 536, hero_cards[1])

    draw.text((645, 542), f"HERO ({hero_position})", fill=(105, 195, 255), font=f_med)
    draw.text((645, 578), f"Stack: ${hero_stack:.0f}", fill=(225, 235, 245), font=f_small)
    draw.text((645, 608), f"To Call: ${to_call:.0f}", fill=(255, 140, 120) if to_call > 0 else (140, 230, 170), font=f_med)
    draw.text((645, 640), "Sua vez de agir", fill=(180, 195, 215), font=f_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def generate_demo_scenarios(demo_dir: Path | None = None) -> list[Path]:
    """Gera dois cenários fictícios padrão: Pré-Flop (sem mesa) e Flop (com draw forte)."""
    target_dir = demo_dir or load_settings().demo_dir

    p1 = render_poker_table(
        target_dir / "scenario_preflop.png",
        title="Partida Ficticia #1 - Pre-Flop (Sem cartas na mesa)",
        hero_cards=["Ah", "Kh"],
        board_cards=[],
        pot=45.0,
        to_call=30.0,
        hero_stack=970.0,
        hero_position="BTN",
        opponents=[
            {"name": "Carlos_TAG", "pos": "CO", "stack": 880.0, "action": "raise", "bet": 30.0},
            {"name": "Marina_LP", "pos": "SB", "stack": 1120.0, "action": "fold", "bet": 0.0},
            {"name": "Pedro_LAG", "pos": "BB", "stack": 990.0, "action": "call", "bet": 10.0},
        ],
    )

    p2 = render_poker_table(
        target_dir / "scenario_flop.png",
        title="Partida Ficticia #2 - Flop com Royal/Flush Draw",
        hero_cards=["As", "Ks"],
        board_cards=["Qs", "Js", "4d"],
        pot=180.0,
        to_call=90.0,
        hero_stack=810.0,
        hero_position="CO",
        opponents=[
            {"name": "Carlos_TAG", "pos": "MP", "stack": 790.0, "action": "bet", "bet": 90.0},
            {"name": "Pedro_LAG", "pos": "BB", "stack": 920.0, "action": "fold", "bet": 0.0},
        ],
    )

    return [p1, p2]


if __name__ == "__main__":
    paths = generate_demo_scenarios()
    for p in paths:
        print(f"Cenário gerado: {p}")
