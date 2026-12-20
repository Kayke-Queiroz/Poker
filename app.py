"""Interface gráfica minimalista (Tkinter) para o Agente de IA de Poker."""

from __future__ import annotations

import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from poker_ai.agent import PokerAgent
from poker_ai.capture import exclude_window_from_capture, frames_are_similar, grab_screen, save_capture
from poker_ai.config import STRATEGY_MODELS, VISION_MODELS, load_settings
from scripts.demo_table import generate_demo_scenarios

BG_APP = "#0b1120"
BG_CARD = "#111827"
BG_SUBTLE = "#1e293b"
FG_TEXT = "#f8fafc"
FG_MUTED = "#94a3b8"
ACCENT = "#38bdf8"

ACTION_COLORS = {
    "RAISE": "#22c55e",
    "ALL-IN": "#16a34a",
    "CALL": "#eab308",
    "CHECK": "#38bdf8",
    "FOLD": "#ef4444",
}


def _format_action_pt(action: str, to_call: float = 0.0) -> str:
    """Converte ações técnicas do poker para comandos diretos em português."""
    act = str(action or "").strip().upper()
    if act == "FOLD":
        return "FUJA"
    if act == "CHECK":
        return "PASSE"
    if act == "CALL":
        return "PAGUE"
    if act == "RAISE":
        return "APOSTE" if to_call <= 0 else "AUMENTE"
    if act == "ALL-IN":
        return "TUDO (ALL-IN)"
    return act or "PASSE"

SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
SUIT_COLOR = {"s": "#0f172a", "c": "#0f172a", "h": "#dc2626", "d": "#dc2626"}

CATEGORY_PT = {
    "Royal Flush": "Royal Flush",
    "Straight Flush": "Straight Flush",
    "Four of a Kind": "Quadra",
    "Full House": "Full House",
    "Flush": "Flush",
    "Straight": "Sequência",
    "Three of a Kind": "Trinca",
    "Two Pair": "Dois Pares",
    "Pair": "Par",
    "High Card": "Carta Alta",
}


class RegionSelector:
    """Overlay translúcido para selecionar uma região (ROI) da tela com o mouse."""

    def __init__(self, master: tk.Tk, on_selected) -> None:
        self.on_selected = on_selected
        self.top = tk.Toplevel(master)
        self.top.attributes("-fullscreen", True)
        self.top.attributes("-alpha", 0.30)
        self.top.attributes("-topmost", True)
        self.top.configure(bg="#0f172a")
        self.top.config(cursor="cross")

        self.canvas = tk.Canvas(self.top, bg="#0f172a", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.create_text(
            master.winfo_screenwidth() // 2,
            40,
            text="Arraste sobre a mesa de poker (ESC para cancelar)",
            fill=FG_TEXT,
            font=("Segoe UI", 14, "bold"),
        )

        self.start_x = 0
        self.start_y = 0
        self.rect = None

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.top.bind("<Escape>", lambda _e: self.top.destroy())

    def _on_press(self, event) -> None:
        self.start_x, self.start_y = event.x_root, event.y_root
        self.rect = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline=ACCENT, width=3
        )

    def _on_drag(self, event) -> None:
        if self.rect is not None:
            self.canvas.coords(
                self.rect,
                self.start_x - self.top.winfo_rootx(),
                self.start_y - self.top.winfo_rooty(),
                event.x,
                event.y,
            )

    def _on_release(self, event) -> None:
        end_x, end_y = event.x_root, event.y_root
        self.top.destroy()
        if abs(end_x - self.start_x) > 30 and abs(end_y - self.start_y) > 30:
            self.on_selected(
                (
                    min(self.start_x, end_x),
                    min(self.start_y, end_y),
                    max(self.start_x, end_x),
                    max(self.start_y, end_y),
                )
            )


def _create_card_widget(parent: tk.Widget, card: str | None, large: bool = False) -> tk.Frame:
    """Renderiza uma carta visual compacta e limpa."""
    w = 56 if large else 46
    h = 74 if large else 62
    frame = tk.Frame(
        parent,
        width=w,
        height=h,
        bg="#f8fafc" if card else "#1e293b",
        highlightbackground="#cbd5e1" if card else "#334155",
        highlightthickness=1,
    )
    frame.pack_propagate(False)

    if not card:
        tk.Label(
            frame,
            text="?",
            bg="#1e293b",
            fg="#64748b",
            font=("Segoe UI", 14 if large else 11, "bold"),
        ).pack(expand=True)
        return frame

    rank = "10" if card[0] == "T" else card[0]
    suit = card[1]
    sym = SUIT_SYMBOL.get(suit, suit)
    col = SUIT_COLOR.get(suit, "#0f172a")

    tk.Label(
        frame,
        text=rank,
        bg="#f8fafc",
        fg=col,
        font=("Segoe UI", 13 if large else 11, "bold"),
        anchor="nw",
    ).pack(anchor="nw", padx=5, pady=(2, 0))

    tk.Label(
        frame,
        text=sym,
        bg="#f8fafc",
        fg=col,
        font=("Segoe UI", 18 if large else 14, "bold"),
    ).pack(expand=True)
    return frame


class PokerAgentApp:
    """Janela minimalista focada em Sua Mão, Jogada Recomendada e Probabilidades."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Poker AI")
        self.root.geometry("480x680")
        self.root.minsize(430, 600)
        self.root.configure(bg=BG_APP)

        self.settings = load_settings()
        self.agent = PokerAgent(self.settings)
        self.region: tuple[int, int, int, int] | None = None
        self.auto_job: str | None = None
        self.last_auto_frame = None
        self.busy = False
        self.details_open = False
        self.options_win: tk.Toplevel | None = None
        self.hist_tree: ttk.Treeview | None = None

        self.topmost_var = tk.BooleanVar(value=False)
        self.auto_var = tk.BooleanVar(value=False)
        self.interval_var = tk.IntVar(value=5)
        self.vision_var = tk.StringVar(value=self.settings.vision_model)
        self.strategy_var = tk.StringVar(value=self.settings.strategy_model)

        self._build_styles()
        self._build_ui()
        self.capture_excluded = exclude_window_from_capture(self.root)
        self._update_ready_status()
        self.root.bind("<F9>", lambda _e: self._on_capture_now())

    def _build_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG_APP)
        style.configure("Card.TFrame", background=BG_CARD)
        style.configure("TLabel", background=BG_APP, foreground=FG_TEXT, font=("Segoe UI", 10))
        style.configure("TCheckbutton", background=BG_APP, foreground=FG_MUTED, font=("Segoe UI", 9))
        style.map("TCheckbutton", background=[("active", BG_APP)], foreground=[("active", FG_TEXT)])
        style.configure("Treeview", background=BG_CARD, foreground=FG_TEXT, fieldbackground=BG_CARD, rowheight=24)
        style.configure("Treeview.Heading", background=BG_SUBTLE, foreground=FG_TEXT, font=("Segoe UI", 9, "bold"))

    def _build_ui(self) -> None:
        # Header compacto (1 linha)
        header = tk.Frame(self.root, bg=BG_APP, padx=14, pady=10)
        header.pack(fill=tk.X)

        tk.Label(
            header, text="Poker AI", bg=BG_APP, fg=FG_TEXT, font=("Segoe UI", 14, "bold")
        ).pack(side=tk.LEFT)

        tk.Button(
            header, text="⚙", bg=BG_SUBTLE, fg=FG_TEXT, relief=tk.FLAT,
            font=("Segoe UI", 11), padx=9, pady=3, cursor="hand2",
            command=self._open_options,
        ).pack(side=tk.RIGHT, padx=(6, 0))

        ttk.Checkbutton(
            header, text="Topo", variable=self.topmost_var, command=self._toggle_topmost
        ).pack(side=tk.RIGHT, padx=6)

        ttk.Checkbutton(
            header, text="Auto", variable=self.auto_var, command=self._toggle_auto
        ).pack(side=tk.RIGHT, padx=4)

        self.btn_capture = tk.Button(
            header, text="Capturar (F9)", bg="#2563eb", fg="white", relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"), padx=12, pady=5, cursor="hand2",
            command=self._on_capture_now,
        )
        self.btn_capture.pack(side=tk.RIGHT, padx=(0, 8))

        # Corpo principal (coluna única espaçada)
        body = tk.Frame(self.root, bg=BG_APP, padx=14)
        body.pack(fill=tk.BOTH, expand=True)

        # --- CARD 1: SUA MÃO & MESA ---
        cards_box = tk.Frame(body, bg=BG_CARD, padx=14, pady=12)
        cards_box.pack(fill=tk.X, pady=(0, 10))

        top_meta = tk.Frame(cards_box, bg=BG_CARD)
        top_meta.pack(fill=tk.X, pady=(0, 8))
        tk.Label(
            top_meta, text="SUA MÃO", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")
        ).pack(side=tk.LEFT)
        self.lbl_hand_tag = tk.Label(
            top_meta, text="Aguardando captura", bg=BG_CARD, fg=ACCENT, font=("Segoe UI", 9, "bold")
        )
        self.lbl_hand_tag.pack(side=tk.RIGHT)

        row_cards = tk.Frame(cards_box, bg=BG_CARD)
        row_cards.pack(fill=tk.X)

        self.hero_cards_frame = tk.Frame(row_cards, bg=BG_CARD)
        self.hero_cards_frame.pack(side=tk.LEFT)
        self._render_cards(self.hero_cards_frame, [], expected=2, large=True)

        tk.Frame(row_cards, width=1, bg=BG_SUBTLE).pack(side=tk.LEFT, fill=tk.Y, padx=14, pady=4)

        board_wrap = tk.Frame(row_cards, bg=BG_CARD)
        board_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.lbl_board_title = tk.Label(
            board_wrap, text="MESA", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold"), anchor="w"
        )
        self.lbl_board_title.pack(fill=tk.X, pady=(0, 4))
        self.board_cards_frame = tk.Frame(board_wrap, bg=BG_CARD)
        self.board_cards_frame.pack(anchor="w")
        self._render_board_empty()

        self.lbl_money = tk.Label(
            cards_box,
            text="Pote $0  ·  Pagar $0  ·  Pot Odds 0%",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.lbl_money.pack(fill=tk.X, pady=(10, 0))

        self.lbl_bets = tk.Label(
            cards_box,
            text="Apostas na mesa: —",
            bg=BG_CARD,
            fg="#cbd5e1",
            font=("Segoe UI", 8),
            anchor="w",
            wraplength=420,
            justify="left",
        )
        self.lbl_bets.pack(fill=tk.X, pady=(4, 0))

        # --- CARD 2: JOGADA RECOMENDADA ---
        rec_box = tk.Frame(body, bg=BG_CARD, padx=14, pady=12)
        rec_box.pack(fill=tk.X, pady=(0, 10))

        self.lbl_action = tk.Label(
            rec_box,
            text="AGUARDANDO ANÁLISE",
            bg=BG_SUBTLE,
            fg=FG_TEXT,
            font=("Segoe UI", 14, "bold"),
            pady=7,
        )
        self.lbl_action.pack(fill=tk.X)

        summary_row = tk.Frame(rec_box, bg=BG_CARD)
        summary_row.pack(fill=tk.X, pady=(8, 0))

        self.lbl_summary = tk.Label(
            summary_row,
            text="Clique em Capturar (F9) ou abra ⚙ para rodar a demo.",
            bg=BG_CARD,
            fg="#e2e8f0",
            font=("Segoe UI", 9),
            anchor="w",
            wraplength=360,
            justify="left",
        )
        self.lbl_summary.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.btn_details = tk.Button(
            summary_row,
            text="Detalhes ▾",
            bg=BG_CARD,
            fg=ACCENT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
            command=self._toggle_details,
        )
        self.btn_details.pack(side=tk.RIGHT, anchor="ne")

        self.txt_reasoning = tk.Text(
            rec_box,
            height=4,
            bg="#0f172a",
            fg="#cbd5e1",
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            wrap=tk.WORD,
            padx=8,
            pady=6,
        )
        # Inicia oculto para manter a UI limpa

        # --- CARD 3: PROBABILIDADES ---
        prob_box = tk.Frame(body, bg=BG_CARD, padx=14, pady=12)
        prob_box.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        eq_head = tk.Frame(prob_box, bg=BG_CARD)
        eq_head.pack(fill=tk.X)
        tk.Label(
            eq_head, text="PROBABILIDADE DE VITÓRIA (EQUITY)", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8, "bold")
        ).pack(side=tk.LEFT)
        self.lbl_sub_eq = tk.Label(
            eq_head, text="Win 0% · Outs 0", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 8)
        )
        self.lbl_sub_eq.pack(side=tk.RIGHT)

        eq_val_row = tk.Frame(prob_box, bg=BG_CARD)
        eq_val_row.pack(fill=tk.X, pady=(2, 6))
        self.lbl_equity_big = tk.Label(
            eq_val_row, text="0.0%", bg=BG_CARD, fg="#22c55e", font=("Segoe UI", 22, "bold")
        )
        self.lbl_equity_big.pack(side=tk.LEFT)

        self.eq_canvas = tk.Canvas(eq_val_row, height=12, bg=BG_SUBTLE, highlightthickness=0)
        self.eq_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(12, 0), pady=8)
        self._draw_eq_bar(0.0)

        self.lbl_viability = tk.Label(
            prob_box,
            text="Mín. viável: —  ·  Média mesa: —  ·  1v1: —",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.lbl_viability.pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            prob_box,
            text="MÃOS FUTURAS ATÉ O RIVER",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(6, 6))

        self.probs_list_frame = tk.Frame(prob_box, bg=BG_CARD)
        self.probs_list_frame.pack(fill=tk.BOTH, expand=True)
        self._render_future_probs({})

        # Rodapé discreto (1 linha)
        self.status_lbl = tk.Label(
            self.root, text="Pronto · Região: Tela inteira", bg=BG_APP, fg=FG_MUTED,
            font=("Segoe UI", 8), anchor="w", padx=14, pady=6
        )
        self.status_lbl.pack(fill=tk.X)

    def _render_cards(self, container: tk.Frame, cards: list[str], expected: int, large: bool) -> None:
        for w in container.winfo_children():
            w.destroy()
        items = list(cards) + [None] * max(0, expected - len(cards))
        for idx, c in enumerate(items[:expected]):
            w = _create_card_widget(container, c, large=large)
            w.pack(side=tk.LEFT, padx=(0 if idx == 0 else 6, 0))

    def _render_board_empty(self) -> None:
        for w in self.board_cards_frame.winfo_children():
            w.destroy()
        tk.Label(
            self.board_cards_frame,
            text="Sem cartas na mesa\n(Pré-flop)",
            bg=BG_CARD,
            fg="#64748b",
            font=("Segoe UI", 9),
            justify="left",
        ).pack(anchor="w", pady=10)

    def _draw_eq_bar(self, pct: float, bar_color: str | None = None) -> None:
        self.eq_canvas.delete("all")
        self.eq_canvas.update_idletasks()
        w = max(120, self.eq_canvas.winfo_width())
        h = 12
        fill_w = max(0, min(w, int(w * (pct / 100.0))))
        color = bar_color or ("#22c55e" if pct >= 55 else ("#eab308" if pct >= 35 else "#ef4444"))
        if fill_w > 0:
            self.eq_canvas.create_rectangle(0, 0, fill_w, h, fill=color, width=0)

    def _render_future_probs(self, probs: dict[str, float]) -> None:
        for w in self.probs_list_frame.winfo_children():
            w.destroy()

        items = [
            (CATEGORY_PT.get(k, k), float(v))
            for k, v in probs.items()
            if float(v) >= 0.5
        ]
        items.sort(key=lambda x: x[1], reverse=True)

        if not items:
            tk.Label(
                self.probs_list_frame,
                text="As probabilidades das mãos futuras aparecerão aqui após o print.",
                bg=BG_CARD,
                fg="#64748b",
                font=("Segoe UI", 9),
                anchor="w",
            ).pack(fill=tk.X, pady=8)
            return

        for name, pct in items[:7]:
            row = tk.Frame(self.probs_list_frame, bg=BG_CARD)
            row.pack(fill=tk.X, pady=3)

            tk.Label(
                row, text=name, bg=BG_CARD, fg="#e2e8f0", font=("Segoe UI", 9), width=14, anchor="w"
            ).pack(side=tk.LEFT)

            bar = tk.Canvas(row, height=10, bg=BG_SUBTLE, highlightthickness=0)
            bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 10))
            bar_w = 180
            fill = max(3, int(bar_w * min(100.0, pct) / 100.0))
            bar_col = "#38bdf8" if pct >= 15 else "#64748b"
            bar.create_rectangle(0, 0, fill, 10, fill=bar_col, width=0)

            tk.Label(
                row, text=f"{pct:.1f}%", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 9, "bold"), width=6, anchor="e"
            ).pack(side=tk.RIGHT)

    def _toggle_details(self) -> None:
        self.details_open = not self.details_open
        if self.details_open:
            self.txt_reasoning.pack(fill=tk.X, pady=(8, 0))
            self.btn_details.config(text="Detalhes ▴")
        else:
            self.txt_reasoning.pack_forget()
            self.btn_details.config(text="Detalhes ▾")

    def _open_options(self) -> None:
        if self.options_win is not None and self.options_win.winfo_exists():
            self.options_win.lift()
            return

        win = tk.Toplevel(self.root)
        win.title("Opções e Histórico")
        win.geometry("500x520")
        win.configure(bg=BG_APP)
        exclude_window_from_capture(win)
        self.options_win = win

        pad = tk.Frame(win, bg=BG_APP, padx=14, pady=12)
        pad.pack(fill=tk.BOTH, expand=True)

        # Ações rápidas
        btn_row = tk.Frame(pad, bg=BG_APP)
        btn_row.pack(fill=tk.X, pady=(0, 10))

        for txt, bg, cmd in (
            ("Definir Região (ROI)", BG_SUBTLE, self._on_select_region),
            ("Limpar Região", "#1e293b", self._clear_region),
            ("Carregar Print...", "#0f766e", self._on_load_file),
            ("Rodar Demo Fictícia", "#7c3aed", self._on_run_demo),
        ):
            tk.Button(
                btn_row, text=txt, bg=bg, fg="white", relief=tk.FLAT,
                font=("Segoe UI", 8, "bold"), padx=8, pady=5, cursor="hand2", command=cmd
            ).pack(side=tk.LEFT, padx=(0, 6))

        # Modelos e intervalo
        cfg = tk.Frame(pad, bg=BG_CARD, padx=12, pady=10)
        cfg.pack(fill=tk.X, pady=(0, 10))

        tk.Label(cfg, text="Modelo de Visão:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", pady=3)
        ttk.Combobox(cfg, textvariable=self.vision_var, values=VISION_MODELS, width=34, state="readonly").grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=3)

        tk.Label(cfg, text="Modelo Estrategista GPT:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).grid(row=1, column=0, sticky="w", pady=3)
        ttk.Combobox(cfg, textvariable=self.strategy_var, values=STRATEGY_MODELS, width=34, state="readonly").grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=3)

        tk.Label(cfg, text="Intervalo Auto-Captura (s):", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).grid(row=2, column=0, sticky="w", pady=3)
        ttk.Spinbox(cfg, from_=2, to=60, textvariable=self.interval_var, width=8).grid(row=2, column=1, sticky="w", padx=(8, 0), pady=3)
        cfg.columnconfigure(1, weight=1)

        # Treinamento com capturas reais
        train_row = tk.Frame(pad, bg=BG_APP)
        train_row.pack(fill=tk.X, pady=(0, 8))

        tk.Button(
            train_row, text="Treinar IA com Capturas", bg="#0284c7", fg="white", relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), padx=9, pady=5, cursor="hand2",
            command=self._on_train_ai,
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            train_row, text="Última: Ganhei", bg="#16a34a", fg="white", relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), padx=8, pady=5, cursor="hand2",
            command=lambda: self._on_mark_outcome("WIN"),
        ).pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            train_row, text="Última: Perdi", bg="#dc2626", fg="white", relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"), padx=8, pady=5, cursor="hand2",
            command=lambda: self._on_mark_outcome("LOSS"),
        ).pack(side=tk.LEFT)

        self.lbl_train_stats = tk.Label(
            pad, text=self._format_training_summary(), bg=BG_APP, fg=FG_MUTED,
            font=("Segoe UI", 8), anchor="w"
        )
        self.lbl_train_stats.pack(fill=tk.X, pady=(0, 6))

        # Histórico SQLite
        tk.Label(pad, text="HISTÓRICO DE MÃOS (SQLITE)", bg=BG_APP, fg=FG_MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(4, 4))
        self.hist_tree = ttk.Treeview(pad, columns=("id", "hero", "board", "eq", "act"), show="headings", height=9)
        for col, txt, w in (("id", "#", 35), ("hero", "Herói", 75), ("board", "Mesa", 130), ("eq", "Eq%", 60), ("act", "Ação", 90)):
            self.hist_tree.heading(col, text=txt)
            self.hist_tree.column(col, width=w)
        self.hist_tree.pack(fill=tk.BOTH, expand=True)
        self._refresh_history()

    def _format_training_summary(self) -> str:
        s = self.agent.db.get_training_summary()
        return (
            f"Treino: {s['total_hands']} mãos · {s['outcomes_count']} resultados "
            f"({s['wins']}V/{s['losses']}D) · {s['policy_states']} estados · {s['templates_count']} templates"
        )

    def _on_train_ai(self) -> None:
        report = self.agent.trainer.train_from_captures()
        if hasattr(self, "lbl_train_stats") and self.lbl_train_stats.winfo_exists():
            self.lbl_train_stats.config(text=self._format_training_summary())
        messagebox.showinfo(
            "Treinamento concluído",
            f"Mãos processadas: {report['hands_processed']}\n"
            f"Resultados inferidos: {report['outcomes_inferred']}\n"
            f"Estados aprendidos: {report['policy_states']}\n"
            f"Templates de cartas salvos: {report['templates_learned']}\n"
            f"Oponentes falsos limpos: {report['bogus_opponents_removed']}",
        )

    def _on_mark_outcome(self, outcome: str) -> None:
        recent = self.agent.db.get_recent_hands(limit=1)
        if not recent:
            return
        hand_id = recent[0]["id"]
        self.agent.db.set_hand_outcome(hand_id, outcome, delta_stack=0.0, source="manual")
        self.agent.trainer.incremental_update()
        if hasattr(self, "lbl_train_stats") and self.lbl_train_stats.winfo_exists():
            self.lbl_train_stats.config(text=self._format_training_summary())
        self.status_lbl.config(text=f"Mão #{hand_id} marcada como {'VITÓRIA' if outcome == 'WIN' else 'DERROTA'} e política atualizada")

    def _toggle_topmost(self) -> None:
        self.root.attributes("-topmost", self.topmost_var.get())

    def _on_select_region(self) -> None:
        RegionSelector(self.root, self._set_region)

    def _update_ready_status(self) -> None:
        reg_txt = f"Região {self.region}" if self.region else "Tela inteira"
        excl_txt = "Invisível nos prints ✓" if self.capture_excluded else "Oculta ao capturar"
        self.status_lbl.config(text=f"Pronto · {reg_txt} · {excl_txt}")

    def _set_region(self, region: tuple[int, int, int, int]) -> None:
        self.region = region
        self._update_ready_status()

    def _clear_region(self) -> None:
        self.region = None
        self._update_ready_status()

    def _grab_ignoring_ui(self):
        """Tira o print ignorando a própria janela (WDA_EXCLUDEFROMCAPTURE ou fallback)."""
        if self.capture_excluded:
            return grab_screen(region=self.region)

        was_visible = self.root.state() != "withdrawn"
        if was_visible:
            self.root.withdraw()
            self.root.update()
            time.sleep(0.12)
        try:
            return grab_screen(region=self.region)
        finally:
            if was_visible:
                self.root.deiconify()
                self.root.update_idletasks()

    def _toggle_auto(self) -> None:
        if self.auto_var.get():
            self._schedule_auto()
        elif self.auto_job:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None

    def _analyze_with_progress(self, image_or_path, *, image_label_path: str | None = None) -> dict:
        return self.agent.analyze_image(
            image_or_path,
            image_label_path=image_label_path,
            vision_model=self.vision_var.get(),
            strategy_model=self.strategy_var.get(),
            on_partial=lambda partial: self.root.after(0, lambda p=partial: self._render_partial(p)),
        )

    def _schedule_auto(self) -> None:
        if not self.auto_var.get():
            return
        if not self.busy:
            img = self._grab_ignoring_ui()
            if frames_are_similar(self.last_auto_frame, img):
                self.status_lbl.config(text="Auto-captura: tela sem alterações.")
            else:
                self.last_auto_frame = img
                saved_path = save_capture(img, self.settings.captures_dir, prefix="poker")
                self._run_async(
                    lambda: self._analyze_with_progress(img, image_label_path=str(saved_path))
                )
        delay_ms = max(2, int(self.interval_var.get())) * 1000
        self.auto_job = self.root.after(delay_ms, self._schedule_auto)

    def _on_capture_now(self) -> None:
        if self.busy:
            return
        img = self._grab_ignoring_ui()
        saved_path = save_capture(img, self.settings.captures_dir, prefix="poker")
        self._run_async(
            lambda: self._analyze_with_progress(img, image_label_path=str(saved_path))
        )

    def _on_load_file(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Selecione um print de poker",
            filetypes=[("Imagens", "*.png;*.jpg;*.jpeg;*.webp"), ("Todos", "*.*")],
        )
        if not file_path:
            return
        self._run_async(lambda: self._analyze_with_progress(Path(file_path)))

    def _on_run_demo(self) -> None:
        paths = generate_demo_scenarios(self.settings.demo_dir)
        chosen = paths[1] if len(paths) > 1 else paths[0]
        self._run_async(lambda: self._analyze_with_progress(chosen))

    def _run_async(self, fn) -> None:
        if self.busy:
            return
        self.busy = True
        self.btn_capture.config(state=tk.DISABLED)
        self.status_lbl.config(text="Analisando print...")

        def worker() -> None:
            try:
                res = fn()
                self.root.after(0, lambda: self._render_result(res))
            except Exception as exc:
                self.root.after(0, lambda: self._render_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _render_error(self, msg: str) -> None:
        self.busy = False
        self.btn_capture.config(state=tk.NORMAL)
        self.status_lbl.config(text=f"Erro: {msg}")
        messagebox.showerror("Erro na análise", msg)

    def _render_table_and_probs(self, res: dict) -> None:
        """Renderiza cartas, apostas e probabilidades (usado tanto na etapa parcial quanto na final)."""
        sim = res["simulation"]
        met = res["metrics"]
        ts = res.get("table_state") or {}

        self._render_cards(self.hero_cards_frame, sim["hero_cards"], expected=2, large=True)
        if sim["board_cards"]:
            self.lbl_board_title.config(text=f"MESA ({sim['street'].upper()})")
            self._render_cards(self.board_cards_frame, sim["board_cards"], expected=len(sim["board_cards"]), large=False)
        else:
            self.lbl_board_title.config(text="MESA (PRÉ-FLOP)")
            self._render_board_empty()

        hand_tag = f"{res['hand_key']} · {sim['current_hand']}"
        if sim["draws"]:
            hand_tag = f"{res['hand_key']} · {sim['draws'][0].split(' (')[0]}"
        self.lbl_hand_tag.config(text=hand_tag)

        money_parts = [
            f"Pote ${met['pot']:.0f}",
            f"Pagar ${met['to_call']:.0f}",
        ]
        if ts.get("hero_stack") is not None:
            money_parts.append(f"Stack ${float(ts['hero_stack']):.0f}")
        money_parts.append(f"Pot Odds {met['pot_odds_pct']}%")
        self.lbl_money.config(text="  ·  ".join(money_parts))

        bet_parts: list[str] = []
        hero_bet = float(ts.get("hero_bet") or 0.0)
        if hero_bet > 0:
            bet_parts.append(f"Você ${hero_bet:.0f}")
        for b in ts.get("opponent_bets") or []:
            pname = b.get("player") or "Oponente"
            act_name = str(b.get("action") or "").upper()
            amt = float(b.get("amount") or 0.0)
            bet_parts.append(f"{pname} {act_name} ${amt:.0f}" if amt > 0 else f"{pname} {act_name}")
        self.lbl_bets.config(
            text="Apostas: " + " · ".join(bet_parts) if bet_parts else "Apostas na mesa: nenhuma visível"
        )

        eq = float(sim["equity_pct"])
        viab = res.get("viability") or {}
        verdict = viab.get("verdict")
        if verdict == "FORTE":
            eq_col = "#22c55e"
            badge = "★ FORTE"
        elif verdict in ("VIÁVEL", "SEMI-BLEFE"):
            eq_col = "#eab308"
            badge = f"✓ {verdict}"
        elif verdict == "GRÁTIS":
            eq_col = "#38bdf8"
            badge = "GRÁTIS"
        elif verdict == "FRACA":
            eq_col = "#ef4444"
            badge = "✗ ABAIXO"
        else:
            eq_col = "#22c55e" if eq >= 50 else ("#eab308" if eq >= 25 else "#ef4444")
            badge = ""

        self.lbl_equity_big.config(text=f"{eq:.1f}%", fg=eq_col)
        self.lbl_sub_eq.config(text=f"Win {sim['win_pct']}% · Tie {sim['tie_pct']}% · Outs {sim['outs']}")
        self._draw_eq_bar(eq, bar_color=eq_col)

        if viab:
            viab_txt = (
                f"{badge}  ·  Mín. viável {viab['min_viable_pct']:.0f}%  ·  "
                f"Média mesa {viab['fair_share_pct']:.0f}%  ·  1v1 {viab['hu_equity_pct']:.0f}%"
            )
            self.lbl_viability.config(text=viab_txt, fg=eq_col)
        else:
            self.lbl_viability.config(text="—", fg=FG_MUTED)

        self._render_future_probs(sim["future_hand_probs"])

    def _render_partial(self, res: dict) -> None:
        """Exibe mão e probabilidades imediatamente enquanto o GPT calcula a jogada."""
        if not res.get("ok"):
            return
        self._render_table_and_probs(res)
        self.lbl_action.config(text="CALCULANDO JOGADA...", bg=BG_SUBTLE, fg=ACCENT)
        self.lbl_summary.config(text="Probabilidades prontas; aguardando recomendação do GPT...")
        self.status_lbl.config(text=f"Visão + Monte Carlo em {res.get('partial_seconds', 0)}s · Consultando GPT...")

    def _render_result(self, res: dict) -> None:
        self.busy = False
        self.btn_capture.config(state=tk.NORMAL)

        if not res.get("ok"):
            self.status_lbl.config(text=res.get("error", "Falha na leitura do print"))
            return

        sim = res["simulation"]
        met = res["metrics"]
        rec = res["recommendation"]
        self._render_table_and_probs(res)

        act = rec["action"]
        act_pt = _format_action_pt(act, to_call=float(met.get("to_call") or 0.0))
        color = ACTION_COLORS.get(act, ACCENT)
        sizing = f" · {rec['sizing']}" if rec.get("sizing") and rec["sizing"] != "N/A" else ""
        self.lbl_action.config(text=f"{act_pt}{sizing}", bg=color, fg=BG_APP)
        self.lbl_summary.config(text=rec.get("summary", ""))

        self.txt_reasoning.delete("1.0", tk.END)
        self.txt_reasoning.insert(tk.END, rec.get("reasoning", ""))
        if rec.get("warnings"):
            self.txt_reasoning.insert(tk.END, "\n\nAlertas: " + "; ".join(rec["warnings"]))

        self._refresh_history()
        elapsed = res.get("elapsed_seconds")
        time_txt = f" · {elapsed}s" if elapsed is not None else ""
        self.status_lbl.config(text=f"Análise #{res.get('hand_id')}{time_txt} · {sim['num_opponents']} oponente(s)")

    def _refresh_history(self) -> None:
        if self.hist_tree is None or not self.hist_tree.winfo_exists():
            return
        for row in self.hist_tree.get_children():
            self.hist_tree.delete(row)
        for h in self.agent.db.get_recent_hands(limit=20):
            act_pt = _format_action_pt(h["recommended_action"], to_call=float(h.get("to_call") or 0.0))
            self.hist_tree.insert(
                "",
                tk.END,
                values=(
                    h["id"],
                    h["hero_cards"],
                    h["board_cards"] or "(pré-flop)",
                    f"{h['equity_pct']}%",
                    act_pt,
                ),
            )


def main() -> None:
    root = tk.Tk()
    PokerAgentApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
