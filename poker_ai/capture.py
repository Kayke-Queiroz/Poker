"""Captura de tela (tela inteira ou região ROI) e deduplicação visual para auto-captura."""

from __future__ import annotations

import base64
import ctypes
import io
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageGrab

WDA_EXCLUDEFROMCAPTURE = 0x00000011


def exclude_window_from_capture(tk_window) -> bool:
    """Impede que a janela Tkinter apareça em prints (Windows 10 2004+)."""
    if sys.platform != "win32":
        return False
    try:
        tk_window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(tk_window.winfo_id()) or tk_window.winfo_id()
        res = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        return bool(res)
    except Exception:
        return False


def grab_screen(region: tuple[int, int, int, int] | None = None) -> Image.Image:
    """Captura a tela inteira ou uma caixa (left, top, right, bottom) no Windows."""
    if region is not None:
        left, top, right, bottom = region
        bbox = (min(left, right), min(top, bottom), max(left, right), max(top, bottom))
        img = ImageGrab.grab(bbox=bbox, all_screens=True)
    else:
        img = ImageGrab.grab(all_screens=False)
    return img.convert("RGB")


def prepare_image(
    img: Image.Image,
    max_width: int = 1280,
) -> Image.Image:
    """Redimensiona mantendo proporção para envio rápido e nítido ao modelo de visão."""
    rgb = img.convert("RGB")
    if rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        new_h = max(1, int(rgb.height * ratio))
        rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
    return rgb


def save_capture(img: Image.Image, captures_dir: Path, prefix: str = "screen") -> Path:
    """Salva o print em disco com timestamp e retorna o Path."""
    captures_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = captures_dir / f"{prefix}_{stamp}.png"
    img.save(out_path, format="PNG", optimize=True)
    return out_path


def image_to_base64_jpeg(img: Image.Image, quality: int = 88, subsampling: int = 0) -> str:
    """Converte imagem PIL para string base64 JPEG (4:4:4 por padrão para preservar cor de naipes)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=subsampling, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_cards_zoom_strip(pil_img: Image.Image, max_width: int = 960) -> Image.Image | None:
    """Localiza as cartas claras na mesa/herói via OpenCV (<80ms) e gera faixa ampliada 2.5x."""
    rgb = np.asarray(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, (0, 0, 195), (180, 50, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if not (w * 0.03 <= cw <= w * 0.16 and h * 0.04 <= ch <= h * 0.25):
            continue
        cx, cy = x + cw / 2.0, y + ch / 2.0
        if not (w * 0.15 <= cx <= w * 0.85 and h * 0.20 <= cy <= h * 0.85):
            continue
        boxes.append((x, y, cw, ch))

    if not boxes:
        return None

    boxes.sort(key=lambda b: b[1])
    groups: list[list[tuple[int, int, int, int]]] = []
    for b in boxes:
        if not groups or abs(b[1] - groups[-1][0][1]) > h * 0.12:
            groups.append([b])
        else:
            groups[-1].append(b)

    crops: list[Image.Image] = []
    for grp in groups:
        x1 = max(0, min(b[0] for b in grp) - 8)
        y1 = max(0, min(b[1] for b in grp) - 8)
        x2 = min(w, max(b[0] + b[2] for b in grp) + 8)
        y2 = min(h, max(b[1] + b[3] for b in grp) + 8)
        crop = pil_img.crop((x1, y1, x2, y2))
        target_w = min(max_width - 16, max(1, int(crop.width * 2.5)))
        scale = target_w / float(crop.width)
        target_h = max(1, int(crop.height * scale))
        crops.append(crop.resize((target_w, target_h), Image.Resampling.LANCZOS))

    # Inclui também o recorte dos botões de ação no canto inferior direito (Passo / Pago X)
    btn_crop = pil_img.crop((int(w * 0.46), int(h * 0.80), w, h))
    if btn_crop.width > 0 and btn_crop.height > 0:
        btn_target_w = min(max_width - 16, max(1, int(btn_crop.width * 1.4)))
        btn_scale = btn_target_w / float(btn_crop.width)
        btn_target_h = max(1, int(btn_crop.height * btn_scale))
        crops.append(btn_crop.resize((btn_target_w, btn_target_h), Image.Resampling.LANCZOS))

    strip_w = max(c.width for c in crops) + 16
    strip_h = sum(c.height for c in crops) + 12 * (len(crops) + 1)
    canvas = Image.new("RGB", (strip_w, strip_h), (18, 22, 28))
    cur_y = 12
    for c in crops:
        canvas.paste(c, (8, cur_y))
        cur_y += c.height + 12
    return canvas


def frames_are_similar(
    img_a: Image.Image | None,
    img_b: Image.Image | None,
    threshold: float = 0.985,
) -> bool:
    """Compara duas imagens via thumbnail 64x64 em escala de cinza para evitar chamadas repetidas."""
    if img_a is None or img_b is None:
        return False
    a = np.asarray(img_a.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
    b = np.asarray(img_b.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
    mean_diff = float(np.mean(np.abs(a - b)))
    similarity = 1.0 - mean_diff
    return similarity >= threshold


def count_active_opponents_cv(pil_img: Image.Image) -> int | None:
    """Conta oponentes ativos pelos versos vermelhos/bordô de cartas nos assentos (<15ms)."""
    rgb = np.asarray(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m1 = cv2.inRange(hsv, (0, 65, 85), (12, 235, 220))
    m2 = cv2.inRange(hsv, (168, 65, 85), (180, 235, 220))
    red = cv2.bitwise_or(m1, m2)
    # Exclui faixa inferior dos botões vermelhos e região central do feltro (cartas da mesa)
    red[int(h * 0.72) :, :] = 0
    red[int(h * 0.25) : int(h * 0.65), int(w * 0.25) : int(w * 0.75)] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    card_backs: list[tuple[float, float, int, int]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if not (w * 0.024 <= cw <= w * 0.14 and h * 0.016 <= ch <= h * 0.12):
            continue
        if area / max(1, cw * ch) < 0.55:
            continue
        card_backs.append((x + cw / 2.0, y + ch / 2.0, cw, ch))

    if not card_backs:
        return None

    clusters: list[list[tuple[float, float, int, int]]] = []
    for cb in sorted(card_backs, key=lambda c: (c[1], c[0])):
        placed = False
        for cl in clusters:
            cx, cy = cl[0][0], cl[0][1]
            if abs(cb[0] - cx) < w * 0.12 and abs(cb[1] - cy) < h * 0.06:
                cl.append(cb)
                placed = True
                break
        if not placed:
            clusters.append([cb])

    # Cada jogador ativo exibe 2 versos lado a lado (2 contornos ou 1 contorno unido largo)
    valid = [cl for cl in clusters if len(cl) >= 2 or cl[0][2] >= w * 0.075]
    return len(valid) if valid else None


def extract_hero_card_corners(pil_img: Image.Image) -> list[Image.Image]:
    """Recorta os cantos superiores esquerdos (rank+naipe) das 2 cartas do herói na parte inferior."""
    rgb = np.asarray(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # Restringe à região inferior central onde ficam as 2 cartas do herói
    y_top, y_bot = int(h * 0.52), int(h * 0.85)
    x_left, x_right = int(w * 0.30), int(w * 0.70)
    roi = hsv[y_top:y_bot, x_left:x_right]
    white = cv2.inRange(roi, (0, 0, 195), (180, 50, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if w * 0.03 <= cw <= w * 0.24 and h * 0.04 <= ch <= h * 0.22:
            boxes.append((x_left + x, y_top + y, cw, ch))

    if not boxes:
        return []

    # Se as 2 cartas do herói vierem unidas em uma única caixa larga (padrão PokerStars), divide ao meio
    largest = max(boxes, key=lambda b: b[2] * b[3])
    if largest[2] >= w * 0.08 and (largest[2] / max(1, largest[3])) >= 1.6:
        lx, ly, lcw, lch = largest
        half = lcw // 2
        boxes = [(lx, ly, half, lch), (lx + half, ly, lcw - half, lch)]
    elif len(boxes) > 2:
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:2]
        boxes.sort(key=lambda b: b[0])
    elif len(boxes) == 2:
        boxes.sort(key=lambda b: b[0])
    else:
        return []

    corners: list[Image.Image] = []
    for x, y, cw, ch in boxes:
        corner_w = max(12, int(cw * 0.45))
        corner_h = max(18, int(ch * (0.90 if ch < h * 0.09 else 0.65)))
        crop = pil_img.crop((x, y, x + corner_w, y + corner_h)).convert("RGB")
        corners.append(crop.resize((36, 52), Image.Resampling.LANCZOS))
    return corners
