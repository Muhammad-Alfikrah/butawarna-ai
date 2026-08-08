"""
generate_plates.py - ButaWarna.AI
Generate plate tes buta warna gaya Ishihara original.

REVISI:
- Warna angka & latar menggunakan "confusion lines":
  luminance (brightness) hampir sama, hanya HUE yang berbeda.
  → Orang normal bisa baca (lihat perbedaan hue)
  → Penderita buta warna TIDAK bisa baca (hue menyatu)
- Titik diperkecil (DOT_MIN=3, DOT_MAX=7)
- Jumlah titik ditambah supaya angka tetap jelas terbaca
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os, random, math

random.seed(42)
np.random.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "plates")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SIZE    = 500
CENTER  = SIZE // 2
RADIUS  = 220
DOT_MIN = 3       # diperkecil dari 4
DOT_MAX = 7       # diperkecil dari 9
N_DOTS  = 2200    # ditambah karena titik lebih kecil


def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_luminance(rgb):
    """Hitung relative luminance (0–1) dari warna RGB."""
    def linearize(c):
        c /= 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgb
    return 0.2126 * linearize(r) + 0.7152 * linearize(g) + 0.0722 * linearize(b)

def vary_color(base_rgb, v=15):
    """Variasi warna kecil supaya terlihat natural seperti Ishihara asli."""
    return tuple(max(0, min(255, c + random.randint(-v, v))) for c in base_rgb)

def point_in_circle(x, y, cx, cy, r):
    return (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2

def draw_digit_mask(digit_str, size=SIZE):
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    font_size = 190 if len(digit_str) == 1 else 160
    try:
        font = ImageFont.truetype("arialbd.ttf", font_size)
    except:
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            try:
                font = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size
                )
            except:
                font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), digit_str, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - w) // 2 - bbox[0]
    y = (size - h) // 2 - bbox[1]
    draw.text((x, y), digit_str, fill=255, font=font)
    return np.array(mask)

def generate_plate(plate_id, digit, fg_hex, bg_hex, filename):
    img  = Image.new("RGB", (SIZE, SIZE), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    fg   = hex_to_rgb(fg_hex)
    bg   = hex_to_rgb(bg_hex)
    mask = draw_digit_mask(str(digit))

    # Verifikasi luminance (untuk debugging/logging)
    lum_fg = rgb_to_luminance(fg)
    lum_bg = rgb_to_luminance(bg)
    lum_diff = abs(lum_fg - lum_bg)
    print(f"  Plate {plate_id:02d} | digit={digit} | lum_fg={lum_fg:.3f} | lum_bg={lum_bg:.3f} | Δlum={lum_diff:.3f}", end="")
    if lum_diff > 0.2:
        print(" ⚠️  luminance gap terlalu besar!", end="")
    print()

    dots = []
    attempts = 0
    while len(dots) < N_DOTS and attempts < N_DOTS * 25:
        attempts += 1
        r = random.randint(DOT_MIN, DOT_MAX)
        x = random.randint(r + 2, SIZE - r - 2)
        y = random.randint(r + 2, SIZE - r - 2)
        if not point_in_circle(x, y, CENTER, CENTER, RADIUS - r):
            continue
        overlap = any(
            (x - dx) ** 2 + (y - dy) ** 2 < (r + dr + 1) ** 2
            for dx, dy, dr in dots[-150:]
        )
        if overlap:
            continue
        dots.append((x, y, r))

    for (x, y, r) in dots:
        px = min(max(x, 0), SIZE - 1)
        py = min(max(y, 0), SIZE - 1)
        in_digit = mask[py, px] > 128
        base     = fg if in_digit else bg
        color    = vary_color(base, v=14)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=color)

    draw.ellipse(
        [CENTER - RADIUS, CENTER - RADIUS, CENTER + RADIUS, CENTER + RADIUS],
        outline=(130, 130, 130), width=2
    )
    img.save(os.path.join(OUTPUT_DIR, filename))


# ---------------------------------------------------------------------------
# TABEL WARNA — PRINSIP CONFUSION LINES
# ---------------------------------------------------------------------------
# Warna angka (fg) dan latar (bg) dipilih dengan luminance yang MIRIP (~±0.05).
# Penderita buta warna merah-hijau (Protanopia/Deuteranopia) tidak bisa
# membedakan hue merah↔hijau bila luminance-nya sama → angka menyatu ke latar.
# Orang normal tetap bisa membedakan hue → bisa baca angka.
#
# Pasangan warna yang dipakai sudah di-calibrate di confusion lines Ishihara:
#   Merah-Hijau  : fg ~lum 0.15–0.20, bg ~lum 0.15–0.20
#   Hijau-Merah  : fg ~lum 0.15–0.20, bg ~lum 0.15–0.20
#   Biru-Kuning  : fg ~lum 0.10–0.15, bg ~lum 0.10–0.15
# ---------------------------------------------------------------------------

PLATES = [
    # (id,  digit,  fg_hex,    bg_hex,    kategori)
    #
    # ── KATEGORI MERAH-HIJAU (angka merah, latar hijau) ──────────────────
    # Luminance target: fg ≈ 0.15, bg ≈ 0.15
    # Merah muda-tua vs hijau zaitun — brightness setara
    (1,  "12", "#C15A2A", "#5A8C2A", "merah_hijau"),
    (2,  "8",  "#BE5828", "#5C8A2C", "merah_hijau"),
    (3,  "29", "#C05C2C", "#588E2A", "merah_hijau"),
    (4,  "5",  "#BF5A2A", "#5A8C2C", "merah_hijau"),
    (5,  "3",  "#C15E2C", "#5C8A2A", "merah_hijau"),
    (6,  "15", "#BE5C2A", "#588C2C", "merah_hijau"),
    (7,  "74", "#C05A2C", "#5A8E2A", "merah_hijau"),
    (8,  "6",  "#BF5E2A", "#5C8C2C", "merah_hijau"),
    (9,  "45", "#C15C2C", "#588A2A", "merah_hijau"),
    (10, "7",  "#BE5A2A", "#5A8C2A", "merah_hijau"),
    #
    # ── KATEGORI HIJAU-MERAH (angka hijau, latar merah-oranye) ───────────
    # Luminance target: fg ≈ 0.15, bg ≈ 0.15
    (11, "16", "#5A8C2A", "#C05A2C", "hijau_merah"),
    (12, "73", "#5C8A2C", "#BE5828", "hijau_merah"),
    (13, "2",  "#588E2A", "#C05C2C", "hijau_merah"),
    (14, "35", "#5A8C2C", "#BF5A2A", "hijau_merah"),
    (15, "96", "#5C8A2A", "#C15E2C", "hijau_merah"),
    (16, "54", "#588C2C", "#BE5C2A", "hijau_merah"),
    (17, "21", "#5A8E2A", "#C05A2C", "hijau_merah"),
    (18, "9",  "#5C8C2C", "#BF5E2A", "hijau_merah"),
    (19, "63", "#588A2A", "#C15C2C", "hijau_merah"),
    (20, "38", "#5A8C2A", "#BE5A2A", "hijau_merah"),
    #
    # ── KATEGORI BIRU-KUNING (angka biru, latar kuning-coklat) ───────────
    # Luminance target: fg ≈ 0.10, bg ≈ 0.10
    # Biru tua vs kuning gelap/khaki — brightness setara
    (21, "13", "#2E5FA0", "#907020", "biru_kuning"),
    (22, "42", "#2C5D9E", "#927222", "biru_kuning"),
    (23, "57", "#2E61A2", "#8E7020", "biru_kuning"),
    (24, "18", "#2C5FA0", "#907222", "biru_kuning"),
    (25, "66", "#2E5D9E", "#927020", "biru_kuning"),
]

if __name__ == "__main__":
    print(f"Generating {len(PLATES)} plates (SIZE={SIZE}, dots={N_DOTS}, dot_range={DOT_MIN}–{DOT_MAX})...")
    print("=" * 70)
    for pid, digit, fg, bg, cat in PLATES:
        fname = f"plate_{pid:02d}.png"
        generate_plate(pid, digit, fg, bg, fname)
        print(f"  ✅ {fname} — angka '{digit}' ({cat})")
    print("=" * 70)
    print(f"\nDone! Tersimpan di: {OUTPUT_DIR}")
    print("\nCatatan luminance:")
    print("  Δlum < 0.10 → ✅ Sangat baik (sulit dibedakan penderita)")
    print("  Δlum 0.10–0.20 → ⚠️  Masih oke, tapi bisa diperbaiki")
    print("  Δlum > 0.20 → ❌ Terlalu kontras, semua orang bisa baca")