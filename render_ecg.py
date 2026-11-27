"""Draw a 12-lead ECG as a standard paper printout.

    from render_ecg import render
    img = render(signal)            # signal: (1000, 12) array in mV at 100 Hz
    img.save("example.png")         # 1080 x 600 RGB image

Layout: 25 mm/s, 10 mm/mV, a 3 x 4 grid of 2.5 s segments
(I/aVR/V1/V4, II/aVL/V2/V5, III/aVF/V3/V6) plus a 10 s lead II rhythm strip,
with a 1 mV calibration pulse on each row. At 4 px/mm one sample is one pixel wide.

This is one possible renderer. You may change it or write your own.
"""
import numpy as np
from PIL import Image, ImageDraw

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GRID = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]

PX_MM = 4                          # pixels per millimetre
PX_S, PX_MV = 25 * PX_MM, 10 * PX_MM   # pixels per second, pixels per millivolt
LEFT, RIGHT, TOP, BOTTOM, ROW_H = 60, 20, 20, 20, 140
WIDTH = LEFT + 10 * PX_S + RIGHT   # 1080
HEIGHT = TOP + 4 * ROW_H + BOTTOM  # 600


def paper():
    """Blank red ECG grid: thin lines every 1 mm, thick lines every 5 mm."""
    img = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for x in range(LEFT % PX_MM, WIDTH, PX_MM):
        major = (x - LEFT) % (5 * PX_MM) == 0
        draw.line([(x, 0), (x, HEIGHT)], fill=(240, 160, 160) if major else (252, 224, 224))
    for y in range(TOP % PX_MM, HEIGHT, PX_MM):
        major = (y - TOP) % (5 * PX_MM) == 0
        draw.line([(0, y), (WIDTH, y)], fill=(240, 160, 160) if major else (252, 224, 224))
    return img


def render(signal, fs=100):
    """signal: (1000, 12) array in mV at 100 Hz, leads in LEADS order -> PIL RGB image."""
    signal = np.asarray(signal, dtype=np.float32)
    n = signal.shape[0]
    img = paper()
    draw = ImageDraw.Draw(img)
    rows = GRID + [["II"]]
    for r, leads in enumerate(rows):
        y0 = TOP + r * ROW_H + ROW_H // 2
        # 1 mV x 0.2 s calibration pulse
        draw.line([(20, y0), (25, y0), (25, y0 - PX_MV), (45, y0 - PX_MV), (45, y0), (50, y0)],
                  fill=(0, 0, 0), width=2)
        seg_len = n // len(leads)
        for c, lead in enumerate(leads):
            x0 = LEFT + c * seg_len * PX_S / fs
            seg = signal[c * seg_len:(c + 1) * seg_len, LEADS.index(lead)]
            points = [(x0 + i * PX_S / fs, y0 - v * PX_MV) for i, v in enumerate(seg)]
            draw.line(points, fill=(0, 0, 0), width=2)
            draw.text((x0 + 4, y0 - 60), lead, fill=(0, 0, 0))
            if c:
                draw.line([(x0, y0 - 12), (x0, y0 + 12)], fill=(0, 0, 0), width=2)
    return img
