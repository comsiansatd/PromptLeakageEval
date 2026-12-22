# Reproduction package for the prompt-leakage evaluation. Authors: R. A. Alsemmeari, S. T. Bakhsh, N. Z. Jhanjhi, M. Humayun.
# Contact: Sheikh Tahir Bakhsh, Cardiff Metropolitan University (sbakhsh@cardiffmet.ac.uk)
"""Draws Figure 2 (system architecture and trust boundary) to outputs/figures/fig2_architecture.png.

    python experiments/draw_fig2_architecture.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon, Ellipse, FancyArrowPatch, Circle
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'outputs', 'figures')
os.makedirs(OUT, exist_ok=True)
import matplotlib.patheffects as pe

plt.rcParams.update({'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif'})
INK = '#111827'; SUBC = '#1F2937'; NOTE = '#374151'
PRIV_A, SEC_A, RUN_A = '#1F7A68', '#245F9E', '#A86A0C'
RED = '#B42318'; GREEN = '#1E6B47'; AMB = '#B7791F'
EDGE = {RED: '#6E120C', AMB: '#6B4510', GREEN: '#0B3A24'}   # darker outline of each fill
LW = 1.5
T, S, N, P = 12.5, 11, 10.5, 14.5      # title, subtitle, note, panel font sizes

fig, ax = plt.subplots(figsize=(11, 9.6))
ax.set_xlim(0, 110); ax.set_ylim(0, 96); ax.set_aspect('equal'); ax.axis('off')
fig.subplots_adjust(0, 0, 1, 1)


def label(x, y, title, sub=None, fs=T, sfs=S, dy=1.0):
    if sub:
        nl = sub.count('\n') + 1
        ax.text(x, y + dy + 0.55 * (nl - 1), title, ha='center', va='center', fontsize=fs, fontweight='bold',
                color=INK, zorder=8)
        ax.text(x, y - dy - 0.3 * (nl - 1) - 0.3, sub, ha='center', va='center', fontsize=sfs, color=SUBC,
                linespacing=1.1, zorder=8)
    else:
        ax.text(x, y, title, ha='center', va='center', fontsize=fs, fontweight='bold', color=INK, zorder=8)


def poly(pts, ec=INK, z=3, lw=LW):
    ax.add_patch(Polygon(pts, closed=True, fc='white', ec=ec, lw=lw, zorder=z, joinstyle='round'))


def process(x0, y0, w, h, ec, title, sub=None):
    ax.add_patch(Rectangle((x0, y0), w, h, fc='white', ec=ec, lw=LW, zorder=3))
    label(x0 + w / 2, y0 + h / 2, title, sub)


def subroutine(x0, y0, w, h, ec, title, sub=None):
    ax.add_patch(Rectangle((x0, y0), w, h, fc='white', ec=ec, lw=LW, zorder=3))
    for xx in (x0 + 1.1, x0 + w - 1.1):
        ax.plot([xx, xx], [y0, y0 + h], color=ec, lw=LW * 0.8, zorder=4)
    label(x0 + w / 2, y0 + h / 2, title, sub)


def terminator(x0, y0, w, h, ec, title):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle='round,pad=0,rounding_size=%f' % (h / 2),
                                fc='white', ec=ec, lw=LW, zorder=3))
    label(x0 + w / 2, y0 + h / 2, title)


def manual_input(x0, y0, w, h, ec, title, sub):
    poly([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h * 0.74)], ec)
    label(x0 + w / 2, y0 + h * 0.43, title, sub)


def display(x0, y0, w, h, ec, title, sub):
    rx = 2.0
    t = np.linspace(-np.pi / 2, np.pi / 2, 30)
    arc = [(x0 + w - rx + rx * np.cos(a), y0 + h / 2 + h / 2 * np.sin(a)) for a in t]
    poly([(x0 + 2.2, y0)] + arc + [(x0 + 2.2, y0 + h), (x0, y0 + h / 2)], ec)
    label(x0 + w / 2 + 0.2, y0 + h / 2, title, sub)


def sort_sym(cx, cy, w, h, ec, title, sub):
    poly([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], ec)
    ax.plot([cx - w / 2, cx + w / 2], [cy, cy], color=ec, lw=LW * 0.8, zorder=4)
    ax.text(cx, cy + 1.6, title, ha='center', va='center', fontsize=T, fontweight='bold', color=INK, zorder=8)
    ax.text(cx, cy - 1.6, sub, ha='center', va='center', fontsize=S, color=SUBC, zorder=8)


def preparation(x0, y0, w, h, ec, title, sub):
    d = 1.8
    poly([(x0 + d, y0), (x0 + w - d, y0), (x0 + w, y0 + h / 2), (x0 + w - d, y0 + h), (x0 + d, y0 + h),
          (x0, y0 + h / 2)], ec)
    label(x0 + w / 2, y0 + h / 2, title, sub, fs=T - 0.5)


def internal_storage(x0, y0, w, h, ec, title, sub):
    ax.add_patch(Rectangle((x0, y0), w, h, fc='white', ec=ec, lw=LW, zorder=3))
    ax.plot([x0, x0 + w], [y0 + h - 1.3, y0 + h - 1.3], color=ec, lw=LW * 0.7, zorder=4)
    ax.plot([x0 + 1.3, x0 + 1.3], [y0, y0 + h], color=ec, lw=LW * 0.7, zorder=4)
    label(x0 + w / 2 + 0.6, y0 + h / 2 - 0.6, title, sub)


def decision(cx, cy, w, h, ec, title, sub):
    poly([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], ec)
    label(cx, cy, title, sub, dy=1.0)


def delay(x0, y0, w, h, ec, title, sub):
    rx = 2.6
    t = np.linspace(-np.pi / 2, np.pi / 2, 40)
    arc = [(x0 + w - rx + rx * np.cos(a), y0 + h / 2 + h / 2 * np.sin(a)) for a in t]
    poly([(x0, y0)] + arc + [(x0, y0 + h)], ec)
    label(x0 + (w - rx * 0.4) / 2, y0 + h / 2, title, sub)


def database(x0, y0, w, h, ec, title, sub):
    e = 2.0
    ax.add_patch(Ellipse((x0 + w / 2, y0 + e / 2), w, e, fc='white', ec=ec, lw=LW, zorder=2.9))
    ax.add_patch(Rectangle((x0, y0 + e / 2), w, h - e, fc='white', ec='none', zorder=3))
    ax.plot([x0, x0], [y0 + e / 2, y0 + h - e / 2], color=ec, lw=LW, zorder=4)
    ax.plot([x0 + w, x0 + w], [y0 + e / 2, y0 + h - e / 2], color=ec, lw=LW, zorder=4)
    ax.add_patch(Ellipse((x0 + w / 2, y0 + h - e / 2), w, e, fc='white', ec=ec, lw=LW, zorder=5))
    label(x0 + w / 2, y0 + h / 2 - 0.5, title, sub)


def data_io(cx, cy, w, h, txt):
    s = 1.1
    ax.add_patch(Polygon([(cx - w / 2 + s, cy + h / 2), (cx + w / 2 + s, cy + h / 2), (cx + w / 2 - s, cy - h / 2),
                          (cx - w / 2 - s, cy - h / 2)], closed=True, fc='white', ec=GREEN, lw=2.4, zorder=6,
                          joinstyle='round'))
    ax.text(cx, cy, txt, ha='center', va='center', fontsize=T, fontweight='bold', color=GREEN, zorder=8,
            path_effects=[pe.withStroke(linewidth=0.55, foreground=GREEN)])


def connector(x, y, num, ec):                                         # Connector symbol: stage number
    ax.add_patch(Circle((x, y), 1.35, fc=ec, ec=ec, lw=1.2, zorder=9))
    ax.text(x, y - 0.05, num, ha='center', va='center', fontsize=10.5, fontweight='bold', color='white', zorder=10)


def chip(x, y, txt, fc):
    ax.add_patch(FancyBboxPatch((x - 1.7, y - 1.5), 3.4, 3.0, boxstyle='round,pad=0,rounding_size=0.5',
                                fc='white', ec=fc, lw=2.2, zorder=4))
    ax.text(x, y, txt, ha='center', va='center', fontsize=T, color=fc, fontweight='bold', zorder=5,
            path_effects=[pe.withStroke(linewidth=0.55, foreground=fc)])


def arrow(pts, color=INK, lw=1.6, ls='-', both=False, z=2, ms=13):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='butt', solid_joinstyle='miter')
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw,
                                 zorder=z + 1, shrinkA=0, shrinkB=0))
    if both:
        ax.add_patch(FancyArrowPatch(pts[1], pts[0], arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw,
                                     zorder=z + 1, shrinkA=0, shrinkB=0))


def note(x, y, txt, color=INK, fs=N, style='italic', **kw):
    ax.text(x, y, txt, ha=kw.pop('ha', 'center'), va='center', fontsize=fs, color=color, style=style, zorder=8, **kw)


# ============ panels =========================================================
ax.add_patch(Rectangle((1, 14.5), 61, 77.5, fc='white', ec='#9AA3AF', lw=1.1, zorder=0))
ax.add_patch(Rectangle((65, 14.5), 44, 77.5, fc='white', ec='#9AA3AF', lw=1.1, zorder=0))
ax.plot([63.5, 63.5], [14.5, 93.2], color=INK, lw=2.0, ls=(0, (5, 3)), zorder=1)
note(63.5, 94.6, 'Trust boundary', fs=N + 0.5)
ax.text(31.5, 89.2, 'NORMAL WORLD (rich OS, untrusted)', ha='center', va='center', fontsize=P,
        fontweight='bold', color=INK)
ax.text(87, 89.2, 'SECURE WORLD (TEE)', ha='center', va='center', fontsize=P, fontweight='bold', color=SEC_A)
note(87, 86.0, 'Isolation modelled in software in this study', color=NOTE, fs=N - 0.5)
note(87, 83.8, 'Cryptography real: X25519, AES-GCM, ECDSA', color=NOTE, fs=N - 0.5)

# ============ normal world ===================================================
ax.add_patch(FancyBboxPatch((15.5, 31.5), 44.5, 52.5, boxstyle='round,pad=0,rounding_size=1.0', fc='none',
                            ec='#4B5563', lw=1.2, ls=(0, (4, 3)), zorder=1))
note(37.75, 82.2, 'Sanitiser process (own UID)', color=NOTE, style='normal')

yA, yB, yC, yD = 74.5, 61.5, 48.5, 36.0      # row centres
bh = 8.6
manual_input(2, yA - 4.6, 11.5, 9.2, INK, 'Prompt', r'input $x$')
process(17.5, yA - bh / 2, 13.5, bh, PRIV_A, 'Detect', 'NER + regex\n' + r'$\rightarrow m, \sigma$')
sort_sym(46.5, yA, 17.5, 11.0, PRIV_A, 'Fragment', 'token spans')
subroutine(37.5, yB - bh / 2, 18.0, bh, PRIV_A, 'DP substitution', 'exponential\n' + r'mechanism, $\varepsilon_t$')
process(37.5, yC - bh / 2, 18.0, bh, INK, 'Embed', r'lookup $\rightarrow E$')
process(37.5, yD - bh / 2, 18.0, bh, SEC_A, 'Encrypt', 'AES-256-GCM,\n' + r'key $k_t$')
connector(17.5, yA + bh / 2, '1', PRIV_A)
connector(37.5, yB + bh / 2, '2', PRIV_A)
connector(37.5, yD + bh / 2, '3', SEC_A)

arrow([(13.5, yA), (17.5, yA)]); note(14.6, yA + 1.4, r'$x$', style='normal', fs=T)
arrow([(31.0, yA), (37.75, yA)])
arrow([(46.5, yA - 5.5), (46.5, yB + bh / 2)])
arrow([(46.5, yB - bh / 2), (46.5, yC + bh / 2)]); note(47.3, (yB + yC) / 2, r'$\tilde{x}$', ha='left',
                                                       style='normal', fs=T)
arrow([(46.5, yC - bh / 2), (46.5, yD + bh / 2)])

# plaintext buffers
ax.text(24.2, 61.5, 'Plaintext\nbuffers', ha='center', va='center', fontsize=S + 0.5, fontweight='bold',
        color=INK, linespacing=1.1)
chip(19.8, 55.0, r'$x$', RED); chip(24.2, 55.0, r'$\tilde{x}$', AMB); chip(28.6, 55.0, r'$E$', AMB)
note(24.2, 49.9, 'exposed during\nStages 1-3, then\nzeroised', color=RED, fs=N, linespacing=1.15)
note(24.2, 45.6, r'(readable by $\mathcal{A}_{\mathrm{kern}}$)', color=RED, fs=N - 0.5)

display(1.6, 40.0, 12.2, 9.0, INK, 'Response', 'to user')
database(19.5, 15.6, 34, 11.0, INK, 'Normal-world storage', r'public weights $W$, evicted KV pages')

# ============ secure world ===================================================
cx = 79.5; mw = 21.0; x0 = cx - mw / 2
process(x0, yA - bh / 2, mw, bh, SEC_A, 'Decrypt', r'$E^\star \rightarrow E$, secure heap')
preparation(93.0, yA - bh / 2, 15.0, bh, SEC_A, 'Attestation', r'ECDH $\rightarrow k_t$')
subroutine(x0, yB - bh / 2, mw, bh, SEC_A, 'Inference', 'transformer,\nsecure-world CPU')
internal_storage(93.5, yB - bh / 2, 13.0, bh, SEC_A, 'KV cache', 'secure heap,\n' + r'$n \leq 512$')
decision(cx, 47.0, 22.0, 11.0, RUN_A, 'KL monitor', 'CUSUM test')
terminator(94.5, 44.0, 13.0, 6.0, INK, 'ABORT')
delay(x0, 28.3, mw, 9.4, RUN_A, 'Sampler', 'constant-time\n' + r'slot $\Delta_t$ (p99)')
connector(x0, yB + bh / 2, '4', SEC_A)

arrow([(93.0, yA), (x0 + mw, yA)]); note(91.5, yA + 1.4, r'$k_t$', style='normal', fs=T)
arrow([(cx, yA - bh / 2), (cx, yB + bh / 2)])
arrow([(x0 + mw, yB), (93.5, yB)], both=True)
arrow([(cx, yB - bh / 2), (cx, 52.5)]); note(cx + 0.8, 54.8, r'$p_t$', ha='left', style='normal', fs=T)
arrow([(cx + 11.0, 47.0), (94.5, 47.0)]); note(92.4, 48.6, 'abort', fs=N - 0.5)
arrow([(cx, 41.5), (cx, 37.7)]); note(cx + 0.8, 39.6, 'continue', ha='left', fs=N - 0.5)
# autoregressive loop
arrow([(x0, 35.5), (67.0, 35.5), (67.0, yB), (x0, yB)], color=NOTE, lw=1.2, ms=11)
note(66.1, 47.5, 'next token', rotation=90, color=NOTE, fs=N - 0.5)

# E* crossing: only prompt-derived data entering the secure world
ax.plot([55.5, 61.0, 61.0, 61.4], [yD, yD, yA, yA], color=GREEN, lw=3.0, zorder=5, solid_joinstyle='miter')
data_io(63.5, yA, 4.6, 4.4, r'$E^\star$')
arrow([(65.9, yA), (x0, yA)], color=GREEN, lw=3.0, z=5, ms=14)
note(63.5, 79.6, 'ciphertext only', color=GREEN, fs=N - 0.5,
     bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none'))

# response back to the user
arrow([(x0, 29.6), (7.7, 29.6), (7.7, 40.0)], lw=1.8)
ax.text(36.0, 29.6, r'$\hat{y}$ (response)', ha='center', va='center', fontsize=S, color='white',
        fontweight='bold', zorder=7, bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.3', fc=INK, ec='none'))

# weights in / KV pages out (encrypted)
arrow([(53.5, 21.1), (108.0, 21.1), (108.0, yB), (106.5, yB)], color=GREEN, lw=1.4,
      ls=(0, (4, 2.5)))
ax.add_patch(FancyArrowPatch((60, 21.1), (53.5, 21.1), arrowstyle='-|>', mutation_scale=12, color=GREEN, lw=1.4,
                             zorder=3, shrinkA=0, shrinkB=0))
note(86.5, 18.6, r'$W$ in (hash-checked); KV pages out if $n > 512$', color=GREEN, fs=N)
note(86.5, 16.3, '(AES-GCM, counter in AAD)', color=GREEN, fs=N - 0.5)

# ============ adversary strip ================================================
ax.plot([1, 109], [13.0, 13.0], color='#9AA3AF', lw=1.0)
cells = [(r'$\mathcal{A}_{\mathrm{API}}$: outputs', 'DP substitution', SEC_A),
         (r'$\mathcal{A}_{\mathrm{mem}}$: runtime memory', 'encryption + TEE', SEC_A),
         (r'$\mathcal{A}_{\mathrm{kern}}$: sanitiser', 'residual exposure', RED),
         (r'$\mathcal{A}_{\mathrm{tim}}$: decode timing', 'constant-time slot', SEC_A),
         (r'$\mathcal{A}_{\mathrm{net}}$: network', 'local inference', SEC_A),
         (r'$\mathcal{A}_{\mathrm{phy}}$: physical', 'out of scope', NOTE)]
fig.canvas.draw(); R = fig.canvas.get_renderer(); inv = ax.transData.inverted()
for i, (a, b, c) in enumerate(cells):
    col, row = i % 3, i // 3
    xx = [2.0, 37.8, 77.5][col]
    yy = 10.3 - row * 3.6
    t1 = ax.text(xx, yy, a, ha='left', va='center', fontsize=S, color=INK)
    bb = t1.get_window_extent(R); xe = inv.transform((bb.x1, bb.y0))[0]
    ax.text(xe + 0.8, yy, r'$\rightarrow$ ' + b, ha='left', va='center', fontsize=S, color=c,
            style='italic' if c == NOTE else 'normal')

# legend
for lx, (ec, t) in zip([6, 38, 75], [(PRIV_A, 'Privacy layer (1, 2)'), (SEC_A, 'Secure execution (3, 4)'),
                                     (RUN_A, 'Runtime (monitor, slot)')]):
    ax.add_patch(Rectangle((lx, 1.4), 2.6, 2.0, fc='white', ec=ec, lw=1.8))
    ax.text(lx + 3.6, 2.4, t, va='center', fontsize=S, color=INK)

fig.savefig(os.path.join(OUT, 'fig2_architecture.png'), dpi=400, bbox_inches='tight', pad_inches=0.05,
            metadata={'Author': 'Sheikh Tahir Bakhsh', 'Title': 'fig2_architecture', 'Software': None})
print('wrote', os.path.join(OUT, 'fig2_architecture.png'))
