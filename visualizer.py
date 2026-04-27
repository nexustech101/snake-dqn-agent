"""
Neural Network Visualizer for Snake DQN.

Opens a separate pygame window showing live network internals:
  • Input layer   — 11 labeled nodes, filled by current state values
  • Hidden layers — 256-node activation heat strips
  • Output layer  — Q-value bars with action labels, chosen action highlighted
  • Weight panels — L1-normalised weight matrix heatmap per layer transition
  • Stats sidebar — episode, score, ε, avg loss, steps/s

Integration (trainer.py training loop):
  viz = NetworkVisualizer(agent)
  viz.open()
  ...
  obs, reward, done = env.step(action)
  viz.update(obs, action, stats)   # stats dict — see NetworkVisualizer.update()
  ...
  viz.close()

Controls:
  W   toggle weight matrix panel
  A   toggle activation flow arrows
  ESC close visualizer window
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any

import numpy as np
import pygame
import torch
import torch.nn as nn

from dqn_agent import DQNAgent


# ── palette ───────────────────────────────────────────────────────────────────

BG          = (10,  11,  14)
PANEL_BG    = (16,  18,  22)
BORDER      = (32,  36,  44)
TEXT_PRI    = (220, 222, 226)
TEXT_SEC    = (100, 105, 115)
TEXT_DIM    = (55,  60,  70)
ACCENT_A    = (230, 90,  55)   # warm — positive activations / food
ACCENT_B    = (55,  150, 220)  # cool  — negative activations
ACCENT_G    = (90,  200, 110)  # green — chosen action
CHOSEN_HL   = (50,  56,  38)   # chosen action background
WEIGHT_POS  = (220, 120, 60)
WEIGHT_NEG  = (60,  120, 220)
GRID_LINE   = (22,  26,  33)

INPUT_LABELS = [
    "danger  straight",
    "danger  right",
    "danger  left",
    "dir  ←",
    "dir  →",
    "dir  ↑",
    "dir  ↓",
    "food  left",
    "food  right",
    "food  above",
    "food  below",
]

ACTION_LABELS = ["straight", "turn right", "turn left"]

W, H       = 1040, 660
STRIP_W    = 18     # width of each hidden-layer heat strip
SIDEBAR_W  = 220    # right stats panel

# Layout X anchors
X_INPUT    = 58
X_H1       = 240
X_H2       = 290
X_OUTPUT   = 460
X_WGT      = 560    # weight matrix panels start
X_STATS    = W - SIDEBAR_W


# ── helpers ───────────────────────────────────────────────────────────────────

def _norm_color(val: float, vmin: float = -1.0, vmax: float = 1.0) -> tuple[int, int, int]:
    """Map a scalar to a warm/cool colour gradient through near-black at zero."""
    t = max(-1.0, min(1.0, val / max(abs(vmin), abs(vmax), 1e-9)))
    if t > 0:
        r = int(ACCENT_A[0] * t)
        g = int(ACCENT_A[1] * t)
        b = int(ACCENT_A[2] * t)
    else:
        r = int(ACCENT_B[0] * -t)
        g = int(ACCENT_B[1] * -t)
        b = int(ACCENT_B[2] * -t)
    return (max(6, r), max(6, g), max(6, b))


def _lerp_color(a: tuple, b: tuple, t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))  # type: ignore[return-value]


def _activation_hook(storage: list):
    def hook(_module, _inp, output):
        storage.clear()
        storage.append(output.detach().cpu().float())
    return hook


# ── main class ────────────────────────────────────────────────────────────────

class NetworkVisualizer:
    """
    Standalone pygame visualizer for a DQNAgent's policy network.

    Call update() every environment step (or every N steps) from your
    training loop. The window is non-blocking — it processes its own
    events internally.
    """

    def __init__(
        self,
        agent: DQNAgent,
        title:     str = "Snake DQN — Network Visualizer",
        fps:       int = 30,
        scale:     int = 1,
    ) -> None:
        self.agent    = agent
        self.title    = title
        self.fps      = fps
        self._open    = False
        self._screen  : pygame.Surface | None = None
        self._clock   : pygame.time.Clock | None = None

        # runtime state
        self._state    : np.ndarray | None = None
        self._action   : int = 0
        self._q_vals   : np.ndarray = np.zeros(3)
        self._stats    : dict[str, Any] = {}
        self._activations: dict[str, list] = {}
        self._hooks    : list = []
        self._show_weights = True
        self._show_arrows  = True

        # loss history for sparkline
        self._loss_hist: deque[float] = deque(maxlen=200)
        self._score_hist: deque[int]  = deque(maxlen=200)

        # timing
        self._last_render = 0.0
        self._step_times:  deque[float] = deque(maxlen=60)
        self._last_step   = time.time()

        # font cache — populated in open()
        self._fonts: dict[str, pygame.font.Font] = {}

    # ── public ──────────────────────────────────────────────────────────────

    def open(self) -> None:
        """Open the visualizer window. Safe to call multiple times."""
        if self._open:
            return
        if not pygame.get_init():
            pygame.init()
        self._screen = pygame.display.set_mode(
            (W, H), pygame.NOFRAME | pygame.SHOWN, display=0
        )
        pygame.display.set_caption(self.title)
        self._clock  = pygame.time.Clock()
        self._open   = True

        # fonts
        mono = "monospace"
        self._fonts = {
            "xs":  pygame.font.SysFont(mono, 10),
            "sm":  pygame.font.SysFont(mono, 12),
            "md":  pygame.font.SysFont(mono, 13),
            "lg":  pygame.font.SysFont(mono, 16, bold=True),
            "xl":  pygame.font.SysFont(mono, 22, bold=True),
        }

        self._attach_hooks()

    def close(self) -> None:
        """Detach hooks and close the window."""
        self._detach_hooks()
        self._open = False
        # Don't call pygame.quit() — the game window uses the same init.

    def update(
        self,
        state:  np.ndarray,
        action: int,
        stats:  dict[str, Any] | None = None,
    ) -> bool:
        """
        Feed the latest step data and re-render.

        stats keys (all optional):
          episode     int
          score       int
          epsilon     float
          loss        float | None
          total_steps int
          best_score  int
          avg100      float
        Returns False if the user has closed the window.
        """
        if not self._open:
            return False

        now = time.time()
        self._step_times.append(now - self._last_step)
        self._last_step = now

        self._state  = state
        self._action = action
        self._stats  = stats or {}

        loss = self._stats.get("loss")
        if loss is not None:
            self._loss_hist.append(float(loss))
        score = self._stats.get("score")
        if score is not None:
            self._score_hist.append(int(score))

        # Run a forward pass to populate activation hooks
        with torch.no_grad():
            t = torch.tensor(state, dtype=torch.float32,
                             device=self.agent.device).unsqueeze(0)
            q = self.agent.policy_net(t)
        self._q_vals = q.squeeze().cpu().numpy()

        # Throttle to target FPS
        if now - self._last_render < 1.0 / self.fps:
            self._handle_events()
            return self._open

        self._last_render = now
        self._render()
        return self._open

    # ── hooks ────────────────────────────────────────────────────────────────

    def _attach_hooks(self) -> None:
        """Register forward hooks on every ReLU layer to capture activations."""
        self._activations.clear()
        self._hooks.clear()
        relu_idx = 0
        for module in self.agent.policy_net.modules():
            if isinstance(module, nn.ReLU):
                key = f"relu_{relu_idx}"
                storage: list = []
                self._activations[key] = storage
                h = module.register_forward_hook(_activation_hook(storage))
                self._hooks.append(h)
                relu_idx += 1

    def _detach_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ── rendering ────────────────────────────────────────────────────────────

    def _render(self) -> None:
        assert self._screen is not None
        surf = self._screen
        surf.fill(BG)
        self._draw_grid(surf)
        self._draw_title(surf)
        self._draw_network(surf)
        self._draw_weight_panels(surf)
        self._draw_stats_panel(surf)
        pygame.display.flip()
        self._handle_events()

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.close()
                elif event.key == pygame.K_w:
                    self._show_weights = not self._show_weights
                elif event.key == pygame.K_a:
                    self._show_arrows = not self._show_arrows

    def _draw_grid(self, surf: pygame.Surface) -> None:
        for x in range(0, W, 40):
            pygame.draw.line(surf, GRID_LINE, (x, 0), (x, H))
        for y in range(0, H, 40):
            pygame.draw.line(surf, GRID_LINE, (0, y), (W, y))

    def _draw_title(self, surf: pygame.Surface) -> None:
        font = self._fonts["lg"]
        ep   = self._stats.get("episode", 0)
        sc   = self._stats.get("score", 0)
        eps  = self._stats.get("epsilon", 0.0)
        lbl  = f"Snake DQN  ·  ep {ep}  ·  score {sc}  ·  ε {eps:.4f}"
        t    = font.render(lbl, True, TEXT_PRI)
        surf.blit(t, (X_INPUT, 12))

        hint = self._fonts["xs"].render(
            "W weight panels  ·  A arrows  ·  ESC close", True, TEXT_DIM)
        surf.blit(hint, (X_INPUT, 30))

    # ── network diagram ──────────────────────────────────────────────────────

    def _draw_network(self, surf: pygame.Surface) -> None:
        state = self._state if self._state is not None else np.zeros(11)

        # Collect activation data
        acts = list(self._activations.values())
        h1   = acts[0][0].numpy().squeeze() if len(acts) > 0 and acts[0] else np.zeros(256)
        h2   = acts[1][0].numpy().squeeze() if len(acts) > 1 and acts[1] else np.zeros(256)

        y_top    = 54
        net_h    = H - 120
        n_inputs = len(INPUT_LABELS)
        row_h    = net_h / (n_inputs - 1)

        # Y centres for input nodes
        input_ys = [int(y_top + i * row_h) for i in range(n_inputs)]
        # Y centre of the strip blocks
        output_ys = [int(y_top + i * (net_h / 2)) for i in range(3)]

        # ── arrows: input → h1 ──────────────────────────────────────────────
        if self._show_arrows:
            try:
                w1 = self.agent.policy_net.net[0].weight.detach().cpu().numpy()  # (256, 11)
                for j, iy in enumerate(input_ys):
                    mag = float(np.abs(w1[:, j]).mean())
                    val = float(state[j])
                    alpha = int(min(180, mag * 600))
                    if alpha < 8:
                        continue
                    col = _lerp_color(BORDER, ACCENT_A if val > 0 else ACCENT_B,
                                      min(1.0, mag * 4))
                    pygame.draw.line(surf, col,
                                     (X_INPUT + 8, iy),
                                     (X_H1 - 2, H // 2), 1)
            except Exception:
                pass

        # ── input nodes ─────────────────────────────────────────────────────
        fn = self._fonts["sm"]
        for i, (y, label) in enumerate(zip(input_ys, INPUT_LABELS)):
            val     = float(state[i]) if self._state is not None else 0.0
            col     = ACCENT_A if val > 0.5 else BORDER
            filled  = val > 0.5
            pygame.draw.circle(surf, col, (X_INPUT, y), 7, 0 if filled else 1)
            lbl_surf = fn.render(label, True, TEXT_PRI if filled else TEXT_SEC)
            surf.blit(lbl_surf, (X_INPUT - lbl_surf.get_width() - 12, y - 6))

        # ── hidden layer 1 heat strip ────────────────────────────────────────
        self._draw_activation_strip(surf, h1, X_H1, y_top, STRIP_W, net_h, "h1")

        # ── arrows: h1 → h2 (skip for visual clarity) ───────────────────────
        if self._show_arrows:
            for x in range(0, STRIP_W, 4):
                sx = X_H1 + x
                val = float(h1[int(x / STRIP_W * len(h1))])
                col = _norm_color(val)
                pygame.draw.line(surf, col, (sx, y_top + net_h // 2),
                                 (X_H2, H // 2), 1)

        # ── hidden layer 2 heat strip ────────────────────────────────────────
        self._draw_activation_strip(surf, h2, X_H2, y_top, STRIP_W, net_h, "h2")

        # ── arrows: h2 → output ─────────────────────────────────────────────
        if self._show_arrows:
            try:
                w_out = self.agent.policy_net.net[4].weight.detach().cpu().numpy()  # (3, 256)
                for k, oy in enumerate(output_ys):
                    mag = float(np.abs(w_out[k]).mean())
                    col = _lerp_color(BORDER, ACCENT_G if k == self._action else ACCENT_A,
                                      min(1.0, mag * 8))
                    pygame.draw.line(surf, col,
                                     (X_H2 + STRIP_W + 2, H // 2),
                                     (X_OUTPUT - 2, oy), 1)
            except Exception:
                pass

        # ── output Q-value bars ──────────────────────────────────────────────
        self._draw_qvalue_bars(surf, output_ys, y_top, net_h)

    def _draw_activation_strip(
        self,
        surf:  pygame.Surface,
        acts:  np.ndarray,
        x:     int,
        y_top: int,
        w:     int,
        h:     int,
        label: str,
    ) -> None:
        n      = len(acts)
        vmax   = max(float(np.abs(acts).max()), 1e-6)
        pix_h  = max(1, h // n)

        for i, v in enumerate(acts):
            col = _norm_color(float(v), vmin=-vmax, vmax=vmax)
            y   = y_top + int(i * h / n)
            pygame.draw.rect(surf, col, (x, y, w, pix_h + 1))

        # border
        pygame.draw.rect(surf, BORDER, (x - 1, y_top - 1, w + 2, h + 2), 1)

        # label
        lf = self._fonts["xs"]
        lt = lf.render(label, True, TEXT_DIM)
        surf.blit(lt, (x + (w - lt.get_width()) // 2, y_top + h + 4))

        # stats
        mean_act = float(np.mean(acts > 0) * 100)
        st = lf.render(f"{mean_act:.0f}%", True, TEXT_DIM)
        surf.blit(st, (x + (w - st.get_width()) // 2, y_top + h + 15))

    def _draw_qvalue_bars(
        self,
        surf:     pygame.Surface,
        ys:       list[int],
        y_top:    int,
        net_h:    int,
    ) -> None:
        q      = self._q_vals
        qmin   = float(q.min())
        qmax   = float(q.max())
        qrange = max(qmax - qmin, 1e-6)
        max_bw = 80
        fn     = self._fonts["sm"]
        fxs    = self._fonts["xs"]

        # Section label
        lbl = self._fonts["md"].render("Q-values", True, TEXT_SEC)
        surf.blit(lbl, (X_OUTPUT, y_top - 18))

        for i, (y, label) in enumerate(zip(ys, ACTION_LABELS)):
            chosen   = i == self._action
            bar_w    = int(max_bw * (q[i] - qmin) / qrange)
            bg_col   = CHOSEN_HL if chosen else PANEL_BG
            bar_col  = ACCENT_G  if chosen else (60, 80, 100)

            # row background
            pygame.draw.rect(surf, bg_col, (X_OUTPUT, y - 14, 200, 28))
            pygame.draw.rect(surf, BORDER,  (X_OUTPUT, y - 14, 200, 28), 1)

            # bar
            if bar_w > 0:
                pygame.draw.rect(surf, bar_col, (X_OUTPUT + 2, y - 10, bar_w, 20))

            # text
            action_t = fn.render(label, True, TEXT_PRI if chosen else TEXT_SEC)
            qval_t   = fn.render(f"{q[i]:+.3f}", True, TEXT_PRI if chosen else TEXT_DIM)
            surf.blit(action_t, (X_OUTPUT + 4,          y - 6))
            surf.blit(qval_t,   (X_OUTPUT + max_bw + 8, y - 6))

            if chosen:
                marker = fn.render("▶", True, ACCENT_G)
                surf.blit(marker, (X_OUTPUT + 160, y - 6))

    # ── weight panels ────────────────────────────────────────────────────────

    def _draw_weight_panels(self, surf: pygame.Surface) -> None:
        if not self._show_weights:
            lbl = self._fonts["sm"].render(
                "W  show weights", True, TEXT_DIM)
            surf.blit(lbl, (X_WGT + 4, H // 2 - 8))
            return

        try:
            layers = [
                m for m in self.agent.policy_net.modules()
                if isinstance(m, nn.Linear)
            ]
        except Exception:
            return

        panel_titles = ["in → h1", "h1 → h2", "h2 → out"]
        panel_h      = (H - 80) // len(layers)
        panel_w      = X_STATS - X_WGT - 24

        title_f = self._fonts["xs"]
        lbl_hdr = self._fonts["md"].render("weight matrices", True, TEXT_SEC)
        surf.blit(lbl_hdr, (X_WGT + 4, 12))

        for li, (layer, title) in enumerate(zip(layers, panel_titles)):
            y0   = 44 + li * panel_h
            y1   = y0 + panel_h - 12
            ph   = y1 - y0 - 18
            pw   = panel_w

            w_np  = layer.weight.detach().cpu().float().numpy()  # (out, in)
            # Downsample to panel size using mean pooling
            h_bins = min(ph, w_np.shape[0])
            w_bins = min(pw, w_np.shape[1])
            downsampled = self._downsample_matrix(w_np, h_bins, w_bins)
            vmax = float(np.abs(downsampled).max()) + 1e-6

            for ry in range(h_bins):
                for rx in range(w_bins):
                    v    = float(downsampled[ry, rx])
                    t    = v / vmax
                    col  = (
                        _lerp_color(BG, WEIGHT_POS, t)  if t > 0 else
                        _lerp_color(BG, WEIGHT_NEG, -t)
                    )
                    px = X_WGT + int(rx * pw / w_bins)
                    py = y0 + 18 + int(ry * ph / h_bins)
                    pw2 = max(1, int(pw / w_bins))
                    ph2 = max(1, int(ph / h_bins))
                    pygame.draw.rect(surf, col, (px, py, pw2 + 1, ph2 + 1))

            # border + title
            pygame.draw.rect(surf, BORDER, (X_WGT, y0 + 18, pw, ph), 1)
            tl = title_f.render(
                f"{title}  {w_np.shape[1]}×{w_np.shape[0]}", True, TEXT_SEC)
            surf.blit(tl, (X_WGT + 2, y0 + 2))

            # colour legend
            leg_y = y0 + ph + 22
            for rx in range(pw):
                t   = (rx / pw) * 2 - 1
                col = (_lerp_color(BG, WEIGHT_NEG, -t) if t < 0
                       else _lerp_color(BG, WEIGHT_POS, t))
                pygame.draw.line(surf, col, (X_WGT + rx, leg_y),
                                 (X_WGT + rx, leg_y + 4))

            n_lbl = title_f.render("−", True, WEIGHT_NEG)
            p_lbl = title_f.render("+", True, WEIGHT_POS)
            surf.blit(n_lbl, (X_WGT, leg_y + 5))
            surf.blit(p_lbl, (X_WGT + pw - 6, leg_y + 5))

    @staticmethod
    def _downsample_matrix(mat: np.ndarray, rows: int, cols: int) -> np.ndarray:
        """Mean-pool a 2D weight matrix to (rows, cols) for display."""
        out = np.zeros((rows, cols), dtype=np.float32)
        r_bins = np.array_split(np.arange(mat.shape[0]), rows)
        c_bins = np.array_split(np.arange(mat.shape[1]), cols)
        for ri, rb in enumerate(r_bins):
            if len(rb) == 0:
                continue
            for ci, cb in enumerate(c_bins):
                if len(cb) == 0:
                    continue
                out[ri, ci] = mat[np.ix_(rb, cb)].mean()
        return out

    # ── stats panel ──────────────────────────────────────────────────────────

    def _draw_stats_panel(self, surf: pygame.Surface) -> None:
        # Background
        pygame.draw.rect(surf, PANEL_BG, (X_STATS, 0, SIDEBAR_W, H))
        pygame.draw.line(surf, BORDER, (X_STATS, 0), (X_STATS, H), 1)

        fn_lg = self._fonts["lg"]
        fn_md = self._fonts["md"]
        fn_sm = self._fonts["sm"]
        fn_xs = self._fonts["xs"]

        s    = self._stats
        rows = [
            ("episode",  str(s.get("episode",     "—"))),
            ("score",    str(s.get("score",        "—"))),
            ("best",     str(s.get("best_score",   "—"))),
            ("avg 100",  f"{s.get('avg100', 0.0):.2f}"),
            ("epsilon",  f"{s.get('epsilon', 0.0):.4f}"),
            ("steps",    f"{s.get('total_steps', 0):,}"),
        ]

        y = 16
        title = fn_lg.render("stats", True, TEXT_PRI)
        surf.blit(title, (X_STATS + 12, y))
        y += 30

        pygame.draw.line(surf, BORDER, (X_STATS + 8, y), (W - 8, y))
        y += 10

        for label, val in rows:
            lb = fn_xs.render(label.upper(), True, TEXT_DIM)
            vb = fn_md.render(val,           True, TEXT_PRI)
            surf.blit(lb, (X_STATS + 12, y))
            surf.blit(vb, (W - vb.get_width() - 12, y))
            y += 22

        y += 6
        pygame.draw.line(surf, BORDER, (X_STATS + 8, y), (W - 8, y))
        y += 10

        # steps/s
        if self._step_times:
            sps = int(1.0 / (sum(self._step_times) / len(self._step_times) + 1e-9))
            lb2 = fn_xs.render("STEPS/S", True, TEXT_DIM)
            v2  = fn_md.render(f"{sps:,}",  True, TEXT_PRI)
            surf.blit(lb2, (X_STATS + 12, y))
            surf.blit(v2,  (W - v2.get_width() - 12, y))
            y += 22

        # Current action
        y += 6
        pygame.draw.line(surf, BORDER, (X_STATS + 8, y), (W - 8, y))
        y += 10
        lb3 = fn_xs.render("ACTION", True, TEXT_DIM)
        surf.blit(lb3, (X_STATS + 12, y))
        y += 16
        act_name = ACTION_LABELS[self._action] if 0 <= self._action < 3 else "—"
        at = fn_md.render(act_name, True, ACCENT_G)
        surf.blit(at, (X_STATS + 12, y))
        y += 26

        pygame.draw.line(surf, BORDER, (X_STATS + 8, y), (W - 8, y))
        y += 10

        # Loss sparkline
        lb4 = fn_xs.render("LOSS", True, TEXT_DIM)
        surf.blit(lb4, (X_STATS + 12, y))
        y += 14
        self._draw_sparkline(surf, list(self._loss_hist), X_STATS + 8, y,
                             SIDEBAR_W - 16, 50, ACCENT_A)
        y += 56

        # Score sparkline
        lb5 = fn_xs.render("SCORE / EP", True, TEXT_DIM)
        surf.blit(lb5, (X_STATS + 12, y))
        y += 14
        self._draw_sparkline(surf, [float(v) for v in self._score_hist],
                             X_STATS + 8, y, SIDEBAR_W - 16, 50, ACCENT_G)
        y += 60

        # Activation density bars (% neurons active per layer)
        lb6 = fn_xs.render("ACTIVATION DENSITY", True, TEXT_DIM)
        surf.blit(lb6, (X_STATS + 12, y))
        y += 14
        acts_list = list(self._activations.values())
        for li, (layer_acts, lname) in enumerate(zip(acts_list, ["h1", "h2"])):
            if layer_acts:
                density = float(np.mean(layer_acts[0].numpy() > 0))
                bw      = int((SIDEBAR_W - 24) * density)
                col     = _lerp_color(ACCENT_B, ACCENT_A, density)
                pygame.draw.rect(surf, PANEL_BG, (X_STATS + 8, y, SIDEBAR_W - 16, 12))
                pygame.draw.rect(surf, col,      (X_STATS + 8, y, bw, 12))
                pygame.draw.rect(surf, BORDER,   (X_STATS + 8, y, SIDEBAR_W - 16, 12), 1)
                lb = fn_xs.render(f"{lname}  {density*100:.0f}%", True, TEXT_DIM)
                surf.blit(lb, (X_STATS + 10, y + 1))
                y += 16

    @staticmethod
    def _draw_sparkline(
        surf:  pygame.Surface,
        data:  list[float],
        x:     int,
        y:     int,
        w:     int,
        h:     int,
        color: tuple,
    ) -> None:
        if len(data) < 2:
            pygame.draw.rect(surf, PANEL_BG, (x, y, w, h))
            pygame.draw.rect(surf, BORDER,   (x, y, w, h), 1)
            return

        pygame.draw.rect(surf, PANEL_BG, (x, y, w, h))
        pygame.draw.rect(surf, BORDER,   (x, y, w, h), 1)

        mn  = min(data)
        mx  = max(data)
        rng = max(mx - mn, 1e-6)

        pts = [
            (
                x + int(i * w / (len(data) - 1)),
                y + h - 2 - int((v - mn) / rng * (h - 4)),
            )
            for i, v in enumerate(data)
        ]
        if len(pts) >= 2:
            pygame.draw.lines(surf, color, False, pts, 1)

        # Latest value label
        last = data[-1]
        lf   = pygame.font.SysFont("monospace", 10)
        lt   = lf.render(f"{last:.4f}" if last < 1 else f"{last:.1f}", True, TEXT_DIM)
        surf.blit(lt, (x + w - lt.get_width() - 2, y + 1))