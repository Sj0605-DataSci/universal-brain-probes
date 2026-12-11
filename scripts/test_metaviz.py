import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import metaviz as M
pos = np.load(os.path.join(os.path.dirname(__file__), "..", "cache", "uhd_pos_registered_head.npy"))
rng = np.random.default_rng(0)
# placeholder r: smooth blob over the grid + noise
c = pos[np.argmin(pos[:, 1])] * 0 + pos.mean(0) + np.array([0, 0.02, -0.01])
r = 0.12 * np.exp(-np.sum((pos - c) ** 2, 1) / (2 * 0.02 ** 2)) + rng.normal(0, 0.015, len(pos))
t = np.arange(-2, 4.01, 0.25)
bump = lambda a, w: a * np.exp(-(t - 0.3) ** 2 / (2 * w ** 2))
panels = []
for cond in ("overt", "minimallyovert", "covert"):
    img = M.brain_image(pos, r, M.PALETTE[cond])
    m = bump(0.15, 0.5); panels.append(dict(cond=cond, brain=img, t=t, ubm=(m, m - 0.02, m + 0.02), raw=bump(0.1, 0.5), sub="placeholder data"))
M.compose(panels, os.path.join(os.path.dirname(__file__), "..", "figs", "metaviz_test.png"), title="Intent to speak")
print("ok")
