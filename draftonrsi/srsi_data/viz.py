"""Render episodes with the standard ARC palette (matplotlib, Agg)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

ARC_RGB = [(0, 0, 0), (30, 147, 255), (249, 60, 49), (79, 204, 48), (255, 220, 0),
           (153, 153, 153), (229, 58, 163), (255, 137, 27), (135, 216, 241), (146, 18, 49)]
CMAP = ListedColormap([(r / 255, g / 255, b / 255) for r, g, b in ARC_RGB])


def draw(ax, g, title=None):
    g = np.asarray(g)
    ax.imshow(g, cmap=CMAP, vmin=0, vmax=9, interpolation="nearest")
    h, w = g.shape
    ax.set_xticks(np.arange(-.5, w, 1), minor=True); ax.set_yticks(np.arange(-.5, h, 1), minor=True)
    ax.grid(which="minor", color="#555", lw=0.3); ax.tick_params(which="both", length=0)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=6)


def render_episode(demos, queries, targets, path, title=""):
    """demos: [(in,out)], queries: [in], targets: [out] (drawn with a 'TARGET' label)."""
    rows = len(demos) + len(queries)
    fig, axes = plt.subplots(2, rows, figsize=(1.3 * rows, 3.0), squeeze=False)
    for j, (a, b) in enumerate(demos):
        draw(axes[0, j], a, f"demo {j} in {a.shape[0]}x{a.shape[1]}"); draw(axes[1, j], b, "demo out")
    for k, q in enumerate(queries):
        j = len(demos) + k
        draw(axes[0, j], q, f"QUERY {k} {q.shape[0]}x{q.shape[1]}")
        draw(axes[1, j], targets[k], "target (hidden)")
    fig.suptitle(title, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
