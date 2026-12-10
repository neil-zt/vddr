import numpy as np


"""
# Datasets, data generation written by Claude
"""

def nested_clusters(branching=(4, 4, 3), spreads=(12.0, 4.0, 1.5), noise=0.06,
                    points_per_leaf=60, dim=50, seed=0):
    """Clusters of clusters of clusters in R^dim (default: 4 x 4 x 3 = 48
    leaves of 60 points, 2,880 points in 50 dimensions).

    Each level places child centers around the parent at a typical distance
    spreads[level]; leaves are Gaussian blobs with per-coordinate std `noise`.
    Returns X (n x dim) and labels (n x levels), coarsest level first.
    """
    rng = np.random.default_rng(seed)
    centers, paths = [np.zeros(dim)], [()]
    for b, s in zip(branching, spreads):
        centers, paths = (
            [c + rng.normal(scale=s / np.sqrt(dim), size=dim) for c in centers for _ in range(b)],
            [p + (j,) for p in paths for j in range(b)])
    X = np.vstack([c + rng.normal(scale=noise, size=(points_per_leaf, dim)) for c in centers])
    paths = np.repeat(np.array(paths), points_per_leaf, axis=0)
    labels = np.zeros_like(paths)
    for level in range(paths.shape[1]):
        _, labels[:, level] = np.unique(paths[:, : level + 1], axis=0, return_inverse=True)
    perm = rng.permutation(len(X))
    return X[perm], labels[perm]


def swiss_roll_of_balls(spacing=4.0, ball_radius=0.5, points_per_ball=160,
                        height=20.0, turns=(1.5, 4.5), seed=0):
    """A Swiss roll (t cos t, h, t sin t) whose "dots" are small balls.

    Ball centers sit on the roll surface, `spacing` apart in arc length and
    in height; each ball has `points_per_ball` Gaussian points of radius
    about `ball_radius`. Zoomed out it is a 2D sheet; zoomed in, each dot is
    a ball. Returns X (n x 3) and labels (n x 3): strip, patch, ball.
    """
    rng = np.random.default_rng(seed)
    arc = lambda t: 0.5 * (t * np.sqrt(1 + t ** 2) + np.arcsinh(t))
    t_grid = np.linspace(turns[0] * np.pi, turns[1] * np.pi, 20000)
    s_grid = arc(t_grid)
    S, H = np.meshgrid(np.arange(s_grid[0] + spacing / 2, s_grid[-1], spacing),
                       np.arange(spacing / 2, height, spacing), indexing="ij")
    S, H = S.ravel(), H.ravel()
    t = np.interp(S, s_grid, t_grid)
    centers = np.column_stack([t * np.cos(t), H, t * np.sin(t)])

    s_frac, h_frac = (S - S.min()) / np.ptp(S), (H - H.min()) / max(np.ptp(H), 1e-12)
    strip = np.minimum((s_frac * 4).astype(int), 3)
    patch = np.minimum((s_frac * 8).astype(int), 7) * 2 + np.minimum((h_frac * 2).astype(int), 1)
    per_ball = np.column_stack([strip, patch, np.arange(len(S))])

    m = points_per_ball
    X = np.repeat(centers, m, axis=0) + rng.normal(scale=ball_radius / np.sqrt(3),
                                                   size=(len(centers) * m, 3))
    labels = np.repeat(per_ball, m, axis=0)
    perm = rng.permutation(len(X))
    return X[perm], labels[perm]


def mnist(n=10000, n_components=50, seed=0):
    """A random sample of n MNIST digits, pixels scaled to [0, 1] and reduced
    to n_components by PCA. Downloads once (about 15 MB) to ~/scikit_learn_data.
    Returns X and labels (n x 1, the digit)."""
    from sklearn.datasets import fetch_openml
    from sklearn.decomposition import PCA

    data = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    pick = np.random.default_rng(seed).choice(len(data.data), size=n, replace=False)
    pixels = data.data[pick].astype(float) / 255.0
    X = PCA(n_components=n_components, random_state=seed).fit_transform(pixels)
    return X, data.target[pick].astype(int)[:, None]


def load_dataset(name):
    """Returns (X, labels)."""
    if name == "nested":
        return nested_clusters()
    if name == "swiss":
        return swiss_roll_of_balls()
    if name == "mnist":
        return mnist()
    raise ValueError(f"unknown dataset {name!r}: use nested, swiss or mnist")


"""
# Window viewer
"""

def window_viewer(render, Y0, colors):

    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider

    home = Y0.mean(axis=0)
    state = {"c": home.copy(), "log_z": 0.0, "static": False}

    fig = plt.figure(figsize=(7, 8))
    ax = fig.add_axes([0.05, 0.2, 0.9, 0.75])
    yaw = Slider(fig.add_axes([0.15, 0.1, 0.7, 0.03]), "yaw", -np.pi, np.pi, valinit=0.3)
    pitch = Slider(fig.add_axes([0.15, 0.05, 0.7, 0.03]), "pitch", -np.pi / 2, np.pi / 2,
                   valinit=-0.4)
    scat = ax.scatter(*np.zeros((2, len(Y0))), c=colors, s=4, cmap="tab20", linewidths=0)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[])

    def redraw(*_):
        z = float(np.exp(state["log_z"]))
        state["V"] = render(state["c"], z, yaw.val, pitch.val, state["static"])
        scat.set_offsets(state["V"])
        ax.set_title(f"{'static Y0' if state['static'] else 'ours (Psi)'}   z = {z:.2f}")
        fig.canvas.draw_idle()

    def on_scroll(event):
        state["log_z"] = float(np.clip(state["log_z"] + 0.15 * event.step, -1.0, 6.0))
        redraw()

    def on_click(event):
        if event.inaxes is ax and event.xdata is not None:
            i = int(np.argmin(((state["V"] - [event.xdata, event.ydata]) ** 2).sum(axis=1)))
            state["c"] = Y0[i].copy()
            redraw()

    yaw.on_changed(redraw)
    pitch.on_changed(redraw)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig._widgets = (yaw, pitch)     # keep the sliders alive with the figure
    redraw()

    plt.show()
    return fig
