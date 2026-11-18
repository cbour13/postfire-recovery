"""Figures for the model comparison (model_*.png in the folder the caller names).

Colors are the dataviz reference palette's first four categorical slots in
fixed order (severity, logistic, logistic_l2, hgb), on its light chart
surface; lines are direct-labeled because two of the slots sit below 3:1
contrast. Predicted risk on the map uses its single-hue blue ramp.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

COLOR = {"severity": "#2a78d6", "logistic": "#eb6834", "logistic_l2": "#1baf7a",
         "hgb": "#eda100"}
NAME = {"severity": "Severity only", "logistic": "Logistic", "logistic_l2": "L2 logistic",
        "hgb": "Gradient boosting"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = ("#fcfcfb", "#0b0b0b", "#52514e", "#898781",
                                         "#e1e0d9", "#c3c2b7")
SLOW, NOT_SLOW = "#eb6834", "#c3c2b7"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
SPLIT_TITLE = {"all": "All fires", "forest": "Forest fires", "shrubland": "Shrubland fires"}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _figure(nrows, ncols, size):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax in axes.ravel():
        _style(ax)
    return fig, axes


def _label_ends(ax, xs, ys_by_model):
    """Direct labels at the right end, nudged apart so they don't collide.
    Keys are model names, or "random" for the baseline."""
    items = sorted(((ys[-1], m) for m, ys in ys_by_model.items()), reverse=True)
    lo, hi = ax.get_ylim()
    gap = 0.045 * (hi - lo)
    placed = []
    for y, m in items:
        y_txt = y
        for p in placed:
            if abs(y_txt - p) < gap:
                y_txt = p - gap
        placed.append(y_txt)
        ax.annotate(NAME.get(m, "Random"), (xs[-1], y), xytext=(xs[-1] + 2, y_txt),
                    color=INK2 if m in NAME else MUTED, fontsize=8, va="center",
                    arrowprops=dict(arrowstyle="-", color=COLOR.get(m, MUTED), lw=0.8))


def _legend(ax, models, **kw):
    """A legend only when there is more than one model (one series needs none)."""
    if len(models) > 1:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK2, **kw)


def _one_model(models):
    return f" ({NAME[models[0]]})" if len(models) == 1 else ""


def recall_curve(curves, path, models):
    """curves: split -> DataFrame (budget, model -> mean recall, model_lo, model_hi)."""
    fig, axes = _figure(1, 3, (13, 4.4))
    for ax, (split, t) in zip(axes[0], curves.items()):
        xs = t["budget"].to_numpy() * 100
        ax.plot(xs, xs / 100, color=MUTED, lw=1.5, ls="--", zorder=1)
        for m in models:
            ax.plot(xs, t[m], color=COLOR[m], lw=2, marker="o", ms=4, zorder=3)
        ax.set_xlim(xs[0] - 1, xs[-1] + 16)
        ax.set_ylim(0, max(0.8, float(np.nanmax(t[list(models)].to_numpy())) + 0.05))
        _label_ends(ax, xs, {**{m: t[m].to_numpy() for m in models}, "random": xs / 100})
        ax.set_title(SPLIT_TITLE[split], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Budget: share of each fire's burned area treated (%)", color=INK2,
                      fontsize=9)
    axes[0][0].set_ylabel("Share of slow area caught (held-out fires)", color=INK2, fontsize=9)
    handles = [plt.Line2D([], [], color=COLOR[m], lw=2, marker="o", ms=4, label=NAME[m])
               for m in models] + [plt.Line2D([], [], color=MUTED, lw=1.5, ls="--",
                                              label="Random")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.suptitle("Budget recall on fires the model never saw (mean of 30 folds)", color=INK,
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def calibration(bins, per_fire, path, models):
    """bins: split -> model -> DataFrame(mean_risk, observed); per_fire: DataFrame
    (model, veg_group, intercept, slope)."""
    fig, axes = _figure(2, 3, (13, 8.2))
    for j, split in enumerate(("all", "forest", "shrubland")):
        ax = axes[0][j]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls="--")
        for m in models:
            b = bins[split][m]
            ax.plot(b["mean_risk"], b["observed"], color=COLOR[m], lw=2, marker="o", ms=5,
                    label=NAME[m])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{SPLIT_TITLE[split]}: reliability", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Predicted risk (bin mean)", color=INK2, fontsize=9)
        ax.set_ylabel("Observed slow share", color=INK2, fontsize=9)
        _legend(ax, models, loc="upper left")
        ax2 = axes[1][j]
        ax2.axhline(1, color=MUTED, lw=1, ls="--")
        ax2.axvline(0, color=MUTED, lw=1, ls="--")
        sub = per_fire if split == "all" else per_fire[per_fire["veg_group"] == split]
        for m in models:
            s = sub[sub["model"] == m]
            ax2.scatter(s["intercept"], s["slope"], s=36, color=COLOR[m], edgecolor=SURFACE,
                        linewidth=1.5, label=NAME[m], zorder=3)
        ax2.set_title(f"{SPLIT_TITLE[split]}: per fire", color=INK, fontsize=11, loc="left")
        ax2.set_xlabel("Calibration intercept (0 = right on average)", color=INK2, fontsize=9)
        ax2.set_ylabel("Calibration slope (1 = right spread)", color=INK2, fontsize=9)
        _legend(ax2, models)
    fig.suptitle(f"Calibration of held-out predictions{_one_model(models)} (5 repeats; 10 bins "
                 "of equal weight; one dot per fire)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def importance(table, path, models):
    """table: model, feature, split, importance (mean over folds), sd."""
    splits = ("all", "forest", "shrubland")
    feats = (table[(table["split"] == "all")].groupby("feature")["importance"].max()
             .sort_values().index.tolist())
    fig, axes = _figure(1, 3, (13, 4.8))
    h = 0.8 / len(models)
    for ax, split in zip(axes[0], splits):
        for i, m in enumerate(models):
            t = table[(table["split"] == split) & (table["model"] == m)].set_index("feature")
            y = np.arange(len(feats)) + (i - (len(models) - 1) / 2) * h
            vals = t["importance"].reindex(feats).to_numpy()
            ax.barh(y, vals, height=h * 0.9, color=COLOR[m], label=NAME[m])
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(np.arange(len(feats)))
        ax.set_yticklabels(feats, fontsize=9, color=INK2)
        ax.set_title(SPLIT_TITLE[split], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Drop in main score when shuffled", color=INK2, fontsize=9)
    _legend(axes[0][0], models, loc="lower right")
    fig.suptitle(f"Permutation importance on held-out folds{_one_model(models)} (within fire; "
                 "fire-level features across fires)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def pdp(dist, sev, path, models):
    """dist: split -> DataFrame(value, model...); sev: split -> DataFrame(class, model...).
    Both rows of a column share one y-axis from 0, so the two effects compare by size."""
    splits = ("all", "forest", "shrubland")
    fig, axes = _figure(2, 3, (13, 7.6))
    for j, split in enumerate(splits):
        ax = axes[0][j]
        d = dist[split]
        for m in models:
            if m in d:
                ax.plot(d["value"], d[m], color=COLOR[m], lw=2, label=NAME[m])
        ax.set_xscale("log")
        ax.set_title(f"{SPLIT_TITLE[split]}: distance to edge", color=INK, fontsize=11,
                     loc="left")
        ax.set_xlabel("Distance to the fire's edge (m, log scale)", color=INK2, fontsize=9)
        ax.set_ylabel("Mean predicted risk", color=INK2, fontsize=9)
        _legend(ax, [m for m in models if m in d])
        ax2 = axes[1][j]
        s = sev[split]
        x = np.arange(len(s))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            ax2.bar(x + (i - (len(models) - 1) / 2) * w, s[m], width=w * 0.9, color=COLOR[m],
                    label=NAME[m])
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"class {int(c)}" for c in s["class"]], color=INK2, fontsize=9)
        ax2.set_title(f"{SPLIT_TITLE[split]}: severity", color=INK, fontsize=11, loc="left")
        ax2.set_ylabel("Mean predicted risk", color=INK2, fontsize=9)
        _legend(ax2, models)
        top = 1.08 * max(float(np.nanmax(d[[m for m in models if m in d]].to_numpy())),
                         float(np.nanmax(s[list(models)].to_numpy())))
        ax.set_ylim(0, top)
        ax2.set_ylim(0, top)
    fig.suptitle(f"Partial dependence on held-out points{_one_model(models)} (mean over 30 "
                 "folds; same y-scale in each column)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fire_map(x, y, risk, slow, title, path, model):
    ratio = np.ptp(y) / np.ptp(x)
    fig, axes = _figure(1, 2, (13, float(np.clip(5.6 * ratio + 1.6, 3.8, 8.0))))
    for ax in axes[0]:
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
    order = np.argsort(risk)
    sc_ = axes[0][0].scatter(x[order], y[order], c=risk[order], cmap=BLUES, vmin=0, vmax=1,
                             s=7, linewidths=0)
    cb = fig.colorbar(sc_, ax=axes[0][0], fraction=0.04, pad=0.02, shrink=0.6)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.set_label("Predicted risk of slow recovery", color=INK2, fontsize=9)
    axes[0][0].set_title(f"Predicted risk ({NAME[model]}, held out; mean of 5 repeats)",
                         color=INK, fontsize=11, loc="left")
    s = slow == 1
    axes[0][1].scatter(x[~s], y[~s], color=NOT_SLOW, s=7, linewidths=0, label="Not slow")
    axes[0][1].scatter(x[s], y[s], color=SLOW, s=7, linewidths=0, label="Slow")
    axes[0][1].legend(frameon=False, fontsize=9, labelcolor=INK2, markerscale=2.5,
                      loc="lower left")
    axes[0][1].set_title("Actual label (year-3 RI below the cutoff)", color=INK, fontsize=11,
                         loc="left")
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
