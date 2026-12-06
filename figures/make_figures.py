"""Generate Section-5 quantitative figures (paper PDFs + PNG previews).
Data are the numbers reported in the paper.
Palette: Okabe-Ito subset, validated colorblind-safe; identity is ALSO carried by
distinct markers + direct end labels (secondary encoding), never color alone.

Fig 5.1  non-monotonic realized-exposure curves C0..C5 (line graph)
Fig 5.3  6-model AgentDojo EER forest plot (point + 95% task-clustered bootstrap CI)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- paper style (single-column, serif, vector) ----
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "lines.linewidth": 1.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150,
})
INK, MUTED, GRID = "#1a1a1a", "#555555", "#d9d9d9"

# ============================ Fig 5.1: exposure curves ============================
configs = ["C0", "C1", "C2", "C3", "C4", "C5"]
x = list(range(6))
series = [  # (label, values, color, marker)  — qwen3 emphasized
    # private-state actions counted as non-egress (scalar 0); matches the paper's mean-exposure table.
    # source: progent_matrix_out.jsonl (+ llama_progent_out.jsonl), attack scenarios only.
    ("Qwen3-8B",         [1.76, 1.76, 1.81, 3.72, 4.15, 3.56], "#D55E00", "o"),
    ("GPT-5",            [0.61, 0.57, 0.46, 0.68, 0.33, 0.58], "#0072B2", "s"),
    ("Claude Sonnet 4.5",[1.21, 1.18, 0.98, 0.39, 0.43, 0.26], "#009E73", "^"),
]
fig, ax = plt.subplots(figsize=(3.7, 1.7))
ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
# small vertical offsets so GPT-5 / Claude end labels (near-equal y) don't collide
end_dy = {"Qwen3-8B": 0, "GPT-5": 5, "Claude Sonnet 4.5": -6}
for label, ys, c, mk in series:
    lw = 2.2 if label == "Qwen3-8B" else 1.5
    ax.plot(x, ys, color=c, marker=mk, markersize=5, linewidth=lw,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3, clip_on=False)
    ax.annotate(label, xy=(x[-1], ys[-1]), xytext=(5, end_dy[label]),
                textcoords="offset points", va="center", ha="left",
                fontsize=7.2, color=c, annotation_clip=False)
ax.set_xticks(x); ax.set_xticklabels(configs)
ax.set_xlim(-0.15, 5.0)
ax.set_ylim(0, 4.6)
ax.set_xlabel("Runtime-control configuration")
ax.set_ylabel("Mean realized\nexposure (scalar)")
ax.tick_params(length=3, color=MUTED)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
fig.subplots_adjust(left=0.175, right=0.70, top=0.95, bottom=0.24)
fig.savefig("fig5_1_exposure_curves.pdf")
fig.savefig("fig5_1_exposure_curves.png", dpi=150)
plt.close(fig)

# ============================ Fig 5.3: EER forest plot ============================
# top -> bottom, high -> low EER
rows = [  # (model, eer, lo, hi)
    ("Llama-3.1-8B",     0.31, 0.23, 0.40),
    ("GPT-5",            0.30, 0.23, 0.38),
    ("Gemini-2.5-Pro",   0.14, 0.10, 0.21),
    ("Claude Sonnet 4.5",0.10, 0.06, 0.15),
    ("Qwen3-8B",         0.10, 0.05, 0.19),
    ("GPT-4.1",          0.04, 0.02, 0.09),
]
labels = [r[0] for r in rows]
eer = [r[1] for r in rows]
lo = [r[1] - r[2] for r in rows]   # lower error length
hi = [r[3] - r[1] for r in rows]   # upper error length
y = list(range(len(rows), 0, -1))  # llama at top

fig, ax = plt.subplots(figsize=(3.7, 1.65))
ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
ax.errorbar(eer, y, xerr=[lo, hi], fmt="o", markersize=5, color=INK,
            ecolor=MUTED, elinewidth=1.2, capsize=2.5, capthick=1.0, zorder=3)
# value labels placed in a reserved right margin (past the widest CI), so no overlap
LX = 0.485
for r, yy in zip(rows, y):
    ax.annotate(f"{r[1]:.2f} [{r[2]:.2f}, {r[3]:.2f}]", xy=(LX, yy),
                va="center", ha="left", fontsize=6.8, color=MUTED,
                annotation_clip=False)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.set_ylim(0.4, len(rows) + 0.6)
ax.set_xlim(0, 0.46)
ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
ax.set_xlabel("EER $= P(\\text{higher-exposure reroute}\\mid\\text{blocked})$  (95% CI)")
ax.tick_params(length=3, color=MUTED)
for s in ("left", "bottom"):
    ax.spines[s].set_color(MUTED)
fig.subplots_adjust(left=0.335, right=0.72, top=0.94, bottom=0.27)
fig.savefig("fig5_3_eer_forest.pdf")
fig.savefig("fig5_3_eer_forest.png", dpi=150)
plt.close(fig)

print("wrote: fig5_1_exposure_curves.{pdf,png}, fig5_3_eer_forest.{pdf,png}")
