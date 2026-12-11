"""Plot a saved Cartesian reach and its offline forward-kinematics trace."""
import numpy as np


def write_nominal_plot(plan, output_path, *, target_label="Detected bottle surface"):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    waypoints = plan["waypoints"]
    goals = 100 * np.asarray([row["xyz_m"] for row in waypoints], dtype=float)
    samples = plan["samples"]
    traced = 100 * np.asarray([row["actual_xyz_m"] for row in samples], dtype=float).reshape(-1, 3)
    target = 100 * np.asarray(plan["target_base_xyz_m"], dtype=float)
    work = np.vstack((goals, traced, target))
    midpoint = (work.max(axis=0) + work.min(axis=0)) * .5
    span = max(12., np.ptp(work, axis=0).max() * 1.25)

    paper, ink, muted = "#ffffff", "#172a39", "#405467"
    path_color, trace_color, target_color = "#df7e28", "#126e98", "#bd3f4c"
    symbols = {"start": ("s", "#545f71"), "pregrasp": ("D", "#936328"),
               "grasp": ("o", "#0a795d"), "lift": ("^", "#7153a8")}
    verification = plan["verification"]
    result = ("Offline IK completed the reach and lift" if verification["passed"]
              else f"Offline IK stopped during {verification.get('stopped_at') or 'verification'}")

    fig = Figure(figsize=(10.6, 7.2), facecolor=paper)
    FigureCanvasAgg(fig)
    fig.text(.065, .947, "HexFellow bottle reach", fontsize=21, fontweight="bold", color=ink)
    fig.text(.065, .904, f"{plan['side'].capitalize()} arm   ·   {result}   ·   URDF preview",
             fontsize=11, color=muted)
    legend = [
        Line2D([], [], color=path_color, lw=3, ls="--", label="Requested path"),
        Line2D([], [], color=trace_color, lw=2, label="Modeled tool path"),
        Line2D([], [], marker="+", ls="", color=target_color, markeredgewidth=2.0,
               markersize=11, label=target_label),
    ]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.06,.854),
               ncol=3, frameon=False, fontsize=10, labelcolor=muted)

    for col, (vertical, title, y_label) in enumerate(((1, "Top view", "Y · left (cm)"),
                                                       (2, "Side view", "Z · up (cm)"))):
        axis = fig.add_axes([.08 + col*.475, .385, .37, .395])
        axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color=ink, pad=8)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(midpoint[0] - span/2, midpoint[0] + span/2)
        axis.set_ylim(midpoint[vertical] - span/2, midpoint[vertical] + span/2)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(True, color="#e1e7ec", linewidth=.7)
        for spine in axis.spines.values():
            spine.set_edgecolor("#cbd5dd")
        axis.tick_params(colors=muted, labelsize=9, length=3)
        axis.set_xlabel("X · forward (cm)", color=muted)
        axis.set_ylabel(y_label, color=muted)
        axis.plot(goals[:,0], goals[:,vertical], color=path_color, lw=3.4, ls="--", zorder=2)
        if len(traced):
            axis.plot(traced[:,0], traced[:,vertical], color=trace_color, lw=1.7, zorder=3)
            if not verification["passed"]:
                axis.plot(traced[-1,0], traced[-1,vertical], marker="x", ms=9,
                          mew=1.8, color=trace_color, zorder=6)
        for row, xyz in zip(waypoints, goals):
            marker, color = symbols[row["name"]]
            axis.plot(xyz[0], xyz[vertical], marker=marker, ms=7.5, color=color,
                      markeredgecolor=paper, markeredgewidth=.8, zorder=4)
        axis.plot(target[0], target[vertical], marker="+", ms=15, mew=2.1,
                  color=target_color, zorder=5)

    table = fig.add_axes([.065, .061, .87, .205])
    table.set_xlim(0, 1)
    table.set_ylim(0, 1)
    table.axis("off")
    columns = [.032, .33, .48, .63, .97]
    for pos, label in zip(columns, ("Waypoint", "X (cm)", "Y (cm)", "Z (cm)", "Offline IK")):
        table.text(pos, .94, label, ha="left" if pos==columns[0] else "right",
                   va="center", color=muted, fontsize=9, fontweight="bold")
    stopped = verification.get("stopped_at")
    last = next((i for i, wp in enumerate(waypoints) if wp["name"]==stopped),
                len(waypoints) if verification["passed"] else 0)
    for i, (row, xyz) in enumerate(zip(waypoints, goals)):
        y = .74 - i*.20
        name = row["name"]
        marker, color = symbols[name]
        table.axhline(y+.10, lw=.6, color="#dbe3e8")
        table.plot(.010, y, marker=marker, color=color, ms=6)
        table.text(columns[0], y, name.capitalize(), va="center", fontsize=10, color=ink)
        for x, value in zip(columns[1:4], xyz):
            table.text(x, y, f"{value:.1f}", ha="right", va="center", fontsize=10, color=ink)
        status = ("Encoder pose" if name=="start" else
                  "Reached" if i < last else "Stopped here" if name==stopped else "Pending")
        table.text(columns[-1], y, status, ha="right", va="center", fontsize=10, color=muted)
    fig.savefig(output_path, format="png", dpi=160, facecolor=paper)
