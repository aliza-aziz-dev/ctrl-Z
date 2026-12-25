"""Member 1: SimWorld ka real-time 3D view (matplotlib).

Sirf dekhne ke liye: yeh hidden positions dikhata hai, lekin brain/ aur nav/
ko kuch nahi deta. Matplotlib mein height z-axis hoti hai, is liye (x, z, y).
"""
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

COLORS = ("tab:blue", "tab:orange", "tab:green", "tab:purple")


def _box(ax, box, color, alpha):
    (cx, cy, cz), (w, h, d) = box["center"], box["size"]
    ax.bar3d(cx - w / 2, cz - d / 2, cy - h / 2, w, d, h,
             color=color, alpha=alpha, shade=True)


def _point(ax, p, **style):
    ax.scatter([p[0]], [p[2]], [p[1]], depthshade=False, **style)


class Viewer:
    def __init__(self, world):
        self.world = world
        self.trails = {}
        self.fig = plt.figure(figsize=(11, 8))
        self.ax = self.fig.add_subplot(projection="3d")

    def record(self):
        """Har step ke baad agents ki position trail mein jodo."""
        for agent_id, a in self.world.agents.items():
            self.trails.setdefault(agent_id, []).append(a["position"])

    def draw(self, pause=0.05):
        world, ax = self.world, self.ax
        angle = (ax.elev, ax.azim)          # user ka ghumaya hua angle yaad rakho
        ax.clear()
        ax.view_init(*angle)
        width, height, depth = world.dimensions

        for b in world.buildings:
            _box(ax, b, "gray", 0.45)
        for b in world.restricted:
            _box(ax, b, "red", 0.08)
        for b in world.movers:
            _box(ax, b, "saddlebrown", 0.8)

        circle = [i * math.tau / 30 for i in range(31)]
        for items, radius, color in (
                (world.hazards, None, "gold"), (world.defenders, 2.5, "crimson")):
            for item in items:
                x, y, z = item["position"]
                r = radius or item["radius"]
                ax.plot([x + r * math.cos(a) for a in circle],
                        [z + r * math.sin(a) for a in circle], [0] * 31, color=color, lw=2)
        for d in world.defenders:
            _point(ax, d["position"], marker="D" if d["mobile"] else "s", s=90, color="crimson")

        for o in world.objects:
            _point(ax, o["position"], marker="^" if o["moving"] else "*", s=160,
                   color="limegreen" if o["found"] else "magenta", edgecolors="black")

        for i, (agent_id, a) in enumerate(world.agents.items()):
            color = COLORS[i % len(COLORS)]
            trail = self.trails.get(agent_id) or [a["position"]]
            ax.plot([p[0] for p in trail], [p[2] for p in trail], [p[1] for p in trail],
                    color=color, lw=1, alpha=0.7)
            _point(ax, a["position"], s=80, color="black" if a["destroyed"] else color,
                   marker="X" if a["destroyed"] else "o")

        s = world.status()
        ax.set_title(f"seed {world.seed} ({world.difficulty})   step {s['timestamp']}/"
                     f"{world.max_steps}   found {s['discovered_count']}/{s['total_beacons']}   "
                     f"lost {s['destroyed_agents']}   requests {s['api_requests']}")
        ax.set(xlim=(0, width), ylim=(0, depth), zlim=(0, height),
               xlabel="x", ylabel="z", zlabel="y (height)")
        ax.set_box_aspect((width, depth, height * 1.5))

        def key(marker, color, text):
            return Line2D([], [], marker=marker, color=color, ls="", ms=9, label=text)

        ax.legend(handles=[
            key("o", COLORS[0], "agent"), key("*", "magenta", "object (stationary)"),
            key("^", "magenta", "object (moving)"), key("*", "limegreen", "discovered"),
            key("s", "crimson", "defender fixed"), key("D", "crimson", "defender mobile"),
            key("o", "gold", "hazard"), key("s", "gray", "building"),
            key("s", "saddlebrown", "moving obstacle"), key("s", "pink", "restricted"),
        ], loc="upper left", bbox_to_anchor=(-0.18, 1.0), fontsize=8)
        if pause:
            plt.pause(pause)

    def show(self):
        """Window tab tak khuli rahe jab tak user band na kare."""
        plt.show()

    def is_open(self):
        return plt.fignum_exists(self.fig.number)

    def save(self, path):
        self.fig.savefig(path, dpi=130, bbox_inches="tight")
