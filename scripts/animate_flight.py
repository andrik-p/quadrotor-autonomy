"""Fly one scenario and render it as a looping GIF, played at a multiple of real time."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from flightsim.crazyflie_params import quad_params  # noqa: E402
from PIL import Image  # noqa: E402
from plot_flight import draw_path, draw_world  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from quadnav.mission import fly  # noqa: E402
from quadnav.scenarios import SCENARIOS  # noqa: E402

VEHICLE_SCALE = 7  # the real vehicle is 9 cm across, too small to see


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", choices=SCENARIOS, default="tower")
    parser.add_argument("-o", "--output", help="default: <scenario>.gif")
    parser.add_argument("--speed", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    world = SCENARIOS[args.scenario]()
    flight = fly(world)
    x, attitude = flight.state["x"], Rotation.from_quat(flight.state["q"])
    times = np.arange(0, flight.time[-1], args.speed / args.fps)
    samples = np.append(np.searchsorted(flight.time, times), len(x) - 1)

    fig = plt.figure(figsize=(6, 6.5), dpi=85)
    ax = fig.add_axes([0, 0.09, 1, 0.91], projection="3d")
    ax.view_init(elev=22, azim=-50)  # a fixed camera keeps the file small
    draw_world(ax, world)
    draw_path(ax, flight.planner.path)
    (trail,) = ax.plot([], [], [], color="#2563eb", lw=2.2, label="flown")
    arms = [ax.plot([], [], [], "o-", color="#0f172a", lw=2.5, ms=5)[0] for _ in range(2)]
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False)

    arm = quad_params["arm_length"] * VEHICLE_SCALE
    tips = np.array([[[arm, 0, 0], [-arm, 0, 0]], [[0, arm, 0], [0, -arm, 0]]])

    frames = []
    for i in samples:
        trail.set_data_3d(*x[: i + 1].T)
        for line, ends in zip(arms, tips, strict=True):
            line.set_data_3d(*(x[i] + attitude[i].apply(ends)).T)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))

    # One shared palette and no dithering, so unchanged pixels compress away between frames.
    palette = frames[-1].quantize(128, method=Image.Quantize.MAXCOVERAGE)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [1000 // args.fps] * (len(frames) - 1) + [1000]  # pause before looping
    output = args.output or f"{args.scenario}.gif"
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0)


if __name__ == "__main__":
    main()
