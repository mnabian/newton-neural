# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Sand Drop: a box dropped on sand and loaded, held by the NeSC sand force inside a Newton solver.

Trains NeSC as the ``sand_contact`` example does, or reuses the model that example cached, then drops a free box on a
bed of sand and presses on it with a vertical load that rises and falls. The scene is a MuJoCo Warp scene with the box
and no ground, and ``SolverNeSC`` gives the box the force of the sand at every step. The same drop is simulated with
Newton's implicit MPM solver, and the red dot in the viewer is where the box is in that simulation. The sand surface
of the NeSC run is the settled bed and is never updated, so the box leaves no print in it.

Success criteria:
- The box is held by the sand: it stays above the floor of the tray.
- The height at which the box rests is within the tolerance of the height at which it rests in the MPM simulation.

Runs:
- `python -m newton_neural.examples sand_drop` (the model of `sand_contact`, 360 trays and 5,000 training steps)
- `python -m newton_neural.examples sand_drop --viewer null --test --world-count 12 --episode-count 1
  --episode-frames 200 --train-steps 500 --tolerance 0.1` (a small run that verifies the pipeline)
"""

import argparse

import newton
import newton.examples
import newton.viewer
import numpy as np
import torch
import warp as wp
from newton.solvers import SolverMuJoCo

from newton_neural.examples.example_sand_contact import BED_DEPTH, TRAY_SIZE, create_parser, prepare
from newton_neural.sand import SandBody, SandSurface, SandTray
from newton_neural.solvers import SolverNeSC

BOX = SandBody("box", (0.16, 0.10, 0.05), mass=5.0)  # A free box the size of a foot [m] and its mass [kg]
GAP = 0.03  # Height of the underside of the box above the sand when it is released [m]
SPEED = 0.5  # Downward speed of the box when it is released [m/s]
LOAD_PEAK = 1.0  # Peak of the vertical load added to the box's weight, in weights of the box
LOAD_START = 0.5  # Time at which the load begins to rise [s]
LOAD_TIME = 1.0  # Duration of the load [s]
FRAME_DT = 0.005  # Step length of the sand model and of the solver [s]
FRAME_COUNT = 400  # Steps of the drop (2 s)
TOLERANCE = 0.01  # Largest difference between the resting heights of the box in the two simulations [m]


def scenario() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The pose ``[1, 7]`` and twist ``[1, 6]`` of the box when it is released and the load ``[steps, 6]`` on it."""
    pose = torch.tensor([[0.0, 0.0, GAP + BOX.size[2] / 2, 0.0, 0.0, 0.0, 1.0]])
    twist = torch.tensor([[0.0, 0.0, -SPEED, 0.0, 0.0, 0.0]])
    time = np.arange(FRAME_COUNT) * FRAME_DT - LOAD_START
    pulse = np.where((time > 0.0) & (time < LOAD_TIME), np.sin(np.pi * time / LOAD_TIME) ** 2, 0.0)
    load = torch.zeros(FRAME_COUNT, 6)
    load[:, 2] = -torch.from_numpy(LOAD_PEAK * BOX.mass * 9.81 * pulse).float()
    return pose, twist, load


def simulate_sand(
    args: argparse.Namespace, pose: torch.Tensor, twist: torch.Tensor, load: torch.Tensor
) -> tuple[SandSurface, np.ndarray]:
    """Run the drop with MPM: the bed it starts from and the position of the box at the start of every step."""
    tray = SandTray([BOX], size=TRAY_SIZE, depth=BED_DEPTH, dt=FRAME_DT, device=args.device)
    tray.reset(pose=pose, twist=twist)
    surface = tray.surface()
    position = []
    for k in range(FRAME_COUNT):
        position.append(tray.pose[0, :3].cpu().numpy())
        tray.step(load=load[k : k + 1])
    return surface, np.stack(position)


def box_model(args: argparse.Namespace, pose: torch.Tensor, twist: torch.Tensor) -> newton.Model:
    """A Newton model with the box released at ``pose`` and ``twist``, and no ground."""
    builder = newton.ModelBuilder()
    config = builder.default_shape_cfg.copy()
    config.density = BOX.mass / float(np.prod(BOX.size))
    x, y, z, qx, qy, qz, qw = pose[0].tolist()
    body = builder.add_body(xform=wp.transform(wp.vec3(x, y, z), wp.quat(qx, qy, qz, qw)), label="box")
    builder.add_shape_box(body, hx=BOX.size[0] / 2, hy=BOX.size[1] / 2, hz=BOX.size[2] / 2, cfg=config)
    builder.joint_qd[:] = twist[0].tolist()
    return builder.finalize(device=args.device)


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args: argparse.Namespace) -> None:
        self.viewer = viewer
        self.tolerance = args.tolerance
        self.sim_time = 0.0
        self.frame = 0
        device = wp.device_to_torch(wp.get_device(args.device))

        nesc = prepare(args, device)[0]
        pose, twist, self.load = (value.to(device) for value in scenario())
        surface, self.reference = simulate_sand(args, pose, twist, self.load)
        self.floor = surface.floor

        model = box_model(args, pose, twist)
        self.solver = SolverNeSC(SolverMuJoCo(model), nesc, BOX.elements(), surface, [0], free=True)
        self.state_0, self.state_1 = model.state(), model.state()
        newton.eval_fk(model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.height: list[float] = []

        nx, ny = surface.height.shape[1:]
        x = surface.lower[0] + (np.arange(nx) + 0.5) * surface.cell
        y = surface.lower[1] + (np.arange(ny) + 0.5) * surface.cell
        grid = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
        self.bed = wp.array(np.c_[grid, surface.height[0].cpu().numpy().reshape(-1)], dtype=wp.vec3)
        self.viewer.set_model(model)
        self.viewer.set_camera(pos=wp.vec3(0.9, -0.9, 0.7), pitch=-25.0, yaw=135.0)

    def step(self) -> None:
        self.height.append(float(wp.to_torch(self.state_0.body_q)[0, 2]))
        self.state_0.clear_forces()
        wp.to_torch(self.state_0.body_f)[0] = self.load[min(self.frame, FRAME_COUNT - 1)]
        self.solver.step(self.state_0, self.state_1, None, None, FRAME_DT)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self.frame += 1
        self.sim_time += FRAME_DT
        if self.frame == FRAME_COUNT:
            self.report()

    def report(self) -> None:
        """Print the height of the box in both simulations, every half second."""
        print("Height of the center of the box above the flat bed [mm], NeSC and MPM:")
        for k in range(0, len(self.height), round(0.5 / FRAME_DT)):
            print(f"  t = {k * FRAME_DT:.1f} s  {1000 * self.height[k]:7.1f}  {1000 * self.reference[k, 2]:7.1f}")

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_points("/sand", self.bed, 0.012, (0.8, 0.7, 0.4))
        marker = wp.array(self.reference[min(self.frame, FRAME_COUNT - 1)][None], dtype=wp.vec3)
        self.viewer.log_points("/mpm", marker, 0.012, (0.9, 0.2, 0.1))
        self.viewer.end_frame()

    def test_final(self) -> None:
        rest, reference = self.height[-1], float(self.reference[len(self.height) - 1, 2])
        print(
            f"The center of the box rests at {1000 * rest:.1f} mm in the NeSC run and {1000 * reference:.1f} mm in MPM."
        )
        if not rest > self.floor + BOX.size[2] / 2:
            raise ValueError(f"the box fell to {1000 * rest:.0f} mm, through the floor of the sand at {self.floor} m")
        if not abs(rest - reference) < self.tolerance:
            raise ValueError(
                f"the box rests {1000 * abs(rest - reference):.0f} mm from where it rests in MPM, "
                f"more than the tolerance of {1000 * self.tolerance:.0f} mm"
            )


if __name__ == "__main__":
    parser = create_parser()
    parser.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE,
        help="Largest difference [m] between the resting heights of --test.",
    )
    parser.set_defaults(num_frames=FRAME_COUNT)
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
