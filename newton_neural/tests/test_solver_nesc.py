# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``SolverNeSC``: the sand wrench that a rigid solver is given, and how a step leaves the state."""

from __future__ import annotations

import unittest

import newton
import torch
import warp as wp
from newton.solvers import SolverBase, SolverXPBD
from torch import Tensor

from newton_neural._src.core.rotation import rotate
from newton_neural.sand import BodyElements, ContactMemory, NeSC, SandSurface
from newton_neural.solvers import SolverNeSC
from newton_neural.tests.unittest_utils import add_function_test

DT = 0.005
SIZE = (0.12, 0.08, 0.05)  # edges of the box [m]
CENTER = (0.01, 0.0, 0.02)  # a center of mass that is not the origin of the body frame [m]
POSE = [[0.1, 0.0, -0.02, 0.0, 0.0, 0.7071068, 0.7071068], [-0.1, 0.05, -0.01, 0.0, 0.0, 0.0, 1.0]]
TWIST = [[0.1, 0.0, -0.3, 0.0, 0.0, 0.5], [0.0, 0.2, -0.2, 0.3, 0.0, 0.0]]


class Recorder(SolverBase):
    """A solver that moves nothing and keeps the external force it was given."""

    def __init__(self, model: newton.Model) -> None:
        super().__init__(model)
        self.forces: list[Tensor] = []

    def step(self, state_in, state_out, control, contacts, dt, *, observables=None) -> None:
        self.forces.append(wp.to_torch(state_in.body_f).clone())


def _model(device: torch.device, worlds: int = 1) -> newton.Model:
    """One box of ``SIZE`` and unit density in each of ``worlds`` worlds, with no ground."""
    builder = newton.ModelBuilder()
    for _ in range(worlds):
        builder.begin_world()
        builder.add_shape_box(builder.add_body(), hx=SIZE[0] / 2, hy=SIZE[1] / 2, hz=SIZE[2] / 2)
        builder.end_world()
    return builder.finalize(device=str(device))


def _state(model: newton.Model, rows: int = 1) -> newton.State:
    """A state with the bodies at ``POSE`` with ``TWIST`` and no load."""
    state = model.state()
    wp.to_torch(state.body_q)[:] = torch.tensor(POSE[:rows], device=wp.to_torch(state.body_q).device)
    wp.to_torch(state.body_qd)[:] = torch.tensor(TWIST[:rows], device=wp.to_torch(state.body_qd).device)
    return state


def _surface(device: torch.device, worlds: int = 1) -> SandSurface:
    """A flat bed for every world, with the bed of the last world 1 cm higher."""
    height = torch.zeros(worlds, 25, 15, device=device)
    height[-1] += 0.01 * (worlds > 1)
    return SandSurface(height, lower=(-0.5, -0.3), cell=0.04)


def _nesc(device: torch.device) -> NeSC:
    return NeSC(frame_dt=DT).to(device)


def _inverse_inertia(model: newton.Model, free: Tensor) -> Tensor:
    """``[bodies, 4]``: inverse mass and inverse moments from the model, zero where not ``free``."""
    mass = wp.to_torch(model.body_inv_mass)
    moments = wp.to_torch(model.body_inv_inertia).diagonal(dim1=1, dim2=2)
    return torch.cat([mass[:, None], moments], dim=1) * free[:, None]


def test_step_matches_a_bare_solver(test: unittest.TestCase, device: torch.device) -> None:
    """The wrapped step is the wrapped solver's step with the sand wrench added to the load, and the load stays."""
    model, nesc, surface = _model(device), _nesc(device), _surface(device)
    elements = BodyElements.box(SIZE)
    load = torch.tensor([[3.0, 0.0, 0.0, 0.0, 0.0, 0.1]], device=device)

    wrapped_in, wrapped_out = _state(model), model.state()
    wp.to_torch(wrapped_in.body_f)[:] = load
    pose, twist = wp.to_torch(wrapped_in.body_q).clone(), wp.to_torch(wrapped_in.body_qd).clone()
    SolverNeSC(SolverXPBD(model), nesc, elements, surface, [0], free=True).step(wrapped_in, wrapped_out, None, None, DT)
    test.assertTrue(torch.equal(wp.to_torch(wrapped_in.body_f), load), "the load is as it was set")

    memory = ContactMemory.at_rest((1,), device=device)
    wrench = nesc.wrench(
        elements,
        torch.zeros(1, dtype=torch.long, device=device),
        pose,
        twist,
        memory,
        surface,
        inverse_inertia=_inverse_inertia(model, torch.ones(1, dtype=torch.bool, device=device)),
        external_wrench=load,
    ).detach()
    test.assertGreater(float(wrench.abs().max()), 1.0, "the box is in the sand and meets a force")
    bare_in, bare_out = _state(model), model.state()
    wp.to_torch(bare_in.body_f)[:] = load + wrench
    SolverXPBD(model).step(bare_in, bare_out, None, None, DT)
    torch.testing.assert_close(wp.to_torch(wrapped_out.body_q), wp.to_torch(bare_out.body_q), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(wp.to_torch(wrapped_out.body_qd), wp.to_torch(bare_out.body_qd), atol=1e-5, rtol=0.0)


def test_rows_worlds_and_center_of_mass(test: unittest.TestCase, device: torch.device) -> None:
    """Each body gets the wrench of its own world's sand about its center of mass, free and prescribed alike."""
    model, nesc, surface = _model(device, worlds=2), _nesc(device), _surface(device, worlds=2)
    wp.to_torch(model.body_com)[:] = torch.tensor(CENTER, device=device)
    elements = BodyElements.box(SIZE)
    free = torch.tensor([False, True], device=device)
    recorder = Recorder(model)
    state = _state(model, rows=2)
    solver = SolverNeSC(recorder, nesc, elements, surface, [0, 1], free=[False, True])
    solver.step(state, state, None, None, DT)

    pose, twist = wp.to_torch(state.body_q), wp.to_torch(state.body_qd)
    center = pose[:, :3] + rotate(pose[:, 3:], torch.tensor(CENTER, device=device).expand(2, 3))
    memory = nesc.advance(ContactMemory.at_rest((2,), device=device), twist)
    expected = nesc.wrench(
        elements,
        torch.zeros(2, dtype=torch.long, device=device),
        torch.cat([center, pose[:, 3:]], dim=1),
        twist,
        memory,
        surface,
        inverse_inertia=_inverse_inertia(model, free),
        external_wrench=torch.zeros(2, 6, device=device),
    ).detach()
    test.assertGreater(float(expected.abs().min(dim=1).values.max()), 0.0)
    torch.testing.assert_close(recorder.forces[0], expected, atol=1e-4, rtol=1e-5)
    test.assertEqual(float(wp.to_torch(state.body_f).abs().max()), 0.0, "the load is as it was set")


def test_reset_forgets_the_motion_of_the_masked_worlds(test: unittest.TestCase, device: torch.device) -> None:
    """A prescribed body is met with the memory of its motion, which a reset takes from the masked worlds only."""
    model, nesc, elements = _model(device, worlds=2), _nesc(device), BodyElements.box(SIZE)
    surface = _surface(device, worlds=2)
    turned = torch.tensor([[0.0, 0.3, -0.2, 0.0, 0.0, 0.0], [0.2, 0.0, -0.2, 0.0, 0.0, 0.3]], device=device)

    def step(solver: SolverNeSC, state: newton.State, twist: Tensor) -> Tensor:
        wp.to_torch(state.body_qd)[:] = twist
        solver.step(state, state, None, None, DT)
        return solver.solver.forces[-1]

    state = _state(model, rows=2)
    solver = SolverNeSC(Recorder(model), nesc, elements, surface, [0, 1])
    step(solver, state, torch.tensor(TWIST, device=device))
    remembered = step(solver, state, turned)
    fresh = step(SolverNeSC(Recorder(model), nesc, elements, surface, [0, 1]), _state(model, rows=2), turned)
    test.assertFalse(torch.allclose(remembered, fresh), "the body that moved the other way before is met differently")
    solver.reset(state, wp.array([True, False, False], dtype=wp.bool, device=model.device))
    again = step(solver, state, turned)
    torch.testing.assert_close(again[0], fresh[0])
    test.assertFalse(torch.allclose(again[1], fresh[1]), "the world that was not reset remembers")
    solver.reset(state)
    torch.testing.assert_close(step(solver, state, turned), fresh)


def test_refusals(test: unittest.TestCase, device: torch.device) -> None:
    """A step of another length, another gravity, a free body that is not diagonal and bad indices are refused."""
    model, nesc, surface, elements = _model(device), _nesc(device), _surface(device), BodyElements.box(SIZE)
    state = _state(model)
    with test.assertRaisesRegex(ValueError, "frames of 0.005 s.*0.01 s"):
        SolverNeSC(Recorder(model), nesc, elements, surface, [0]).step(state, state, None, None, 0.01)
    with test.assertRaisesRegex(ValueError, "gravity of 5.0"):
        SolverNeSC(Recorder(model), NeSC(gravity=5.0), elements, surface, [0])
    for bodies, element_sets in (([1], None), ([0, 0], None), ([0], [1])):
        with test.assertRaisesRegex(ValueError, "distinct indices"):
            SolverNeSC(Recorder(model), nesc, elements, surface, bodies, element_sets=element_sets)
    with test.assertRaisesRegex(ValueError, "1 fields"):
        SolverNeSC(Recorder(_model(device, worlds=2)), nesc, elements, surface, [0, 1])
    wp.to_torch(model.body_inv_inertia)[0, 0, 1] = 100.0
    SolverNeSC(Recorder(model), nesc, elements, surface, [0])  # a prescribed body may have any inertia
    with test.assertRaisesRegex(ValueError, "diagonal"):
        SolverNeSC(Recorder(model), nesc, elements, surface, [0], free=True)


def test_box_dropped_on_sand_is_held(test: unittest.TestCase, device: torch.device) -> None:
    """A free box dropped on a bed that is never updated is stopped by the sand instead of falling through."""
    model, surface = _model(device), _surface(device)
    state, other = model.state(), model.state()
    wp.to_torch(state.body_q)[:] = torch.tensor([[0.0, 0.0, 0.08, 0.0, 0.0, 0.0, 1.0]], device=device)
    solver = SolverNeSC(SolverXPBD(model), _nesc(device), BodyElements.box(SIZE), surface, [0], free=True)
    for _ in range(100):
        solver.step(state, other, None, None, DT)
        state, other = other, state
    pose = wp.to_torch(state.body_q)
    test.assertTrue(torch.isfinite(pose).all())
    test.assertGreater(float(pose[0, 2]), -0.1, "the sand holds the box; in free fall it would be 1.2 m down")


class TestSolverNeSC(unittest.TestCase):
    pass


for _test in (
    test_step_matches_a_bare_solver,
    test_rows_worlds_and_center_of_mass,
    test_reset_forgets_the_motion_of_the_masked_worlds,
    test_refusals,
    test_box_dropped_on_sand_is_held,
):
    add_function_test(TestSolverNeSC, _test.__name__, _test)


if __name__ == "__main__":
    unittest.main()
