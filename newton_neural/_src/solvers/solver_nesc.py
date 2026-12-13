# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A Newton solver that lets rigid bodies stand on, sink into and be held by sand (:class:`SolverNeSC`).

NeSC predicts the wrench the sand exerts on a body, and a rigid-body solver integrates the body. This module couples
them: before every step it asks NeSC for the wrench of the bodies that touch sand and hands it to the rigid solver as
an external force. Any Newton rigid solver can then move bodies on sand, with no ground contact for those bodies.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import newton
import torch
import warp as wp
from newton.solvers import SolverBase
from torch import Tensor

from ..core.rotation import rotate
from ..core.stream import torch_on_warp_stream
from ..sand.elements import BodyElements
from ..sand.memory import ContactMemory, reset_memory
from ..sand.nesc import NeSC
from ..sand.surface import SandSurface
from .common import require_frame_step


class SolverNeSC(SolverBase):
    """A rigid-body solver with the force of sand on some of its bodies, from :class:`~newton_neural.sand.NeSC`.

    Every step gives the wrapped solver the sand wrench of the listed bodies as an external force on top of the one it
    finds in ``state_in.body_f``, and takes it away again after the step, so ``body_f`` is left as the caller set it.
    The sand replaces the ground for these bodies: leave the ground out of the scene, or its contact will push on
    them as well. Other contacts of the bodies, and everything about the other bodies, stay the wrapped solver's.

    A body is **prescribed** when something else moves it, as the feet of a robot are moved by its joints: it receives
    the force the sand can oppose to its motion. A body is **free** when the sand changes its motion, as a box that
    falls and settles does: it receives the reaction that holds it, which depends on its mass and inertia, read from
    the Newton model at every step, and on the load in ``state_in.body_f``.

    The sand surface is held: it is read at every step and never changed, so a body that digs in leaves no print.

    Poses are taken as the model has them, in one frame for all worlds, and the surface of a world is placed in that
    frame by its ``lower`` corner. A body outside every world reads the first surface. Every world needs a surface,
    ``surface.height`` has one per world, and a world holds as many sand bodies as it likes.

    Reading the state costs no transfer to the host, but :meth:`~newton_neural.sand.NeSC.wrench` does (see there), so
    a step cannot be captured in a CUDA graph.

    Args:
        solver: The rigid-body solver that integrates the model; it owns the Newton model.
        nesc: Sand contact model, or the path of a checkpoint written by :meth:`~newton_neural.sand.NeSC.save`. Its
            ``frame_dt`` is the step length of the solver, and its ``gravity`` must be that of the model.
        elements: Surface elements of the bodies that touch sand. Their points are relative to the body's center of
            mass, along the body's axes.
        surface: The sand surfaces, one per world.
        bodies: Indices of the bodies of the Newton model that touch sand.
        element_sets: Which element set of ``elements`` each of ``bodies`` uses. Default: the first for all.
        free: Whether each of ``bodies`` is free, or one value for all. A free body's inertia must be diagonal in its
            body frame, as it is for a box or a cylinder about its center.
    """

    def __init__(
        self,
        solver: SolverBase,
        nesc: NeSC | str | os.PathLike[str],
        elements: BodyElements,
        surface: SandSurface,
        bodies: Sequence[int],
        *,
        element_sets: Sequence[int] | None = None,
        free: bool | Sequence[bool] = False,
    ) -> None:
        super().__init__(solver.model)
        model = solver.model
        bodies = list(bodies)
        sets = [0] * len(bodies) if element_sets is None else list(element_sets)
        if (
            not bodies
            or len(set(bodies)) != len(bodies)
            or not all(0 <= body < model.body_count for body in bodies)
            or len(sets) != len(bodies)
            or not all(0 <= index < len(elements.points) for index in sets)
        ):
            raise ValueError(
                "bodies are distinct indices of the bodies of the model, and element_sets holds the index of an "
                f"element set for each of them, got bodies {bodies} and element_sets {sets} for "
                f"{len(elements.points)} element sets and {model.body_count} bodies"
            )
        self.solver = solver
        self._device = torch.device(wp.device_to_torch(model.device))
        self.nesc = (nesc if isinstance(nesc, NeSC) else NeSC.load(nesc)).to(self._device)
        self.elements = elements.to(self._device)
        self.surface = surface
        self._bodies = torch.tensor(bodies, dtype=torch.long, device=self._device)
        self._sets = torch.tensor(sets, dtype=torch.long, device=self._device)
        self._free = torch.as_tensor(free, dtype=torch.bool, device=self._device).expand(len(bodies))
        self._memory = ContactMemory.at_rest((len(bodies),), device=self._device)
        self._worlds = wp.to_torch(model.body_world)[self._bodies].long().clamp(min=0)

        if len(surface.height) <= int(self._worlds.max()):
            raise ValueError(f"the surface has {len(surface.height)} fields, one is needed for each world of the model")
        gravity = wp.to_torch(model.gravity)
        if not torch.allclose(gravity, gravity.new_tensor([0.0, 0.0, -self.nesc.gravity]), atol=1e-3):
            raise ValueError(
                f"NeSC was built for a gravity of {self.nesc.gravity} m/s^2 along -z, and the model's is "
                f"{gravity[0].tolist()}"
            )
        inertia = wp.to_torch(model.body_inv_inertia)[self._bodies][self._free]
        if not torch.allclose(inertia, inertia.diagonal(dim1=1, dim2=2).diag_embed(), rtol=1e-4, atol=1e-6):
            raise ValueError("the inertia of a free body is diagonal in its body frame, and one of them is not")

    def _inverse_inertia(self) -> Tensor:
        """``[bodies, 4]``: inverse mass and inverse principal moments of the sand bodies, zero for prescribed ones."""
        mass = wp.to_torch(self.model.body_inv_mass)[self._bodies]
        moments = wp.to_torch(self.model.body_inv_inertia)[self._bodies].diagonal(dim1=1, dim2=2)
        return torch.cat([mass[:, None], moments], dim=1) * self._free[:, None]

    @torch.inference_mode()
    def step(
        self,
        state_in: newton.State,
        state_out: newton.State,
        control: newton.Control | None,
        contacts: newton.Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance the model by one frame of the sand model (``dt == nesc.frame_dt``).

        Args:
            state_in: Input state. Its ``body_f`` is the load on the bodies; it is restored after the step.
            state_out: Output state (may alias ``state_in``).
            control: Controls, as the wrapped solver takes them.
            contacts: Contacts, as the wrapped solver takes them.
            dt: Step duration [s].
            observables: Observables container allocated by the wrapped solver, which fills it.
        """
        require_frame_step(self.nesc.frame_dt, dt)
        if state_in.body_f is None:
            raise ValueError("the sand wrench is added to body_f, and the state has none")
        with torch_on_warp_stream(self._device):
            force = wp.to_torch(state_in.body_f)
            origin = wp.to_torch(state_in.body_q)[self._bodies]
            twist = wp.to_torch(state_in.body_qd)[self._bodies]
            center = wp.to_torch(self.model.body_com)[self._bodies]
            # NeSC takes the pose of the center of mass, and Newton the pose of the body frame.
            pose = torch.cat([origin[:, :3] + rotate(origin[:, 3:], center), origin[:, 3:]], dim=1)
            self._memory = self.nesc.advance(self._memory, twist)
            wrench = self.nesc.wrench(
                self.elements,
                self._sets,
                pose,
                twist,
                self._memory,
                self.surface.select(self._worlds),
                inverse_inertia=self._inverse_inertia(),
                external_wrench=force[self._bodies],
            )
            force.index_add_(0, self._bodies, wrench)
            self.solver.step(state_in, state_out, control, contacts, dt, observables=observables)
            force.index_add_(0, self._bodies, wrench, alpha=-1.0)

    @torch.inference_mode()
    def reset(
        self,
        state: newton.State,
        world_mask: wp.array[wp.bool] | None = None,
        flags: newton.StateFlags | int | None = None,
    ) -> None:
        """Reset the wrapped solver and the memory of the sand bodies of the masked worlds.

        Args:
            state: State to reset in place.
            world_mask: Which worlds to reset, as for any solver. Default: all.
            flags: Which attributes of the state to reset, as for any solver.
        """
        self.solver.reset(state, world_mask, flags)
        with torch_on_warp_stream(self._device):
            if world_mask is None:
                self._memory = ContactMemory.at_rest((len(self._bodies),), device=self._device)
            else:
                world = wp.to_torch(self.model.body_world)[self._bodies].long()
                self._memory = reset_memory(self._memory, wp.to_torch(world_mask)[world])

    def notify_model_changed(self, flags: newton.ModelFlags | int) -> None:
        """Pass the notice to the wrapped solver. Mass, inertia and center of mass are read at every step."""
        self.solver.notify_model_changed(flags)
