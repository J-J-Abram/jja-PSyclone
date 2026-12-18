# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''This module contains the Kokkos-specific directive nodes.'''

from psyclone.errors import GenerationError
from psyclone.psyir.nodes.data_sharing_attribute_mixin import (
    DataSharingAttributeMixin)
from psyclone.psyir.nodes.directive import RegionDirective
from psyclone.psyir.nodes.literal import Literal
from psyclone.psyir.nodes.loop import Loop

# The maximum rank supported by Kokkos::MDRangePolicy.
MAX_KOKKOS_COLLAPSE = 6


class KokkosParallelForDirective(DataSharingAttributeMixin, RegionDirective):
    '''Represents a Kokkos::parallel_for over a (perfectly nested) loop
    nest. The body of the directive must be a single Loop and the first
    `collapse` loops of the nest are mapped onto the Kokkos iteration
    space. Kokkos executes the loop nest on its default execution space,
    which is a GPU if Kokkos has been built with a GPU backend.

    There is no Fortran syntax for this directive, it is only
    meaningful to the :py:class:`~psyclone.psyir.backend.kokkos.KokkosWriter`.

    :param collapse: the number of perfectly nested loops that make up the
        Kokkos iteration space, or None for a single loop.
    :param kwargs: additional keyword arguments provided to the super class.

    '''
    def __init__(self, collapse: int | None = None, **kwargs):
        self.collapse = collapse
        super().__init__(**kwargs)

    def __eq__(self, other) -> bool:
        '''
        :param other: the object to check equality to.

        :returns: whether other is equal to self, i.e. it is also a
            KokkosParallelForDirective with the same collapse value.

        '''
        return super().__eq__(other) and self.collapse == other.collapse

    @property
    def collapse(self) -> int | None:
        '''
        :returns: the number of nested loops that make up the iteration
            space or None for a single loop.

        '''
        return self._collapse

    @collapse.setter
    def collapse(self, value: int | None) -> None:
        '''
        :param value: the number of nested loops that make up the iteration
            space or None for a single loop.

        :raises TypeError: if the value is not an integer or None.
        :raises ValueError: if the value is not between 1 and 6.

        '''
        if value is not None and (isinstance(value, bool) or
                                  not isinstance(value, int)):
            raise TypeError(
                f"The KokkosParallelForDirective collapse value must be an "
                f"integer or None, but '{value}' has been given.")
        if value is not None and not 1 <= value <= MAX_KOKKOS_COLLAPSE:
            raise ValueError(
                f"The KokkosParallelForDirective collapse value must be "
                f"between 1 and {MAX_KOKKOS_COLLAPSE}, but '{value}' has "
                f"been given.")
        self._collapse = value

    @property
    def collapsed_loops(self) -> list[Loop]:
        '''
        :returns: the loops mapped onto the Kokkos iteration space, from the
            outermost to the innermost.

        :raises GenerationError: if the body of this directive is not a
            single Loop containing `collapse` perfectly nested loops.

        '''
        loops = []
        body = self.dir_body.children
        node = body[0] if len(body) == 1 else None
        for depth in range(self.collapse or 1):
            if not isinstance(node, Loop):
                raise GenerationError(
                    f"A KokkosParallelForDirective must contain a single "
                    f"Loop with as many perfectly nested loops as its "
                    f"collapse value ({self.collapse or 1}) but the "
                    f"statement at depth {depth} is not a Loop.")
            loops.append(node)
            body = node.loop_body.children
            node = body[0] if len(body) == 1 else None
        return loops

    def validate_global_constraints(self) -> None:
        '''Perform validation checks that can only be done at code-generation
        time.

        :raises GenerationError: if the body is not a perfectly nested loop
            nest of the required depth.
        :raises GenerationError: if any of the loops has a step other than 1
            (Kokkos iteration spaces are contiguous).

        '''
        for loop in self.collapsed_loops:
            step = loop.step_expr
            if not (isinstance(step, Literal) and step.value == "1"):
                raise GenerationError(
                    f"A KokkosParallelForDirective only supports loops with "
                    f"a step of 1 but the loop over '{loop.variable.name}' "
                    f"has step '{step.debug_string()}'.")
        super().validate_global_constraints()

    def begin_string(self) -> str:
        '''
        :returns: the opening statement of this directive.

        '''
        return "kokkos parallel_for"

    def end_string(self) -> str:
        '''
        :returns: the closing statement of this directive.

        '''
        return "end kokkos parallel_for"


# For automatic API documentation generation
__all__ = ["KokkosParallelForDirective"]
