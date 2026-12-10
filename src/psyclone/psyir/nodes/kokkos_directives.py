# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''This module contains the Kokkos-specific PSyIR nodes. Kokkos is not a
directive-based programming model (kernels are expressed as C++ lambdas
passed to ``Kokkos::parallel_for``) but, in the PSyIR, a parallel loop nest
is still best represented as a directive wrapping the loop(s) to be
parallelised. This allows the existing parallelisation transformations and
dependency analysis to be reused.

'''

from psyclone.errors import GenerationError
from psyclone.psyir.nodes.data_sharing_attribute_mixin import (
    DataSharingAttributeMixin)
from psyclone.psyir.nodes.directive import RegionDirective
from psyclone.psyir.nodes.loop import Loop


#: The maximum number of loops that Kokkos can collapse into a single
#: ``MDRangePolicy`` (this is the maximum rank supported by Kokkos).
MAX_KOKKOS_COLLAPSE = 6


class KokkosParallelForDirective(DataSharingAttributeMixin, RegionDirective):
    '''Class representing a ``Kokkos::parallel_for`` over a (possibly
    collapsed) loop nest. The directive's body must be a single Loop. If
    ``collapse`` is greater than one then that Loop must be the outermost of
    ``collapse`` perfectly-nested loops, which will be mapped onto a
    ``Kokkos::MDRangePolicy`` of that rank.

    :param collapse: the number of perfectly-nested loops to collapse into a
        single iteration space or None (equivalent to a collapse of 1).
    :param kwargs: additional keyword arguments provided to the PSyIR node.

    '''
    _children_valid_format = "Schedule"

    def __init__(self, collapse: int | None = None, **kwargs):
        super().__init__(**kwargs)
        self._collapse = None
        self.collapse = collapse  # Use setter with error checking.

    def __eq__(self, other) -> bool:
        '''Two KokkosParallelForDirective nodes are equal if they have the
        same collapse value (and the inherited equality is True).

        :param other: the object to check equality to.

        :returns: whether other is equal to self.

        '''
        is_eq = super().__eq__(other)
        return is_eq and self.collapse == other.collapse

    @property
    def collapse(self) -> int | None:
        '''
        :returns: the number of perfectly-nested loops to collapse into a
            single iteration space, or None if there is no collapse.

        '''
        return self._collapse

    @collapse.setter
    def collapse(self, value: int | None) -> None:
        '''
        :param value: the number of perfectly-nested loops to collapse or
            None.

        :raises TypeError: if the value is not an integer or None.
        :raises ValueError: if the value is not positive or exceeds the
            maximum rank supported by Kokkos.

        '''
        if value is not None and (isinstance(value, bool) or
                                  not isinstance(value, int)):
            raise TypeError(
                f"The {type(self).__name__} collapse value must be a "
                f"positive integer or None but found '{value}'.")
        if value is not None and not 0 < value <= MAX_KOKKOS_COLLAPSE:
            raise ValueError(
                f"The {type(self).__name__} collapse value must be between 1 "
                f"and {MAX_KOKKOS_COLLAPSE} but found {value}.")
        self._collapse = value

    @property
    def parallel_loops(self) -> list[Loop]:
        '''
        :returns: the perfectly-nested loops (outermost first) that are
            mapped onto the Kokkos iteration space.

        :raises GenerationError: if the body of this directive is not a
            single Loop, or if it does not contain as many perfectly-nested
            loops as the collapse value specifies.

        '''
        if len(self.dir_body.children) != 1:
            raise GenerationError(
                f"A {type(self).__name__} can only be applied to a single "
                f"loop but this Node has {len(self.dir_body.children)} "
                f"children: {self.dir_body.children}")
        loops = []
        cursor = self.dir_body
        for depth in range(self._collapse or 1):
            if len(cursor.children) != 1 or not isinstance(cursor[0], Loop):
                if depth == 0:
                    raise GenerationError(
                        f"A {type(self).__name__} can only be applied to a "
                        f"loop but this Node has a child of type "
                        f"'{type(cursor[0]).__name__}'")
                raise GenerationError(
                    f"{type(self).__name__} must have as many immediately "
                    f"nested loops as the collapse clause specifies but "
                    f"'{self}' has a collapse={self._collapse} and the "
                    f"nested body at depth {depth} cannot be collapsed.")
            loops.append(cursor[0])
            cursor = cursor[0].loop_body
        return loops

    def node_str(self, colour: bool = True) -> str:
        '''
        :param colour: whether or not to include colour control codes.

        :returns: a text description of this node, possibly coloured.

        '''
        return f"{self.coloured_name(colour)}[collapse={self.collapse}]"

    def begin_string(self) -> str:
        '''Returns the beginning statement of this directive, i.e.
        "kokkos parallel_for". The visitor is responsible for adding the
        correct directive beginning (e.g. "!$" in Fortran). Note that
        non-Kokkos backends only ever see this as a (harmless) comment.

        :returns: the beginning statement for this directive.

        '''
        string = "kokkos parallel_for"
        if self._collapse:
            string += f" collapse({self._collapse})"
        return string

    def end_string(self) -> str:
        '''
        :returns: the end statement for this directive, which is empty as
            Kokkos has no closing statement.

        '''
        return ""

    def validate_global_constraints(self) -> None:
        '''Perform validation checks that can only be done at code-generation
        time.

        :raises GenerationError: if the body of this directive is not a
            (collapsible) loop nest.

        '''
        # Accessing the property performs the validation.
        _ = self.parallel_loops
        super().validate_global_constraints()


# For automatic API documentation generation
__all__ = ["KokkosParallelForDirective", "MAX_KOKKOS_COLLAPSE"]
