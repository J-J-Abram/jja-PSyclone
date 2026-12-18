# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''This module provides the KokkosParallelLoopTrans transformation.'''

from psyclone.psyir.nodes import KokkosParallelForDirective, Literal, Node
from psyclone.psyir.nodes.kokkos_directives import MAX_KOKKOS_COLLAPSE
from psyclone.psyir.transformations.parallel_loop_trans import (
    ParallelLoopTrans)
from psyclone.psyir.transformations.transformation_error import (
    TransformationError)
from psyclone.utils import transformation_documentation_wrapper


@transformation_documentation_wrapper
class KokkosParallelLoopTrans(ParallelLoopTrans):
    '''Marks a loop (or a nest of perfectly-nested loops, if the ``collapse``
    option is given) to be executed as a ``Kokkos::parallel_for``. The
    transformation reuses the dependency analysis of its parent class to
    ensure that the iterations of the loop are independent. For example:

    >>> from psyclone.psyir.frontend.fortran import FortranReader
    >>> from psyclone.psyir.backend.kokkos import KokkosWriter
    >>> from psyclone.psyir.nodes import Loop
    >>> from psyclone.psyir.transformations import KokkosParallelLoopTrans
    >>> psyir = FortranReader().psyir_from_source("""
    ... subroutine my_subroutine(a, n)
    ...     integer, intent(in) :: n
    ...     real, dimension(n), intent(out) :: a
    ...     integer :: i
    ...     do i = 1, n
    ...         a(i) = 0.0
    ...     end do
    ... end subroutine
    ... """)
    >>> KokkosParallelLoopTrans().apply(psyir.walk(Loop)[0])

    The Kokkos backend can then be used to generate the C++ code for the
    routine (using ``KokkosWriter()(psyir)``).

    Parallel loops must have a step of 1 and reductions are not yet
    supported.

    '''
    def __str__(self) -> str:
        return "Add a 'Kokkos parallel_for' to a loop"

    def _directive(self, children: list[Node],
                   collapse: int | None = None
                   ) -> KokkosParallelForDirective:
        '''Creates the KokkosParallelForDirective needed by this
        transformation.

        :param children: the nodes that will be children of the directive.
        :param collapse: the number of nested loops to collapse or None.
            Kokkos can only collapse up to MAX_KOKKOS_COLLAPSE loops so
            larger values are reduced to that maximum.

        :returns: the new directive node.

        '''
        if collapse is not None:
            collapse = min(collapse, MAX_KOKKOS_COLLAPSE)
        return KokkosParallelForDirective(children=children,
                                          collapse=collapse)

    def validate(self, node: Node, options=None, **kwargs) -> None:
        '''Checks that the transformation can be applied to the supplied
        node.

        :param node: the loop to parallelise.
        :param options: a dictionary with options for transformations.

        :raises TransformationError: if the step of the loop is not the
            literal 1.
        :raises TransformationError: if any of the checks of the parent
            class fail.

        '''
        # The parent class checks that the node is a Loop.
        super().validate(node, options=options, **kwargs)
        step = node.step_expr
        if not (isinstance(step, Literal) and step.value == "1"):
            raise TransformationError(
                f"{self.name} can only be applied to loops with a step "
                f"of 1 but the loop over '{node.variable.name}' has a "
                f"step of '{step.debug_string()}'.")


# For Sphinx AutoAPI documentation generation
__all__ = ["KokkosParallelLoopTrans"]
