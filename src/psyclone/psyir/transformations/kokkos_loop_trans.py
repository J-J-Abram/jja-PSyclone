# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

''' This module contains the KokkosLoopTrans transformation.'''

from typing import Any

from psyclone.psyir.nodes import (
    KokkosParallelForDirective, Literal, Loop, Node)
from psyclone.psyir.transformations.parallel_loop_trans import (
    ParallelLoopTrans)
from psyclone.psyir.transformations.transformation_error import (
    TransformationError)
from psyclone.utils import transformation_documentation_wrapper


@transformation_documentation_wrapper
class KokkosLoopTrans(ParallelLoopTrans):
    '''Offloads a loop (or a perfectly nested loop nest if `collapse` is
    given) by enclosing it in a
    :py:class:`~psyclone.psyir.nodes.KokkosParallelForDirective`. The
    :py:class:`~psyclone.psyir.backend.kokkos.KokkosWriter` generates a
    ``Kokkos::parallel_for`` from this directive, which runs on the GPU if
    Kokkos has been built with a GPU backend. The usual
    :py:class:`~psyclone.psyir.transformations.ParallelLoopTrans` dependence
    analysis is performed to check that the loop can safely be parallelised.

    For example:

    >>> from psyclone.psyir.backend.kokkos import KokkosWriter
    >>> from psyclone.psyir.frontend.fortran import FortranReader
    >>> from psyclone.psyir.nodes import Loop
    >>> from psyclone.psyir.transformations import KokkosLoopTrans
    >>> psyir = FortranReader().psyir_from_source("""
    ... subroutine add(a, b, n)
    ...     integer, intent(in) :: n
    ...     real, intent(inout) :: a(n)
    ...     real, intent(in) :: b(n)
    ...     integer :: i
    ...     do i = 1, n
    ...       a(i) = a(i) + b(i)
    ...     end do
    ... end subroutine add
    ... """)
    >>> KokkosLoopTrans().apply(psyir.walk(Loop)[0])
    >>> print(KokkosWriter()(psyir))
    #include <Kokkos_Core.hpp>
    <BLANKLINE>
    void add(double * __restrict__ a_ptr, int aLEN1, \
double * __restrict__ b_ptr, int bLEN1, int n){
      Kokkos::View<double*, Kokkos::LayoutLeft, \
Kokkos::DefaultExecutionSpace::memory_space, \
Kokkos::MemoryTraits<Kokkos::Unmanaged>> a(a_ptr, aLEN1);
      Kokkos::View<double*, Kokkos::LayoutLeft, \
Kokkos::DefaultExecutionSpace::memory_space, \
Kokkos::MemoryTraits<Kokkos::Unmanaged>> b(b_ptr, bLEN1);
      int i;
      Kokkos::parallel_for("add", Kokkos::RangePolicy<>(1, n + 1), \
KOKKOS_LAMBDA(const int i) {
        a(i - 1) = (a(i - 1) + b(i - 1));
      });
      Kokkos::fence();
    }
    <BLANKLINE>
    <BLANKLINE>

    '''
    def __str__(self):
        return "Adds a 'Kokkos parallel_for' directive to a loop"

    def _directive(self, children: list[Node],
                   collapse: int | None = None) -> KokkosParallelForDirective:
        '''
        Creates the KokkosParallelForDirective needed by this transformation.

        :param children: list of child nodes of the new directive Node.
        :param collapse: number of nested loops to collapse or None if
            no collapse is required.

        :returns: the new directive node.

        '''
        return KokkosParallelForDirective(children=children,
                                          collapse=collapse)

    def validate(self, node: Loop, options: dict[str, Any] | None = None,
                 **kwargs: Any) -> None:
        '''
        Checks that the supplied loop can be converted into a
        Kokkos::parallel_for.

        :param node: the loop to which the transformation will be applied.
        :param options: a dictionary with options for transformations.
        :param kwargs: the options accepted by the parent class.

        :raises TransformationError: if the step of the loop is not 1.

        '''
        super().validate(node, options=options, **kwargs)
        step = node.step_expr
        if not (isinstance(step, Literal) and step.value == "1"):
            raise TransformationError(
                f"{self.name} only supports loops with a step of 1 but the "
                f"loop over '{node.variable.name}' has step "
                f"'{step.debug_string()}'.")


# For Sphinx AutoAPI documentation generation
__all__ = ["KokkosLoopTrans"]
