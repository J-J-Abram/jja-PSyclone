# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Performs pytest tests on the KokkosParallelLoopTrans transformation.'''

import pytest

from psyclone.psyir.nodes import (
    Assignment, KokkosParallelForDirective, Loop, Routine)
from psyclone.psyir.nodes.kokkos_directives import MAX_KOKKOS_COLLAPSE
from psyclone.psyir.transformations import (
    KokkosParallelLoopTrans, TransformationError)


def test_kokkos_parallel_loop_trans_str():
    '''Tests the string representation and name of the transformation.'''
    trans = KokkosParallelLoopTrans()
    assert str(trans) == "Add a 'Kokkos parallel_for' to a loop"
    assert trans.name == "KokkosParallelLoopTrans"


def test_kokkos_parallel_loop_trans_apply(fortran_reader, fortran_writer):
    '''Tests that the transformation wraps the loop in a directive.'''
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub(a, n)
          integer, intent(in) :: n
          real, dimension(n), intent(out) :: a
          integer :: i
          do i = 1, n
            a(i) = 0.0
          end do
        end subroutine''')
    KokkosParallelLoopTrans().apply(psyir.walk(Loop)[0])
    directives = psyir.walk(KokkosParallelForDirective)
    assert len(directives) == 1
    assert directives[0].collapse is None
    assert isinstance(directives[0].parent, Routine)
    assert isinstance(directives[0].parallel_loops[0], Loop)
    assert "  !$kokkos parallel_for\n  do i = 1, n, 1\n" in (
        fortran_writer(psyir))


def test_kokkos_parallel_loop_trans_collapse(fortran_reader):
    '''Tests that the collapse option is passed to the directive.'''
    code = '''
        subroutine my_sub(a, n)
          integer, intent(in) :: n
          real, dimension(n, n), intent(out) :: a
          integer :: i, j
          do j = 1, n
            do i = 1, n
              a(i, j) = 0.0
            end do
          end do
        end subroutine'''
    psyir = fortran_reader.psyir_from_source(code)
    KokkosParallelLoopTrans().apply(psyir.walk(Loop)[0], collapse=True)
    assert psyir.walk(KokkosParallelForDirective)[0].collapse == 2

    psyir = fortran_reader.psyir_from_source(code)
    KokkosParallelLoopTrans().apply(psyir.walk(Loop)[0], collapse=1)
    assert psyir.walk(KokkosParallelForDirective)[0].collapse == 1


def test_kokkos_parallel_loop_trans_collapse_limit(fortran_reader):
    '''Tests that the collapse value is limited to the maximum rank that
    Kokkos supports.'''
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub(a)
          real, dimension(2,2,2,2,2,2,2), intent(out) :: a
          integer :: i1, i2, i3, i4, i5, i6, i7
          do i7 = 1, 2
          do i6 = 1, 2
          do i5 = 1, 2
          do i4 = 1, 2
          do i3 = 1, 2
          do i2 = 1, 2
          do i1 = 1, 2
            a(i1, i2, i3, i4, i5, i6, i7) = 0.0
          end do
          end do
          end do
          end do
          end do
          end do
          end do
        end subroutine''')
    assert MAX_KOKKOS_COLLAPSE == 6
    KokkosParallelLoopTrans().apply(psyir.walk(Loop)[0], collapse=True)
    directive = psyir.walk(KokkosParallelForDirective)[0]
    assert directive.collapse == MAX_KOKKOS_COLLAPSE
    assert len(directive.parallel_loops) == MAX_KOKKOS_COLLAPSE


def test_kokkos_parallel_loop_trans_validate_errors(fortran_reader):
    '''Tests the errors raised by the validation of the transformation.'''
    trans = KokkosParallelLoopTrans()
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub(a, n)
          integer, intent(in) :: n
          real, dimension(n), intent(inout) :: a
          integer :: i
          do i = 1, n, 2
            a(i) = 0.0
          end do
          do i = 2, n
            a(i) = a(i - 1) + 1.0
          end do
        end subroutine''')
    loops = psyir.walk(Loop)

    # The target must be a loop.
    with pytest.raises(TransformationError) as err:
        trans.apply(psyir.walk(Assignment)[0])
    assert ("Target of KokkosParallelLoopTrans transformation must be a "
            "sub-class of Loop but got 'Assignment'" in str(err.value))

    # Kokkos policies have no step.
    with pytest.raises(TransformationError) as err:
        trans.apply(loops[0])
    assert ("KokkosParallelLoopTrans can only be applied to loops with a "
            "step of 1 but the loop over 'i' has a step of '2'."
            in str(err.value))

    # The dependency analysis of the parent class is applied.
    with pytest.raises(TransformationError):
        trans.apply(loops[1])
    assert not psyir.walk(KokkosParallelForDirective)
