# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Tests for the KokkosLoopTrans transformation.'''

import pytest

from psyclone.psyir.nodes import KokkosParallelForDirective, Loop
from psyclone.psyir.transformations import (
    KokkosLoopTrans, TransformationError)

CODE = '''
subroutine sub(a, b, n)
  integer, intent(in) :: n
  real, intent(inout) :: a(n, n)
  real, intent(in) :: b(n, n)
  integer :: i, j
  do j = 1, n
    do i = 1, n
      a(i, j) = b(i, j)
    end do
  end do
  do j = 2, n, 2
    do i = 1, n
      a(i, j) = b(i, j)
    end do
  end do
  do j = 2, n
    do i = 1, n
      a(i, j) = a(i, j - 1)
    end do
  end do
end subroutine sub
'''


def test_kokkos_loop_trans_str():
    '''Test the string representation of the transformation.'''
    assert (str(KokkosLoopTrans()) ==
            "Adds a 'Kokkos parallel_for' directive to a loop")


def test_kokkos_loop_trans_apply(fortran_reader):
    '''Test that the transformation inserts the directive around a loop.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    loop = psyir.walk(Loop, stop_type=Loop)[0]
    KokkosLoopTrans().apply(loop)
    directive = psyir.walk(KokkosParallelForDirective)[0]
    assert directive.collapse is None
    assert directive.dir_body[0] is loop


def test_kokkos_loop_trans_apply_collapse(fortran_reader):
    '''Test that the collapse option is passed to the directive.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    loop = psyir.walk(Loop, stop_type=Loop)[0]
    KokkosLoopTrans().apply(loop, collapse=2)
    directive = psyir.walk(KokkosParallelForDirective)[0]
    assert directive.collapse == 2
    assert directive.dir_body[0] is loop


def test_kokkos_loop_trans_validate_step(fortran_reader):
    '''Test that loops with a step other than 1 are rejected.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    loop = psyir.walk(Loop, stop_type=Loop)[1]
    with pytest.raises(TransformationError) as err:
        KokkosLoopTrans().apply(loop)
    assert ("KokkosLoopTrans only supports loops with a step of 1 but the "
            "loop over 'j' has step '2'." in str(err.value))
    assert not psyir.walk(KokkosParallelForDirective)


def test_kokkos_loop_trans_validate_dependence(fortran_reader):
    '''Test that the parallelisation dependence analysis is performed.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    loop = psyir.walk(Loop, stop_type=Loop)[2]
    with pytest.raises(TransformationError) as err:
        KokkosLoopTrans().apply(loop)
    assert ("Loop cannot be parallelised because:\nError: The write access "
            "to 'a(i,j)' in 'a(i,j) = a(i,j - 1)'" in str(err.value))
    # The check can be bypassed.
    KokkosLoopTrans().apply(loop, force=True)
    assert psyir.walk(KokkosParallelForDirective)
