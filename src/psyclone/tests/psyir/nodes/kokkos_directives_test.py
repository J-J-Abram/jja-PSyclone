# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Tests for the Kokkos directive nodes.'''

import pytest

from psyclone.errors import GenerationError
from psyclone.psyir.nodes import KokkosParallelForDirective, Loop

CODE = '''
subroutine sub(a, n)
  integer, intent(in) :: n
  real, intent(inout) :: a(n, n)
  integer :: i, j
  do j = 1, n
    do i = 1, n
      a(i, j) = 0.0
    end do
  end do
end subroutine sub
'''


def test_kokkos_parallel_for_collapse():
    '''Test the collapse property validates its value.'''
    assert KokkosParallelForDirective().collapse is None
    assert KokkosParallelForDirective(collapse=3).collapse == 3
    with pytest.raises(TypeError) as err:
        KokkosParallelForDirective(collapse="2")
    assert ("The KokkosParallelForDirective collapse value must be an "
            "integer or None, but '2' has been given." in str(err.value))
    # A bool is an int in Python but is not a sensible collapse value.
    with pytest.raises(TypeError) as err:
        KokkosParallelForDirective(collapse=True)
    assert "must be an integer or None, but 'True'" in str(err.value)
    for value in (0, 7):
        with pytest.raises(ValueError) as err:
            KokkosParallelForDirective(collapse=value)
        assert ("The KokkosParallelForDirective collapse value must be "
                f"between 1 and 6, but '{value}' has been given."
                in str(err.value))


def test_kokkos_parallel_for_strings_and_eq():
    '''Test the directive strings and the equality and copy behaviour.'''
    directive = KokkosParallelForDirective(collapse=2)
    assert directive.begin_string() == "kokkos parallel_for"
    assert directive.end_string() == "end kokkos parallel_for"
    assert directive == KokkosParallelForDirective(collapse=2)
    assert directive != KokkosParallelForDirective(collapse=3)
    assert directive.copy().collapse == 2


def test_kokkos_parallel_for_collapsed_loops(fortran_reader):
    '''Test that collapsed_loops returns the loops that are collapsed.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    outer = psyir.walk(Loop)[0]
    inner = psyir.walk(Loop)[1]
    directive = KokkosParallelForDirective(children=[outer.detach()])
    assert directive.collapsed_loops == [outer]
    directive.collapse = 2
    assert directive.collapsed_loops == [outer, inner]
    directive.validate_global_constraints()


def test_kokkos_parallel_for_collapsed_loops_errors(fortran_reader):
    '''Test that collapsed_loops rejects bodies that are not loop nests of
    the required depth.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    outer = psyir.walk(Loop)[0]
    inner = psyir.walk(Loop)[1]
    # Collapsing more loops than there are in the nest.
    directive = KokkosParallelForDirective(collapse=3,
                                           children=[outer.detach()])
    with pytest.raises(GenerationError) as err:
        _ = directive.collapsed_loops
    assert ("A KokkosParallelForDirective must contain a single Loop with "
            "as many perfectly nested loops as its collapse value (3) but "
            "the statement at depth 2 is not a Loop." in str(err.value))
    # A body with more than one statement.
    inner.parent.addchild(inner.copy())
    directive.collapse = 2
    with pytest.raises(GenerationError) as err:
        _ = directive.collapsed_loops
    assert "the statement at depth 1 is not a Loop" in str(err.value)
    # An empty body.
    empty = KokkosParallelForDirective()
    with pytest.raises(GenerationError) as err:
        empty.validate_global_constraints()
    assert "the statement at depth 0 is not a Loop" in str(err.value)


def test_kokkos_parallel_for_validate_step(fortran_reader):
    '''Test that validate_global_constraints rejects loops with a step
    other than 1.'''
    psyir = fortran_reader.psyir_from_source(
        CODE.replace("do j = 1, n", "do j = 1, n, 2"))
    directive = KokkosParallelForDirective(
        children=[psyir.walk(Loop)[0].detach()])
    with pytest.raises(GenerationError) as err:
        directive.validate_global_constraints()
    assert ("A KokkosParallelForDirective only supports loops with a step "
            "of 1 but the loop over 'j' has step '2'." in str(err.value))
