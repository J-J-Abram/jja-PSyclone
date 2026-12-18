# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Performs pytest tests on the Kokkos directive PSyIR nodes.'''

import pytest

from psyclone.errors import GenerationError
from psyclone.psyir.nodes import (
    Assignment, KokkosParallelForDirective, Loop, Routine)
from psyclone.psyir.nodes.kokkos_directives import MAX_KOKKOS_COLLAPSE

# A routine with a perfectly-nested 2D loop nest.
CODE = '''
subroutine my_sub(a, n, m)
  integer, intent(in) :: n, m
  real, dimension(n, m), intent(out) :: a
  integer :: i, j
  do j = 1, m
    do i = 1, n
      a(i, j) = 0.0
    end do
  end do
end subroutine
'''


def make_directive(fortran_reader, collapse=None):
    '''Parses the CODE and wraps its outermost loop in a directive.

    :returns: the directive, which is attached to the routine.
    '''
    psyir = fortran_reader.psyir_from_source(CODE)
    loop = psyir.walk(Loop)[0]
    directive = KokkosParallelForDirective(children=[loop.detach()],
                                           collapse=collapse)
    psyir.walk(Routine)[0].addchild(directive)
    return directive


def test_kokkos_parallel_for_init_and_collapse():
    '''Tests the construction of the directive and the collapse setter.'''
    directive = KokkosParallelForDirective()
    assert directive.collapse is None
    assert KokkosParallelForDirective(collapse=2).collapse == 2
    directive.collapse = MAX_KOKKOS_COLLAPSE
    assert directive.collapse == MAX_KOKKOS_COLLAPSE
    directive.collapse = None
    assert directive.collapse is None

    for value in ("2", 2.0, True):
        with pytest.raises(TypeError) as err:
            directive.collapse = value
        assert ("The KokkosParallelForDirective collapse value must be a "
                "positive integer or None but found" in str(err.value))
    for value in (0, -1, MAX_KOKKOS_COLLAPSE + 1):
        with pytest.raises(ValueError) as err:
            directive.collapse = value
        assert (f"The KokkosParallelForDirective collapse value must be "
                f"between 1 and {MAX_KOKKOS_COLLAPSE} but found {value}."
                in str(err.value))


def test_kokkos_parallel_for_eq(fortran_reader):
    '''Tests that equality takes the collapse value into account.'''
    directive1 = make_directive(fortran_reader, collapse=2)
    directive2 = directive1.copy()
    assert directive1 == directive2
    directive2.collapse = 1
    assert directive1 != directive2


def test_kokkos_parallel_for_strings(fortran_reader):
    '''Tests node_str, begin_string and end_string.'''
    directive = make_directive(fortran_reader)
    assert directive.node_str(colour=False) == (
        "KokkosParallelForDirective[collapse=None]")
    assert directive.begin_string() == "kokkos parallel_for"
    assert directive.end_string() == ""
    directive.collapse = 2
    assert directive.node_str(colour=False) == (
        "KokkosParallelForDirective[collapse=2]")
    assert directive.begin_string() == "kokkos parallel_for collapse(2)"


def test_kokkos_parallel_for_parallel_loops(fortran_reader):
    '''Tests that parallel_loops returns the loops being parallelised.'''
    directive = make_directive(fortran_reader)
    outer = directive.dir_body[0]
    assert directive.parallel_loops == [outer]
    directive.collapse = 2
    assert directive.parallel_loops == [outer, outer.loop_body[0]]


def test_kokkos_parallel_for_parallel_loops_errors(fortran_reader):
    '''Tests that parallel_loops rejects bodies that are not loop nests.'''
    # More than one statement in the body.
    directive = make_directive(fortran_reader)
    directive.dir_body.addchild(directive.dir_body[0].copy())
    with pytest.raises(GenerationError) as err:
        _ = directive.parallel_loops
    assert ("A KokkosParallelForDirective can only be applied to a single "
            "loop but this Node has 2 children" in str(err.value))

    # An empty body.
    directive = make_directive(fortran_reader)
    directive.dir_body[0].detach()
    with pytest.raises(GenerationError) as err:
        _ = directive.parallel_loops
    assert ("A KokkosParallelForDirective can only be applied to a single "
            "loop but this Node has 0 children" in str(err.value))

    # A single statement that is not a loop.
    directive = make_directive(fortran_reader)
    assignment = directive.walk(Assignment)[0].copy()
    directive.dir_body[0].replace_with(assignment)
    with pytest.raises(GenerationError) as err:
        _ = directive.parallel_loops
    assert ("A KokkosParallelForDirective can only be applied to a loop but "
            "this Node has a child of type 'Assignment'" in str(err.value))

    # Collapse of more loops than are available.
    directive = make_directive(fortran_reader, collapse=3)
    with pytest.raises(GenerationError) as err:
        _ = directive.parallel_loops
    assert ("KokkosParallelForDirective must have as many immediately "
            "nested loops as the collapse clause specifies but" in
            str(err.value))
    assert "has a collapse=3 and the nested body at depth 2" in str(err.value)


def test_kokkos_parallel_for_validate_global_constraints(fortran_reader):
    '''Tests that the global constraints check the loop nest.'''
    directive = make_directive(fortran_reader, collapse=2)
    directive.validate_global_constraints()
    directive.collapse = 3
    with pytest.raises(GenerationError) as err:
        directive.validate_global_constraints()
    assert "nested body at depth 2 cannot be collapsed" in str(err.value)


def test_kokkos_parallel_for_in_fortran(fortran_reader, fortran_writer):
    '''Tests that the Fortran backend treats the directive as a comment-like
    sentinel with no closing statement.'''
    directive = make_directive(fortran_reader, collapse=2)
    code = fortran_writer(directive.root)
    assert "!$kokkos parallel_for collapse(2)\n" in code
    assert "end parallel_for" not in code
