# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Tests for the Kokkos PSyIR backend.'''

import pytest

from psyclone.psyir.backend.kokkos import KokkosWriter
from psyclone.psyir.backend.visitor import VisitorError
from psyclone.psyir.frontend.fortran import FortranReader
from psyclone.psyir.nodes import KokkosParallelForDirective, Loop
from psyclone.psyir.transformations import KokkosLoopTrans


def test_kokkos_writer_gen_declaration_and_indices(fortran_reader):
    '''Test the C++ specific declarations and the array indexing.'''
    psyir = fortran_reader.psyir_from_source('''
    subroutine sub(a, n)
      integer, intent(in) :: n
      real, intent(inout) :: a(n, n, n)
      a(1, n, 3) = 1.0
    end subroutine sub
    ''')
    writer = KokkosWriter()
    symbol = psyir.children[0].symbol_table.lookup("a")
    # An array is declared as an unmanaged, column-major View.
    assert writer.gen_declaration(symbol) == (
        "Kokkos::View<double***, Kokkos::LayoutLeft, "
        "Kokkos::DefaultExecutionSpace::memory_space, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> a")
    # A scalar keeps its normal C declaration.
    assert writer.gen_declaration(
        psyir.children[0].symbol_table.lookup("n")) == "int n"
    code = writer(psyir)
    assert "a(1 - 1,n - 1,3 - 1) = 1.0;" in code


def test_kokkos_writer_routine(fortran_reader):
    '''Test the generation of a function, including the Kokkos header, the
    extent arguments and the local declarations.'''
    psyir = fortran_reader.psyir_from_source('''
    subroutine sub(a, b, n)
      integer, intent(in) :: n
      real, intent(inout) :: a(n)
      real, intent(in) :: b(n, 2)
      real :: tmp
      tmp = b(1, 2)
      a(1) = tmp
    end subroutine sub
    ''')
    code = KokkosWriter()(psyir)
    assert code == (
        "#include <Kokkos_Core.hpp>\n\n"
        "void sub(double * __restrict__ a_ptr, int aLEN1, "
        "double * __restrict__ b_ptr, int bLEN1, int bLEN2, int n){\n"
        "  Kokkos::View<double*, Kokkos::LayoutLeft, "
        "Kokkos::DefaultExecutionSpace::memory_space, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> a(a_ptr, aLEN1);\n"
        "  Kokkos::View<double**, Kokkos::LayoutLeft, "
        "Kokkos::DefaultExecutionSpace::memory_space, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> b(b_ptr, bLEN1, bLEN2);\n"
        "  double tmp;\n"
        "  tmp = b(1 - 1,2 - 1);\n"
        "  a(1 - 1) = tmp;\n"
        "}\n\n")


def test_kokkos_writer_routine_errors(fortran_reader):
    '''Test that unsupported arguments and locals are reported.'''
    psyir = fortran_reader.psyir_from_source('''
    subroutine sub(n)
      integer, intent(inout) :: n
      n = 1
    end subroutine sub
    ''')
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("Cannot generate Kokkos code for routine 'sub' because scalar "
            "argument 'n' is not intent(in) and scalars are passed by value."
            in str(err.value))
    psyir = fortran_reader.psyir_from_source('''
    subroutine sub()
      real :: tmp(10)
      tmp(1) = 1.0
    end subroutine sub
    ''')
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("Cannot generate Kokkos code for routine 'sub' because it has "
            "a local array ('tmp')." in str(err.value))


CODE = '''
subroutine sub(a, b, n, m)
  integer, intent(in) :: n, m
  real, intent(inout) :: a(n, m)
  real, intent(in) :: b(n, m)
  integer :: i, j
  real :: tmp
  do j = 1, m
    do i = 1, n
      tmp = 2.0 * b(i, j)
      a(i, j) = a(i, j) + tmp
    end do
  end do
end subroutine sub
'''


def test_kokkos_writer_parallel_for_single_loop(fortran_reader):
    '''Test a Kokkos::parallel_for over a single loop, where the inner loop
    and the scalar temporary are private to the iteration.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    KokkosLoopTrans().apply(psyir.walk(Loop)[0])
    code = KokkosWriter()(psyir)
    assert (
        "  Kokkos::parallel_for(\"sub\", Kokkos::RangePolicy<>(1, m + 1), "
        "KOKKOS_LAMBDA(const int j) {\n"
        "    int i;\n"
        "    double tmp;\n"
        "    for(i=1; i<=n; i+=1)\n"
        "    {\n"
        "      tmp = (2.0 * b(i - 1,j - 1));\n"
        "      a(i - 1,j - 1) = (a(i - 1,j - 1) "
        "+ tmp);\n"
        "    }\n"
        "  });\n"
        "  Kokkos::fence();\n" in code)


def test_kokkos_writer_parallel_for_collapse(fortran_reader):
    '''Test a Kokkos::parallel_for with a multi-dimensional range, in which
    the innermost loop is the first (fastest) dimension.'''
    psyir = fortran_reader.psyir_from_source(CODE)
    KokkosLoopTrans().apply(psyir.walk(Loop)[0], collapse=2)
    code = KokkosWriter()(psyir)
    assert (
        "  Kokkos::parallel_for(\"sub\", "
        "Kokkos::MDRangePolicy<Kokkos::Rank<2, Kokkos::Iterate::Left, "
        "Kokkos::Iterate::Left>>({1, 1}, "
        "{n + 1, m + 1}), KOKKOS_LAMBDA(const int i, const int j) {\n"
        "    double tmp;\n"
        "    tmp = (2.0 * b(i - 1,j - 1));\n"
        "    a(i - 1,j - 1) = (a(i - 1,j - 1) "
        "+ tmp);\n"
        "  });\n"
        "  Kokkos::fence();\n" in code)


def test_kokkos_writer_parallel_for_without_routine():
    '''Test the label used when the directive is not inside a routine.'''
    directive = KokkosParallelForDirective()
    psyir = FortranReader().psyir_from_source('''
    subroutine sub(n)
      integer, intent(in) :: n
      integer :: i
      do i = 1, n
      end do
    end subroutine sub
    ''')
    directive.dir_body.addchild(psyir.walk(Loop)[0].detach())
    code = KokkosWriter()(directive)
    assert "Kokkos::parallel_for(\"kokkos_parallel_for\"" in code


def test_kokkos_writer_parallel_for_not_private(fortran_reader):
    '''Test that a scalar that is not private to each iteration is
    reported.'''
    psyir = fortran_reader.psyir_from_source('''
    subroutine sub(a, n)
      integer, intent(in) :: n
      real, intent(inout) :: a(n)
      integer :: i
      real :: tmp
      tmp = 0.0
      do i = 1, n
        a(i) = a(i) + tmp
        tmp = a(i)
      end do
    end subroutine sub
    ''')
    KokkosLoopTrans().apply(psyir.walk(Loop)[0], force=True)
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("Cannot generate a Kokkos::parallel_for because the following "
            "scalars are not private to each iteration: ['tmp']."
            in str(err.value))
