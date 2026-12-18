# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Performs pytest tests on the psyclone.psyir.backend.kokkos module.'''

import pytest

from psyclone.psyir.backend.kokkos import KokkosWriter
from psyclone.psyir.backend.visitor import VisitorError
from psyclone.psyir.nodes import (
    KokkosParallelForDirective, Literal, Loop, Range, Routine)
from psyclone.psyir.symbols import (
    ArgumentInterface, ArrayType, DataSymbol, ScalarType,
    UnresolvedInterface, UnsupportedFortranType)
from psyclone.psyir.transformations import KokkosParallelLoopTrans


def parallelise(fortran_reader, code, **kwargs):
    '''Parses the code and applies the KokkosParallelLoopTrans to its first
    loop.

    :returns: the PSyIR of the code.
    '''
    psyir = fortran_reader.psyir_from_source(code)
    KokkosParallelLoopTrans().apply(psyir.walk(Loop)[0], **kwargs)
    return psyir


def test_kokkos_writer_init():
    '''Tests that arrays are indexed using parentheses.'''
    assert KokkosWriter().array_parenthesis == ("(", ")")


def test_kokkos_writer_gen_type():
    '''Tests the mapping from PSyIR types to C++ types.'''
    writer = KokkosWriter()
    assert writer.gen_type(ScalarType.integer_type()) == "int"
    assert writer.gen_type(ScalarType.boolean_type()) == "bool"
    assert writer.gen_type(ScalarType.character_type()) == "char"
    assert writer.gen_type(ScalarType.real_type()) == "double"
    assert writer.gen_type(ScalarType.real_double_type()) == "double"
    assert writer.gen_type(ScalarType.real8_type()) == "double"
    assert writer.gen_type(ScalarType.real_single_type()) == "float"
    assert writer.gen_type(ScalarType.real4_type()) == "float"
    assert writer.gen_type(ScalarType(ScalarType.Intrinsic.INTEGER, 8)) == (
        "long")
    assert writer.gen_type(ScalarType(ScalarType.Intrinsic.INTEGER,
                                      ScalarType.Precision.DOUBLE)) == "long"
    # The element type is used for arrays.
    assert writer.gen_type(ArrayType(ScalarType.real4_type(), [2])) == "float"
    with pytest.raises(NotImplementedError) as err:
        writer.gen_type(ScalarType.complex_type())
    assert "Could not generate Kokkos type for datatype" in str(err.value)


def test_kokkos_writer_gen_declaration_scalars():
    '''Tests the declaration of scalar symbols.'''
    writer = KokkosWriter()
    assert writer.gen_declaration(
        DataSymbol("a", ScalarType.integer_type())) == "int a"
    assert writer.gen_declaration(
        DataSymbol("a", ScalarType.real_single_type())) == "float a"
    symbol = DataSymbol("a", ScalarType.complex_type())
    with pytest.raises(NotImplementedError) as err:
        writer.gen_declaration(symbol)
    assert ("Could not generate Kokkos definition for variable 'a', type "
            in str(err.value))
    assert "is not yet supported." in str(err.value)


def test_kokkos_writer_gen_declaration_arrays():
    '''Tests the declaration of array symbols as unmanaged Kokkos Views.'''
    writer = KokkosWriter()
    array_type = ArrayType(ScalarType.real_type(), [2, 3])
    # Arguments that are only read are declared const.
    symbol = DataSymbol("a", array_type,
                        interface=ArgumentInterface(
                            ArgumentInterface.Access.READ))
    assert writer.gen_declaration(symbol) == (
        "Kokkos::View<const double**, Kokkos::LayoutLeft, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> a")
    symbol = DataSymbol("a", array_type,
                        interface=ArgumentInterface(
                            ArgumentInterface.Access.READWRITE))
    assert writer.gen_declaration(symbol) == (
        "Kokkos::View<double**, Kokkos::LayoutLeft, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> a")
    # Arrays of unknown size are also supported.
    symbol = DataSymbol("a", ArrayType(ScalarType.integer_type(),
                                       [ArrayType.Extent.ATTRIBUTE]),
                        interface=ArgumentInterface(
                            ArgumentInterface.Access.UNKNOWN))
    assert writer.gen_declaration(symbol) == (
        "Kokkos::View<int*, Kokkos::LayoutLeft, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> a")


def test_kokkos_writer_gen_declaration_array_errors():
    '''Tests the errors for unsupported array declarations.'''
    writer = KokkosWriter()
    array_type = ArrayType(ScalarType.real_type(), [2])
    # Local arrays are not supported.
    with pytest.raises(VisitorError) as err:
        writer.gen_declaration(DataSymbol("a", array_type))
    assert ("The Kokkos backend only supports arrays that are routine "
            "arguments but 'a' is not." in str(err.value))

    # Only a lower bound of 1 is supported.
    bounds = ArrayType(ScalarType.real_type(),
                       [(Literal("0", ScalarType.integer_type()),
                         Literal("5", ScalarType.integer_type()))])
    symbol = DataSymbol("a", bounds, interface=ArgumentInterface())
    with pytest.raises(VisitorError) as err:
        writer.gen_declaration(symbol)
    assert ("The Kokkos backend only supports arrays with a lower bound of "
            "1 but 'a' has a lower bound of '0'." in str(err.value))

    # Arrays of an unsupported type.
    symbol = DataSymbol("a", ArrayType(ScalarType.complex_type(), [2]),
                        interface=ArgumentInterface())
    with pytest.raises(NotImplementedError) as err:
        writer.gen_declaration(symbol)
    assert ("Could not generate Kokkos definition for variable 'a'"
            in str(err.value))

    # Symbols that are arrays but do not have an ArrayType.
    unsupported = UnsupportedFortranType(
        "integer, pointer :: a(:)",
        partial_datatype=ArrayType(ScalarType.integer_type(),
                                   [ArrayType.Extent.DEFERRED]))
    symbol = DataSymbol("a", unsupported, interface=ArgumentInterface())
    with pytest.raises(NotImplementedError) as err:
        writer.gen_declaration(symbol)
    assert ("Could not generate Kokkos definition for variable 'a'"
            in str(err.value))


def test_kokkos_writer_gen_indices(fortran_reader):
    '''Tests that array indices are converted to be zero-based.'''
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub(a, i)
          integer, intent(in) :: i
          real, dimension(10, 10), intent(inout) :: a
          a(i, 3) = a(i + 1, 1)
        end subroutine''')
    code = KokkosWriter()(psyir)
    assert "a(i - 1,2) = a((i + 1) - 1,0);" in code


def test_kokkos_writer_gen_indices_range(fortran_reader):
    '''Tests that array notation is rejected.'''
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub(a)
          real, dimension(10), intent(inout) :: a
          a(:) = 0.0
        end subroutine''')
    assert psyir.walk(Range)
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("The Kokkos backend does not support array notation but found "
            "an array access with a range." in str(err.value))


def test_kokkos_writer_loop_node(fortran_reader):
    '''Tests that serial loops declare their variable and that loops with a
    negative step count downwards.'''
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub(a, n)
          integer, intent(in) :: n
          real, dimension(n), intent(inout) :: a
          integer :: i
          do i = 1, n
            a(i) = 1.0
          end do
          do i = n, 1, -1
            a(i) = 2.0
          end do
        end subroutine''')
    code = KokkosWriter()(psyir)
    assert ("  for(int i = 1; i <= n; i += 1)\n"
            "  {\n"
            "    a(i - 1) = 1.0;\n"
            "  }\n" in code)
    assert "for(int i = n; i >= 1; i += (-1))" in code
    # The loop variable is not declared again at the top of the function.
    assert "int i;" not in code


def test_kokkos_writer_parallel_for_1d(fortran_reader):
    '''Tests the code generated for a single parallel loop, including the
    complete function and the include of the Kokkos header.'''
    psyir = parallelise(fortran_reader, '''
        subroutine my_sub(a, b, n)
          integer, intent(in) :: n
          real, dimension(n), intent(out) :: a
          real, dimension(n), intent(in) :: b
          integer :: i
          do i = 1, n
            a(i) = b(i) + 1.0
          end do
        end subroutine''')
    assert KokkosWriter()(psyir) == (
        "#include <Kokkos_Core.hpp>\n"
        "\n"
        "void my_sub(\n"
        "  Kokkos::View<double*, Kokkos::LayoutLeft, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> a,\n"
        "  Kokkos::View<const double*, Kokkos::LayoutLeft, "
        "Kokkos::MemoryTraits<Kokkos::Unmanaged>> b,\n"
        "  int n\n"
        ") {\n"
        "  Kokkos::parallel_for(\"my_sub\",\n"
        "    Kokkos::RangePolicy<>(1, n + 1),\n"
        "    KOKKOS_LAMBDA(const int i) {\n"
        "      a(i - 1) = (b(i - 1) + 1.0);\n"
        "    });\n"
        "}\n"
        "\n")


def test_kokkos_writer_parallel_for_collapse(fortran_reader):
    '''Tests that collapsed loops use an MDRangePolicy with the innermost
    loop first.'''
    psyir = parallelise(fortran_reader, '''
        subroutine my_sub(a, n, m)
          integer, intent(in) :: n, m
          real, dimension(n, m), intent(out) :: a
          integer :: i, j
          do j = 2, m
            do i = 1, 10
              a(i, j) = 0.0
            end do
          end do
        end subroutine''', collapse=2)
    code = KokkosWriter()(psyir)
    assert ("  Kokkos::parallel_for(\"my_sub\",\n"
            "    Kokkos::MDRangePolicy<Kokkos::Rank<2, Kokkos::Iterate::Left, "
            "Kokkos::Iterate::Left>>({1, 2}, {11, m + 1}),\n"
            "    KOKKOS_LAMBDA(const int i, const int j) {\n"
            "      a(i - 1,j - 1) = 0.0;\n"
            "    });\n" in code)


def test_kokkos_writer_parallel_for_inner_serial_loop(fortran_reader):
    '''Tests that loops inside a parallel loop are serial and that private
    scalars are declared inside the lambda.'''
    psyir = parallelise(fortran_reader, '''
        subroutine my_sub(a, n, m)
          integer, intent(in) :: n, m
          real, dimension(n, m), intent(inout) :: a
          integer :: i, j
          real :: tmp
          do i = 1, n
            tmp = 2.0
            do j = 1, m
              a(i, j) = a(i, j) * tmp
            end do
          end do
        end subroutine''')
    code = KokkosWriter()(psyir)
    assert ("    KOKKOS_LAMBDA(const int i) {\n"
            "      double tmp;\n"
            "      tmp = 2.0;\n"
            "      for(int j = 1; j <= m; j += 1)\n"
            "      {\n"
            "        a(i - 1,j - 1) = (a(i - 1,j - 1) * tmp);\n"
            "      }\n"
            "    });\n" in code)


def test_kokkos_writer_parallel_for_errors(fortran_reader, monkeypatch):
    '''Tests the errors generated by the parallel for directive.'''
    psyir = parallelise(fortran_reader, '''
        subroutine my_sub(a, n)
          integer, intent(in) :: n
          real, dimension(n), intent(out) :: a
          integer :: i
          do i = 1, n
            a(i) = 1.0
          end do
        end subroutine''')
    directive = psyir.walk(KokkosParallelForDirective)[0]

    # Parallel loops must have a step of 1.
    directive.dir_body[0].step_expr.replace_with(
        Literal("2", ScalarType.integer_type()))
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("The Kokkos backend only supports parallel loops with a step of "
            "1 but the loop over 'i' has a step of '2'." in str(err.value))

    directive.dir_body[0].step_expr.replace_with(
        Literal("1", ScalarType.integer_type()))

    # First-private variables and variables that need synchronisation are
    # not supported. The data sharing analysis is replaced with a fixed
    # result to test the error handling independently of that analysis.
    scalar = DataSymbol("s", ScalarType.real_type())
    monkeypatch.setattr(KokkosParallelForDirective,
                        "infer_sharing_attributes",
                        lambda _: (set(), {scalar}, set()))
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("The Kokkos backend does not support first-private variables but "
            "found: 's'." in str(err.value))
    monkeypatch.setattr(KokkosParallelForDirective,
                        "infer_sharing_attributes",
                        lambda _: (set(), set(), {scalar}))
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("The Kokkos backend does not support variables that need "
            "synchronisation but found: 's'." in str(err.value))


def test_kokkos_writer_routine_errors(fortran_reader):
    '''Tests the errors generated when writing a routine.'''
    # Scalar arguments that are written cannot be passed by value.
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub(n)
          integer, intent(out) :: n
          n = 1
        end subroutine''')
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("The Kokkos backend passes scalar arguments by value but 'n' is "
            "written by the routine 'my_sub'." in str(err.value))

    # Unresolved symbols cannot be translated.
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub()
          integer :: n
          n = 1
        end subroutine''')
    psyir.walk(Routine)[0].symbol_table.add(
        DataSymbol("unknown_var", ScalarType.integer_type(),
                   interface=UnresolvedInterface()))
    with pytest.raises(VisitorError) as err:
        KokkosWriter()(psyir)
    assert ("Cannot generate Kokkos code because the symbol table contains "
            "unresolved data entries" in str(err.value))
    assert "'unknown_var'" in str(err.value)


def test_kokkos_writer_local_scalars(fortran_reader):
    '''Tests that local scalars are declared at the top of the function.'''
    psyir = fortran_reader.psyir_from_source('''
        subroutine my_sub()
          integer :: n
          n = 1
        end subroutine''')
    assert KokkosWriter()(psyir) == (
        "#include <Kokkos_Core.hpp>\n"
        "\n"
        "void my_sub() {\n"
        "  int n;\n"
        "  n = 1;\n"
        "}\n"
        "\n")
