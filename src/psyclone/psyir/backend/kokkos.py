# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Kokkos (C++) PSyIR backend. Generates C++ code from PSyIR nodes, converting
any KokkosParallelForDirective into a Kokkos::parallel_for.

'''

from psyclone.psyir.backend.c import CWriter
from psyclone.psyir.backend.visitor import VisitorError
from psyclone.psyir.nodes import (
    KokkosParallelForDirective, Node, Routine, Schedule)
from psyclone.psyir.symbols import ArgumentInterface, DataSymbol


class KokkosWriter(CWriter):
    '''Implements a PSyIR-to-C++ back-end that supports Kokkos. It extends
    the CWriter with the ability to generate a (void) function from a
    Routine and a Kokkos::parallel_for from a KokkosParallelForDirective.

    The generated code makes the following assumptions:

    - arrays are passed as flattened pointers to memory that is accessible
      from the Kokkos default execution space (e.g. the ``data()`` of a
      ``Kokkos::View``) and have a lower bound of 1 in every dimension.
      The extent of each dimension ``n`` of an array ``a`` is passed in
      an extra ``int aLENn`` argument which follows the array;
    - scalar arguments are passed by value and so must be intent(in);
    - local variables must be scalars;
    - as in the CWriter, all reals are mapped to ``double``.

    :param kwargs: additional keyword arguments provided to the super class.

    '''
    def gen_declaration(self, symbol: DataSymbol) -> str:
        '''
        :param symbol: the symbol to declare.

        :returns: the C++ declaration of the given symbol.

        '''
        # 'restrict' is not C++, but compilers support '__restrict__'.
        return super().gen_declaration(symbol).replace(
            "* restrict ", "* __restrict__ ")

    def gen_indices(self, indices: list[Node],
                    var_name: str | None = None) -> list[str]:
        '''
        :param indices: the PSyIR nodes representing the dimensions of an
            array access.
        :param var_name: the name of the array being accessed.

        :returns: the (single) flattened, zero-based, column-major index
            into the array.

        '''
        summands = []
        stride = ""
        for dimension, child in enumerate(indices, start=1):
            term = f"({self._visit(child)} - 1)"
            summands.append(f"{term} * {stride}" if stride else term)
            extent = f"{var_name}LEN{dimension}"
            stride = f"{stride} * {extent}" if stride else extent
        return [" + ".join(summands)]

    def filecontainer_node(self, node: Node) -> str:
        '''
        :param node: a FileContainer PSyIR node.

        :returns: the C++ code, preceded by the include for Kokkos.

        '''
        return "#include <Kokkos_Core.hpp>\n\n" + super().filecontainer_node(
            node)

    def routine_node(self, node: Routine) -> str:
        '''
        :param node: a Routine PSyIR node.

        :returns: the C++ code for a void function with the same arguments
            as the routine.

        :raises VisitorError: if the routine has a scalar argument that is
            not intent(in).
        :raises VisitorError: if the routine has a local array.

        '''
        symtab = node.symbol_table
        arguments = []
        for symbol in symtab.argument_list:
            arguments.append(self.gen_declaration(symbol))
            if symbol.is_array:
                # Pass the extent of each dimension (see gen_indices).
                for dim in range(1, len(symbol.shape) + 1):
                    arguments.append(f"int {symbol.name}LEN{dim}")
            elif symbol.interface.access != ArgumentInterface.Access.READ:
                raise VisitorError(
                    f"Cannot generate Kokkos code for routine '{node.name}' "
                    f"because scalar argument '{symbol.name}' is not "
                    f"intent(in) and scalars are passed by value.")

        code = f"{self._nindent}void {node.name}({', '.join(arguments)}){{\n"
        self._depth += 1
        for symbol in symtab.automatic_datasymbols:
            if symbol.is_array:
                raise VisitorError(
                    f"Cannot generate Kokkos code for routine '{node.name}' "
                    f"because it has a local array ('{symbol.name}').")
            code += self.gen_local_variable(symbol)
        for child in node.children:
            code += self._visit(child)
        self._depth -= 1
        return code + f"{self._nindent}}}\n\n"

    def kokkosparallelfordirective_node(
            self, node: KokkosParallelForDirective) -> str:
        '''
        :param node: a KokkosParallelForDirective PSyIR node.

        :returns: the C++ code for a Kokkos::parallel_for that executes the
            body of the innermost collapsed loop, followed by a fence so
            that the behaviour is the same as the sequential loop.

        :raises VisitorError: if a scalar in the directive body needs to be
            firstprivate or shared with synchronisation.

        '''
        loops = node.collapsed_loops
        private, fprivate, need_sync = node.infer_sharing_attributes()
        if fprivate or need_sync:
            names = sorted(sym.name for sym in fprivate | need_sync)
            raise VisitorError(
                f"Cannot generate a Kokkos::parallel_for because the "
                f"following scalars are not private to each iteration: "
                f"{names}.")

        # In a Kokkos::MDRangePolicy with Iterate::Left the first index
        # varies the fastest, so the loops are listed innermost first to
        # match the column-major layout of the arrays.
        starts = [self._visit(loop.start_expr) for loop in reversed(loops)]
        stops = [f"{self._visit(loop.stop_expr)} + 1"
                 for loop in reversed(loops)]
        variables = [loop.variable for loop in reversed(loops)]
        if len(loops) == 1:
            policy = f"Kokkos::RangePolicy<>({starts[0]}, {stops[0]})"
        else:
            policy = (
                f"Kokkos::MDRangePolicy<Kokkos::Rank<{len(loops)}, "
                f"Kokkos::Iterate::Left, Kokkos::Iterate::Left>>"
                f"({{{', '.join(starts)}}}, {{{', '.join(stops)}}})")
        routine = node.ancestor(Routine)
        label = routine.name if routine else "kokkos_parallel_for"
        params = ", ".join(f"const int {var.name}" for var in variables)

        code = (f"{self._nindent}Kokkos::parallel_for(\"{label}\", {policy}, "
                f"KOKKOS_LAMBDA({params}) {{\n")
        self._depth += 1
        # The collapsed loop variables are lambda parameters, any other
        # private scalar is declared locally in the lambda.
        for symbol in sorted(private - set(variables),
                             key=lambda sym: sym.name):
            code += self.gen_local_variable(symbol)
        body: Schedule = loops[-1].loop_body
        for child in body.children:
            code += self._visit(child)
        self._depth -= 1
        return code + f"{self._nindent}}});\n{self._nindent}Kokkos::fence();\n"


# For Sphinx AutoAPI documentation generation
__all__ = ["KokkosWriter"]
