# -----------------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright (c) 2026 Science and Technology
#                         Facilities Council
# SPDX-License-Identifier: BSD-3-Clause
# See the full LICENSE file in the project root for details.
# -----------------------------------------------------------------------------

'''Kokkos PSyIR backend. Generates C++ code that uses Kokkos from PSyIR
nodes. It extends the C backend, so is limited to the subset of the PSyIR
that the C backend can handle.

The following assumptions are made about the generated code:

* Arrays are only supported as routine arguments, where they are
  represented as unmanaged ``Kokkos::View`` objects (using
  ``Kokkos::MemoryTraits<Kokkos::Unmanaged>``, so the View neither owns nor
  reference-counts the memory) with ``Kokkos::LayoutLeft`` (so that they
  have the same memory layout as Fortran arrays).
* All array dimensions have a lower bound of 1 (the generated code
  subtracts one from every array index).
* All real variables without an explicit precision of 4 bytes are 64-bit
  (as in the OpenCL backend) and all precision symbols are assumed to
  represent double precision.

'''

from psyclone.psyir.backend.c import CWriter, TYPE_MAP_TO_C
from psyclone.psyir.backend.visitor import VisitorError
from psyclone.psyir.nodes import (
    DataNode, FileContainer, KokkosParallelForDirective, Literal, Loop,
    Range, Routine, UnaryOperation)
from psyclone.psyir.symbols import (
    ArgumentInterface, ArrayType, DataSymbol, ScalarType)


class KokkosWriter(CWriter):
    '''Implements a PSyIR-to-Kokkos (C++) back-end for the PSyIR AST.

    :param kwargs: additional keyword arguments provided to the super class.

    '''
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Kokkos Views are indexed using function-call syntax, e.g. a(i, j).
        self._array_parenthesis = ("(", ")")

    def gen_indices(self, indices: list[DataNode],
                    var_name: str | None = None) -> list[str]:
        '''Given a list of PSyIR nodes representing the dimensions of an
        array, return a list of strings representing those array dimensions.
        Since Kokkos Views are zero-based and PSyIR arrays are one-based,
        one is subtracted from each index.

        :param indices: the PSyIR nodes of the array indices.
        :param var_name: the name of the array (unused).

        :returns: the C++ representation of the array indices.

        :raises VisitorError: if any of the indices is a Range.

        '''
        result = []
        for index in indices:
            if isinstance(index, Range):
                raise VisitorError(
                    "The Kokkos backend does not support array notation but "
                    "found an array access with a range. Consider using "
                    "ArrayRange2LoopTrans to convert it into a loop.")
            if (isinstance(index, Literal) and
                    index.datatype.intrinsic == ScalarType.Intrinsic.INTEGER):
                result.append(str(int(index.value) - 1))
            else:
                result.append(f"{self._visit(index)} - 1")
        return result

    @staticmethod
    def gen_type(datatype: ScalarType | ArrayType) -> str:
        '''
        :param datatype: the PSyIR scalar datatype (or the array datatype,
            in which case the type of its elements is generated).

        :returns: the C++ type corresponding to the PSyIR datatype.

        :raises NotImplementedError: if the datatype is not supported.

        '''
        intrinsic = getattr(datatype, "intrinsic", None)
        precision = getattr(datatype, "precision", None)
        if (intrinsic == ScalarType.Intrinsic.REAL and
                precision in (ScalarType.Precision.SINGLE, 4)):
            return "float"
        if (intrinsic == ScalarType.Intrinsic.INTEGER and
                precision in (ScalarType.Precision.DOUBLE, 8)):
            return "long"
        try:
            return TYPE_MAP_TO_C[intrinsic]
        except KeyError as err:
            raise NotImplementedError(
                f"Could not generate Kokkos type for datatype "
                f"'{datatype}', it is not yet supported.") from err

    def gen_declaration(self, symbol: DataSymbol) -> str:
        '''Generates the C++ declaration of the symbol. Arrays are declared
        as unmanaged ``Kokkos::View`` objects (which are only supported for
        routine arguments), while scalars are declared by value.

        :param symbol: the symbol to declare.

        :returns: the C++ declaration of the symbol. No indentation or
            punctuation is included.

        :raises NotImplementedError: if the type of the symbol is not
            supported.
        :raises VisitorError: if the symbol is an array that is not a routine
            argument or has a lower bound other than 1.

        '''
        datatype = symbol.datatype
        if not symbol.is_array:
            try:
                return f"{self.gen_type(datatype)} {symbol.name}"
            except NotImplementedError as err:
                raise NotImplementedError(
                    f"Could not generate Kokkos definition for variable "
                    f"'{symbol.name}', type '{datatype}' is not yet "
                    f"supported.") from err

        if not isinstance(datatype, ArrayType):
            raise NotImplementedError(
                f"Could not generate Kokkos definition for variable "
                f"'{symbol.name}', type '{datatype}' is not yet supported.")
        if not symbol.is_argument:
            raise VisitorError(
                f"The Kokkos backend only supports arrays that are routine "
                f"arguments but '{symbol.name}' is not.")
        for bounds in datatype.shape:
            if not isinstance(bounds, ArrayType.ArrayBounds):
                continue
            lower = bounds.lower
            if not (isinstance(lower, Literal) and lower.value == "1"):
                raise VisitorError(
                    f"The Kokkos backend only supports arrays with a lower "
                    f"bound of 1 but '{symbol.name}' has a lower bound of "
                    f"'{self._visit(lower)}'.")
        try:
            element = self.gen_type(datatype)
        except NotImplementedError as err:
            raise NotImplementedError(
                f"Could not generate Kokkos definition for variable "
                f"'{symbol.name}', type '{datatype}' is not yet "
                f"supported.") from err
        if (isinstance(symbol.interface, ArgumentInterface) and
                symbol.interface.access == ArgumentInterface.Access.READ):
            element = f"const {element}"
        rank = "*" * len(datatype.shape)
        return (f"Kokkos::View<{element}{rank}, Kokkos::LayoutLeft, "
                f"Kokkos::MemoryTraits<Kokkos::Unmanaged>> {symbol.name}")

    def loop_node(self, node: Loop) -> str:
        '''Generates a serial C++ for loop. The loop variable is declared in
        the loop header. Loops with a literal negative step count downwards.

        :param node: the Loop PSyIR node.

        :returns: the C++ code for the loop.

        '''
        start = self._visit(node.start_expr)
        stop = self._visit(node.stop_expr)
        step = self._visit(node.step_expr)
        name = node.variable.name
        # A step that is a negative literal or a negated expression (which is
        # how the Fortran frontend represents e.g. a step of -1) is assumed
        # to make the loop count downwards.
        step_expr = node.step_expr
        negative = (
            (isinstance(step_expr, Literal) and
             step_expr.value.startswith("-")) or
            (isinstance(step_expr, UnaryOperation) and
             step_expr.operator == UnaryOperation.Operator.MINUS))
        compare = ">=" if negative else "<="

        self._depth += 1
        body = "".join(self._visit(child) for child in node.loop_body)
        self._depth -= 1

        return (f"{self._nindent}for(int {name} = {start}; "
                f"{name} {compare} {stop}; {name} += {step})\n"
                f"{self._nindent}{{\n{body}{self._nindent}}}\n")

    def _exclusive_bound(self, expr: DataNode) -> str:
        '''
        :param expr: the (inclusive) upper bound of a loop.

        :returns: the C++ expression for the equivalent exclusive upper
            bound, as expected by the Kokkos execution policies.

        '''
        if (isinstance(expr, Literal) and
                expr.datatype.intrinsic == ScalarType.Intrinsic.INTEGER):
            return str(int(expr.value) + 1)
        return f"{self._visit(expr)} + 1"

    def kokkosparallelfordirective_node(
            self, node: KokkosParallelForDirective) -> str:
        '''Generates a ``Kokkos::parallel_for`` call for the loop nest in the
        directive. A single loop uses a ``Kokkos::RangePolicy`` and multiple
        collapsed loops use a ``Kokkos::MDRangePolicy``. The loop nest is
        ordered with the innermost loop first (and ``Iterate::Left``) to
        match the layout of Fortran arrays.

        :param node: the KokkosParallelForDirective PSyIR node.

        :returns: the C++ code for the parallel loop.

        :raises VisitorError: if any of the parallelised loops has a step
            that is not the literal 1 or if the loop body requires
            first-private variables or variables that need synchronisation.

        '''
        # Innermost loop first.
        loops = list(reversed(node.parallel_loops))
        for loop in loops:
            step = loop.step_expr
            if not (isinstance(step, Literal) and step.value == "1"):
                raise VisitorError(
                    f"The Kokkos backend only supports parallel loops with "
                    f"a step of 1 but the loop over '{loop.variable.name}' "
                    f"has a step of '{self._visit(step)}'.")

        starts = ", ".join(self._visit(loop.start_expr) for loop in loops)
        stops = ", ".join(self._exclusive_bound(loop.stop_expr)
                          for loop in loops)
        if len(loops) == 1:
            policy = f"Kokkos::RangePolicy<>({starts}, {stops})"
        else:
            policy = (f"Kokkos::MDRangePolicy<Kokkos::Rank<{len(loops)}, "
                      f"Kokkos::Iterate::Left, Kokkos::Iterate::Left>>("
                      f"{{{starts}}}, {{{stops}}})")
        arguments = ", ".join(f"const int {loop.variable.name}"
                              for loop in loops)
        routine = node.ancestor(Routine)
        label = routine.name if routine else "psyclone_kernel"

        # Scalars that are written in the loop body must be declared in the
        # lambda so that each iteration has its own copy.
        private, fprivate, need_sync = node.infer_sharing_attributes()
        for symbols, description in ((fprivate, "first-private variables"),
                                     (need_sync, "variables that need "
                                                 "synchronisation")):
            if symbols:
                names = ", ".join(sorted(f"'{sym.name}'" for sym in symbols))
                raise VisitorError(
                    f"The Kokkos backend does not support {description} but "
                    f"found: {names}.")
        loop_variables = {loop.variable for loop in node.walk(Loop)}
        self._depth += 2
        declarations = "".join(
            f"{self._nindent}{self.gen_declaration(sym)};\n"
            for sym in sorted(private - loop_variables,
                              key=lambda sym: sym.name))
        body = "".join(self._visit(child)
                       for child in node.parallel_loops[-1].loop_body)
        self._depth -= 2

        indent = self._nindent
        return (f"{indent}Kokkos::parallel_for(\"{label}\",\n"
                f"{indent}{self._indent}{policy},\n"
                f"{indent}{self._indent}KOKKOS_LAMBDA({arguments}) {{\n"
                f"{declarations}{body}"
                f"{indent}{self._indent}}});\n")

    def routine_node(self, node: Routine) -> str:
        '''Generates a C++ function for the Routine. Array arguments are
        passed as Kokkos Views and scalar arguments are passed by value.

        :param node: the Routine PSyIR node.

        :returns: the C++ code for the function.

        :raises VisitorError: if the routine contains unresolved symbols or
            has scalar arguments that are written (these would need to be
            passed by reference).

        '''
        symtab = node.symbol_table
        unresolved = (set(symtab.unresolved_datasymbols) -
                      set(symtab.precision_datasymbols))
        if unresolved:
            names = ", ".join(sorted(f"'{sym.name}'" for sym in unresolved))
            raise VisitorError(
                f"Cannot generate Kokkos code because the symbol table "
                f"contains unresolved data entries (i.e. that have no "
                f"defined Interface) which are not used purely to define the "
                f"precision of other symbols: {names}")
        arguments = symtab.argument_list
        for symbol in arguments:
            if symbol.is_scalar and symbol.interface.access in (
                    ArgumentInterface.Access.WRITE,
                    ArgumentInterface.Access.READWRITE):
                raise VisitorError(
                    f"The Kokkos backend passes scalar arguments by value "
                    f"but '{symbol.name}' is written by the routine "
                    f"'{node.name}'.")

        self._depth += 1
        declared_args = ",\n".join(
            f"{self._nindent}{self.gen_declaration(sym)}"
            for sym in arguments)
        # Loop variables are declared in the loop headers.
        loop_variables = {loop.variable for loop in node.walk(Loop)}
        locals_code = "".join(
            self.gen_local_variable(sym)
            for sym in symtab.automatic_datasymbols
            if sym not in loop_variables)
        body = "".join(self._visit(child) for child in node.children)
        self._depth -= 1

        if declared_args:
            header = (f"{self._nindent}void {node.name}(\n{declared_args}\n"
                      f"{self._nindent}) {{\n")
        else:
            header = f"{self._nindent}void {node.name}() {{\n"
        return f"{header}{locals_code}{body}{self._nindent}}}\n\n"

    def filecontainer_node(self, node: FileContainer) -> str:
        '''Generates the C++ for a FileContainer, preceded by the include
        of the Kokkos header.

        :param node: the FileContainer PSyIR node.

        :returns: the C++ code.

        '''
        code = super().filecontainer_node(node)
        return f"#include <Kokkos_Core.hpp>\n\n{code}"


# For automatic API documentation generation
__all__ = ["KokkosWriter"]
