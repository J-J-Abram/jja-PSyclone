# Minimal Kokkos GPU support in PSyclone

Branch: `kokkos-minimum` (created from `master`, nothing committed yet).

## Summary

A PSyclone transformation script can now mark loops for GPU offload with
Kokkos and write the result as C++ containing `Kokkos::parallel_for`:

```python
from psyclone.psyir.backend.kokkos import KokkosWriter
from psyclone.psyir.transformations import KokkosLoopTrans

KokkosLoopTrans().apply(loop, collapse=2)
print(KokkosWriter()(psyir))
```

Kokkos has no pragma syntax and is C++, so unlike OpenACC or OpenMP target it
cannot be added as "one more directive in the Fortran output". It needs a
directive node, a transformation, and a C++ writer. These are the three pieces
that were added. Everything else is reused.

> **Verification status.** 17 new unit tests pass with 100% coverage of the new
> modules, `ruff` is clean and the transformation's doctest passes. The
> unmanaged `Kokkos::View` output was re-checked the same way, after switching
> from hand-flattened pointers. The generated C++ has **not** been compiled
> against Kokkos (no compiler or Kokkos was available, and a compile check I
> attempted was blocked). Treat the output as checked against expected text,
> not against a compiler.

## What was done

```mermaid
flowchart LR
    F["Fortran source"] --> R["FortranReader<br/>(existing)"]
    R --> P["PSyIR tree"]
    P --> T["KokkosLoopTrans<br/>(NEW)"]
    T --> D["PSyIR tree with<br/>KokkosParallelForDirective<br/>(NEW node)"]
    D --> W["KokkosWriter<br/>(NEW)"]
    W --> C["C++ with<br/>Kokkos::parallel_for"]
    D -.->|"unchanged path"| FW["FortranWriter<br/>(existing, not used for Kokkos)"]

    classDef new fill:#cfe8cf,stroke:#2e7d32,stroke-width:2px;
    classDef old fill:#eeeeee,stroke:#9e9e9e;
    class T,D,W new;
    class R,P,FW,F,C old;
```

### Files

| File | Change | Production lines |
|------|--------|------------------|
| `psyir/nodes/kokkos_directives.py` | new: `KokkosParallelForDirective` | 141 |
| `psyir/transformations/kokkos_loop_trans.py` | new: `KokkosLoopTrans` | 107 |
| `psyir/backend/kokkos.py` | new: `KokkosWriter` | 197 |
| `psyir/nodes/__init__.py`, `psyir/transformations/__init__.py` | 1 import + 1 export each | 4 |
| `changelog` | one entry | 4 |

Line counts include docstrings, which the style guide requires. There are also
three test files (387 lines), which the style guide requires for all new code.

### How the new classes fit into the existing hierarchy

```mermaid
classDiagram
    class RegionDirective
    class DataSharingAttributeMixin
    class KokkosParallelForDirective {
        +collapse
        +collapsed_loops
        +validate_global_constraints()
    }
    RegionDirective <|-- KokkosParallelForDirective
    DataSharingAttributeMixin <|-- KokkosParallelForDirective

    class ParallelLoopTrans {
        dependence analysis
        collapse analysis
        apply()
    }
    class KokkosLoopTrans {
        +_directive()
        +validate() step is 1
    }
    ParallelLoopTrans <|-- KokkosLoopTrans
    KokkosLoopTrans ..> KokkosParallelForDirective : creates

    class CWriter {
        loops, assignments
        expressions, arrays
    }
    class KokkosWriter {
        +routine_node()
        +kokkosparallelfordirective_node()
        +gen_indices()
        +gen_declaration()
        +filecontainer_node()
    }
    CWriter <|-- KokkosWriter
    KokkosWriter ..> KokkosParallelForDirective : writes
```

### What the writer generates

```mermaid
flowchart TB
    subgraph IN["PSyIR input"]
        L1["do j = 1, m<br/>do i = 1, n<br/>a(i,j) = a(i,j) + 2*b(i,j)"]
    end
    subgraph OUT["C++ output"]
        O1["#include &lt;Kokkos_Core.hpp&gt;"]
        O2["void sub(double* a_ptr, int aLEN1, int aLEN2, ...)"]
        O2b["unmanaged Kokkos::View a(a_ptr, aLEN1, aLEN2)"]
        O3["Kokkos::parallel_for(label,<br/>MDRangePolicy Rank2 Left,<br/>KOKKOS_LAMBDA(const int i, const int j))"]
        O4["a(i-1, j-1) = ..."]
        O5["Kokkos::fence()"]
    end
    L1 --> O1 --> O2 --> O2b --> O3 --> O4 --> O5
```

Design decisions inside the writer, each needed for correct output:

| Decision | Reason |
|----------|--------|
| Loops listed innermost first, with `Iterate::Left` | Fortran is column-major, so the first index must vary fastest. This gives coalesced GPU access. |
| `RangePolicy` for one loop, `MDRangePolicy` for 2 to 6 | Kokkos does not allow an `MDRangePolicy` of rank 1, and caps the rank at 6. |
| `stop + 1` as the end bound | Fortran loop bounds are inclusive, Kokkos ranges are exclusive. |
| `(index - 1)` in array subscripts | PSyIR keeps Fortran's 1-based indices, but Kokkos views are 0-based. |
| Each array argument wrapped in an **unmanaged** `Kokkos::View` with `LayoutLeft` | See "Memory management" below. |
| `Kokkos::fence()` after each region | `parallel_for` is asynchronous on a GPU. Without it, later host code could read stale data. |
| Private scalars declared inside the lambda | `KOKKOS_LAMBDA` captures by value, so a captured scalar cannot be assigned to. |
| `__restrict__` instead of `restrict` | `restrict` is not valid C++. |

## What the "directive" node is (and is not)

Kokkos has no directives: it is a C++ library and a parallel loop is a
`Kokkos::parallel_for(...)` call with a lambda. `KokkosParallelForDirective` is
not a pragma and never appears in the generated C++. "Directive" is PSyclone's
own name for a PSyIR node that wraps a loop to mark it as a parallel region
(`omp parallel do`, `acc kernels` and so on are all nodes of this kind). The
Kokkos node reuses that kind of node, but it is written out as a function call.

What it does:

- **Marks the loop.** It records that a loop nest becomes a `parallel_for` and
  how many nested loops are collapsed. Without a node in the tree, the writer
  could not tell an offloaded loop from an ordinary one.
- **Reuses the analysis.** Through `DataSharingAttributeMixin` it gets the
  existing code that works out which scalars are private to each iteration. The
  writer uses this to declare those scalars inside the lambda.

When it is used, all at code-generation time:

1. `KokkosLoopTrans().apply(loop)` in a transformation script wraps the loop in
   the node, after the usual dependence checks.
2. `KokkosWriter` finds the node while writing C++ and emits the
   `Kokkos::parallel_for` call followed by `Kokkos::fence()`.

The node does not exist at run time. Its `begin_string()` and `end_string()`
(`kokkos parallel_for`) are only required by the `RegionDirective` base class and
are only seen if the tree is written with `FortranWriter` (see Limitations).

Dropping the node and letting `KokkosWriter` choose the loops itself would be
smaller, but would lose the dependence checking and the script control over which
loops are offloaded. It would also be the only kind of parallelism in PSyclone
that does not follow the usual transformation, node and backend structure.

## Why this is the minimum

The test applied was: *could any piece be removed or replaced by something
existing without making the stated goal (offload scripts' loops to a GPU
through Kokkos) impossible or incorrect?*

```mermaid
flowchart TD
    GOAL["Goal: scripts can offload loops<br/>to GPU via Kokkos"]

    GOAL --> Q1{"Need a way to mark<br/>a loop for offload?"}
    Q1 -->|"yes"| A1["Directive node<br/>KokkosParallelForDirective"]
    A1 --> Q1a{"Existing nodes reusable?"}
    Q1a -->|"no: OMP/ACC nodes emit<br/>pragmas, not Kokkos calls"| A1b["new node, but reuses<br/>RegionDirective and<br/>DataSharingAttributeMixin"]

    GOAL --> Q2{"Need safe, scripted<br/>application of it?"}
    Q2 -->|"yes"| A2["KokkosLoopTrans"]
    A2 --> Q2a{"Need to write<br/>dependence analysis?"}
    Q2a -->|"no: ParallelLoopTrans has it"| A2b["subclass supplies only<br/>_directive() and a step check"]

    GOAL --> Q3{"Need C++ output?"}
    Q3 -->|"yes: Kokkos is C++"| A3["KokkosWriter"]
    A3 --> Q3a{"Write a new backend?"}
    Q3a -->|"no: CWriter handles<br/>expressions, loops, arrays"| A3b["subclass adds only what<br/>CWriter lacks"]

    GOAL --> Q4{"Need other changes?"}
    Q4 -->|"CLI flag, generator.py,<br/>docs, examples, config"| A4["NOT needed:<br/>scripts can call the writer"]

    classDef need fill:#cfe8cf,stroke:#2e7d32;
    classDef skip fill:#f8d7da,stroke:#b71c1c;
    class A1,A2,A3 need;
    class A4 skip;
```

### Each addition cannot be removed

| Piece | Why it cannot be dropped | What it avoids rewriting |
|-------|--------------------------|--------------------------|
| `KokkosParallelForDirective` | Something in the tree must record "this loop nest becomes a `parallel_for`". Existing directives render as `!$omp` or `!$acc` pragmas, which Kokkos does not use. | Reuses `RegionDirective` (body handling, copying, lowering) and `DataSharingAttributeMixin` (private scalar inference), so no analysis code was written. |
| `KokkosLoopTrans` | Scripts need a validated way to insert the directive. | Subclasses `ParallelLoopTrans`: dependence checks, `collapse`, `force`, `ignore_dependencies_for` and reduction rejection are inherited. Only `_directive()` and a step-of-1 check were written. |
| `KokkosWriter` | Kokkos is C++. The only backends are Fortran, `CWriter` and OpenCL, and none emits `Kokkos::parallel_for`. | Subclasses `CWriter`, which already writes assignments, literals, `if` blocks, loops and operators. Only the Kokkos-specific nodes and the C++ differences were added. |
| `routine_node` in the writer | `CWriter` could not write a `Routine` at all. Running it on a Fortran subroutine fails with `Unsupported node 'Routine'`. | A small function, with checks that refuse inputs it would otherwise silently get wrong. |

### What was deliberately left out

| Not added | Why leaving it out is safe |
|-----------|----------------------------|
| A `psyclone` command-line option to emit C++ | Scripts can call `KokkosWriter` directly. This was the option chosen at the start. It avoids touching `generator.py`, which is Fortran-only today. |
| Managed Kokkos data (allocating `Kokkos::View`s, deep copies, host/device mirrors) | The writer only wraps memory the caller already owns and assumes the GPU can access it. Allocation and transfer are a larger design question than offloading loops. |
| Reductions (`parallel_reduce`) | `ParallelLoopTrans` already rejects reductions unless asked, so they fail cleanly instead of being mishandled. |
| Kokkos-specific tuning (team policies, tiling) | Not needed for correct GPU offload. |
| User guide pages, example scripts | Not required for functionality. The classes have docstrings and a doctest. |
| Changes to existing transformations or nodes | None were needed. Existing code is only touched by 4 lines of registration. |

### What "minimum" does and does not claim

- It is minimum **for this design**: Fortran in, a script transformation, and
  C++ out through the writer. A different design (for example, only emitting
  marker comments for an external tool) would be smaller, but would not produce
  compilable Kokkos code.
- It is **not** minimum in capability. The limitations below follow from keeping
  the change small.

## Memory management

Before this change the writer did not use `Kokkos::View` at all: arrays were raw
pointers that were flattened by hand (`a[(i-1) + (j-1)*aLEN1]`). That was
unmanaged in effect, but not expressed in Kokkos. It is now explicit:

- Each array argument `a` is passed as `a_ptr` plus its extents, and wrapped at
  the top of the function in
  `Kokkos::View<double**, Kokkos::LayoutLeft, Kokkos::DefaultExecutionSpace::memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>> a(a_ptr, aLEN1, aLEN2);`
- **Unmanaged** means Kokkos never allocates, reference-counts or frees the
  memory. The caller owns it, so no allocation, deallocation or deep copy is
  generated. A managed view would allocate its own memory, which would not match
  Fortran arrays that already exist in the caller.
- `LayoutLeft` is column-major, as in Fortran, so `a(i - 1, j - 1)` addresses the
  same element as the Fortran `a(i, j)` and the `Iterate::Left` ordering still
  gives coalesced access.
- The memory space is `DefaultExecutionSpace::memory_space`, so `a_ptr` must
  point to memory in that space (for example a `Kokkos::View`'s `data()`, or
  unified memory). This is the same assumption as before, now written in the
  generated code.
- The views are captured by value in the `KOKKOS_LAMBDA`, which is cheap for
  unmanaged views because there is no reference count to update.

## Limitations

- Arrays are passed as pointers with a lower bound of 1, in memory the GPU can
  access (for example a `Kokkos::View`'s `data()`). The extents are passed as
  extra `int aLENn` arguments. Kokkos limits views to rank 8; the writer does
  not check this.
- Scalar arguments must be `intent(in)`. Local arrays are rejected.
- All reals become `double`, as in the existing `CWriter`.
- Loops must have a step of 1. Reductions and scalars needing `firstprivate`
  are rejected.
- `psyclone -s script.py` still writes Fortran. C++ comes only from calling
  `KokkosWriter` in the script.
- Writing a tree containing the directive with `FortranWriter` gives meaningless
  `!$kokkos` comments. This is harmless but not useful.

## Test status

| Check | Result |
|-------|--------|
| New tests (17) | pass |
| Coverage of the 3 new modules | 100% |
| `ruff check` | clean |
| Doctest in `KokkosLoopTrans` | passes |
| Wider `psyir`, `core` and `psyGen` tests | 11 to 14 failures, varying between runs. The ones I compared also fail without my changes (tree-sitter missing, empty `external/` submodules, parallel-run ordering). |
| Compile and run of the generated C++ | **not done** |
