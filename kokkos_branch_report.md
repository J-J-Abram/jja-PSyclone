# Kokkos support on the `kokkos-experiment` branch

## Summary

The branch (one commit, `2271f498fd`, on top of `master`) adds **experimental
Kokkos support** to PSyclone's PSyIR layer. A Fortran loop nest can now be
marked as parallel and then written out as C++ that calls `Kokkos::parallel_for`.
Kokkos picks the execution backend (OpenMP, CUDA, HIP, SYCL, ...) when the
generated code is compiled, so the same output can target a GPU.

The change is 11 files, about 1,300 lines added. Roughly 640 of those lines are
tests. There is no Kokkos-specific code in any of the PSyKAl APIs (LFRic,
GOcean, NEMO).

**GPU note:** nothing in the branch is explicitly GPU-specific, such as memory
spaces or `deep_copy`. The output is *GPU-capable* because it uses
`Kokkos::View` and `KOKKOS_LAMBDA`. Host/device data movement is not generated
yet (see [Limitations](#current-limitations)).

## What was added

| Piece | File | Role |
|---|---|---|
| `KokkosParallelForDirective` | `psyir/nodes/kokkos_directives.py` | PSyIR marker node wrapping a loop nest. It has a `collapse` property (1 to 6). |
| `KokkosParallelLoopTrans` | `psyir/transformations/kokkos_parallel_loop_trans.py` | Applies the directive to a loop. It reuses the dependency analysis from `ParallelLoopTrans` and requires a step of 1. |
| `KokkosWriter` | `psyir/backend/kokkos.py` | C++ back-end. It extends the existing C back-end. |
| Tests | `tests/psyir/{nodes,transformations,backend}/kokkos_*_test.py` | Unit tests for each piece. |
| Docs | `doc/user_guide/transformations.rst`, `doc/developer_guide/psyir_frontends_backends.rst`, `changelog` | Documentation of the new classes and their limitations. |

The classes are exported from `psyclone.psyir.nodes` and
`psyclone.psyir.transformations`.

### Pipeline

```mermaid
flowchart LR
    F["Fortran source"] -->|FortranReader| P["PSyIR"]
    P -->|"KokkosParallelLoopTrans<br/>(validate: step == 1, no dependencies)"| D["PSyIR with<br/>KokkosParallelForDirective"]
    D -->|KokkosWriter| C["C++ using<br/>Kokkos::parallel_for"]
    D -.->|"FortranWriter<br/>(emits !$kokkos comment only)"| FC["Fortran + comment"]
    C -->|"compiled with Kokkos<br/>(OpenMP / CUDA / HIP / SYCL)"| X["CPU or GPU executable"]
```

### Class structure

```mermaid
classDiagram
    class ParallelLoopTrans
    class KokkosParallelLoopTrans {
        +validate(node)
        -_directive(children, collapse)
    }
    class RegionDirective
    class DataSharingAttributeMixin
    class KokkosParallelForDirective {
        +collapse : int | None
        +parallel_loops : list~Loop~
        +begin_string()
        +validate_global_constraints()
    }
    class CWriter
    class KokkosWriter {
        +gen_declaration(symbol)
        +gen_indices(indices)
        +kokkosparallelfordirective_node(node)
        +routine_node(node)
        +filecontainer_node(node)
    }

    ParallelLoopTrans <|-- KokkosParallelLoopTrans
    RegionDirective <|-- KokkosParallelForDirective
    DataSharingAttributeMixin <|-- KokkosParallelForDirective
    CWriter <|-- KokkosWriter
    KokkosParallelLoopTrans ..> KokkosParallelForDirective : creates
    KokkosWriter ..> KokkosParallelForDirective : visits
```

## How the generated code maps onto Kokkos

| PSyIR / Fortran | C++ output |
|---|---|
| Array argument | `Kokkos::View<T*..., Kokkos::LayoutLeft, Kokkos::MemoryTraits<Kokkos::Unmanaged>>`. `LayoutLeft` matches Fortran column-major order, `intent(in)` gives `const T`, and `Unmanaged` means the View wraps caller-owned memory without owning or reference-counting it. |
| Scalar argument | Passed by value. |
| Array index `a(i,j)` | `a(i - 1, j - 1)`. Kokkos is 0-based and PSyIR is 1-based. |
| Single parallel loop | `Kokkos::RangePolicy<>(start, stop + 1)`. |
| `collapse(n)` | `Kokkos::MDRangePolicy<Rank<n, Iterate::Left, Iterate::Left>>`, with the innermost loop first. |
| Loop body | `KOKKOS_LAMBDA(const int i, ...) { ... }` |
| Private scalars | Declared inside the lambda, so each iteration has its own copy. |
| Serial loops inside a parallel loop | Plain C++ `for` loops. |
| File | Starts with `#include <Kokkos_Core.hpp>`. |

Example (taken from `test_kokkos_writer_parallel_for_1d`):

```cpp
#include <Kokkos_Core.hpp>

void my_sub(
  Kokkos::View<double*, Kokkos::LayoutLeft, Kokkos::MemoryTraits<Kokkos::Unmanaged>> a,
  Kokkos::View<const double*, Kokkos::LayoutLeft, Kokkos::MemoryTraits<Kokkos::Unmanaged>> b,
  int n
) {
  Kokkos::parallel_for("my_sub",
    Kokkos::RangePolicy<>(1, n + 1),
    KOKKOS_LAMBDA(const int i) {
      a(i - 1) = (b(i - 1) + 1.0);
    });
}
```

## Current limitations

These come from the developer guide and the back-end's error checks.

- **No data management.** Arrays are only supported as routine arguments with a
  lower bound of 1. There is no allocation, host mirror or `deep_copy`, so the
  caller has to supply device-resident Views.
- **No Fortran interface.** The caller must be C++ code that has already
  called `Kokkos::initialize`. No `ISO_C_BINDING` wrapper is generated.
- **No reductions**, first-private variables or variables needing
  synchronisation. All of these raise a `VisitorError`.
- **Step must be 1** for parallel loops.
- **Scalar arguments must be read-only**, because they are passed by value.
- **Restricted PSyIR.** No `CodeBlock` nodes, derived types or Fortran array
  notation (ranges). Calls to other routines are not mentioned in the docs and
  have no tests, so they should be treated as unsupported inside a lambda.
- **Real precision** is assumed to be double unless it is 4 bytes.
- **Not run in this report.** The generated C++ is checked only by string
  comparison in unit tests. It is never compiled or run against Kokkos. I also
  could not run the test suite when writing this report, because PSyclone's
  Python dependencies are not installed in this environment.

## Suggested next steps

```mermaid
flowchart TD
    A["Today:<br/>parallel_for on View arguments"] --> B["1. Prove it compiles and runs<br/>(compile tests, OpenMP + CUDA)"]
    B --> C["2. Data management<br/>(View allocation, mirrors, deep_copy)"]
    B --> D["3. Reductions<br/>(parallel_reduce)"]
    C --> E["4. Fortran interop<br/>(ISO_C_BINDING wrapper, init/finalize)"]
    D --> F["5. Device-callable kernels<br/>(calls inside lambdas)"]
    E --> G["6. API integration<br/>(LFRic / GOcean / NEMO scripts)"]
    F --> G
    G --> H["7. Performance features<br/>(TeamPolicy, tiling, async)"]
```

1. **Compile and run tests (highest priority).** Add `--compile`-style
   integration tests that build the output against a real Kokkos install (Serial
   and OpenMP in CI, CUDA or HIP where available). Everything else builds on
   this, and it would catch bugs that string comparisons cannot, such as the
   `-1` index offsets, `LayoutLeft`, and `Iterate::Left` ordering.
2. **Data management.** Support local and allocatable arrays as `Kokkos::View`
   allocations. Generate `create_mirror_view` and `deep_copy` for host/device
   transfers, with an explicit memory-space or execution-space choice. This is
   the missing piece for GPU use.
3. **Reductions.** Map the reduction handling that the OpenMP transformations
   already have onto `Kokkos::parallel_reduce`. Lift the current
   first-private and needs-synchronisation errors where a clean mapping exists.
   For example, first-private scalars are naturally captured by the lambda.
   Atomics could map to `Kokkos::atomic_add`.
4. **Fortran interoperability.** Generate an `extern "C"` entry point and the
   Fortran `bind(C)` interface (or integrate with FLCL) plus
   `Kokkos::initialize` and `finalize` handling. This lets PSyclone transform
   existing Fortran applications end to end.
5. **Device-callable kernels.** Allow calls inside the parallel region by
   annotating the callee with `KOKKOS_INLINE_FUNCTION`. Combine this with the
   existing kernel-inlining transformations. Also map PSyIR intrinsics onto
   `Kokkos::` math functions, and support derived types by flattening them to
   Views or passing structs.
6. **PSyKAl API integration.** Add example scripts and tutorials for LFRic,
   GOcean and NEMO, modelled on the existing OpenMP and OpenACC GPU scripts.
   This shows where the PSyIR restrictions bite in real codes.
7. **Performance features.** Add `TeamPolicy` and hierarchical parallelism
   (for example for LFRic's column-wise kernels), MDRange tile-size hints,
   non-unit steps and non-1 lower bounds (via an index offset), and asynchronous
   execution with execution-space instances and fences.
