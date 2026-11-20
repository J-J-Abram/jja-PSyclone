# Applying `LFRicKokkosTrans` to LFRic kernels (no GPU needed)

How to take an LFRic algorithm file, apply the Kokkos transformation from
the PSyclone branch `origin/feat/kokkos-wind-mapping`, and inspect what it
generates.

## Status of these instructions

**None of this has been run.** It was written from the branch's source,
tests and docs, and from the layout of the `lfric_apps` checkout on the
original machine. Where a step depends on something I could not confirm, it
is marked **(unverified)**. Treat the script in section 2 as a first draft.

## What this does and does not need

- **Needs:** PSyclone installed from the branch, plus the LFRic core and
  LFRic Apps sources so that kernel modules can be found.
- **Does not need:** a GPU, Kokkos, or a Fortran/C++ compiler.
  `LFRicKokkosTrans.apply()` returns the generated C++ as a string and
  rewrites the PSy layer in memory.
- **What you are transforming:** the PSy layer, not a kernel file directly.
  PSyclone reads an algorithm file, finds the `invoke(...)` calls, builds the
  PSy-layer loops that call those kernels, and your script applies the
  transformation to selected loops. So "a script from the kernel layer" such
  as the `transmute/` scripts in `lfric_atm/optimisation/` does not apply:
  those work on plain Fortran, and `LFRicKokkosTrans` only accepts an
  `LFRicLoop`.

## 0. Prerequisites

- A `stfc/PSyclone` checkout that has the branch
  `origin/feat/kokkos-wind-mapping`.
- LFRic core and LFRic Apps checked out at versions that match each other.
- Python 3.9 or later, with network access to install dependencies.

## 1. Install the branch in its own environment

```bash
cd <PSyclone checkout>
git fetch origin
git worktree add ../psyclone-kokkos origin/feat/kokkos-wind-mapping
cd ../psyclone-kokkos
git submodule update --init external/fparser   # only if pip can't fetch fparser itself
python3 -m venv ~/venvs/psyclone-kokkos && source ~/venvs/psyclone-kokkos/bin/activate
pip install -e .[test]
python -c "from psyclone.domain.lfric.transformations import LFRicKokkosTrans; print('ok')"
```

Then run the branch's own tests, to prove the install is healthy before
using it on anything else:

```bash
cd src/psyclone/tests
pytest -q -n auto domain/lfric/transformations psyir/backend/kokkos_test.py
```

If these fail, stop and sort that out first.

## 2. Create the transformation script

Save as `kokkos_script.py`. It uses the `trans(psyir)` style found in
`examples/lfric/scripts/`. **(unverified)** — the calls are based on the
transformation's docstrings and tests, not on a run.

```python
import os
from psyclone.domain.lfric import LFRicLoop
from psyclone.domain.lfric.transformations import LFRicKokkosTrans
from psyclone.psyir.nodes import Routine
from psyclone.psyir.transformations import TransformationError

TARGETS = {t.strip().lower()
           for t in os.getenv("KOKKOS_TARGETS", "").split(",") if t.strip()}
OUT_DIR = os.getenv("KOKKOS_OUT", "kokkos_out")
TEAM = os.getenv("KOKKOS_TEAM_SIZE")          # optional, e.g. 32


def trans(psyir):
    os.makedirs(OUT_DIR, exist_ok=True)
    t = LFRicKokkosTrans()
    options = {"team_size": int(TEAM)} if TEAM else None
    count = 0
    for loop in psyir.walk(LFRicLoop):
        kerns = loop.kernels()
        if len(kerns) != 1:
            continue
        name = kerns[0].name
        print(f"[kokkos] candidate kernel: {name}")
        if TARGETS and not any(tg in name.lower() for tg in TARGETS):
            continue
        invoke = loop.ancestor(Routine).name
        try:
            t.validate(loop, options=options)
        except TransformationError as err:
            print(f"[kokkos] REFUSED {name} in {invoke}: {err}")
            continue
        try:
            cpp = t.apply(loop, options=options)
        except Exception as err:   # report and carry on, this is a survey
            print(f"[kokkos] FAILED  {name} in {invoke}: "
                  f"{type(err).__name__}: {err}")
            continue
        count += 1
        path = os.path.join(OUT_DIR, f"{invoke}_{name}_{count}.cpp")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(cpp)
        print(f"[kokkos] CAPTURED {name} in {invoke} -> {path}")
```

Notes on the script:

- With `KOKKOS_TARGETS` unset it tries every single-kernel loop, which is
  useful for a coverage survey. Set it to a comma-separated list of name
  fragments to restrict it.
- `kern.name` may be the subroutine name (e.g. `moist_dyn_gas_code`) or the
  kernel type name. The script prints every candidate so you can see which
  form it gives; matching is by substring so a short fragment works either
  way.
- Coloured loops: if you want them, apply colouring first, as
  `psykal/global.py` in `lfric_atm/optimisation/` does with `colour_loops`.
  How the script should handle already-coloured loops is **(unverified)**.
- `KOKKOS_TEAM_SIZE` asks for a team policy of that size. Other options the
  transformation reads are `atomics`, `disjoint_writes` and `bounded_locals`
  (see the docstring of `LFRicKokkosTrans.apply`). Add them to the
  `options` dict if you want to try them.

## 3. Smoke test on the branch's known-good kernel

Use the branch's own test kernel first, so a failure points at your setup
and not at a real LFRic kernel. This writes the sample files out of the
tests:

```bash
mkdir -p ~/kokkos_smoke && cd ~/kokkos_smoke
python - <<'EOF'
import importlib.util, pathlib
p = pathlib.Path("<psyclone-kokkos>/src/psyclone/tests/domain/lfric/"
                 "transformations/lfric_kokkos_sources.py")
spec = importlib.util.spec_from_file_location("srcs", p)
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
pathlib.Path("kokkos_alg.f90").write_text(s._ALGORITHM)
pathlib.Path("moist_dyn_gas_kernel_mod.f90").write_text(s._KERNEL)
pathlib.Path("planet_config_mod.f90").write_text(s._PLANET_CONFIG)
EOF
cp <path-to>/kokkos_script.py .
KOKKOS_TARGETS=moist_dyn psyclone -api lfric -s ./kokkos_script.py \
    -d . -I . -oalg alg_out.f90 -opsy psy_out.f90 kokkos_alg.f90
```

Replace `<psyclone-kokkos>` and `<path-to>` with your real paths. If the
command-line flags differ in your version, check `psyclone --help`.

Expected result, from the branch's own test assertions:

- `kokkos_out/…moist_dyn_gas….cpp` contains
  `extern "C" void moist_dyn_gas_kokkos(` and
  `Kokkos::RangePolicy<>(0, ncells)`.
- `psy_out.f90` contains `bind(C)` and `call moist_dyn_gas_kokkos(`, and no
  `call moist_dyn_gas_code(`.

## 4. Read the output

In the generated `.cpp`, look for:

- the launch type: `RangePolicy` or `TeamPolicy`;
- the Views, each with its role (`readonly`, `readwrite`) and its staging
  call;
- where `Kokkos::atomic_add` or `Kokkos::single` appear;
- where team scratch is used for run-time-sized temporaries.

In `psy_out.f90`, look for:

- the `bind(C)` interface block and its kind-width assertions;
- where the original `…_code` call has gone;
- that the halo-exchange and `set_dirty` calls are still present, in the
  right order.

## 5. Move to real LFRic Apps kernels

1. **Pick an algorithm file** from `lfric_apps` that invokes the kernel you
   care about.
2. **Copy PSyclone's real command line.** The LFRic build runs PSyclone with
   its own config file and `-d` / `-I` paths. Find that command in a
   verbose build log or in the build system's PSyclone rules, reuse the same
   flags, and add `-s ./kokkos_script.py`. If you skip this, module
   resolution usually fails with a confusing error. **(unverified)** — I did
   not inspect the build system's exact invocation.
3. **Run it** with `KOKKOS_TARGETS=<fragment of kernel name>` so only the
   kernel you want is transformed.
4. **Read the `[kokkos]` lines.** A refusal message is a finding: it says
   which part of the kernel falls outside the transformation's contract.
   Expect refusals for stencil kernels, CMA operators, LFRic built-ins and
   logical arrays, among others. Keep a list.
5. **Try options** such as `KOKKOS_TEAM_SIZE=32`, `atomics` and
   `disjoint_writes`.

Existing scripts under `lfric_atm/optimisation/<platform>/` that are
relevant: `psykal/global.py` (PSy-layer, OpenMP only, uses helpers from
`psyclone_tools`) is a good template. The `transmute/` scripts operate on
plain Fortran and are not usable here.

## 6. Make a baseline with the existing GPU route

Run the same algorithm file through the repo's current directive-based
script:

```bash
LFRIC_OFFLOAD_DIRECTIVES=acc psyclone <same flags> \
    -s <PSyclone>/examples/lfric/scripts/gpu_offloading.py \
    -oalg /dev/null -opsy psy_acc.f90 <algorithm>
```

Use `omp` instead of `acc` for OpenMP target offload. Compare `psy_acc.f90`
(Fortran with directives) with the Kokkos `psy_out.f90` (a call into
generated C++). Note that `gpu_offloading.py` module-inlines and inlines the
kernels itself; do not copy those steps into the Kokkos script, because
`LFRicKokkosTrans.apply` expects the loop to still hold the kernel.
**(unverified)** — I did not test what happens if you inline first.

## 7. Optional: compile the generated C++ (still no GPU)

Needs Kokkos and a C++ compiler.

1. Write out the header the regions include:
   `from psyclone.psyir.backend.kokkos_staging import header_text,
   include_line`. Write `header_text()` to a file with the name that
   `include_line()` shows.
2. Compile a generated `.cpp` against a Kokkos install built with the OpenMP
   or Serial backend. This checks that the C++ is valid. It does not check
   numerical results.
3. For an actual GPU build you need Kokkos with CUDA, HIP or SYCL, plus a
   driver that calls the region (the full LFRic app, or your own). The
   branch has no recipe for this. Its docs refer to "whole-model gates" and
   a tool `psy-ir-aidev` (`bin/measure-timestep`) that are not in the repo,
   so ask the branch's authors how they run it.
4. At run time, set `LFRIC_KOKKOS_STAGING=non-field` for a device build.
   The default, `none`, assumes the device can read the caller's memory.
   `all` is for correctness checks only; the header itself says timings in
   that mode are meaningless.

## Known limits of the branch

- The transformation refuses LFRic built-ins, stencil and CMA kernels,
  logical arrays, and a dof loop that contains a loop to spread across a
  team.
- Without `team_size`, the launch asks for `Kokkos::AUTO`, which is one
  team member on the OpenMP back-end.
- The branch looks like prototype work, and I found no benchmarks comparing
  it with the OpenACC/OpenMP-offload route.

## What to record

Keep these so the results can be reviewed:

- the `[kokkos]` log lines (captured / refused / failed) for each run;
- one generated `.cpp` and the matching `psy_out.f90` section;
- any traceback;
- the PSyclone commit (`git rev-parse HEAD` in the branch worktree) and the
  LFRic core / Apps commits used.
