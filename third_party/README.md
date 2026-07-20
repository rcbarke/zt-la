# Third-party submodules

Each sub-directory in `third_party/` is a **git submodule** — a pointer
to a separate upstream repository at a specific commit. They are not
files committed into the Closing the Loop repository. The pointers live
in `.gitmodules` and the parent repo's tree.

## Directory map

| Directory | Upstream | Why we depend on it | Phase that touches it |
|---|---|---|---|
| `salad/` | https://github.com/NVlabs/salad | The SALAD link-adaptation algorithm is research code with no PyPI release. We need its `algos.SALAD`, `algos.OLLA`, and `algos.ILLA` classes plus the sigmoid-fit BLER table at `data/bler_table_sigmoid_fit.csv`. | 2 (Sprint 0/2) |
| `sionna/` | https://github.com/NVlabs/sionna | Source-level reference. Sionna itself is installed via pip (`sionna==2.0.1` in `requirements.txt`); the submodule is here so contributors can grep upstream tests, the SYS / RT tutorials, and the BLER-table sources offline. Do not import from this directory at runtime. | informational |
| `sionna-rk/` | https://github.com/NVlabs/sionna-rk | Reference for the SRK online follow-on; out of scope for the closed offline MVP. | follow-on |
| `aerial-cuda-accelerated-ran/` | https://github.com/NVIDIA/aerial-cuda-accelerated-ran | Reference for accelerator-resident PHY documentation pointers: cuPHY L1 (LDPC/Polar, modulation, MIMO processing, channel estimation), the PHY controller, L2 adapter, fronthaul driver, test MAC, and RU emulator that define the online deployment target. Untouched by Phase 2. | follow-on |
| `aerial-framework/` | https://github.com/NVIDIA/aerial-framework | Reference for the DSP lowering path: Python/JAX/PyTorch and C++/CUDA signal-processing blocks compiled through MLIR-TensorRT into CUDA-graph pipelines with deterministic microsecond scheduling, GPU networking, and MAC/RU emulation against ACAR's kernels. This is the substrate that would lower the ZT-LA verifier and policy from the offline harness into a slot-timed runtime. Out of scope for the closed offline MVP; do not import from this directory at runtime. | follow-on |

## How to populate them

**On a fresh clone**, ask git to fetch submodules at clone time:

    git clone --recurse-submodules <closing-the-loop URL>

**On an existing clone** that did not initialize submodules:

    git submodule update --init --recursive

For ergonomic equivalents — and for the `--rebuild` and `--dry-run`
modes that sometimes save a debugging session — use the wrapper:

    bash scripts/infra/sync_third_party.sh
    bash scripts/infra/sync_third_party.sh salad             # subset
    bash scripts/infra/sync_third_party.sh aerial-framework  # subset
    bash scripts/infra/sync_third_party.sh --rebuild         # deinit + reinit

The build script can also init submodules in one step:

    bash scripts/00_build_environment.sh --with-submodules

After populating, run `python scripts/infra/verify_environment.py` to
confirm every adapter can read what it expects.

## Pinned commits

The pinned commit for each submodule is recorded in the parent repo's
tree, not in any file in this directory. To see the current pins:

    git submodule status

Output looks like:

     a1b2c3d…  third_party/salad                          (heads/main)
     e4f5a6b…  third_party/sionna                         (v2.0.1)
     ...

To bump a pin: `cd third_party/<repo>`, `git fetch && git checkout
<new-ref>`, `cd ../..`, `git add third_party/<repo>`, and commit. The
parent repo records the new SHA.

## What "submodule" means for adapters under `src/`

- **Imports.** SALAD's source uses bare top-level imports
  (`from algos import …`, `from utils import …`), which would clobber
  the global `sys.path` if added unconditionally. All Closing the Loop
  code reaches SALAD through `ctl._third_party.import_salad()`, which
  injects the submodule path lazily and idempotently. No other
  submodule is imported at runtime; `sionna-rk/`,
  `aerial-cuda-accelerated-ran/`, and `aerial-framework/` are
  reference checkouts only.

- **Edits.** Do not edit files inside any `third_party/<repo>/`
  directory. Submodules are read-only as far as this repo is concerned;
  any change must go upstream and then be picked up by bumping the pin.
  If we need to change behavior, we wrap the upstream class in an
  adapter under `src/` instead.

- **Trims.** Do not delete files inside a submodule (e.g. `figs/`,
  `notebooks/`). The submodule directory should always equal exactly
  what `git submodule update` produces, otherwise `git status` flags it
  as dirty forever.

## SALAD provenance

- Upstream: https://github.com/NVlabs/salad
- License: NVIDIA License (`salad/LICENSE.txt` in the populated submodule)
- Citation: Maggi, Wiesmayr, Cammerer, Hoydis, Aoudia, Afghah, Keller,
  *"SALAD: Self-Adaptive Link Adaptation"*, NVlabs/salad, 2025.

What our adapters actually consume from the SALAD checkout:

- `algos/{template,olla,salad}.py` — the `ILLA`, `OLLA`, `SALAD`,
  `LinkAdaptation` classes.
- `utils/{interpolators,estimators,misc,loss}.py` — `Sigmoid`,
  `OLLASINREstimator`, `StudentSINREstimator`, `TeacherSINREstimator`,
  `get_bler_sigmoid_params`, `BCELoss`.
- `data/bler_table_sigmoid_fit.csv` — the sigmoid-fit BLER table
  consumed by `link_adaptation.bler_curves`.

## Aerial Framework provenance

- Upstream: https://github.com/NVIDIA/aerial-framework
- Citation: NVIDIA, *"Aerial Framework: A real-time signal-processing
  framework for GPU-accelerated 5G/6G pipelines"*, 2026.

What future work consumes from the checkout (reference only; nothing is
imported by Phase 2 code):

- The MLIR-TensorRT lowering path from Python prototypes to ACAR
  CUDA-graph pipelines, which maps one-for-one onto the offline paper's
  boundary: measured DMRS/SRS channel estimates replace oracle
  `x_gNB` / `f_ch` evidence, executed code blocks and HARQ replace
  table-mapped BLER, and RB/PRG-indexed actuation supplies the
  frequency-selective actuator the wideband action class lacks.
- The deterministic-scheduling, GPU-networking, and MAC/RU-emulation
  examples that convert the offline forward-compute envelope into an
  end-to-end slot-timed claim.
