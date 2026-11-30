# FissionOpt (pre-overhaul CLI)

FissionOpt searches for reactor layouts for the **pre-overhaul NuclearCraft** ruleset. This is a C23 command-line rewrite of the original `Fission` implementation; the separate NuclearCraft: Overhauled optimizer and the web frontend are not included.

## Dependencies

- A C23 compiler and Make
- [inih](https://github.com/benhoyt/inih), the INI parser

The neural network is built into FissionOpt (a 3-layer MLP trained with analytic backpropagation and Adam), so no other libraries are required.

## Usage

```sh
fissionopt --ini reactor.ini --timeout 3600
fissionopt --ini reactor.ini --oom 1024 --state run.state
fissionopt --continue run.state --timeout 600
fissionopt --ini-template > reactor.ini
fissionopt --help
fissionopt --help --timeout
```

The optimizer runs until interrupted or until a configured stop condition is reached. Progress, diagnostics, a readable layer-by-layer preview of the best reactor (including its two-character block-code legend), and the final metrics summary go to stderr. At a stop boundary, FissionOpt writes a checkpoint. The preview prints one `y` slice at a time, with `x` as rows and `z` as columns; the outer casing is not included because the optimizer stores the interior layout. SIGINT and SIGTERM only set a signal flag; the checkpoint is written by the main loop after the current optimizer step has completed.

The checkpoint contains the configuration, current and best samples, optimizer counters and penalties, the PRNG state and shuffled coordinate permutation, and (when enabled) the neural network's coefficients, Adam accumulators, trajectory ring, replay features, and target values. The binary format is versioned but is intended to be resumed by a compatible build of FissionOpt on the same architecture and ABI.

The MLP replay pool holds up to one million feature vectors. At the maximum 82 features per vector, its feature storage alone can reach about 626 MiB, before target values and network/workspace allocations. The feature vector includes block and invalid-block histograms, evaluator statistics, and coarse spatial counts for fuel cells, moderators, normal coolers, and active coolers. Setting `[neural_net] use_neural_net = false` avoids this pool and the network. `--oom` checks resident memory after each optimizer step; it is a soft cap, not an allocator-level limit.

`--timeout N` and `--oom N` are checked after each complete optimizer step. OOM is based on the process resident set size (RSS), read from `/proc/self/statm` on Linux. It is a graceful soft cap: one indivisible optimizer step can temporarily take the process beyond the configured threshold before the next check.

## INI format

Run `--ini-template` for a fully commented example. The file has five sections:

- `[core]`: interior dimensions, fuel base power/heat, objective, accessibility and heat-neutral constraints, and symmetry.
- `[neural_net]`: whether to enable neural-network guidance for the MLP heuristic. Other heuristics ignore `use_neural_net`; disabling it skips the network and replay-pool allocations.
- `[limits]`: maximum block counts. `-1` means unlimited; `0` prohibits that block. The 15 normal coolers, 15 active variants, fuel cells, and moderators have separate limits.
- `[cooling]`: cooling rates in H/t for the 15 normal and 15 active cooler variants; a new run replaces these values with `--preset` (default `default`).
- `[heuristics]`: initialization density and tile-family weights, MGA novelty weight, SA calibration/acceptance settings, and Tabu candidate/tenure settings.

The objective is `power`, `breeder`, or `efficiency`. Boolean values accept `true`/`false`, `yes`/`no`, `on`/`off`, and `1`/`0`.

## Options

| Option | Description |
|---|---|
| `-h`, `--help [OPTION]` | Complete help, or short help for one option. |
| `--ini PATH` | Load INI configuration. |
| `--ini-template` | Print the commented INI template and exit. |
| `--continue PATH` | Resume a checkpoint, including its settings. |
| `--state PATH` | Checkpoint output path. Defaults to `fissionopt.state`, or the `--continue` path when resuming. |
| `--timeout N` | Stop after N seconds at the next completed optimizer step. |
| `--oom N` | Stop when RSS reaches N MiB at the next completed optimizer step. |
| `--heuristic NAME` | Select `mlp` (default), `sa`, `mga`, or `tabu`. |
| `--seed U64` | Set the decimal unsigned 64-bit PRNG seed for a new run (default `5489`). |
| `--fuel-type NAME` | Override INI fuel power/heat using a named preset. |
| `--preset NAME` | Override INI cooling rates using `default` (default), `e2e`, or `po3`. |
| `--gpu` | Attempt OpenCL acceleration for batched candidate evaluation and the spatial evaluator; fall back to CPU if unavailable. OpenCL acceleration should only be considered for interiors of more than 1000 blocks of volume. |

Only one of `--ini` and `--continue` may be specified. A checkpoint is written when timeout, OOM, SIGINT, SIGTERM, or an optimizer error stops the run.

## Heuristics

`--heuristic` selects the search strategy for a new run:

- `mlp` (default): the existing MLP-guided optimizer. Neural-network guidance is controlled by `[neural_net] use_neural_net` in the INI file.
- `sa`: simulated annealing, with temperature calibrated using a stratified sample of every neighbourhood operator, adaptive operator weights, a configurable acceptance-rate controller, and periodic reheating after stagnation. Its move portfolio includes single-orbit changes, symmetry-aware swaps, local clusters, fuel-cell/moderator lines, cooler substitutions, and cooler relocation.
- `mga`: a memetic genetic algorithm. It maintains a population, uses bounded 3-D module crossover across symmetry orbits, selects parents using fitness rank and exact symmetry-weighted layout novelty, adapts mutation strength to diversity/stagnation, and locally refines offspring using the shared structural neighbourhood portfolio. Inventory repair preferentially trims blocks outside an inherited module.
- `tabu`: short-term-memory Tabu Search. It evaluates a bounded candidate list from the shared structural neighbourhood portfolio, prohibits immediate reversal of changed symmetry-orbit assignments using randomized tabu tenures, and uses an aspiration rule when a tabu move improves the global best. A diversification restart follows prolonged stagnation.

All heuristics use mixed-density initial layouts with independently configurable cooler, fuel-cell, and moderator family weights. Infeasible configurations receive a normalized heat-violation penalty that increases with stagnation; feasible score ties prefer fewer inactive blocks and less excess cooling. MGA diversity is measured over every symmetry orbit and weighted by the number of physical blocks represented by each orbit. The four maintained heuristics use the same evaluator, objective, symmetry rules, tile limits, and feasibility constraints. Progress and final summaries report complete reactor evaluations as well as optimizer steps; use evaluation counts when comparing strategies because an MLP step can include neural-network training without evaluating another reactor.

The selected heuristic and its search state are stored in checkpoints, including the MGA population, SA operator weights and acceptance controller, and Tabu Search memory. This update advances the checkpoint format to version 10; version 9 and earlier checkpoints must be regenerated rather than resumed with this build. A resumed run restores its saved heuristic, heuristic settings, and PRNG state; supplying `--heuristic` with `--continue` is allowed only when it matches the checkpoint. `--seed` applies only to new `--ini` runs and is rejected with `--continue`.

The `[heuristics]` defaults are: initialization occupancy 0.40–0.80, family weights 0.55/0.225/0.225 (coolers/fuel cells/moderators), MGA novelty weight 0.20, SA target acceptance 0.28 with 48 calibration proposals and a 256-proposal controller window, and Tabu with 8 candidates and tenure 7–19. These are tunable search parameters, not NuclearCraft ruleset or algorithm-version identifiers.

## Fuel presets

`--fuel-type NAME` overrides `fuel_base_power` and `fuel_base_heat` after loading the selected INI file. Preset names are lowercase; `Def` is removed, the mod prefix is separated with a hyphen, atomic numbers are prefixed with a hyphen, and terminal `O` is written as `-oxide`. For example, `E2ELECm247O` becomes `e2e-lecm-247-oxide`. An unknown name prints the complete list of valid preset names and their power/heat values. Fuel presets can be used with `--ini`, not `--continue`.

## Cooling-rate presets

`--preset NAME` replaces all 30 passive and active cooler rates from the INI file after it has been loaded. The accepted names are `default`, `e2e`, and `po3`; the default is `default` even when the option is omitted. Consequently, custom `[cooling]` values in the INI file are replaced by the selected preset. Run `--help --preset` to list the valid cooling presets, or `--help --fuel-type` to list every valid fuel preset. Cooling presets can be used with `--ini`, not `--continue`.

## GPU evaluation

`--gpu` attempts to load an OpenCL GPU at runtime and uses it for the spatial evaluator stages and independent candidate batches. The cooler-accessibility flood fill remains on the CPU; the neural network and optimization/search logic are not moved to the GPU. The backend requires an OpenCL GPU exposing `cl_khr_fp64`. OpenCL headers and SDKs are not build dependencies. If the loader/device is unavailable or runtime execution fails, FissionOpt reports a warning and continues with the CPU evaluator. Use `gpu=OpenCL` in the run header to confirm that the backend initialized successfully.

## Benchmark

Run `make benchmark` to execute MLP, SA, MGA, and Tabu Search with CPU evaluation, followed by the same four heuristics with `--gpu`. Each run uses `--timeout 600 --oom 1024`, starts from a fresh initialization, and writes its own checkpoint and output log under `benchmark-results/`; GPU logs and checkpoints use the `*-gpu` suffix. The GPU tests still run when no compatible GPU is present, in which case they measure the CPU fallback. Set `BENCHMARK_SEED` to select a reproducible seed, for example `make benchmark BENCHMARK_SEED=42`.

## Other

Release binaries do not contain the `-march=native` flag during compilation for compatibility. If wanted, compile the project with those flags.

### Cooler-accessibility profiling

Set `FISSIONOPT_ACCESSIBILITY_PROFILE=1` to report CPU cooler-accessibility traversal counters at shutdown (dequeued cells, neighbour slots, boundary/visited/incompatible skips, accepted nodes, and boundary seeds per cooler type). Counters are collected only when this variable is enabled.

### GPU profiling

Set `FISSIONOPT_GPU_PROFILE=1` when running with `--gpu` to enable OpenCL event profiling. At shutdown, FissionOpt prints accumulated device time for uploads, each evaluator kernel, downloads, and the queue-completion wait. Profiling is disabled by default so normal GPU runs do not pay the event-query overhead. The cooling-rate table is uploaded once per device-buffer allocation, GPU transfers are queued asynchronously and synchronized once after the batch, and the host-side packing/result buffers are retained for reuse.
