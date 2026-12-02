# FissionOpt

FissionOpt is a C23 command-line reactor optimizer with two selectable NuclearCraft fission rulesets: **pre-overhaul** (the default) and **NuclearCraft: Overhauled**. The original `Fission` implementation remains the pre-overhaul evaluator; the Overhaul rules are implemented as a separate CPU evaluator with their own fuel, neutron-flux, heat-sink, irradiation, and cluster mechanics.

## Dependencies

- A C23 compiler and Make
- [inih](https://github.com/benhoyt/inih), the INI parser

The neural network is built into FissionOpt (a 3-layer MLP trained with analytic backpropagation and Adam), so no other libraries are required.

### Cross-compiling a Windows executable from Arch Linux

The Makefile has a `windows` target that uses the 64-bit MinGW-w64 cross-compiler. On Arch Linux, install it with:

```sh
sudo pacman -S --needed make mingw-w64-gcc
```

`mingw-w64-gcc` pulls in the matching MinGW-w64 binutils, headers, C runtime, and winpthreads packages. Build the executable from the project root:

```sh
make windows
```

This writes `fissionopt.exe` in the project root. The native Linux objects in `build/` are separate from the Windows objects in `build-windows/`; you can build both targets without cleaning between them. The default target is x86-64 Windows. To use a differently named cross-compiler, set `WINDOWS_CC`, for example `make windows WINDOWS_CC=x86_64-w64-mingw32-gcc`.

The Windows build includes the CLI and the interactive terminal UI (Windows 10 or newer with a VT-capable console is required for the UI). OpenCL remains optional and is loaded at runtime from `OpenCL.dll`; it is not bundled with the executable. Without an installed OpenCL implementation, `--gpu` falls back to CPU evaluation. `make clean` removes both native and Windows build products.

Checkpoint files contain ABI-dependent binary data; do not assume a checkpoint written by the Linux executable can be resumed by the Windows executable, or vice versa.

To run the generated executable on Windows, copy `fissionopt.exe` and your INI files to the Windows machine and invoke it from a terminal, for example `fissionopt.exe --ini reactor.ini`. Wine can be used for a basic Linux-side smoke test if it is installed, e.g. `wine fissionopt.exe --help`.

## Usage

```sh
fissionopt --ini reactor.ini --timeout 3600
fissionopt --ini reactor.ini --algorithm overhaul --timeout 3600
fissionopt --ini reactor.ini --oom 1024 --state run.state
fissionopt --continue run.state --timeout 600
fissionopt --ini-template > reactor.ini
fissionopt --ui
fissionopt --ui --ini reactor.ini --heuristic tabu
fissionopt --help
fissionopt --help --timeout
```

`--algorithm pre-overhaul|overhaul` selects the reactor ruleset for a new run; it defaults to `pre-overhaul` and overrides the `algorithm` key in `[core]`. The selected algorithm is stored in checkpoints, and a resumed run rejects an explicitly supplied algorithm that differs from the checkpoint.

The optimizer runs until interrupted or until a configured stop condition is reached. Progress, diagnostics, a readable layer-by-layer preview of the best reactor (including its two-character block-code legend), and the final metrics summary go to stderr. At a stop boundary, FissionOpt writes a checkpoint. The 3-D interior follows Minecraft's coordinate convention: **X is the row axis, Y is vertical (height/layers), and Z is the column axis**. The preview prints one Y layer at a time, with X as rows and Z as columns; the outer casing is not included because the optimizer stores the interior layout. SIGINT and SIGTERM only set a signal flag; the checkpoint is written by the main loop after the current optimizer step has completed.

The checkpoint contains the configuration, current and best samples, optimizer counters and penalties, the PRNG state and shuffled coordinate permutation, and (when enabled) the neural network's coefficients, Adam accumulators, trajectory ring, replay features, and target values. The binary format is versioned but is intended to be resumed by a compatible build of FissionOpt on the same architecture and ABI.

The MLP replay pool holds up to one million feature vectors. For pre-overhaul, the maximum 82 features per vector means feature storage alone can reach about 626 MiB. Overhaul can use up to 226 features per vector (about 1.68 GiB of feature storage), before target values and network/workspace allocations. Features contain block and invalid-block histograms, evaluator statistics, and coarse spatial block-family counts. Setting `[neural_net] use_neural_net = false` avoids the replay pool and network. `--oom` checks resident memory after each optimizer step; it is a soft cap, not an allocator-level limit.

`--timeout N` and `--oom N` are checked after each complete optimizer step. OOM is based on the process resident set size (RSS), read from `/proc/self/statm` on Linux. It is a graceful soft cap: one indivisible optimizer step can temporarily take the process beyond the configured threshold before the next check.

## NuclearCraft: Overhauled ruleset

Select Overhaul with `--algorithm overhaul` or `algorithm = overhaul` in `[core]`. The command-line option takes precedence over the INI setting. Pre-overhaul remains the default. The Overhaul evaluator uses the original Overhaul tile set and rules: fuel-specific efficiency, heat, criticality and self-priming; CF-252 / Po-Be / Ra-Be source variants; moderator and reflector neutron paths; shielding and irradiation flux; all 32 heat-sink activation recipes; connected heat clusters; casing-connected output; cooling penalties; and the functional-block sparsity multiplier.

Fuel definitions are configured in `[overhaul]`. Fuel indices start at zero, and `fuel_count` selects how many definitions are active. The default TBU definition is 1.25 efficiency, 234 criticality, 40 heat, and not self-priming. Non-self-priming fuels have the normal cell plus three source variants; self-priming fuels use only the normal cell. Fuel and source caps are independent. Example:

```ini
[core]
algorithm = overhaul
size_x = 7
size_y = 7
size_z = 7
; Keep the legacy core goal valid; the Overhaul objective is set below.
goal = power

[overhaul]
fuel_count = 1
fuel_0_efficiency = 1.25
fuel_0_limit = -1
fuel_0_criticality = 234
fuel_0_heat = 40
fuel_0_self_priming = false
source_cf252_limit = -1
source_po_be_limit = 0
source_ra_be_limit = 0
controllable = false
goal = output

[overhaul_limits]
water = -1
moderator_1 = -1
moderator_2 = -1
moderator_3 = -1
reflector_1 = -1
reflector_2 = -1
shield = -1
irradiator = -1
conductor = -1
```

Supported Overhaul objectives are `output`, `fuel-use`, `efficiency`, and `irradiation`. Set `controllable = true` to enforce the shield-on inactive-cell constraint. `[overhaul_limits]` accepts per-block counts for all heat sinks, moderators, reflectors, shields, irradiators, and conductors; `-1` is unlimited and `0` prohibits a block. `fuel_N_limit` and the three `source_*_limit` values limit fuel cells and source variants separately.

The terminal UI has ruleset-specific settings: pre-overhaul exposes fuel base power/heat and cooling rates, while Overhaul exposes its objective, controllability, fuel definitions, neutron-source caps, and Overhaul block limits. `--fuel-type` selects from the pre-overhaul preset list by default, or from the Overhaul preset list when `--algorithm overhaul` (or an Overhaul INI) is selected. Use `--help` or `--help --fuel-type` to list both groups. `--preset` remains pre-overhaul-only. The Overhaul evaluator always runs on the CPU; requesting `--gpu` falls back to CPU evaluation with a warning.

## Terminal UI

`fissionopt --ui` opens a full-screen terminal interface for the selected ruleset. `--algorithm overhaul` or an Overhaul INI selects the Overhaul controls; otherwise the pre-overhaul controls are shown. The settings and reactor interior model follow the corresponding pre-overhaul or Overhaul FissionOpt web interface included in the reference codebase.

- **Left panel, settings.** Move with Up/Down, change values with Left/Right (Shift+Left/Right changes by ×10), press Enter to type an exact value or toggle, and Backspace to reset an option to its starting value. Shift+Delete resets every option to the built-in UI defaults (stop an active run first). Tab / Shift+Tab jump between sections; Left/Right on a section header folds it. Pre-overhaul offers fuel and cooling presets. Overhaul offers its objective, controllability, up to 16 fuel definitions (efficiency, limit, criticality, heat and self-priming), three neutron-source limits, and Overhaul block limits. Options that the selected heuristic ignores are dimmed. Invalid combinations are reported live at the bottom.
- **Right panel, live preview.** Objective value, metrics, step/evaluation counts and throughput, elapsed time, RSS, heuristic-specific status, a sparkline of the best objective (and of the training loss for MLP), block counts including casing, and the best layout drawn layer by layer (X = rows, Y = height/layers, Z = columns). PgUp/PgDn page through Y layers when they do not fit. Overhaul uses its own block codes; the terminal UI's JSON export action is currently available only for pre-overhaul.
- **Run control.** `r` starts a run (or pauses/resumes), `p` pauses, `s` stops, `c` continues a finished run, `j` writes `reactor.json` for NC-Reactor-Planner (same format as the web page's *Save JSON*), `q` quits, `?` shows all keys and the tile legend. Settings are locked while a run is active, except the timeout and RSS cap.
- **Checkpoints and reports.** Whenever a run ends (stop, timeout, RSS cap, signal, error, quit) the checkpoint is written to `--state`, and on exit the usual summary and plain-text layout are printed to stderr. `--continue run.state --ui` opens the UI paused on the restored run.
- **Saved UI preferences.** The complete settings and search options are saved when the UI exits and restored on the next `--ui` invocation. Pre-overhaul and Overhaul keep separate saved states, stored in `ui.pre-overhaul.ini` / `ui.pre-overhaul.options` and `ui.overhaul.ini` / `ui.overhaul.options` under `${XDG_CONFIG_HOME:-$HOME/.config}/fissionopt/`. `--ui` without `--algorithm` uses the pre-overhaul state; command-line options and an explicitly supplied `--ini` or `--continue` configuration take precedence. Shift+Delete also writes the built-in defaults immediately.
- Terminals narrower than 100 columns show one panel at a time; `v` switches between them. The minimum size is 60×18. Truecolor is used when `COLORTERM` advertises it, otherwise 256 colours.

## INI format

Run `--ini-template` for the pre-overhaul template, or `--ini-template --algorithm overhaul` for the separate Overhaul template. The pre-overhaul template has five sections:

- `[core]`: interior dimensions (`size_x` = rows, `size_y` = vertical layers/height, `size_z` = columns), fuel base power/heat, objective, accessibility and heat-neutral constraints, and symmetry.
- `[neural_net]`: whether to enable neural-network guidance for the MLP heuristic. Other heuristics ignore `use_neural_net`; disabling it skips the network and replay-pool allocations.
- `[limits]`: maximum block counts. `-1` means unlimited; `0` prohibits that block. The 15 normal coolers, 15 active variants, fuel cells, and moderators have separate limits.
- `[cooling]`: cooling rates in H/t for the 15 normal and 15 active cooler variants; a new run replaces these values with `--preset` (default `default`).
- `[heuristics]`: initialization density and tile-family weights, MGA novelty weight, SA calibration/acceptance settings, and Tabu candidate/tenure settings.

The pre-overhaul objective is `power`, `breeder`, or `efficiency`; the Overhaul objective is `output`, `fuel-use`, `efficiency`, or `irradiation`. Boolean values accept `true`/`false`, `yes`/`no`, `on`/`off`, and `1`/`0`.

## Options

| Option | Description |
|---|---|
| `-h`, `--help [OPTION]` | Complete help, or short help for one option. |
| `--ini PATH` | Load INI configuration. |
| `--ini-template` | Print the pre-overhaul INI template; combine with `--algorithm overhaul` for the Overhaul template. |
| `--continue PATH` | Resume a checkpoint, including its settings. |
| `--state PATH` | Checkpoint output path. Defaults to `fissionopt.state`, or the `--continue` path when resuming. |
| `--timeout N` | Stop after N seconds at the next completed optimizer step. |
| `--oom N` | Stop when RSS reaches N MiB at the next completed optimizer step. |
| `--heuristic NAME` | Select `sa` (default), `mlp`, `mga`, or `tabu`. |
| `--seed U64` | Set the decimal unsigned 64-bit PRNG seed for a new run (default `5489`). |
| `--fuel-type NAME` | Select a fuel preset from the pre-overhaul or Overhaul list according to the selected algorithm. |
| `--preset NAME` | Override INI cooling rates using `default` (default), `e2e`, or `po3`. |
| `--ui` | Open the interactive terminal UI (see [Terminal UI](#terminal-ui)). `--ini` or `--continue` is optional; `--algorithm` selects the ruleset. `--heuristic`, `--seed`, `--gpu`, `--timeout` and `--oom` pre-fill matching options. `--fuel-type` follows the selected algorithm; `--preset` remains pre-overhaul-only. Requires an interactive terminal. |
| `--gpu` | Attempt OpenCL acceleration for batched candidate evaluation and the spatial evaluator; fall back to CPU if unavailable. OpenCL acceleration should only be considered for interiors of more than 1000 blocks of volume. |

Only one of `--ini` and `--continue` may be specified (with `--ui` both are optional, but still mutually exclusive). A checkpoint is written when timeout, OOM, SIGINT, SIGTERM, or an optimizer error stops the run.

## Heuristics

`--heuristic` selects the search strategy for a new run:

- `sa` (default): simulated annealing, with temperature calibrated using a stratified sample of every neighbourhood operator, adaptive operator weights, a configurable acceptance-rate controller, and periodic reheating after stagnation. Its move portfolio includes single-orbit changes, symmetry-aware swaps, local clusters, fuel-cell/moderator lines, cooler substitutions, and cooler relocation.
- `mlp`: the MLP-guided optimizer. Neural-network guidance is controlled by `[neural_net] use_neural_net` in the INI file.
- `mga`: a memetic genetic algorithm. It maintains a population, uses bounded 3-D module crossover across symmetry orbits, selects parents using fitness rank and exact symmetry-weighted layout novelty, adapts mutation strength to diversity/stagnation, and locally refines offspring using the shared structural neighbourhood portfolio. Inventory repair preferentially trims blocks outside an inherited module.
- `tabu`: short-term-memory Tabu Search. It evaluates a bounded candidate list from the shared structural neighbourhood portfolio, prohibits immediate reversal of changed symmetry-orbit assignments using randomized tabu tenures, and uses an aspiration rule when a tabu move improves the global best. A diversification restart follows prolonged stagnation.

All heuristics use mixed-density initial layouts with independently configurable cooler, fuel-cell, and moderator family weights. Infeasible configurations receive a normalized heat-violation penalty that increases with stagnation; feasible score ties prefer fewer inactive blocks and less excess cooling. MGA diversity is measured over every symmetry orbit and weighted by the number of physical blocks represented by each orbit. The four maintained heuristics use the same evaluator, objective, symmetry rules, tile limits, and feasibility constraints. Progress and final summaries report complete reactor evaluations as well as optimizer steps; use evaluation counts when comparing strategies because an MLP step can include neural-network training without evaluating another reactor.

The selected heuristic and its search state are stored in checkpoints, including the MGA population, SA operator weights and acceptance controller, and Tabu Search memory. This update advances the checkpoint format to version 11; version 10 and earlier checkpoints must be regenerated rather than resumed with this build. A resumed run restores its saved heuristic, heuristic settings, and PRNG state; supplying `--heuristic` with `--continue` is allowed only when it matches the checkpoint. `--seed` applies only to new `--ini` runs and is rejected with `--continue`.

The `[heuristics]` defaults are: initialization occupancy 0.40–0.80, family weights 0.55/0.225/0.225 (coolers/fuel cells/moderators), MGA novelty weight 0.20, SA target acceptance 0.28 with 48 calibration proposals and a 256-proposal controller window, and Tabu with 8 candidates and tenure 7–19. These are tunable search parameters, not NuclearCraft ruleset or algorithm-version identifiers.

## Fuel presets

`--fuel-type NAME` selects a preset from the list associated with the active algorithm. Without `--algorithm`, pre-overhaul is the default; an algorithm in the INI file is used when no CLI override is supplied. Fuel presets can be used with `--ini`, not `--continue`.

For **pre-overhaul**, the preset overrides `fuel_base_power` and `fuel_base_heat`. Names are lowercase; `Def` is removed, the mod prefix is separated with a hyphen, atomic numbers are prefixed with a hyphen, and terminal `O` is written as `-oxide`. For example, `E2ELECm247O` becomes `e2e-lecm-247-oxide`.

For **Overhaul**, the preset overrides the first fuel definition's efficiency, criticality, heat, and self-priming values. Its configured fuel limit and any additional fuel definitions are preserved. Names are taken from the Overhaul fuel presets, such as `hea-242-ox`, `hea-242-ni`, and `hea-242-za`.

An invalid preset lists the names for the selected algorithm. Plain `--help` and `--help --fuel-type` list both algorithm-specific groups regardless of the selected algorithm.

## Cooling-rate presets

`--preset NAME` replaces all 30 passive and active cooler rates from the INI file after it has been loaded. The accepted names are `default`, `e2e`, and `po3`; the default is `default` even when the option is omitted. Consequently, custom `[cooling]` values in the INI file are replaced by the selected preset. Run `--help --preset` to list the valid cooling presets. Plain `--help` and `--help --fuel-type` list every fuel preset for both algorithms. Cooling presets can be used with `--ini`, not `--continue`.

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
