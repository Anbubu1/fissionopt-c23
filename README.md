# FissionOpt

FissionOpt is a C23 reactor-layout optimizer for the two NuclearCraft rulesets:
**pre-overhaul** and **NuclearCraft: Overhauled**. It provides a command-line
interface and an optional interactive terminal UI.

## Requirements

- **GCC and Clang** are the supported compiler toolchains; use either with `CC=gcc` or `CC=clang`. The project builds in C23 mode.
- GNU Make.
- The bundled INI parser in `deps/inih/` (no separate download is needed).

The neural network is built in. OpenCL is optional and is loaded at runtime.

## Build and run

```sh
make CC=gcc                 # or: make CC=clang
./fissionopt --help
./fissionopt --ini benchmarks/small.ini --timeout 60
```

Use `make clean` before switching compilers because both toolchains use the
same native object directory. `make check` runs the core tests plus CLI and INI-template
smoke tests. The build uses C23, automatic header dependencies, and strict
warnings treated as errors.

Generate a starting configuration with:

```sh
./fissionopt --ini-template > reactor.ini
./fissionopt --ini-template --algorithm overhaul > overhaul.ini
```

## Choose a ruleset

Pre-overhaul is the default. Select the ruleset for a new run with
`--algorithm pre-overhaul` or `--algorithm overhaul`; the command-line option
takes precedence over the INI `algorithm` setting.

| | Pre-overhaul | Overhaul |
|---|---|---|
| Objectives | `power`, `breeder`, `efficiency` | `output`, `fuel-use`, `efficiency`, `irradiation` |
| Thermal feasibility | Optional whole-reactor heat neutrality | No cells with positive net heat |
| Other constraints | Cooler accessibility and block limits | Optional shield constraint, fuel/source limits, heat-sink and flux rules |
| GPU evaluation | Optional OpenCL acceleration | CPU only |

The rulesets use different evaluators and scoring rules. Pre-overhaul evaluates
whole-reactor heat neutrality and accounts for excess cooling and invalid
blocks when breaking score ties. Overhaul evaluates per-cell positive heat,
shield constraints when controllable mode is enabled, and neutron-flux
contributions. The INI templates expose their separate settings.

## Common commands

```sh
# Start a new run
./fissionopt --ini reactor.ini --heuristic sa --seed 42 --timeout 3600

# Save checkpoints to a chosen path and stop at an RSS threshold
./fissionopt --ini reactor.ini --oom 1024 --state run.state

# Resume a checkpoint (its settings, heuristic and random state are restored)
./fissionopt --continue run.state --timeout 600

# Open the interactive UI
./fissionopt --ui
./fissionopt --ui --ini reactor.ini
```

`--timeout` and `--oom` are checked after each complete optimizer step. A stop
request from SIGINT or SIGTERM is also handled at a safe step boundary, where a
checkpoint is written. The RSS limit is a soft cap: one optimizer step can
briefly exceed it before the next check. On Linux, RSS is read from
`/proc/self/statm`.

During a CLI run whose pre-overhaul objective is `efficiency`, type `power`
and press Enter to switch the active run to power optimisation. The best
efficiency reached at that point becomes a hard minimum for subsequent best
designs. Type `help` during a run to show the runtime commands. This switch is
available only for pre-overhaul runs and can be made once per run.

Useful options:

| Option | Purpose |
|---|---|
| `--ini PATH` | Load settings from an INI file. |
| `--ini-template` | Print the pre-overhaul template; add `--algorithm overhaul` for the Overhaul template. |
| `--algorithm NAME` | Choose `pre-overhaul` or `overhaul` for a new run. |
| `--continue PATH` | Resume a checkpoint. Cannot be combined with `--ini`. |
| `--state PATH` | Set the checkpoint output path. Defaults to `fissionopt.state`, or the input checkpoint path when resuming. |
| `--heuristic NAME` | Choose `mlp`, `sa`, `mga`, or `tabu`. |
| `--seed N` | Set the unsigned 64-bit seed for a new run. |
| `--timeout N` | Stop after N seconds. |
| `--oom N` | Stop when RSS reaches N MiB. |
| `--fuel-type NAME` | Apply a preset for the selected ruleset. |
| `--preset NAME` | Apply a pre-overhaul cooling-rate preset (`default`, `e2e`, or `po3`). |
| `--gpu` | Attempt OpenCL acceleration where supported; otherwise use the CPU evaluator. |
| `--ui` | Start the terminal interface. Requires an interactive terminal. |

Run `./fissionopt --help` or `./fissionopt --help OPTION` for complete option
help and preset names. `--preset` is pre-overhaul-only. `--gpu` does not move
the neural network or search algorithms to the GPU, and Overhaul always uses
the CPU evaluator. The OpenCL backend requires a device with `cl_khr_fp64`.

## INI settings

Use `--ini-template` rather than building a configuration from scratch.

Pre-overhaul configuration uses:

- `[core]` for dimensions, fuel, objective, symmetry and thermal/accessibility constraints.
- `[limits]` for block limits (`-1` means unlimited; `0` prohibits a block).
- `[cooling]` for the 15 passive and 15 active cooler rates.
- `[neural_net]` to disable MLP network guidance and its replay pool.
- `[heuristics]` for initialization, MGA, simulated-annealing and Tabu settings.

Overhaul uses `[core]`, `[overhaul]` and `[overhaul_limits]`. Fuel entries are
indexed from zero (`fuel_0_...`); fuel and neutron-source limits are separate.
The supported Overhaul objectives are `output`, `fuel-use`, `efficiency` and
`irradiation`. `controllable = true` enables its shield-related constraint.

The pre-overhaul objective names are `power`, `breeder` and `efficiency`.
Boolean settings accept `true`/`false`, `yes`/`no`, `on`/`off` and `1`/`0`.

## Search strategies

- `sa`: simulated annealing with adaptive move weights and acceptance control.
- `mlp`: MLP-guided search; network guidance can be disabled in the INI file.
- `mga`: memetic genetic search with population diversity and local refinement.
- `tabu`: short-term-memory Tabu Search with diversification after stagnation.

All strategies share the selected ruleset's evaluator, objective, symmetry
handling, tile limits and feasibility constraints. Compare strategies using
evaluation counts as well as optimizer steps: an MLP step can include training
without evaluating another reactor.

The MLP replay pool can use substantial memory. Feature storage alone can
reach approximately 626 MiB for pre-overhaul or 1.68 GiB for Overhaul, before
other network and workspace allocations. Set `[neural_net] use_neural_net = false`
to disable network guidance and avoid those allocations.

## Terminal UI

The UI shows editable settings, run status, objective metrics, a best-layout
preview and (for MLP) training loss. Arrow keys navigate and change settings;
Enter edits a value directly. During a pre-overhaul efficiency run, select
**Switch to power (keep efficiency)** or press `w` to change the objective to
power while enforcing the best efficiency reached so far as a hard minimum.
The captured efficiency floor is shown beside the objective and is saved in
checkpoints. Main controls are:

| Key | Action |
|---|---|
| `r` | Start, pause or resume a run |
| `p` | Pause |
| `w` | Switch a pre-overhaul efficiency run to power, keeping its current best efficiency as a minimum |
| `s` | Stop and checkpoint |
| `c` | Continue a finished run |
| `j` | Export `reactor.json` (pre-overhaul only) |
| `q` | Quit |
| `?` | Show key help and the tile legend |

Settings are locked while a run is active, except for the live efficiency-to-power switch. UI preferences are saved separately
for each ruleset under `${XDG_CONFIG_HOME:-$HOME/.config}/fissionopt/` on Linux
or the user's roaming application-data directory on Windows.

The reactor interior is displayed one Y layer at a time: **X is rows, Y is
vertical layers, and Z is columns**. The outer casing is not part of the stored
interior layout.

## Checkpoints and benchmarks

Checkpoints store settings, optimizer state, random-generator state and any
heuristic-specific data. The binary format is versioned but ABI-dependent;
use a compatible build on the same architecture and ABI. Do not assume that a
checkpoint can be moved between Linux and Windows or between different
compiler/ABI combinations. This version writes checkpoint format 12.

`make benchmark` runs the four search strategies with CPU evaluation and then
with `--gpu`, using the small benchmark configuration. Each run has a 600-second
timeout and a 1024 MiB RSS cap. Logs and checkpoints are written to
`benchmark-results/`; set `BENCHMARK_SEED` to choose the seed.

`make benchmark OVERHAUL=1` (and the other `benchmark-*` targets) runs the same
strategies with `--algorithm overhaul` on the Overhaul configurations in
`benchmarks/overhaul/` (`small`, `medium`, `large`, `other`; same interior sizes as
the pre-overhaul files). Logs and checkpoints go to `benchmark-results/overhaul/`.
Overhaul always uses the CPU evaluator, so the `--gpu` targets run on the CPU.

## Windows cross-compilation

On Arch Linux, install MinGW-w64 and build with:

```sh
sudo pacman -S --needed mingw-w64-gcc
make windows
```

This produces `fissionopt.exe`. Set `WINDOWS_CC` to use another cross-compiler.
The Windows UI requires Windows 10 or newer with a VT-capable console. OpenCL
is not bundled; `--gpu` uses `OpenCL.dll` at runtime when available.

## Diagnostics

Set `FISSIONOPT_ACCESSIBILITY_PROFILE=1` to print cooler-accessibility
traversal counters at shutdown. Set `FISSIONOPT_GPU_PROFILE=1` with `--gpu`
to print OpenCL upload, kernel, download and queue-wait timings.
