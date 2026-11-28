# FissionOpt (pre-overhaul CLI)

FissionOpt searches for reactor layouts for the **pre-overhaul NuclearCraft** ruleset. This is a C23 command-line rewrite of the original `Fission` implementation; the separate NuclearCraft: Overhauled optimizer and the web frontend are not included.

## Dependencies

- A C23 compiler and Make
- [inih](https://github.com/benhoyt/inih), the INI parser

Fetch inih into `deps/inih` (the default used by the Makefile) and build:

```sh
git clone https://github.com/benhoyt/inih deps/inih
make
```

Or run `make deps` to clone it automatically. Override `INI_DIR` when it is located elsewhere. The neural network is built into FissionOpt (a 3-layer MLP trained with analytic backpropagation and Adam), so no other libraries are required.

## Usage

```sh
./fissionopt --ini reactor.ini --timeout 3600
./fissionopt --ini reactor.ini --oom 1024 --state run.state
./fissionopt --continue run.state --timeout 600
./fissionopt --ini-template > reactor.ini
./fissionopt --help
./fissionopt --help --timeout
```

The optimizer runs until interrupted or until a configured stop condition is reached. Progress, diagnostics, and a readable layer-by-layer preview of the best reactor (including its two-character block-code legend) go to stderr. At a stop boundary, FissionOpt writes a checkpoint and emits the best design as JSON on stdout, so stdout remains suitable for piping to JSON tools. The preview prints one `x` slice at a time, with `y` as rows and `z` as columns; the outer casing is not included because the optimizer stores the interior layout. SIGINT and SIGTERM only set a signal flag; the checkpoint is written by the main loop after the current optimizer step has completed.

The checkpoint contains the configuration, current and best samples, optimizer counters and penalties, the PRNG state and shuffled coordinate permutation, and (when enabled) the neural network's coefficients, Adam accumulators, trajectory ring, replay features, and target values. The binary format is versioned but is intended to be resumed by a compatible build of FissionOpt on the same architecture and ABI.

The pre-overhaul replay pool holds up to one million feature vectors. At the maximum 70 features per vector, its feature storage alone can reach about 534 MiB, before target values and network/workspace allocations. Disabling `use_neural_net` avoids this pool and the network. `--oom` checks resident memory after each optimizer step; it is a soft cap, not an allocator-level limit.

`--timeout N` and `--oom N` are checked after each complete optimizer step. OOM is based on the process resident set size (RSS), read from `/proc/self/statm` on Linux. It is a graceful soft cap: one indivisible optimizer step can temporarily take the process beyond the configured threshold before the next check.

## INI format

Run `--ini-template` for a fully commented example. The file has three sections:

- `[core]`: interior dimensions, fuel base power/heat, objective, accessibility and heat-neutral constraints, symmetry, and whether to enable the neural-network-guided reinforcement-learning stage.
- `[limits]`: maximum block counts. `-1` means unlimited; `0` prohibits that block. The 15 normal coolers, 15 active variants, fuel cells, and moderators have separate limits.
- `[cooling]`: cooling rates in H/t for the 15 normal and 15 active cooler variants.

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

Only one of `--ini` and `--continue` may be specified. A checkpoint is written when timeout, OOM, SIGINT, SIGTERM, or an optimizer error stops the run.
