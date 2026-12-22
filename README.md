# lobotomy

[![CI](https://github.com/sourcepirate/lobotomy/actions/workflows/ci.yml/badge.svg)](https://github.com/sourcepirate/lobotomy/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/sourcepirate/lobotomy?sort=semver)](https://github.com/sourcepirate/lobotomy/releases)
[![Rust 1.88+](https://img.shields.io/badge/rust-1.88%2B-orange)](https://github.com/sourcepirate/lobotomy)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

A Rust TUI (ratatui) for exploring and surgically editing the weights of
HuggingFace `safetensors` models — layer by layer, live, with undo/redo and
a copy-plus-diff save. Local-first: a repo id is fetched once into a cache,
everything after that happens on disk.

![lobotomy demo: navigating the tensor tree, flipping through the overview,
heatmap, and cells tabs, opening help, and quitting](docs/demo.gif)

## Build and run

Requires Rust 1.88+. Prebuilt binaries for Linux, macOS (Intel + Apple
Silicon), and Windows are attached to each
[release](https://github.com/sourcepirate/lobotomy/releases) (tags `v*`).

```bash
cargo build --release

# local file or directory
target/release/lobotomy ./my-model
target/release/lobotomy ./model.safetensors

# HF repo id (downloaded once into ~/.cache/lobotomy)
target/release/lobotomy Qwen/Qwen2.5-0.5B
target/release/lobotomy Qwen/Qwen2.5-0.5B --revision main
target/release/lobotomy Qwen/Qwen2.5-0.5B --offline     # cache only
```

Missing files are fetched in parallel over up to 8 connections, and files
larger than 64 MiB are split into 64 MiB byte-range chunks so even a
single-file model downloads concurrently. Transfers write into hidden `.part`
files, show an in-place progress bar on a terminal, retry transient network
errors, and resume from completed chunks (or an HTTP `Range` request for a
partially downloaded whole file) if a previous download was interrupted.
Large shards are never buffered in memory. Set `HF_TOKEN` for gated
repositories.

Visual check without a terminal:

```bash
cargo run --example preview -- ./my-model heatmap 120 34
```

`preview` accepts `overview`, `heatmap`, `cells`, `layers`, `graph`, or
`help` as the second argument.

## Screen

```text
 header   repo · arch · tensor count · dirty count
 layers   collapsible groups: relative names, shapes, dtype, block summary
 detail   [1] overview   [2] heatmap   [3] cells   [4] layers   [5] graph   [?] help
 status   mode · selection · undo/redo · last action (green/red)
 prompt   one-line command bar with cursor, history and tab completion
```

The app opens on the first tensor in a transformer layer when one exists.
**NORMAL** is for navigation; **COMMAND** is for typing. Confirmation states
protect zeroing and quitting with edits. `Esc` cancels the current prompt or
confirmation.

## Keys

| Key | Action |
| --- | --- |
| `j` / `k`, `↓` / `↑` | move through the tensor tree · `g` / `G` first / last |
| `Space`, `Enter` | expand/collapse a group · select a tensor |
| `h` / `l`, `←` / `→` | collapse / expand; in Cells, move between cells; in Graph, compact / full |
| `[` / `]` | previous / next tensor; in Graph, previous / next node |
| `1` `2` `3` `4` `5` `?` | overview · heatmap · cells · layers · graph · help |
| `+` / `-` | page the N-D heatmap slice; scroll the graph detail |
| `,` / `.` | page the cell grid |
| `o` | in Layers, sort by layer order or parameter count |
| `/` | filter tensors |
| `:` | open the general command prompt (`select`, `page`, `slice`, etc.) |
| `s` `n` `p` `c` | scale · noise · prune · clamp (prompt for params) |
| `e` | edit the focused cell: `set <flat-row>,<column> <value>` |
| `z` | zero the selected tensor (asks for confirmation; undo remains available) |
| `u` / `r` | undo / redo |
| `S` | save a copy + diff log |
| `q`, `Ctrl-C` | quit; with edits, choose save, discard, or keep working |

In the Cells tab, arrows (or `h/j/k/l`) move the highlighted value. Wide
tensors scroll horizontally to keep the selected column visible. For tensors
with more than two dimensions, rows are flattened across the leading
dimensions; the selected coordinate is shown below the table. Prompt `↑`/`↓`
recalls previously submitted commands.

Edits report before→after mean and sparsity in the status line. The heatmap is
a truecolor half-block gradient (`▀`, two samples per cell) with a min/max
legend; 1-D tensors render as a single strip rather than a tiled block.

## Architecture views

safetensors stores tensors and shapes, not a computation graph. lobotomy
infers the forward pass from `config.json` plus tensor naming (llama/qwen/
mistral/gpt2, Falcon-H1 style hybrid attention + Mamba, and Mixtral style MoE).
Only headers are read, so opening the graph is instant even for large shards.

`4 layers` is a full-width table of every block and top-level stage: type,
hidden width, attention heads (query/key-value), head dimension, FFN width,
parameter count, tensor count and dirty count. `o` sorts by layer order or
parameter count; `Enter` jumps to that block's first tensor.

`5 graph` shows the pipeline `embed → B0 → … → Bn → norm → head` with
dimensions, then expands the focused node into its dataflow. Residual adds are
marked `↺ residual`, parallel attention/Mamba branches are drawn with `├─▶`
and `└─▶`, and tied embeddings are shown as an implicit `lm_head` node.

```text
╭ graph · falcon_h1 · 24 blocks · 91.13M params ───────────────────────────╮
│╭────────────╮   ╭────────────╮   ╭───╮   ╭────────────╮   ╭────────────╮ │
││embed       │─▶ │B0 hybrid   │─▶ │…  │─▶ │B23 hybrid  │─▶ │final norm  │ │
││32768×512   │   │512h · 3.10M│   │   │   │512h · 3.10M│   │512         │ │
│╰────────────╯   ╰────────────╯   ╰───╯   ╰────────────╯   ╰────────────╯ │
│── block 0 · hybrid ─────────────────────────────────────────────────────  │
│x ─▶ input_layernorm 512                                                  │
│  ├─▶ self_attn q 512→512 · k 512→128 · v 512→128 · o 512→512             │
│  └─▶ mamba in 512→1688 · conv 896×4 · out 768→512 · d_state 64  ↺ residual│
│  ─▶ pre_ff_layernorm 512                                                 │
│  ─▶ feed_forward 512→768→512 · gate×up  ↺ residual                       │
╰──────────────────────────────────────────────────────────────────────────╯
```

`j`/`k` (or `[`/`]`) moves the graph focus, `h`/`l` switches between compact
and full boxes, `+`/`-` scrolls the focused dataflow, and `Enter` opens that
node's tensor. Unrecognized tensors are kept in an `other` bucket instead of
being dropped; config/shape mismatches appear as warnings under the graph.

## Commands

```text
scale <factor> · noise <sigma> · zero · prune <threshold> · clamp <lo> <hi>
set <flat-row>,<column> <value> · select <full-name|unique-fragment|N> · filter <text>
slice <n|+|-> · page <n|+|-> · undo · redo · save [dir]
```

`Tab` completes command names and tensor names after `filter` or `select`.
Paths containing spaces can be quoted: `save "/path/to/my output"`.
Tensor numbers, slice numbers, and cell pages are one-based; cell row/column
coordinates in `set` remain zero-based.

## Saving

Saving never overwrites the source. It writes a new directory containing:

- a new `model.safetensors` (untouched tensors are copied as raw bytes from
  their mmap, only edited tensors are re-encoded)
- copied `config.json`, `tokenizer*`, `special_tokens_map.json`,
  `generation_config.json`
- `lobotomy-diff.jsonl`, one line per edit operation, for replay/audit

The result is re-opened and verified (key set and shapes) before the save is
reported as successful.

Saving runs in the background and reports byte-level copy progress while the TUI
remains responsive. Editing and quitting are paused until verification finishes.
The app refuses to overwrite an existing model file or edit log; choose a new
output directory instead.

## Tests

```bash
cargo test          # model, dtypes, stats, edits, architecture inference, safe save, and TUI interactions
cargo fmt --check
cargo clippy --all-targets -- -D warnings
```

The TUI tests drive the app headlessly through `ratatui::backend::TestBackend`
and synthetic key events, asserting on rendered buffer contents.
