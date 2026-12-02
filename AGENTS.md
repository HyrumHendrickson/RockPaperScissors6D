# AGENTS.md

Guidance for AI coding agents and automated tooling working in this repository.

## Overview

`rps6d` is a native Rust desktop application: a cyclic rock-paper-scissors cellular automaton in 3 to 6 dimensions, rendered with `three-d` (OpenGL) and `egui`. There is no WebAssembly, JavaScript or web target. Do not add one.

## Commands

```sh
cargo run --release                                   # run the app
cargo test --locked                                   # unit tests
cargo fmt --all --check                               # formatting (rustfmt.toml: max_width 120)
cargo clippy --all-targets --locked -- -D warnings    # lints, warnings are errors
cargo run --release --example bench                   # step benchmark
```

All four of fmt, clippy, test and a release build must pass before a change is complete. Minimum supported Rust version is 1.92, set by the egui dependency family.

## Architecture

- `src/sim.rs`: `World` owns the padded cell storage (a one-cell border per axis, refreshed by `sync_borders` only for the neighbor-by-neighbor path), the public API and the rayon pool selection. `src/sim/kernel.rs` holds the inner loops.
- Every rule is reduced to the count `k` of predator neighbors. Threshold: convert when `k >= limit`. Random neighbor: convert when `u < k / N * win`, which has the same distribution as picking a random neighbor, because cells are independent. Do not reintroduce per-cell random neighbor gathers.
- `kernel::box_step` handles the all-adjacent neighborhood with separable box sums on compact (unpadded) one-byte arrays: stage 1 fuses axes 0 to d-3 per cache-sized block, stage 2 sums axis d-2, stage 3 sums the last axis and applies the rule. With wrap-around only two species channels are summed because the three counts add up to `3^d`; with walls three channels are summed. It never reads borders.
- `kernel/many.rs` (`box_step_many`, `rows_step_many`) is the same for 4 to 11 species; 3 species keeps the original path untouched. Species `s` is eaten by `s+1..=s+k` (mod n), where `k` is the world's `reach` (`1..=sim::max_reach(n)`, `sim::eats(n, reach, a, b)`; `Op::Reach`, format version 5, older files use the largest reach); letters for n > 3 are reversed (letter position `n-1-s`) so A eats B and C for n = 5. Counts are per relative predator `j` (the species `j` ahead), so the rule code never needs absolute species. Cells pack to 2 bits for 3 species and 4 bits above; `WALL` is 255; `max_padded_cells(n)` shrinks the cap. Keep `many_species_threshold_matches_naive_reference` and the random-rule probability test passing.
- `kernel::rows_step` handles `Faces` and `FacesAndEdges` neighbor by neighbor over padded rows.
- Work is split into fixed-size tasks (`TASK_CELLS`), each seeded with `task_seed(base, task)`, so output depends only on the seed, never on the thread count. Hot loops are written as branch-free iterator zips over slices so they vectorize; avoid `if` chains and short per-row slices in them, which measured several times slower.
- `src/view.rs`: `ViewBuilder` turns a `World` and `ViewSpec` into cube instances (with exposed-face culling) and a 2D slice image.
- `src/frames.rs`: packed frames (2 bits per cell), `Recording` (XOR delta per frame plus a keyframe every `KEY_EVERY`, LZ4; the in-memory form of a run being played), `Cursor` for random access, `History` for stepping back, and the older full-frame `.rps6d` reader and writer. The reader bounds every length by the file size; keep it that way.
- `src/replay.rs`: the saved-run format (`RPS6DRPL`). A run is `Setup` (seed, settings, optional start frame) plus a list of `Op`s (step runs, frame markers, edits, setting changes) plus per-frame counts and regions. `ReplayLog` records it live, `Replayer` rebuilds frames incrementally and verifies every frame's counts. Anything that changes the world while a run is recorded must either be an `Op` or be derived from them; otherwise replays diverge. Stepping must stay deterministic: a change to the rules breaks old files, which are then refused with `FrameError::Diverged`, so bump `VERSION` for such changes. `World::block` (random square side) is a run setting: it lives in `Params`, changes are logged as `Op::Block`, and `App::edit` syncs params before logging an edit so `Op::Randomize` replays with the same size (format version 3). `World::team` works the same way (`Op::Team`, format version 4): with it off, `decide_many` uses only the strongest predator's count; version 1 to 3 files decode with it on. Version 2 added `Setup.species`; version 1 files decode as 3 species.
- `src/clusters.rs`: flood-fill measurement of the largest region per species, run only while its graph is on. Tests compare it with a slow reference.
- `src/app/session.rs`: more `impl App`: recording (into a `ReplayLog`; world edits go through `App::edit` with an `Op`), saved-run loading (`advance_loading`, called from `tick`), playback, edit mode, stepping back, cell editing, native file dialogs (`run_file_requests` must be called from the main loop, outside egui). Playback worlds are loaded with `World::unpack`.
- The seed shown in the seed box is `App::seed`; Randomize uses the box when it was edited, else a new seed.
- `src/layout.rs`: `Layout` owns dimension count, sizes and axis roles; enforces `MAX_PADDED_CELLS`.
- `src/app.rs`: `App` state, ticking (time-boxed to roughly 16 ms per frame) and the egui panel. No GL code here.
- `src/scene.rs`: GL resources, camera, lights, drawing. No simulation logic here.
- `src/lib.rs` has `#![forbid(unsafe_code)]`; keep it that way.

## Conventions

- Keep simulation and view code free of GL and UI types so it stays unit-testable.
- Any change to stepping must preserve determinism across thread counts; the `result_does_not_depend_on_thread_count` test guards this.
- Rule changes must still match the reference tests in `sim.rs`, including the statistical test of the random rule and the lane generator correlation test in `kernel.rs`.
- Add or update tests next to the code they cover. Avoid new dependencies; justify any that are added.
- Commit `Cargo.lock`; CI builds with `--locked`.

## Verifying rendering without a display

On a headless Linux machine, run under Xvfb with software OpenGL:

```sh
Xvfb :99 -screen 0 1400x900x24 &
DISPLAY=:99 LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe \
  MESA_GL_VERSION_OVERRIDE=4.5 MESA_GLSL_VERSION_OVERRIDE=450 \
  cargo run --release &
sleep 10 && DISPLAY=:99 import -window root shot.png
```
