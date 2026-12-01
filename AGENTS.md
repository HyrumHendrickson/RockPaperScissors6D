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

- `src/sim.rs`: `World` stores cells with a one-cell mirrored border per axis (`sync_borders`), so neighbors are index offsets. `step` is chunked (16,384 cells) with a per-chunk xorshift32 generator, so output depends only on the seed, never on thread count. Threshold rule has a vectorized row path.
- Threshold rule with the all-adjacent neighborhood runs through `World::step_box` (separable box sums over slabs); the `box_sum_path_matches_the_neighbor_by_neighbor_count` test checks it against a per-neighbor reference, including wrap off.
- `src/view.rs`: `ViewBuilder` turns a `World` and `ViewSpec` into cube instances (with exposed-face culling) and a 2D slice image.
- `src/layout.rs`: `Layout` owns dimension count, sizes and axis roles; enforces `MAX_PADDED_CELLS`.
- `src/app.rs`: `App` state, ticking (time-boxed to roughly 16 ms per frame) and the egui panel. No GL code here.
- `src/scene.rs`: GL resources, camera, lights, drawing. No simulation logic here.
- `src/lib.rs` has `#![forbid(unsafe_code)]`; keep it that way.

## Conventions

- Keep simulation and view code free of GL and UI types so it stays unit-testable.
- Any change to stepping must preserve determinism across thread counts; the `result_does_not_depend_on_thread_count` test guards this.
- Threshold-rule changes must still match the naive reference test in `sim.rs`.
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
