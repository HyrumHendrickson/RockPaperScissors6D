# Changelog

## Unreleased

- Larger worlds: axis size up to 512, up to 64 million padded cells.
- Option to turn wrap-around off, giving the world hard walls.
- Step results are written in place, without per-chunk copies, and index tables use half the memory.
- The view builder gathers only the cut region, runs on all cores, and no longer builds the view twice per update.
- Threshold rule on the all-adjacent neighborhood uses a separable box sum in cache-sized slabs: up to about 10 times faster in 6D and 5 times in 4D and 5D on large worlds.
- The view draws at most 1,000,000 cubes and reports when it truncates.

## 0.1.0

- Initial release: native 3D to 6D cyclic rock-paper-scissors simulator with per-axis sizes, cube slice selection, cut plane, random-neighbor and threshold rules, and multithreaded stepping.
