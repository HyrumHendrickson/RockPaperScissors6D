//! Times the simulation step without opening a window.
//!
//! ```text
//! cargo run --release --example bench
//! ```

use std::time::Instant;

use rps6d::sim::{Neighborhood, Rule, World};

fn main() {
    let cases: [(&str, &[usize], Neighborhood, Rule); 5] = [
        (
            "3D 96^3, random rule, all 26 neighbors",
            &[96, 96, 96],
            Neighborhood::All,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "4D 32x32x32x16, random rule, all 80 neighbors",
            &[32, 32, 32, 16],
            Neighborhood::All,
            Rule::RandomNeighbor { win_chance: 0.5 },
        ),
        (
            "4D 24x24x24x12, threshold 40 of 80 neighbors",
            &[24, 24, 24, 12],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 40 },
        ),
        (
            "5D 16x16x16x12x8, threshold 4 of 10 face neighbors",
            &[16, 16, 16, 12, 8],
            Neighborhood::Faces,
            Rule::Threshold { min_neighbors: 4 },
        ),
        (
            "6D 16x16x16x8x6x6, threshold 40 of 728 neighbors",
            &[16, 16, 16, 8, 6, 6],
            Neighborhood::All,
            Rule::Threshold { min_neighbors: 40 },
        ),
    ];
    println!("{} hardware threads", std::thread::available_parallelism().map_or(1, |n| n.get()));
    for (name, sizes, neighborhood, rule) in cases {
        for threads in [1, std::thread::available_parallelism().map_or(1, |n| n.get())] {
            let mut world = World::new(sizes, neighborhood, 1).expect("valid world");
            world.set_threads(threads);
            world.step(rule); // warm up
            let steps = 5;
            let start = Instant::now();
            for _ in 0..steps {
                world.step(rule);
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0 / steps as f64;
            println!("{name:<56} {threads:>2} thread(s): {ms:>8.1} ms/step");
        }
    }
}
