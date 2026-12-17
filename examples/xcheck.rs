//! Cross-check driver: reads raw little-endian arrays from a directory, runs one operation and
//! writes raw arrays back.  Used by the test scripts that compare against the Python library.
//!
//!   xcheck assign <dir>    points.f64 mask.u8 meta.txt [init.i32]  ->  cell.i32 points_out.f64 trace.f64 out.txt
//!   xcheck exact <dir>     points.f64 mask.u8 meta.txt cell0.i32  ->  cell.i32 out.txt
//!   xcheck rng <seed> <m> <out>
//!   xcheck lap <dir>       cost.f64 meta.txt                      ->  ans.i32 out.txt
//!   xcheck grid <dir>      meta.txt                               ->  mask.u8 meta_out.txt
//!   xcheck poisson <dir>   b.f64 meta.txt                         ->  phi.f64
//!   xcheck gpu <dir>       points.f64|f32 mask.u8 stages.i32 offsets.i32 meta.txt [init.i32]  ->  cell.i32 trace.i32 out.txt
//!   xcheck gpulap <dir>    p.f32 [q.f32] meta.txt                 ->  ans.i32 out.txt
#![allow(clippy::field_reassign_with_default)]

use shufflesnap::exact::{ExactOptions, solve_certified};
use shufflesnap::{Grid, Init, Normalize, Options, Partial, Preset, Solver, assign};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

fn read_f64(p: &Path) -> Vec<f64> {
    fs::read(p).unwrap().chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn read_i32(p: &Path) -> Vec<i32> {
    fs::read(p).unwrap().chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn write_f64(p: &Path, v: &[f64]) {
    fs::write(p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
}
fn write_i32(p: &Path, v: &[i32]) {
    fs::write(p, v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
}
fn meta(dir: &Path) -> HashMap<String, String> {
    fs::read_to_string(dir.join("meta.txt"))
        .unwrap()
        .lines()
        .filter_map(|l| l.split_once(' ').map(|(k, v)| (k.to_string(), v.trim().to_string())))
        .collect()
}
fn get<T: std::str::FromStr>(m: &HashMap<String, String>, k: &str, d: T) -> T {
    m.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
}
fn grid_of(dir: &Path, m: &HashMap<String, String>) -> Grid {
    let mask: Vec<bool> = fs::read(dir.join("mask.u8")).unwrap().iter().map(|&b| b != 0).collect();
    Grid::new(mask, get(m, "width", 0), get(m, "height", 0), (get(m, "pitch_x", 1.0), get(m, "pitch_y", 1.0))).unwrap()
}
fn solver_of(id: i32) -> Solver {
    Solver::from_id(id).unwrap()
}

fn read_f32(p: &Path) -> Vec<f32> {
    fs::read(p).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn gpu(dir: &Path) {
    use shufflesnap::gpu::{Gpu, GpuProblem, Points};
    let m = meta(dir);
    let (width, height): (usize, usize) = (get(&m, "width", 0), get(&m, "height", 0));
    let mask: Vec<bool> = fs::read(dir.join("mask.u8")).unwrap().iter().map(|&b| b != 0).collect();
    let mut rank = vec![-1i32; mask.len()];
    let mut cells = 0;
    let (mut c0, mut r0, mut c1, mut r1) = (usize::MAX, usize::MAX, 0, 0);
    for (p, &b) in mask.iter().enumerate() {
        if b {
            rank[p] = cells;
            cells += 1;
            let (x, y) = (p % width, p / width);
            (c0, r0, c1, r1) = (c0.min(x), r0.min(y), c1.max(x), r1.max(y));
        }
    }
    let (f64s, f32s);
    let points = if dir.join("points.f32").exists() {
        f32s = read_f32(&dir.join("points.f32"));
        Points::F32(&f32s)
    } else {
        f64s = read_f64(&dir.join("points.f64"));
        Points::F64(&f64s)
    };
    let stages: Vec<[i32; 4]> = read_i32(&dir.join("stages.i32")).chunks(4).map(|c| c.try_into().unwrap()).collect();
    let offsets: Vec<[i32; 2]> = read_i32(&dir.join("offsets.i32")).chunks(2).map(|c| c.try_into().unwrap()).collect();
    let init = dir.join("init.i32").exists().then(|| read_i32(&dir.join("init.i32")));
    let mut g = Gpu::new().unwrap();
    let pb = GpuProblem {
        points,
        width,
        height,
        rank: (cells as usize != mask.len()).then_some(&rank[..]),
        cells: cells as usize,
        pitch: (get(&m, "pitch_x", 1.0), get(&m, "pitch_y", 1.0)),
        cell_box: [c0 as f64, r0 as f64, c1 as f64, r1 as f64],
        normalize: get(&m, "normalize", 1),
        init: init.as_deref(),
        seed: get(&m, "seed", 0u64),
        window: get(&m, "window", 8),
        stages: &stages,
        offsets: &offsets,
        skip_clean: get(&m, "skip_clean", 1) != 0,
        start_kind: get(&m, "start_kind", 2),
        count_steps: get(&m, "count_steps", 0) != 0,
        phase_times: get(&m, "phase_times", 0) != 0,
    };
    let reps: usize = get(&m, "reps", 1);
    let mut r = g.solve(&pb);
    for _ in 1..reps {
        r = g.solve(&pb);
    }
    match r {
        Ok(r) => {
            write_i32(&dir.join("cell.i32"), &r.cell);
            write_i32(&dir.join("trace.i32"), &r.trace.concat());
            write_f64(&dir.join("times.f64"), &r.phase_times);
            fs::write(
                dir.join("out.txt"),
                format!(
                    "ok 1\ncost {:e}\nphases {}\nsolved {}\nmoved {}\nfinished {}\nsetup_s {:e}\nsolve_s {:e}\ntotal_s {:e}\nsubgroups {}\nax {:e}\nbx {:e}\nay {:e}\nby {:e}\nsteps {}\n",
                    r.cost, r.phases, r.solved, r.moved, r.finished as i32, r.setup_s, r.solve_s, r.total_s,
                    g.info().subgroups as i32, r.map[0], r.map[1], r.map[2], r.map[3], r.steps.iter().sum::<i64>()
                ),
            )
            .unwrap();
        }
        Err(e) => fs::write(dir.join("out.txt"), format!("ok 0\nerror {:?}\n", e.to_string().replace(' ', "_"))).unwrap(),
    }
}

fn gpulap(dir: &Path) {
    use shufflesnap::gpu::Gpu;
    let m = meta(dir);
    let p = read_f32(&dir.join("p.f32"));
    let q = dir.join("q.f32").exists().then(|| read_f32(&dir.join("q.f32")));
    let mut g = Gpu::new().unwrap();
    let r = g.solve_lap(&p, q.as_deref(), get(&m, "batch", 1), get(&m, "n", 1), get(&m, "window", 0), get(&m, "ordered", 0) != 0);
    match r {
        Ok((ans, s)) => {
            write_i32(&dir.join("ans.i32"), &ans);
            fs::write(dir.join("out.txt"), format!("ok 1\ngpu_s {s:e}\nsubgroups {}\n", g.info().subgroups as i32)).unwrap();
        }
        Err(e) => fs::write(dir.join("out.txt"), format!("ok 0\nerror {:?}\n", e.to_string().replace(' ', "_"))).unwrap(),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "gpu" => gpu(Path::new(&a[2])),
        "gpulap" => gpulap(Path::new(&a[2])),
        "assign" => {
            let dir = Path::new(&a[2]);
            let m = meta(dir);
            let grid = grid_of(dir, &m);
            let pts = read_f64(&dir.join("points.f64"));
            let mut o = Options::default();
            o.preset = match m.get("preset").map(|s| s.as_str()) {
                Some("fast") => Preset::Fast,
                Some("quality") => Preset::Quality,
                _ => Preset::Balanced,
            };
            o.normalize = match m.get("normalize").map(|s| s.as_str()) {
                Some("none") => Normalize::None,
                Some("fit") => Normalize::Fit,
                _ => Normalize::Bbox,
            };
            o.init = match m.get("init").map(|s| s.as_str()) {
                Some("bisect") => Init::Bisect,
                Some("rowsort") => Init::Rowsort,
                Some("explicit") => Init::Explicit(read_i32(&dir.join("init.i32"))),
                _ => Init::Random,
            };
            o.seed = get(&m, "seed", 0u64);
            o.threads = get(&m, "threads", 0usize);
            o.solver = solver_of(get(&m, "solver", 4));
            o.exact = get(&m, "exact", 0) != 0;
            o.skip_clean = get(&m, "skip_clean", 1) != 0;
            o.device = match m.get("device").map(|s| s.as_str()) {
                Some("auto") => shufflesnap::Device::Auto,
                Some("gpu") => shufflesnap::Device::Gpu,
                _ => shufflesnap::Device::Cpu,
            };
            if let Some(w) = m.get("window") {
                o.window = w.parse().ok();
            }
            if let Some(r) = m.get("ratio") {
                o.ratio = r.parse().ok();
            }
            let t = std::time::Instant::now();
            let r = assign(&pts, Some(&grid), &o).unwrap();
            let el = t.elapsed().as_secs_f64();
            write_i32(&dir.join("cell.i32"), &r.cell);
            write_f64(&dir.join("points_out.f64"), &r.points);
            write_f64(&dir.join("trace.f64"), &r.trace.iter().flatten().cloned().collect::<Vec<_>>());
            fs::write(
                dir.join("out.txt"),
                format!(
                    "cost {:e}\nlower_bound {:e}\ngap {:e}\ncertified {}\nfinished {}\ntime {}\nsolve_s {}\nexact_s {}\n",
                    r.cost,
                    r.lower_bound.unwrap_or(f64::NAN),
                    r.gap.unwrap_or(f64::NAN),
                    r.certified.map_or(-1, |b| b as i32),
                    r.finished as i32,
                    el,
                    r.timings.solve_s,
                    r.timings.exact_s
                ),
            )
            .unwrap();
        }
        "exact" => {
            let dir = Path::new(&a[2]);
            let m = meta(dir);
            let grid = grid_of(dir, &m);
            let pts = read_f64(&dir.join("points.f64"));
            let cell0 = read_i32(&dir.join("cell0.i32"));
            let o = ExactOptions { threads: get(&m, "threads", 0usize), verbose: get(&m, "verbose", 0) != 0, ..Default::default() };
            let t = std::time::Instant::now();
            let r = solve_certified(&pts, &grid, &cell0, &o).unwrap();
            write_i32(&dir.join("cell.i32"), &r.cell);
            fs::write(
                dir.join("out.txt"),
                format!(
                    "cost {:e}\nlower_bound {:e}\ngap {:e}\ncertified {}\ntolerance {:e}\nrounds {}\ntime {}\n",
                    r.cost, r.lower_bound, r.gap, r.certified as i32, r.tolerance, r.rounds.len(), t.elapsed().as_secs_f64()
                ),
            )
            .unwrap();
        }
        "auction" => {
            // the first auction phase of the exact solver from given potentials v0.f64
            let dir = Path::new(&a[2]);
            let m = meta(dir);
            let grid = grid_of(dir, &m);
            let pts = read_f64(&dir.join("points.f64"));
            let cell0 = read_i32(&dir.join("cell0.i32"));
            let v0 = read_f64(&dir.join("v0.f64"));
            let eps_final: f64 = get(&m, "eps_final", 1e-6);
            let pb = shufflesnap::kernels::Problem::new(&pts, grid.index(), grid.width(), grid.height(), grid.centers()).unwrap();
            let t = std::time::Instant::now();
            let mut au = shufflesnap::kernels::SparseAuction::new(&pb, &cell0, &v0, grid.pitch(), 12, 2, 0).unwrap();
            let t_new = t.elapsed().as_secs_f64();
            let eps0 = (au.max_slack() / 5.0).max(eps_final);
            let t = std::time::Instant::now();
            au.run(eps0, eps_final, 5.0, -1.0).unwrap();
            let el = t.elapsed().as_secs_f64();
            let cell = au.cells();
            let cost = shufflesnap::kernels::assignment_cost(&pts, grid.centers(), &cell, 0);
            println!("rust: new {t_new:.2}s run {el:.2}s bids {} cost {cost:.6}", au.bids);
        }
        "rng" => {
            let seed: u64 = a[2].parse().unwrap();
            let m: usize = a[3].parse().unwrap();
            write_i32(Path::new(&a[4]), &shufflesnap::rng::Pcg64::new(seed).permutation(m));
        }
        "lap" => {
            let dir = Path::new(&a[2]);
            let m = meta(dir);
            let (k, mm) = (get(&m, "k", 0usize), get(&m, "m", 0usize));
            let cost = read_f64(&dir.join("cost.f64"));
            let (ans, tot) = shufflesnap::kernels::solve_lap(&cost, k, mm, solver_of(get(&m, "solver", 0))).unwrap();
            write_i32(&dir.join("ans.i32"), &ans);
            fs::write(dir.join("out.txt"), format!("total {:e}\n", tot)).unwrap();
        }
        "grid" => {
            let dir = Path::new(&a[2]);
            let m = meta(dir);
            let n: usize = get(&m, "n", 1);
            let pitch = (get(&m, "pitch_x", 1.0), get(&m, "pitch_y", 1.0));
            let g = match m.get("kind").map(|s| s.as_str()).unwrap_or("for_count") {
                "disk" => Grid::disk(n, pitch),
                _ => Grid::for_count(
                    n,
                    get(&m, "aspect", 1.0),
                    match m.get("partial").map(|s| s.as_str()) {
                        Some("start") => Partial::Start,
                        Some("free") => Partial::Free,
                        _ => Partial::Center,
                    },
                    pitch,
                ),
            }
            .unwrap();
            fs::write(dir.join("mask.u8"), g.mask().iter().map(|&b| b as u8).collect::<Vec<_>>()).unwrap();
            fs::write(dir.join("meta_out.txt"), format!("width {}\nheight {}\n", g.width(), g.height())).unwrap();
        }
        "poisson" => {
            let dir = Path::new(&a[2]);
            let m = meta(dir);
            let (h, w) = (get(&m, "h", 1usize), get(&m, "w", 1usize));
            let mut b = read_f64(&dir.join("b.f64"));
            shufflesnap::kernels::neumann_poisson(&mut b, h, w, 0).unwrap();
            write_f64(&dir.join("phi.f64"), &b);
        }
        _ => panic!("unknown command"),
    }
}
