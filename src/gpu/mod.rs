//! The GPU engine: ShuffleSnap and batches of small exact assignment problems on any GPU that wgpu
//! drives (Vulkan, Metal, DirectX 12).
//!
//! A port of the CUDA and Metal engines of the original package (`shufflesnap-gpu`).  The kernels
//! are those of the CUDA engine; the host side follows the Metal engine, since WGSL has no
//! acquire/release memory operations for the CUDA engine's single-launch mode: one dispatch per
//! tiling, the points converted to fixed point on the host, and the cost summed there.  Both CUDA
//! modes give the same result, so this engine solves the same windows as the CUDA one.
//!
//! Where a GPU runs subgroups of 32 (or more) invocations, a workgroup of 32 is one subgroup and the
//! reductions are single subgroup operations; elsewhere they go through workgroup memory.

mod wgsl;

use crate::kernels::parallel::{resolve_threads, run_team};
use crate::{Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use wgpu::BufferUsages as U;

const EMPTY: i32 = -1;
const MASKED: i32 = -2;
const MAX_PHASES: usize = 65536;
const CHUNK_CELLS: i64 = 1 << 25; // cells per submission: the display waits for long ones
const POISSON: i32 = 0;
const QUANTILE: i32 = 1;
const STITCH: i32 = 2;
const PHASE_STRIDE: u64 = 256; // uniform offsets must be multiples of 256
const CTR_WORDS: usize = 8; // count, moved, solved, improved, steps, unused
const MAX_DIM: u32 = 65535; // workgroups per dimension of a dispatch

// buffers kept between calls
const B_XY: usize = 0;
const B_ID: usize = 1;
const B_V: usize = 2;
const B_STAMP: usize = 3;
const B_LIST: usize = 4;
const B_CTR: usize = 5;
const B_ARGS: usize = 6;
const B_RANK: usize = 7;
const B_PTS: usize = 8;
const B_UNI: usize = 9;
const B_SETUP: usize = 10;
const B_LAP_P: usize = 11;
const B_LAP_Q: usize = 12;
const B_LAP_OUT: usize = 13;
const B_BATCH: usize = 14;
const B_STAGE: usize = 15;
const B_TAB: usize = 16;
const B_POS: usize = 17;
const B_N: usize = 18;

/// Points as the caller has them: `(n, 2)` row-major.
#[derive(Clone, Copy, Debug)]
pub enum Points<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
}

impl Points<'_> {
    pub fn len(&self) -> usize {
        match self {
            Points::F64(p) => p.len(),
            Points::F32(p) => p.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline]
    fn at(&self, i: usize) -> f64 {
        match self {
            Points::F64(p) => p[i],
            Points::F32(p) => p[i] as f64,
        }
    }
}

/// A ShuffleSnap problem for [`Gpu::solve`].
#[derive(Clone, Copy, Debug)]
pub struct GpuProblem<'a> {
    pub points: Points<'a>,
    /// Lattice.
    pub width: usize,
    pub height: usize,
    /// Rank of every lattice position among the usable cells in row-major order, -1 where masked;
    /// `None` if all positions are usable.
    pub rank: Option<&'a [i32]>,
    /// Usable cells.
    pub cells: usize,
    pub pitch: (f64, f64),
    /// Lattice coordinates x0, y0, x1, y1 of the usable cells' bounding box.
    pub cell_box: [f64; 4],
    /// 0 none, 1 bbox, 2 fit (as the CPU package's `normalize_points`).
    pub normalize: i32,
    /// Starting cell of every point, or `None` for a seeded random start drawn on the GPU.
    pub init: Option<&'a [i32]>,
    pub seed: u64,
    /// 5, 8, 12 or 16.
    pub window: usize,
    /// (sx, sy, max rounds (< 0: unlimited), stop when nothing moves).  Bits 1 and up of the last
    /// column, if set, pick the tilings of a stage of fixed length.
    pub stages: &'a [[i32; 4]],
    pub offsets: &'a [[i32; 2]],
    /// Solve again only windows that changed (needs the default offsets).
    pub skip_clean: bool,
    /// Starting duals: 0 Poisson, 1 quantile, 2 the previous phase's duals (the default).
    pub start_kind: i32,
    /// Count the steps of the shortest-path searches.
    pub count_steps: bool,
    /// Time every phase (runs them one at a time, so it is slower).
    pub phase_times: bool,
}

/// Outcome of [`Gpu::solve`].
#[derive(Clone, Debug, Default)]
pub struct GpuResult {
    /// Cell of every point.
    pub cell: Vec<i32>,
    /// Total squared displacement in grid units.
    pub cost: f64,
    /// normalized = (ax x + bx, ay y + by): `[ax, bx, ay, by]`.
    pub map: [f64; 4],
    pub setup_s: f64,
    pub solve_s: f64,
    pub total_s: f64,
    pub solved: i64,
    pub moved: i64,
    pub phases: usize,
    pub finished: bool,
    /// Per phase: stage, round, offset, sx, sy, windows solved, improved, points moved.
    pub trace: Vec<[i32; 8]>,
    /// Per phase, if asked for.
    pub phase_times: Vec<f64>,
    /// Per phase, if asked for.
    pub steps: Vec<i64>,
}

/// The GPU in use.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    /// "vulkan", "metal", "dx12", ...
    pub backend: String,
    pub driver: String,
    pub vendor: u32,
    pub device: u32,
    /// Whether the reductions are subgroup operations.
    pub subgroups: bool,
    /// Largest buffer, in bytes.
    pub max_buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PhaseU {
    x: [i32; 8],
    y: [i32; 8],
    lw: i32,
    lh: i32,
    index: i32,
    start: i32,
    keep: i32,
    listed: i32,
    track: i32,
    since: i32,
    c2x: i32,
    c2y: i32,
    total: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SetupU {
    n: u32,
    hbits: u32,
    mask: u32,
    points: u32,
    cells: u32,
    masked: u32,
    pad: [u32; 2],
    key: [u32; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BatchU {
    batch: u32,
    n: u32,
    one_q: u32,
    start: i32,
}

fn bytes<T: Copy>(s: &[T]) -> &[u8] {
    // SAFETY: plain data without padding is read as bytes.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// One tiling along one axis: residue subgrids of stride s, windows of w shifted by o.  Residues
/// a < r have q + 1 positions and n1 windows, the others q and n2.
fn axis(len: usize, s: i32, o: i32, w: i32) -> [i32; 8] {
    let (l, s) = (len as i32, s);
    let shift = (w - o.rem_euclid(w)) % w;
    let (q, r) = (l / s, l % s);
    let n1 = (q + 1 + shift + w - 1) / w;
    let n2 = if q > 0 { (q + shift + w - 1) / w } else { 0 };
    [s, shift, w, r, q, n1, n2, r * n1 + (s - r) * n2]
}

/// Seeded bijection of [0, n): the keys of the Feistel network (as the CUDA engine).
fn perm(n: u64, seed: u64) -> SetupU {
    let mut bits = 2;
    while (1u64 << bits) < n {
        bits += 2;
    }
    let mut p = SetupU { n: n as u32, hbits: bits / 2, mask: (1u32 << (bits / 2)) - 1, ..Default::default() };
    let mut z = seed;
    for k in 0..6 {
        z = z.wrapping_add(0x9e3779b97f4a7c15);
        let mut y = z;
        y = (y ^ (y >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        y = (y ^ (y >> 27)).wrapping_mul(0x94d049bb133111eb);
        p.key[k] = (y ^ (y >> 31)) as u32;
    }
    p
}

/// Orthonormal DCT-II bases for the Poisson start: fwd[n][k][x], inv[n][x][k] = fwd[n][k][x], and
/// the Laplacian's eigenvalues lam[n][k].
fn tables() -> Vec<f32> {
    let mut t = vec![0f32; 2 * 17 * 256 + 17 * 16];
    let pi = std::f64::consts::PI;
    for n in 1..=16usize {
        for k in 0..n {
            t[2 * 17 * 256 + n * 16 + k] = (2.0 - 2.0 * (pi * k as f64 / n as f64).cos()) as f32;
            for x in 0..n {
                let s = if k > 0 { (2.0 / n as f64).sqrt() } else { (1.0 / n as f64).sqrt() };
                let v = (s * (pi * (x as f64 + 0.5) * k as f64 / n as f64).cos()) as f32;
                t[n * 256 + k * 16 + x] = v;
                t[17 * 256 + n * 256 + x * 16 + k] = v;
            }
        }
    }
    t
}

/// Workgroups for `n` problems: (x, y) with x * y >= n.
fn dims(n: u64) -> (u32, u32) {
    if n <= MAX_DIM as u64 { (n as u32, 1) } else { (MAX_DIM, n.div_ceil(MAX_DIM as u64) as u32) }
}

/// f(begin, end) over [0, n) in blocks on all cores; the results in order.
fn par<R: Send>(n: usize, block: usize, f: impl Fn(usize, usize) -> R + Sync) -> Vec<R> {
    let blocks = n.div_ceil(block.max(1));
    let team = resolve_threads(0).min(blocks).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<(usize, R)> = run_team(team, |_| {
        let mut mine = Vec::new();
        loop {
            let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if b >= blocks {
                return mine;
            }
            mine.push((b, f(b * block, ((b + 1) * block).min(n))));
        }
    })
    .into_iter()
    .flatten()
    .collect();
    parts.sort_by_key(|p| p.0);
    parts.into_iter().map(|p| p.1).collect()
}

/// A coordinate as the caller has it.
trait Coord: Copy + Send + Sync {
    fn f(self) -> f64;
}
impl Coord for f64 {
    #[inline(always)]
    fn f(self) -> f64 {
        self
    }
}
impl Coord for f32 {
    #[inline(always)]
    fn f(self) -> f64 {
        self as f64
    }
}

/// Fixed point of a point as in the CUDA engine: rint((p a + b) pitch scale), the first two in
/// one rounding.
struct Fixed {
    ax: f64,
    bx: f64,
    ay: f64,
    by: f64,
    px: f64,
    py: f64,
    scale: f64,
}

#[inline(always)]
fn fixed_block<T: Coord>(p: &[T], out: &mut [[i32; 2]], k: &Fixed) {
    for (o, c) in out.iter_mut().zip(p.as_chunks::<2>().0) {
        *o = [
            (c[0].f().mul_add(k.ax, k.bx) * k.px * k.scale).round_ties_even() as i32,
            (c[1].f().mul_add(k.ay, k.by) * k.py * k.scale).round_ties_even() as i32,
        ];
    }
}

// The same operations with the instructions for them instead of library calls: the results are
// the same, since both are exactly rounded.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma,sse4.1")]
unsafe fn fixed_block_fma<T: Coord>(p: &[T], out: &mut [[i32; 2]], k: &Fixed) {
    fixed_block(p, out, k)
}

fn fixed_of<T: Coord>(p: &[T], k: &Fixed) -> Vec<[i32; 2]> {
    let n = p.len() / 2;
    let mut out = vec![[0i32; 2]; n];
    let o = crate::kernels::parallel::Shared::new(&mut out);
    const BL: usize = 1 << 15;
    par(n, BL, |a, e| {
        // SAFETY: the blocks are disjoint.
        let dst = unsafe { std::slice::from_raw_parts_mut(o.ptr().add(a), e - a) };
        let src = &p[2 * a..2 * e];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("fma") && std::arch::is_x86_feature_detected!("sse4.1") {
            // SAFETY: the CPU has the features.
            unsafe { fixed_block_fma(src, dst, k) };
            return;
        }
        fixed_block(src, dst, k)
    });
    out
}

fn to_fixed(p: Points, k: &Fixed) -> Vec<[i32; 2]> {
    match p {
        Points::F64(p) => fixed_of(p, k),
        Points::F32(p) => fixed_of(p, k),
    }
}

/// The cell of every point and the total cost in double precision from the original coordinates,
/// from the lattice position of every point (`pos`, little-endian words).
fn finish<T: Coord>(p: &[T], pos: &[u8], rank: Option<&[i32]>, width: usize, map: [f64; 4], pitch: (f64, f64)) -> (Vec<i32>, f64) {
    let n = p.len() / 2;
    let mut cell = vec![0i32; n];
    let out = crate::kernels::parallel::Shared::new(&mut cell);
    let [ax, bx, ay, by] = map;
    let w = width as u32;
    let sums = par(n, 1 << 15, |a, e| {
        let mut sum = 0.0;
        for i in a..e {
            let q = u32::from_le_bytes([pos[4 * i], pos[4 * i + 1], pos[4 * i + 2], pos[4 * i + 3]]);
            // SAFETY: the blocks are disjoint.
            unsafe { *out.at(i) = rank.map_or(q as i32, |r| r[q as usize]) };
            let (y, x) = (q / w, q % w);
            let ux = p[2 * i].f() * ax + bx - pitch.0 * x as f64;
            let uy = p[2 * i + 1].f() * ay + by - pitch.1 * y as f64;
            sum += ux * ux + uy * uy;
        }
        sum
    });
    (cell, sums.iter().sum())
}

#[derive(Clone, Copy)]
enum Bind {
    Rw,
    Ro,
    Uni,
    UniDyn(u64),
}

const L_PHASE: &[(u32, Bind)] = &[
    (0, Bind::Rw),
    (1, Bind::Rw),
    (2, Bind::Rw),
    (3, Bind::Rw),
    (4, Bind::Ro),
    (5, Bind::Rw),
    (6, Bind::Ro),
    (7, Bind::UniDyn(std::mem::size_of::<PhaseU>() as u64)),
];
const L_LIST: &[(u32, Bind)] =
    &[(4, Bind::Ro), (5, Bind::Rw), (6, Bind::Rw), (8, Bind::UniDyn(std::mem::size_of::<PhaseU>() as u64))];
const L_ARGS: &[(u32, Bind)] = &[(6, Bind::Rw), (7, Bind::Rw), (8, Bind::UniDyn(std::mem::size_of::<PhaseU>() as u64))];
const L_PLACE: &[(u32, Bind)] = &[(0, Bind::Rw), (1, Bind::Rw), (2, Bind::Ro), (3, Bind::Ro), (9, Bind::Uni)];
const L_GRID: &[(u32, Bind)] = &[(0, Bind::Ro), (2, Bind::Rw), (6, Bind::Ro), (7, Bind::Uni)];
const L_POINTS: &[(u32, Bind)] = &[(0, Bind::Ro), (1, Bind::Ro), (2, Bind::Rw), (7, Bind::Uni)];
const L_PROBE: &[(u32, Bind)] = &[(0, Bind::Rw)];
const L_INVERT: &[(u32, Bind)] = &[(1, Bind::Rw), (9, Bind::Uni), (10, Bind::Rw)];

/// A dispatch waiting for the next submission.
struct Op {
    pipe: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    offset: Option<u32>,
    groups: Groups,
}

enum Groups {
    Direct(u32, u32),
    Indirect(wgpu::Buffer, u64),
}

/// The engine on one GPU.  Buffers are kept between calls and grow on demand.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuInfo,
    limits: wgpu::Limits,
    pipes: HashMap<String, wgpu::ComputePipeline>,
    layouts: HashMap<&'static str, (wgpu::BindGroupLayout, wgpu::PipelineLayout)>,
    bufs: Vec<Option<wgpu::Buffer>>,
    errors: Arc<Mutex<Vec<String>>>,
}

fn unavailable(e: impl std::fmt::Display) -> Error {
    Error::Unavailable(e.to_string())
}

impl Gpu {
    /// The engine on the fastest GPU (or the one `WGPU_ADAPTER_NAME` names; `WGPU_BACKEND` picks
    /// the API).  `SHUFFLESNAP_GPU_SUBGROUPS=0` turns the subgroup operations off.
    pub fn new() -> Result<Gpu> {
        pollster::block_on(Self::create())
    }

    async fn create() -> Result<Gpu> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = if std::env::var_os("WGPU_ADAPTER_NAME").is_some() {
            wgpu::util::initialize_adapter_from_env(&instance, None).await
        } else {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                    apply_limit_buckets: false,
                })
                .await
        }
        .map_err(|e| unavailable(format!("no usable GPU: {e}")))?;
        let ai = adapter.get_info();
        if !adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
            return Err(unavailable(format!("no usable GPU: {} cannot run compute shaders", ai.name)));
        }
        // SHUFFLESNAP_GPU_SUBGROUPS=0 makes the reductions go through workgroup memory
        let sub = adapter.features().contains(wgpu::Features::SUBGROUP)
            && ai.subgroup_max_size >= 32
            && std::env::var("SHUFFLESNAP_GPU_SUBGROUPS").map_or(true, |v| v != "0");
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("shufflesnap"),
                required_features: if sub { wgpu::Features::SUBGROUP } else { wgpu::Features::empty() },
                required_limits: limits.clone(),
                ..Default::default()
            })
            .await
            .map_err(|e| unavailable(format!("no usable GPU: {e}")))?;
        let errors = Arc::new(Mutex::new(Vec::new()));
        let sink = errors.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| sink.lock().unwrap().push(e.to_string())));
        let mut g = Gpu {
            device,
            queue,
            info: GpuInfo {
                name: ai.name.clone(),
                backend: ai.backend.to_str().to_string(),
                driver: format!("{} {}", ai.driver, ai.driver_info).trim().to_string(),
                vendor: ai.vendor,
                device: ai.device,
                subgroups: false,
                max_buffer: limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64),
            },
            limits,
            pipes: HashMap::new(),
            layouts: HashMap::new(),
            bufs: (0..B_N).map(|_| None).collect(),
            errors,
        };
        g.info.subgroups = sub && g.probe().unwrap_or(false);
        g.upload_tables()?;
        Ok(g)
    }

    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    /// Frees the buffers kept between calls.
    pub fn release(&mut self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        for b in self.bufs.iter_mut() {
            if let Some(b) = b.take() {
                b.destroy();
            }
        }
        let _ = self.upload_tables();
    }

    fn upload_tables(&mut self) -> Result<()> {
        let t = tables();
        let b = self.buf(B_TAB, (t.len() * 4) as u64, U::STORAGE | U::COPY_DST)?;
        self.queue.write_buffer(&b, 0, bytes(&t));
        Ok(())
    }

    /// Whether a workgroup of 32 is one subgroup on this GPU.
    fn probe(&mut self) -> Result<bool> {
        let pipe = self.pipeline("probe", L_PROBE, "probe", || wgsl::PROBE.to_string())?;
        let out = self.buf(B_PTS, 256, U::STORAGE | U::COPY_SRC)?;
        let bind = self.bind("probe", &[(0, &out, None)]);
        self.submit(vec![Op { pipe, bind, offset: None, groups: Groups::Direct(1, 1) }], &[]);
        let r = self.read(&[(out.clone(), 0, 128)])?;
        self.bufs[B_PTS] = None;
        Ok(words(&r[0]).iter().all(|&v| v == 1))
    }

    fn check(&self) -> Result<()> {
        let mut e = self.errors.lock().unwrap();
        if let Some(m) = e.first().cloned() {
            e.clear();
            return Err(if m.to_lowercase().contains("memory") {
                Error::OutOfMemory(format!("out of GPU memory: {m}"))
            } else {
                unavailable(format!("GPU failure: {m}"))
            });
        }
        Ok(())
    }

    fn wait(&self) -> Result<()> {
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| unavailable(format!("GPU failure: {e}")))?;
        self.check()
    }

    /// The buffer in `slot`, at least `size` bytes; a larger one replaces a smaller one.
    fn buf(&mut self, slot: usize, size: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer> {
        let size = size.max(16).next_multiple_of(256);
        if let Some(b) = &self.bufs[slot]
            && b.size() >= size && b.usage() == usage {
                return Ok(b.clone());
            }
        // dropped, not destroyed: work in flight keeps it until it is done
        self.bufs[slot] = None;
        let gb = |x: u64| x as f64 * 1e-9;
        if size > self.limits.max_buffer_size
            || (usage.contains(U::STORAGE) && size > self.limits.max_storage_buffer_binding_size)
        {
            return Err(Error::OutOfMemory(format!(
                "out of GPU memory: a buffer of {:.2} GB is needed, {} takes at most {:.2} GB",
                gb(size),
                self.info.name,
                gb(self.info.max_buffer)
            )));
        }
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(Error::OutOfMemory(format!("out of GPU memory: {:.2} GB more needed ({e})", gb(size))));
        }
        self.bufs[slot] = Some(b.clone());
        Ok(b)
    }

    fn layout(&mut self, key: &'static str, spec: &[(u32, Bind)]) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
        if let Some(l) = self.layouts.get(key) {
            return l.clone();
        }
        let entries: Vec<_> = spec
            .iter()
            .map(|&(binding, b)| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match b {
                        Bind::Rw => wgpu::BufferBindingType::Storage { read_only: false },
                        Bind::Ro => wgpu::BufferBindingType::Storage { read_only: true },
                        Bind::Uni | Bind::UniDyn(_) => wgpu::BufferBindingType::Uniform,
                    },
                    has_dynamic_offset: matches!(b, Bind::UniDyn(_)),
                    min_binding_size: match b {
                        Bind::UniDyn(s) => wgpu::BufferSize::new(s),
                        _ => None,
                    },
                },
                count: None,
            })
            .collect();
        let bgl = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(key), entries: &entries });
        let pl = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(key),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        self.layouts.insert(key, (bgl.clone(), pl.clone()));
        (bgl, pl)
    }

    fn pipeline(
        &mut self, name: &str, spec: &'static [(u32, Bind)], entry: &str, src: impl FnOnce() -> String,
    ) -> Result<wgpu::ComputePipeline> {
        if let Some(p) = self.pipes.get(name) {
            return Ok(p.clone());
        }
        let key = layout_key(spec);
        let (_, pl) = self.layout(key, spec);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        // SAFETY: the kernels index only within their arrays (bounds follow from the problem
        // sizes checked on the host), so the runtime checks are left out.
        let module = unsafe {
            self.device.create_shader_module_trusted(
                wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(src().into()) },
                wgpu::ShaderRuntimeChecks::unchecked(),
            )
        };
        let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(entry),
            // every kernel writes the workgroup memory it reads
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(Error::logic(format!("GPU kernel {name}: {e}")));
        }
        self.pipes.insert(name.to_string(), p.clone());
        Ok(p)
    }

    /// A bind group for the layout named `key`: (binding, buffer, size of the binding or the whole buffer).
    fn bind(&mut self, key: &'static str, res: &[(u32, &wgpu::Buffer, Option<u64>)]) -> wgpu::BindGroup {
        let bgl = self.layouts[key].0.clone();
        let entries: Vec<_> = res
            .iter()
            .map(|&(binding, b, size)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: b,
                    offset: 0,
                    size: size.and_then(wgpu::BufferSize::new),
                }),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(key), layout: &bgl, entries: &entries })
    }

    /// Submits `ops` in one compute pass, after clearing `clear` (buffer, offset, size).
    fn submit(&self, ops: Vec<Op>, clear: &[(&wgpu::Buffer, u64, u64)]) {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        for &(b, o, s) in clear {
            enc.clear_buffer(b, o, Some(s));
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for op in &ops {
                pass.set_pipeline(&op.pipe);
                match op.offset {
                    Some(o) => pass.set_bind_group(0, &op.bind, &[o]),
                    None => pass.set_bind_group(0, &op.bind, &[]),
                }
                match &op.groups {
                    Groups::Direct(x, y) => {
                        if *x > 0 {
                            pass.dispatch_workgroups(*x, *y, 1)
                        }
                    }
                    Groups::Indirect(b, at) => pass.dispatch_workgroups_indirect(b, *at),
                }
            }
        }
        self.queue.submit([enc.finish()]);
    }

    /// Copies of (buffer, offset, size), once the work submitted so far is done.
    fn read(&mut self, regions: &[(wgpu::Buffer, u64, u64)]) -> Result<Vec<Vec<u8>>> {
        let total: u64 = regions.iter().map(|r| r.2).sum();
        let stage = self.buf(B_STAGE, total, U::MAP_READ | U::COPY_DST)?;
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let mut at = 0;
        for (b, o, s) in regions {
            enc.copy_buffer_to_buffer(b, *o, &stage, at, *s);
            at += s;
        }
        self.queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        stage.map_async(wgpu::MapMode::Read, 0..total.max(4), move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv().map_err(unavailable)?.map_err(|e| unavailable(format!("GPU failure: {e}")))?;
        let mut out = Vec::with_capacity(regions.len());
        {
            let view = stage.get_mapped_range(0..total.max(4)).map_err(|e| unavailable(format!("GPU failure: {e}")))?;
            let mut at = 0usize;
            for r in regions {
                out.push(view[at..at + r.2 as usize].to_vec());
                at += r.2 as usize;
            }
        }
        stage.unmap();
        Ok(out)
    }

    /// ShuffleSnap: assigns every point to its own cell.  On running out of GPU memory the buffers
    /// kept from earlier calls are freed and the problem is tried once more.
    pub fn solve(&mut self, pb: &GpuProblem) -> Result<GpuResult> {
        match self.run(pb) {
            Err(Error::OutOfMemory(_)) => {
                self.release();
                let r = self.run(pb);
                if r.is_err() {
                    self.release();
                }
                r
            }
            r => r,
        }
    }

    fn run(&mut self, pb: &GpuProblem) -> Result<GpuResult> {
        let t0 = Instant::now();
        let since = |t: Instant| t.elapsed().as_secs_f64();
        let (width, height) = (pb.width, pb.height);
        let w = pb.window;
        if !pb.points.len().is_multiple_of(2) {
            return Err(Error::invalid("points must have shape (n, 2)"));
        }
        let n = pb.points.len() / 2;
        let q = width * height;
        let m = pb.cells;
        if n < 1 || n > m || m > q || q > i32::MAX as usize {
            return Err(Error::invalid("need 1 <= points <= cells <= 2^31 - 1"));
        }
        if ![5, 8, 12, 16].contains(&w) {
            return Err(Error::invalid("window must be 5, 8, 12 or 16"));
        }
        match pb.rank {
            None if m != q => return Err(Error::invalid("mask and cell count disagree")),
            Some(r) if r.len() != q || m == q => return Err(Error::invalid("mask and cell count disagree")),
            _ => {}
        }
        if pb.stages.is_empty()
            || pb.stages.iter().any(|s| s[0] < 1 || s[1] < 1 || (s[2] < 0 && s[3] & 1 == 0))
        {
            return Err(Error::invalid("stages need strides >= 1, and unlimited rounds need stop=1"));
        }
        if pb.offsets.is_empty() {
            return Err(Error::invalid("offsets must not be empty"));
        }
        if !(0..=2).contains(&pb.normalize) || !(0..=2).contains(&pb.start_kind) {
            return Err(Error::invalid("normalize and start_kind must be 0, 1 or 2"));
        }
        if let Some(init) = pb.init {
            if init.len() != n {
                return Err(Error::invalid("init must give every point its own cell"));
            }
            let mut seen = vec![false; m];
            for &c in init {
                if c < 0 || c as usize >= m || std::mem::replace(&mut seen[c as usize], true) {
                    return Err(Error::invalid("init must give every point its own cell"));
                }
            }
        }

        // normalization and fixed-point scale, as in the CUDA engine
        let pts = pb.points;
        let boxes = par(n, 1 << 15, |a, e| {
            let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut z = 0.0;
            for i in a..e {
                let (x, y) = (pts.at(2 * i), pts.at(2 * i + 1));
                x0 = if x < x0 { x } else { x0 };
                x1 = if x > x1 { x } else { x1 };
                y0 = if y < y0 { y } else { y0 };
                y1 = if y > y1 { y } else { y1 };
                z += x * 0.0 + y * 0.0; // NaN if any value is not finite
            }
            (x0, y0, x1, y1, z)
        });
        let (mut bx0, mut by0, mut bx1, mut by1, mut bad) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0);
        for b in boxes {
            bx0 = bx0.min(b.0);
            by0 = by0.min(b.1);
            bx1 = bx1.max(b.2);
            by1 = by1.max(b.3);
            bad += b.4;
        }
        if bad != 0.0 || !(bx1 - bx0).is_finite() || !(by1 - by0).is_finite() {
            return Err(Error::invalid("points contain NaN or infinite values"));
        }
        let (px, py) = pb.pitch;
        if !(px > 0.0 && py > 0.0) {
            return Err(Error::invalid("pitch must be positive"));
        }
        let cb = pb.cell_box;
        let (cx0, cx1, cy0, cy1) = (cb[0] * px, cb[2] * px, cb[1] * py, cb[3] * py);
        let (ex, ey) = (bx1 - bx0, by1 - by0);
        let (mut ax, mut bxm, mut ay, mut bym) = (1.0, 0.0, 1.0, 0.0);
        if pb.normalize == 1 {
            ax = if ex > 0.0 { (cx1 - cx0) / ex } else { 0.0 };
            ay = if ey > 0.0 { (cy1 - cy0) / ey } else { 0.0 };
            bxm = if ex > 0.0 { cx0 - bx0 * ax } else { 0.5 * (cx0 + cx1) };
            bym = if ey > 0.0 { cy0 - by0 * ay } else { 0.5 * (cy0 + cy1) };
        } else if pb.normalize == 2 {
            let mut s = f64::INFINITY;
            if ex > 0.0 {
                s = s.min((cx1 - cx0) / ex);
            }
            if ey > 0.0 {
                s = s.min((cy1 - cy0) / ey);
            }
            if !s.is_finite() {
                s = 1.0;
            }
            ax = s;
            ay = s;
            bxm = 0.5 * (cx0 + cx1) - 0.5 * (bx0 + bx1) * s;
            bym = 0.5 * (cy0 + cy1) - 0.5 * (by0 + by1) * s;
        }
        let mut reach = ((width + w) as f64 * px * px).max((height + w) as f64 * py * py).max(1e-300);
        for v in [bx0 * ax + bxm, bx1 * ax + bxm] {
            reach = reach.max(v.abs() * px);
        }
        for v in [by0 * ay + bym, by1 * ay + bym] {
            reach = reach.max(v.abs() * py);
        }
        let scale = (1073741823.0 / reach).log2().floor().exp2();
        let fx = Fixed { ax, bx: bxm, ay, by: bym, px, py, scale };
        let c2x = (px * px * scale).round_ties_even() as i32;
        let c2y = (py * py * scale).round_ties_even() as i32;

        // device data
        let sto = U::STORAGE | U::COPY_DST | U::COPY_SRC;
        let dxy = self.buf(B_XY, 8 * q as u64, sto)?;
        let did = self.buf(B_ID, 4 * q as u64, sto)?;
        let dv = self.buf(B_V, 4 * q as u64, sto)?;
        let (bw, bh) = (2 * (width / w) + 2, 2 * (height / w) + 2);
        let dstamp = self.buf(B_STAMP, 4 * (bw * bh) as u64, sto)?;
        let dlist = self.buf(B_LIST, 4 * ((width / w + 2) * (height / w + 2)) as u64, sto)?;
        let dctr = self.buf(B_CTR, (MAX_PHASES * CTR_WORDS * 4) as u64, sto)?;
        let dargs = self.buf(B_ARGS, (MAX_PHASES * 12) as u64, U::STORAGE | U::INDIRECT)?;
        let dtab = self.bufs[B_TAB].clone().expect("tables");
        self.queue.write_buffer(&dstamp, 0, bytes(&vec![-1i32; bw * bh]));
        let mut clear = vec![(dv.clone(), 0, 4 * q as u64), (dctr.clone(), 0, (MAX_PHASES * CTR_WORDS * 4) as u64)];
        let mut ops = Vec::new();
        let mut su = perm(m as u64, pb.seed);
        su.points = n as u32;
        su.cells = q as u32;
        su.masked = pb.rank.is_some() as u32;
        let dsetup = self.buf(B_SETUP, std::mem::size_of::<SetupU>() as u64, U::UNIFORM | U::COPY_DST)?;
        self.queue.write_buffer(&dsetup, 0, bytes(std::slice::from_ref(&su)));
        if let Some(init) = pb.init {
            // the start on the host: occupants and points by lattice position
            let mut ids = vec![EMPTY; q];
            let mut xy = vec![[0i32; 2]; q];
            let mut place = vec![0u32; m];
            match pb.rank {
                Some(r) => {
                    for (p, &c) in r.iter().enumerate() {
                        if c < 0 {
                            ids[p] = MASKED;
                        } else {
                            place[c as usize] = p as u32;
                        }
                    }
                }
                None => place.iter_mut().enumerate().for_each(|(c, p)| *p = c as u32),
            }
            let fx = to_fixed(pts, &fx);
            for (i, &c) in init.iter().enumerate() {
                let p = place[c as usize] as usize;
                ids[p] = i as i32;
                xy[p] = fx[i];
            }
            self.queue.write_buffer(&did, 0, bytes(&ids));
            self.queue.write_buffer(&dxy, 0, bytes(&xy));
        } else {
            let dpts = self.buf(B_PTS, 8 * n as u64, U::STORAGE | U::COPY_DST)?;
            let fx = to_fixed(pts, &fx);
            self.queue.write_buffer(&dpts, 0, bytes(&fx));
            let drank = self.buf(B_RANK, if pb.rank.is_some() { 4 * q as u64 } else { 16 }, U::STORAGE | U::COPY_DST)?;
            if let Some(r) = pb.rank {
                self.queue.write_buffer(&drank, 0, bytes(r));
            }
            let pipe = self.pipeline("place_random", L_PLACE, "place_random", || wgsl::MISC.to_string())?;
            let bind = self.bind(
                layout_key(L_PLACE),
                &[(0, &dxy, None), (1, &did, None), (2, &dpts, None), (3, &drank, None), (9, &dsetup, None)],
            );
            let (x, y) = dims((q as u64).div_ceil(256));
            ops.push(Op { pipe, bind, offset: None, groups: Groups::Direct(x, y) });
        }
        let setup_s = since(t0);

        // pipelines and the uniform buffer of the phases
        let count = pb.count_steps;
        let sub = self.info.subgroups;
        let solve_pipe =
            self.pipeline(&format!("phase_{w}{}", if count { "+" } else { "" }), L_PHASE, "solve_phase", || {
                wgsl::phase_module(w, count, sub)
            })?;
        let list_pipe = self.pipeline("list_dirty", L_LIST, "list_dirty", || wgsl::MISC.to_string())?;
        let args_pipe = self.pipeline("list_args", L_ARGS, "list_args", || wgsl::MISC.to_string())?;
        let mut cap = 1024usize;
        let mut uni = self.buf(B_UNI, cap as u64 * PHASE_STRIDE, U::UNIFORM | U::COPY_DST)?;
        cap = (uni.size() / PHASE_STRIDE) as usize;
        let psize = Some(std::mem::size_of::<PhaseU>() as u64);
        let binds = |g: &mut Gpu, uni: &wgpu::Buffer| {
            (
                g.bind(
                    layout_key(L_PHASE),
                    &[
                        (0, &dxy, None),
                        (1, &did, None),
                        (2, &dv, None),
                        (3, &dstamp, None),
                        (4, &dlist, None),
                        (5, &dctr, None),
                        (6, &dtab, None),
                        (7, uni, psize),
                    ],
                ),
                g.bind(layout_key(L_LIST), &[(4, &dstamp, None), (5, &dlist, None), (6, &dctr, None), (8, uni, psize)]),
                g.bind(layout_key(L_ARGS), &[(6, &dctr, None), (7, &dargs, None), (8, uni, psize)]),
            )
        };
        let mut bg = binds(self, &uni);

        let k_off = pb.offsets.len();
        let mut res = GpuResult { map: [ax, bxm, ay, bym], finished: true, ..Default::default() };
        let mut phase = 0usize;
        let mut stage_phases: usize;
        let mut load = 0i64;
        let mut pending: Vec<(usize, PhaseU)> = Vec::new(); // uniforms of the ops not yet submitted
        let mut trace: Vec<[i32; 8]> = Vec::new();
        let mut times: Vec<f64> = Vec::new();

        // submits the ops collected so far, with the uniforms and counters of their phases
        let commit = |g: &mut Gpu, ops: &mut Vec<Op>, pending: &mut Vec<(usize, PhaseU)>, clear: &mut Vec<(wgpu::Buffer, u64, u64)>, uni: &wgpu::Buffer| {
            for (p, u) in pending.iter() {
                g.queue.write_buffer(uni, *p as u64 * PHASE_STRIDE, bytes(std::slice::from_ref(u)));
            }
            let cl: Vec<_> = clear.iter().map(|(b, o, s)| (b, *o, *s)).collect();
            g.submit(std::mem::take(ops), &cl);
            pending.clear();
            clear.clear();
        };

        let runs = |s: usize, k: usize| -> bool {
            let st = &pb.stages[s];
            let tilings = st[3] >> 1;
            if tilings != 0 {
                return (tilings >> k) & 1 != 0;
            }
            // when the first window already covers its whole subgrid, the other tilings only cut up
            // a solved window
            k == 0
                || !(width as i32 <= w as i32 * st[0]
                    && height as i32 <= w as i32 * st[1]
                    && pb.offsets[0][0] % w as i32 == 0
                    && pb.offsets[0][1] % w as i32 == 0)
        };

        macro_rules! launch {
            ($s:expr, $r:expr, $k:expr) => {{
                let (s, r, k): (usize, i32, usize) = ($s, $r, $k);
                let st = pb.stages[s];
                if phase >= cap {
                    commit(self, &mut ops, &mut pending, &mut clear, &uni);
                    self.wait()?;
                    self.bufs[B_UNI] = None;
                    uni = self.buf(B_UNI, (2 * cap) as u64 * PHASE_STRIDE, U::UNIFORM | U::COPY_DST)?;
                    cap = (uni.size() / PHASE_STRIDE) as usize;
                    bg = binds(self, &uni);
                }
                let mut ph = PhaseU {
                    x: axis(width, st[0], pb.offsets[k][0], w as i32),
                    y: axis(height, st[1], pb.offsets[k][1], w as i32),
                    lw: width as i32,
                    lh: height as i32,
                    index: phase as i32,
                    c2x,
                    c2y,
                    ..Default::default()
                };
                ph.start = if phase == 0 && pb.init.is_none() {
                    QUANTILE
                } else if pb.start_kind == 1 {
                    QUANTILE
                } else {
                    POISSON
                };
                if pb.start_kind == 2 && stage_phases > 0 {
                    ph.start = STITCH;
                }
                stage_phases += 1;
                ph.keep = (pb.start_kind == 2) as i32;
                ph.track = (st[0] == 1 && st[1] == 1 && pb.skip_clean) as i32;
                ph.listed = (ph.track != 0 && r > 0) as i32;
                let total = ph.x[7] as i64 * ph.y[7] as i64;
                ph.total = total as i32;
                ph.since = phase as i32 - k_off as i32;
                pending.push((phase, ph));
                clear.push((dctr.clone(), (phase * CTR_WORDS * 4) as u64, (CTR_WORDS * 4) as u64));
                let off = Some((phase as u64 * PHASE_STRIDE) as u32);
                let t_phase = Instant::now();
                if pb.phase_times {
                    commit(self, &mut ops, &mut pending, &mut clear, &uni);
                    self.wait()?;
                }
                if ph.listed != 0 {
                    let (x, y) = dims((total as u64).div_ceil(64));
                    ops.push(Op { pipe: list_pipe.clone(), bind: bg.1.clone(), offset: off, groups: Groups::Direct(x, y) });
                    ops.push(Op { pipe: args_pipe.clone(), bind: bg.2.clone(), offset: off, groups: Groups::Direct(1, 1) });
                    ops.push(Op {
                        pipe: solve_pipe.clone(),
                        bind: bg.0.clone(),
                        offset: off,
                        groups: Groups::Indirect(dargs.clone(), phase as u64 * 12),
                    });
                    load += q as i64 / 16;
                } else {
                    let cells = total * (w * w) as i64;
                    if load > 0 && load + cells > CHUNK_CELLS {
                        commit(self, &mut ops, &mut pending, &mut clear, &uni);
                        load = 0;
                    }
                    let (x, y) = dims(total as u64);
                    ops.push(Op { pipe: solve_pipe.clone(), bind: bg.0.clone(), offset: off, groups: Groups::Direct(x, y) });
                    load += cells;
                }
                if pb.phase_times {
                    commit(self, &mut ops, &mut pending, &mut clear, &uni);
                    self.wait()?;
                    times.push(since(t_phase));
                }
                trace.push([s as i32, r, k as i32, st[0], st[1], 0, 0, 0]);
                phase += 1;
            }};
        }

        for s in 0..pb.stages.len() {
            stage_phases = 0;
            let st = pb.stages[s];
            let maxr = st[2];
            if st[3] & 1 == 0 {
                for r in 0..maxr.max(0) {
                    for k in 0..k_off {
                        if runs(s, k) {
                            launch!(s, r, k);
                        }
                    }
                }
                continue;
            }
            // Rounds after the first one without moves change nothing and, with the dirty list, cost
            // next to nothing: send several at a time, and count phases up to that round.
            let cheap = pb.skip_clean && st[0] == 1 && st[1] == 1;
            let mut batch = if pb.phase_times || !cheap { 1 } else { 4 };
            let first = phase;
            let (mut issued, mut checked) = (0i32, 0i32);
            let mut done = false;
            while !done {
                let mut r = 0;
                while r < batch && (maxr < 0 || issued < maxr) && phase + k_off <= MAX_PHASES {
                    for k in 0..k_off {
                        launch!(s, issued, k);
                    }
                    r += 1;
                    issued += 1;
                }
                commit(self, &mut ops, &mut pending, &mut clear, &uni);
                load = 0;
                if checked == issued {
                    res.finished = maxr >= 0 && issued == maxr;
                    break;
                }
                let lo = first + checked as usize * k_off;
                let hi = first + issued as usize * k_off;
                let c = self.read(&[(dctr.clone(), (lo * CTR_WORDS * 4) as u64, ((hi - lo) * CTR_WORDS * 4) as u64)])?;
                let c = words(&c[0]);
                let base = checked;
                while checked < issued && !done {
                    let at = ((checked - base) as usize * k_off) * CTR_WORDS;
                    let mv: u64 = (0..k_off).map(|k| c[at + k * CTR_WORDS + 1] as u64).sum();
                    checked += 1;
                    done = mv == 0;
                }
                if maxr >= 0 && issued == maxr {
                    done = true;
                }
                if cheap && !pb.phase_times {
                    batch = (batch * 2).min(64);
                }
            }
            phase = first + checked as usize * k_off;
            trace.truncate(phase);
            times.truncate(phase);
        }
        // the lattice position of every point
        let dpos = self.buf(B_POS, 4 * n as u64, U::STORAGE | U::COPY_SRC)?;
        let pipe = self.pipeline("invert", L_INVERT, "invert", || wgsl::MISC.to_string())?;
        let bind = self.bind(layout_key(L_INVERT), &[(1, &did, None), (9, &dsetup, None), (10, &dpos, None)]);
        let (x, y) = dims((q as u64).div_ceil(256));
        ops.push(Op { pipe, bind, offset: None, groups: Groups::Direct(x, y) });
        commit(self, &mut ops, &mut pending, &mut clear, &uni);

        // assignment and its cost in double precision from the original coordinates
        let back = self.read(&[(dpos, 0, 4 * n as u64), (dctr.clone(), 0, (phase.max(1) * CTR_WORDS * 4) as u64)])?;
        res.solve_s = since(t0) - setup_s;
        let ids = &back[0];
        let ctr = words(&back[1]);
        let (cell, cost) = match pts {
            Points::F64(p) => finish(p, ids, pb.rank, width, [ax, bxm, ay, bym], (px, py)),
            Points::F32(p) => finish(p, ids, pb.rank, width, [ax, bxm, ay, bym], (px, py)),
        };
        res.cost = cost;
        res.cell = cell;
        res.phases = phase;
        for (k, tr) in trace.iter_mut().enumerate().take(phase) {
            let c = &ctr[k * CTR_WORDS..(k + 1) * CTR_WORDS];
            res.solved += c[2] as i64;
            res.moved += c[1] as i64;
            tr[5] = c[2] as i32;
            tr[6] = c[3] as i32;
            tr[7] = c[1] as i32;
            if count {
                res.steps.push(c[4] as i64);
            }
        }
        res.trace = trace;
        res.phase_times = times;
        res.setup_s = setup_s;
        res.total_s = since(t0);
        Ok(res)
    }

    /// Batches of small exact assignments on squared Euclidean cost.  `p`: `(batch, n, 2)`.  With
    /// `window > 0` the targets are the cells (x, y), 0 <= x, y < window, numbered y window + x
    /// (n = window^2, window 5, 8, 12 or 16), and `ordered` says that point i is already near cell
    /// i; otherwise `q` holds the targets, `(batch, n, 2)` or `(n, 2)` shared by all, n <= 256.
    /// Returns the target of every point and the seconds spent on the GPU.
    pub fn solve_lap(
        &mut self, p: &[f32], q: Option<&[f32]>, batch: usize, n: usize, window: usize, ordered: bool,
    ) -> Result<(Vec<i32>, f64)> {
        match self.run_lap(p, q, batch, n, window, ordered) {
            Err(Error::OutOfMemory(_)) => {
                self.release();
                self.run_lap(p, q, batch, n, window, ordered)
            }
            r => r,
        }
    }

    fn run_lap(
        &mut self, p: &[f32], q: Option<&[f32]>, batch: usize, n: usize, window: usize, ordered: bool,
    ) -> Result<(Vec<i32>, f64)> {
        if n < 1 || batch < 1 {
            return Err(Error::invalid("points must have shape (batch, n, 2) with batch, n >= 1"));
        }
        if p.len() != batch * n * 2 {
            return Err(Error::invalid("points must have shape (batch, n, 2)"));
        }
        let one_q = match (window, q) {
            (0, None) => return Err(Error::invalid("give either targets or window")),
            (0, Some(q)) if q.len() == n * 2 => true,
            (0, Some(q)) if q.len() == batch * n * 2 => false,
            (0, Some(_)) => return Err(Error::invalid("targets must have shape (batch, n, 2) or (n, 2)")),
            (_, Some(_)) => return Err(Error::invalid("give either targets or window")),
            (w, None) => {
                if ![5, 8, 12, 16].contains(&w) || n != w * w {
                    return Err(Error::invalid("window must be one of 5, 8, 12, 16 and n its square"));
                }
                false
            }
        };
        if window == 0 && n > 256 {
            return Err(Error::invalid("at most 256 points per problem"));
        }
        if p.iter().chain(q.unwrap_or(&[])).any(|v| !v.is_finite()) {
            return Err(Error::invalid("coordinates must be finite"));
        }
        let (name, pipe) = if window > 0 {
            let name = format!("grid_{window}");
            let sub = self.info.subgroups;
            let pipe = self.pipeline(&name, L_GRID, "lap_grid", || wgsl::grid_module(window, sub))?;
            (L_GRID, pipe)
        } else {
            let c = if n <= 32 { 1 } else if n <= 64 { 2 } else if n <= 128 { 4 } else { 8 };
            let sub = self.info.subgroups;
            let pipe = self.pipeline(&format!("points_{c}"), L_POINTS, "lap_points", || wgsl::points_module(c, sub))?;
            (L_POINTS, pipe)
        };
        // problems per submission: within the buffer limits and short enough for the display
        let per = (self.info.max_buffer / (8 * n as u64)).min((1u64 << 24) / n as u64).max(1) as usize;
        let mut out = vec![0i32; batch * n];
        let mut gpu_s = 0.0;
        let dq = self.buf(B_LAP_Q, if one_q { 8 * n as u64 } else { 8 * (per.min(batch) * n) as u64 }, U::STORAGE | U::COPY_DST)?;
        if let (true, Some(q)) = (one_q, q) {
            self.queue.write_buffer(&dq, 0, bytes(q));
        }
        let mut a = 0;
        while a < batch {
            let k = per.min(batch - a);
            let dp = self.buf(B_LAP_P, 8 * (k * n) as u64, U::STORAGE | U::COPY_DST)?;
            let dout = self.buf(B_LAP_OUT, 4 * (k * n) as u64, U::STORAGE | U::COPY_SRC)?;
            let db = self.buf(B_BATCH, 16, U::UNIFORM | U::COPY_DST)?;
            self.queue.write_buffer(&dp, 0, bytes(&p[2 * a * n..2 * (a + k) * n]));
            if let (false, Some(q)) = (one_q, q) {
                self.queue.write_buffer(&dq, 0, bytes(&q[2 * a * n..2 * (a + k) * n]));
            }
            let u = BatchU { batch: k as u32, n: n as u32, one_q: one_q as u32, start: if ordered { POISSON } else { QUANTILE } };
            self.queue.write_buffer(&db, 0, bytes(std::slice::from_ref(&u)));
            let tab = self.bufs[B_TAB].clone().expect("tables");
            let bind = if window > 0 {
                self.bind(layout_key(name), &[(0, &dp, None), (2, &dout, None), (6, &tab, None), (7, &db, None)])
            } else {
                self.bind(layout_key(name), &[(0, &dp, None), (1, &dq, None), (2, &dout, None), (7, &db, None)])
            };
            let (x, y) = dims(k as u64);
            // the uploads first: the time is that of the solves alone
            self.queue.submit([]);
            self.wait()?;
            let t = Instant::now();
            self.submit(vec![Op { pipe: pipe.clone(), bind, offset: None, groups: Groups::Direct(x, y) }], &[]);
            self.wait()?;
            gpu_s += t.elapsed().as_secs_f64();
            let r = self.read(&[(dout, 0, 4 * (k * n) as u64)])?;
            for (o, v) in out[a * n..(a + k) * n].iter_mut().zip(words(&r[0])) {
                *o = v as i32;
            }
            a += k;
        }
        Ok((out, gpu_s))
    }
}

fn layout_key(spec: &'static [(u32, Bind)]) -> &'static str {
    if std::ptr::eq(spec, L_PHASE) {
        "phase"
    } else if std::ptr::eq(spec, L_LIST) {
        "list"
    } else if std::ptr::eq(spec, L_ARGS) {
        "args"
    } else if std::ptr::eq(spec, L_PLACE) {
        "place"
    } else if std::ptr::eq(spec, L_GRID) {
        "grid"
    } else if std::ptr::eq(spec, L_POINTS) {
        "points"
    } else if std::ptr::eq(spec, L_INVERT) {
        "invert"
    } else {
        "probe"
    }
}
