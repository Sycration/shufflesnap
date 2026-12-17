//! Assembles the WGSL modules from the files in `wgsl/`.
//!
//! The kernels keep one problem's state in per-invocation arrays with a fixed number `C` of
//! entries, and every loop over them is written out here so that each entry is a register:
//!
//! - lines between `//EACH` and `//END` are repeated for `c` in `0..C`, with `@c` replaced by `c`;
//! - `PICK(a, s)` is `a[s]` as a chain of selects (no indexing with a variable);
//! - `COST(x, y)` is the window solver's cost of row `(x, y)` on the column `@c`;
//! - the workgroup arrays of rows hold four values per element: `sx[i]` is the value `i`, `sx4[q]`
//!   the element `q`;
//! - `$G` is the suffix of an instantiation (`f`: full windows, `g`: general ones);
//! - lines between `//SUB` and `//WG` are only for GPUs with subgroups, those between `//WG` and
//!   `//ENDMODE` only for the others.

const SUBGROUP: &str = include_str!("wgsl/subgroup.wgsl");
const WORKGROUP: &str = include_str!("wgsl/workgroup.wgsl");
const LAP_STATE: &str = include_str!("wgsl/lap_state.wgsl");
const LAP_CORE: &str = include_str!("wgsl/lap_core.wgsl");
const ENGINE_WINDOW: &str = include_str!("wgsl/engine_window.wgsl");
const ENGINE_PHASE: &str = include_str!("wgsl/engine_phase.wgsl");
const BATCH_GRID: &str = include_str!("wgsl/batch_grid.wgsl");
const BATCH_POINTS: &str = include_str!("wgsl/batch_points.wgsl");
pub(crate) const MISC: &str = include_str!("wgsl/misc.wgsl");

pub(crate) const PROBE: &str = r#"
@group(0) @binding(0) var<storage, read_write> o: array<u32>;
@compute @workgroup_size(32)
fn probe(@builtin(local_invocation_index) li: u32, @builtin(subgroup_invocation_id) si: u32) {
    let ok = subgroupAdd(1u) == 32u && si == li && subgroupBallot(true).x == 0xffffffffu
        && subgroupShuffle(li, 31u - li) == 31u - li && subgroupMin(li) == 0u;
    o[li] = select(0u, 1u, ok);
}
"#;

fn clog2(x: usize) -> u32 {
    let mut b = 0;
    while (1usize << b) < x {
        b += 1;
    }
    b
}

/// Constants of a solver whose columns fill `c` registers per invocation.
fn sizes(c: usize) -> String {
    let s = 32 * c;
    let t = clog2(s);
    let sh = t + 1;
    format!(
        "const C: i32 = {c};\nconst S: i32 = {s};\nconst T: u32 = {t}u;\nconst SH: u32 = {sh}u;\n\
         const M: i32 = {m};\nconst LOW: i32 = {low};\nconst SRC: i32 = {s};\n\
         const NONE: i32 = -2147483647 - 1;\nconst TOP: u32 = 0x80000000u;\n",
        m = 1u32 << t,
        low = (1u32 << sh) - 1,
    )
}

/// Constants of the solver for windows of `w x w` cells.
fn window_sizes(w: usize, count: bool) -> String {
    let n = w * w;
    let c = n.div_ceil(32);
    let s = 32 * c;
    let sh = clog2(s) + 1;
    let b = 31 - sh - clog2(4 * (w - 1));
    format!(
        "{}const W: i32 = {w};\nconst N: i32 = {n};\nconst B: u32 = {b}u;\nconst BMAX: i32 = {bmax};\n\
         const SHARED_A: bool = {shared};\nconst COUNT: bool = {count};\n\
         const GEN_f: bool = false;\nconst GEN_g: bool = true;\nconst PART_f: bool = {part};\nconst PART_g: bool = true;\n\
         const POISSON: i32 = 0;\nconst QUANTILE: i32 = 1;\nconst STITCH: i32 = 2;\n\
         const FWD: i32 = 0;\nconst INV: i32 = 4352;\nconst LAM: i32 = 8704;\nconst PSCALE: f32 = {pscale:e};\n",
        sizes(c),
        bmax = (1u32 << b) - 1,
        shared = 32 % w == 0,
        part = n != s,
        pscale = -0.5f32 / (1u32 << sh) as f32,
    )
}

fn helpers(subgroups: bool) -> &'static str {
    if subgroups { SUBGROUP } else { WORKGROUP }
}

// naga takes the subgroup operations without `enable subgroups;` (the device feature gates them)
fn header(_subgroups: bool) -> &'static str {
    ""
}

/// The phase kernel for windows of `w x w`, counting search steps if `count`.
pub(crate) fn phase_module(w: usize, count: bool, subgroups: bool) -> String {
    let c = (w * w).div_ceil(32);
    let src = [
        header(subgroups).to_string(),
        window_sizes(w, count),
        helpers(subgroups).to_string(),
        LAP_STATE.to_string(),
        LAP_CORE.to_string(),
        ENGINE_WINDOW.to_string(),
        ENGINE_PHASE.to_string(),
    ]
    .concat();
    instantiate(&expand(&modes(&src, subgroups), c), &["f", "g"])
}

/// Batches of problems on the cells of a `w x w` window.
pub(crate) fn grid_module(w: usize, subgroups: bool) -> String {
    let c = (w * w).div_ceil(32);
    let src = [
        header(subgroups).to_string(),
        window_sizes(w, false),
        helpers(subgroups).to_string(),
        LAP_STATE.to_string(),
        LAP_CORE.to_string(),
        BATCH_GRID.to_string(),
    ]
    .concat();
    instantiate(&expand(&modes(&src, subgroups), c), &["f"])
}

/// Batches of problems of at most `32 c` points with arbitrary targets.
pub(crate) fn points_module(c: usize, subgroups: bool) -> String {
    let km = 0x4B40_0000u32 << (clog2(32 * c) + 1);
    let src = [
        header(subgroups).to_string(),
        sizes(c),
        format!("const KM: u32 = {km}u;\n"),
        helpers(subgroups).to_string(),
        BATCH_POINTS.to_string(),
    ]
    .concat();
    expand(&modes(&src, subgroups), c)
}

/// Functions whose name ends in `_$G` (from `fn` to the `}` that closes them at the start of a
/// line) are written once per suffix; the rest once.
fn instantiate(src: &str, suffixes: &[&str]) -> String {
    let mut out = String::new();
    let mut template = String::new();
    for line in src.lines() {
        if template.is_empty() && !(line.starts_with("fn ") && line.contains("_$G(")) {
            out += line;
            out.push('\n');
            continue;
        }
        template += line;
        template.push('\n');
        if line == "}" {
            for g in suffixes {
                out += &template.replace("$G", g);
            }
            template.clear();
        }
    }
    assert!(template.is_empty(), "unterminated function");
    out
}

fn modes(src: &str, subgroups: bool) -> String {
    let mut out = String::with_capacity(src.len());
    let mut keep = true;
    for line in src.lines() {
        match line.trim() {
            "//SUB" => keep = subgroups,
            "//WG" => keep = !subgroups,
            "//ENDMODE" => keep = true,
            _ if keep => {
                out += line;
                out.push('\n');
            }
            _ => {}
        }
    }
    out
}

fn expand(src: &str, c: usize) -> String {
    let mut out = String::with_capacity(src.len() * 3);
    let mut block: Option<Vec<&str>> = None;
    for line in src.lines() {
        match line.trim() {
            "//EACH" => {
                assert!(block.is_none(), "nested //EACH");
                block = Some(Vec::new());
            }
            "//END" => {
                let b = block.take().expect("//END without //EACH");
                for k in 0..c {
                    for l in &b {
                        out += &expand_line(l, Some(k), c);
                        out.push('\n');
                    }
                }
            }
            _ => match block.as_mut() {
                Some(b) => b.push(line),
                None => {
                    out += &expand_line(line, None, c);
                    out.push('\n');
                }
            },
        }
    }
    assert!(block.is_none(), "//EACH without //END");
    out
}

fn expand_line(line: &str, k: Option<usize>, c: usize) -> String {
    let mut s = expand_macro(line, "PICK(", |a| {
        let mut e = format!("{}[0]", a[0]);
        for i in 1..c {
            e = format!("select({e}, {}[{i}], ({}) == {i})", a[0], a[1]);
        }
        e
    });
    s = expand_macro(&s, "COST(", |a| format!("cost_$G({}, {}, ca[@c], cb[@c], z[@c])", a[0], a[1]));
    // the row arrays hold four values per element
    for name in ["sx", "sy", "sw", "su", "sqx", "sqy"] {
        s = expand_macro(&s, &format!("{name}["), |a| format!("{name}@[({0}) >> 2u][({0}) & 3]", a[0]));
        s = s.replace(&format!("{name}4["), &format!("{name}["));
    }
    s = s.replace("@[", "[");
    if let Some(k) = k {
        s = s.replace("@c", &k.to_string());
    }
    s
}

/// Replaces every `name...)` (or `name...]`, `name` ending in the opening bracket) by
/// `f(arguments)`.
fn expand_macro(line: &str, name: &str, f: impl Fn(&[String]) -> String) -> String {
    let close = if name.ends_with('[') { ']' } else { ')' };
    let mut s = line.to_string();
    while let Some(at) = find_word(&s, name) {
        let open = at + name.len();
        let (mut depth, mut args, mut cur, mut end) = (0, Vec::new(), String::new(), None);
        for (i, ch) in s[open..].char_indices() {
            match ch {
                c if c == close && depth == 0 => {
                    args.push(cur.trim().to_string());
                    end = Some(open + i);
                    break;
                }
                '(' | '[' => {
                    depth += 1;
                    cur.push(ch);
                }
                ')' | ']' => {
                    depth -= 1;
                    cur.push(ch);
                }
                ',' if depth == 0 => args.push(std::mem::take(&mut cur).trim().to_string()),
                _ => cur.push(ch),
            }
        }
        let end = end.expect("unbalanced macro arguments");
        s = format!("{}{}{}", &s[..at], f(&args), &s[end + 1..]);
    }
    s
}

fn find_word(s: &str, name: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(i) = s[from..].find(name) {
        let at = from + i;
        let before = s[..at].chars().next_back();
        if !before.is_some_and(|ch| ch.is_alphanumeric() || ch == '_') {
            return Some(at);
        }
        from = at + name.len();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(src: &str) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{}", e.emit_to_string(src)),
        };
        let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all());
        if let Err(e) = v.validate(&module) {
            panic!("{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn modules_are_valid() {
        for sub in [false, true] {
            for w in [5, 8, 12, 16] {
                validate(&phase_module(w, false, sub));
                validate(&phase_module(w, true, sub));
                validate(&grid_module(w, sub));
            }
            for c in [1, 2, 4, 8] {
                validate(&points_module(c, sub));
            }
        }
        validate(MISC);
        validate(PROBE);
    }
}
