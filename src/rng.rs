//! The random start: NumPy's `default_rng(seed).permutation(m)`, reproduced exactly (PCG64 seeded
//! through `SeedSequence`, Fisher-Yates with masked rejection), so that the same seed gives the
//! same start as the Python library.

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;
const MIX_MULT_L: u32 = 0xca01f9dd;
const MIX_MULT_R: u32 = 0x4973f715;
const XSHIFT: u32 = 16;
const POOL: usize = 4;

fn hashmix(mut value: u32, hash_const: &mut u32) -> u32 {
    value ^= *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

/// `SeedSequence(seed).generate_state(4, uint64)`.
fn seed_state(seed: u64) -> [u64; 4] {
    let mut entropy: Vec<u32> = Vec::new();
    let mut s = seed;
    if s == 0 {
        entropy.push(0);
    }
    while s > 0 {
        entropy.push(s as u32);
        s >>= 32;
    }
    let mut pool = [0u32; POOL];
    let mut hc = INIT_A;
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(*entropy.get(i).unwrap_or(&0), &mut hc);
    }
    for i_src in 0..POOL {
        for i_dst in 0..POOL {
            if i_src != i_dst {
                let h = hashmix(pool[i_src], &mut hc);
                pool[i_dst] = mix(pool[i_dst], h);
            }
        }
    }
    for &e in entropy.iter().skip(POOL) {
        for p in pool.iter_mut() {
            let h = hashmix(e, &mut hc);
            *p = mix(*p, h);
        }
    }
    let mut words = [0u32; 8];
    let mut hc = INIT_B;
    for (i, w) in words.iter_mut().enumerate() {
        let mut d = pool[i % POOL] ^ hc;
        hc = hc.wrapping_mul(MULT_B);
        d = d.wrapping_mul(hc);
        *w = d ^ (d >> XSHIFT);
    }
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = words[2 * i] as u64 | (words[2 * i + 1] as u64) << 32;
    }
    out
}

const PCG_MULT: u128 = 0x2360ED051FC65DA44385DF649FCCF645;

pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_u32: bool,
    buf_u32: u32,
}

impl Pcg64 {
    pub fn new(seed: u64) -> Pcg64 {
        let st = seed_state(seed);
        let init = (st[0] as u128) << 64 | st[1] as u128;
        let seq = (st[2] as u128) << 64 | st[3] as u128;
        let mut r = Pcg64 { state: 0, inc: (seq << 1) | 1, has_u32: false, buf_u32: 0 };
        r.step();
        r.state = r.state.wrapping_add(init);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let xored = ((self.state >> 64) as u64) ^ (self.state as u64);
        xored.rotate_right((self.state >> 122) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.has_u32 {
            self.has_u32 = false;
            return self.buf_u32;
        }
        let n = self.next_u64();
        self.has_u32 = true;
        self.buf_u32 = (n >> 32) as u32;
        n as u32
    }

    /// Uniform integer in `[0, max]` by masked rejection (NumPy's `random_interval`).
    pub fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        if max <= 0xffff_ffff {
            loop {
                let v = self.next_u32() as u64 & mask;
                if v <= max {
                    return v;
                }
            }
        }
        loop {
            let v = self.next_u64() & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// `permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<i32> {
        let mut a: Vec<i32> = (0..n as i32).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            a.swap(i, j);
        }
        a
    }
}
