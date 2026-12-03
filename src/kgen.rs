pub const N_MINUS_1: [u8; 32] = [
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe,
    0xba, 0xae, 0xdc, 0xe6, 0xaf, 0x48, 0xa0, 0x3b,
    0xbf, 0xd2, 0x5e, 0x8c, 0xd0, 0x36, 0x41, 0x40,
];

const M48: u64 = (1u64 << 48) - 1;
const MULT: u64 = 0x5DEE_CE66_D;
const ADD: u64 = 0xB;

#[inline(always)]
fn nxt26(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(MULT).wrapping_add(ADD) & M48;
    (*state >> (48 - 26)) as u32
}

#[inline(always)]
fn nxt27(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(MULT).wrapping_add(ADD) & M48;
    (*state >> (48 - 27)) as u32
}

#[inline]
pub fn build_pool_lcg(base_seed: u64) -> [u8; 256] {
    let seed = (base_seed << 8) ^ 1;
    let mut state = (seed ^ MULT) & M48;
    let mut pool = [0u8; 256];
    for i in 0..128 {
        let numerator = ((nxt26(&mut state) as u64) << 27) + (nxt27(&mut state) as u64);
        let t = (numerator >> 37) as u16;
        let b = t.to_be_bytes();
        pool[2 * i] = b[0];
        pool[2 * i + 1] = b[1];
    }
    pool
}

#[inline(always)]
fn xor_seed_int(pool: &mut [u8; 256], x: u64, at: usize) {
    let xi = x as u32;
    pool[at] ^= (xi & 0xFF) as u8;
    pool[at + 1] ^= ((xi >> 8) & 0xFF) as u8;
    pool[at + 2] ^= ((xi >> 16) & 0xFF) as u8;
    pool[at + 3] ^= ((xi >> 24) & 0xFF) as u8;
}

const fn identity_s() -> [u8; 256] {
    let mut s = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        s[i] = i as u8;
        i += 1;
    }
    s
}

const IDENTITY_S: [u8; 256] = identity_s();

macro_rules! ksa_step {
    ($s:expr, $j:expr, $i:expr, $kb:expr) => {{
        let i = $i;
        let jn = $j.wrapping_add(unsafe { *$s.get_unchecked(i) }).wrapping_add($kb);
        $j = jn;
        let j = jn as usize;
        unsafe {
            let a = *$s.get_unchecked(i);
            let b = *$s.get_unchecked(j);
            *$s.get_unchecked_mut(i) = b;
            *$s.get_unchecked_mut(j) = a;
        }
    }};
}

macro_rules! prga_step {
    ($s:expr, $pi:expr, $pj:expr) => {{
        $pi = $pi.wrapping_add(1);
        let pi = $pi as usize;
        $pj = $pj.wrapping_add(unsafe { *$s.get_unchecked(pi) });
        let pj = $pj as usize;
        unsafe {
            let a = *$s.get_unchecked(pi);
            let b = *$s.get_unchecked(pj);
            *$s.get_unchecked_mut(pi) = b;
            *$s.get_unchecked_mut(pj) = a;
            *$s.get_unchecked(a.wrapping_add(b) as usize)
        }
    }};
}

#[inline]
fn rc4_k_bytes(key: &[u8; 256]) -> [u8; 32] {
    let mut s = [0u8; 256];
    for i in 0..256 {
        s[i] = i as u8;
    }
    let mut j = 0usize;
    for i in 0..256 {
        j = (j + s[i] as usize + key[i] as usize) & 255;
        s.swap(i, j);
    }
    let mut out = [0u8; 32];
    let (mut pi, mut pj, mut idx) = (0usize, 0usize, 0usize);
    for n in 0..33 {
        pi = (pi + 1) & 255;
        pj = (pj + s[pi] as usize) & 255;
        s.swap(pi, pj);
        let b = s[(s[pi] as usize + s[pj] as usize) & 255];
        if n == 0 {
            continue;
        }
        out[idx] = b;
        idx += 1;
    }
    out
}

/// Four independent RC4 streams. Lanes share `pool` and `t1`; only `t2` differs.
/// A single core can overlap the four dependency chains.
#[inline(never)]
fn rc4_k_bytes4(pool: &[u8; 256], t1: u64, t2: [u64; 4]) -> [[u8; 32]; 4] {
    let t1b = (t1 as u32).to_le_bytes();
    let t2b = [
        (t2[0] as u32).to_le_bytes(),
        (t2[1] as u32).to_le_bytes(),
        (t2[2] as u32).to_le_bytes(),
        (t2[3] as u32).to_le_bytes(),
    ];

    let mut s0 = IDENTITY_S;
    let mut s1 = IDENTITY_S;
    let mut s2 = IDENTITY_S;
    let mut s3 = IDENTITY_S;
    let mut j0 = 0u8;
    let mut j1 = 0u8;
    let mut j2 = 0u8;
    let mut j3 = 0u8;

    for i in 0..4 {
        let kb = pool[i] ^ t1b[i];
        ksa_step!(&mut s0, j0, i, kb);
        ksa_step!(&mut s1, j1, i, kb);
        ksa_step!(&mut s2, j2, i, kb);
        ksa_step!(&mut s3, j3, i, kb);
    }
    for i in 4..8 {
        let b = pool[i];
        let o = i - 4;
        ksa_step!(&mut s0, j0, i, b ^ t2b[0][o]);
        ksa_step!(&mut s1, j1, i, b ^ t2b[1][o]);
        ksa_step!(&mut s2, j2, i, b ^ t2b[2][o]);
        ksa_step!(&mut s3, j3, i, b ^ t2b[3][o]);
    }
    for i in 8..256 {
        let kb = pool[i];
        ksa_step!(&mut s0, j0, i, kb);
        ksa_step!(&mut s1, j1, i, kb);
        ksa_step!(&mut s2, j2, i, kb);
        ksa_step!(&mut s3, j3, i, kb);
    }

    let mut o0 = [0u8; 32];
    let mut o1 = [0u8; 32];
    let mut o2 = [0u8; 32];
    let mut o3 = [0u8; 32];
    let (mut p0, mut q0) = (0u8, 0u8);
    let (mut p1, mut q1) = (0u8, 0u8);
    let (mut p2, mut q2) = (0u8, 0u8);
    let (mut p3, mut q3) = (0u8, 0u8);
    for n in 0..33 {
        let b0 = prga_step!(&mut s0, p0, q0);
        let b1 = prga_step!(&mut s1, p1, q1);
        let b2 = prga_step!(&mut s2, p2, q2);
        let b3 = prga_step!(&mut s3, p3, q3);
        if n == 0 {
            continue;
        }
        o0[n - 1] = b0;
        o1[n - 1] = b1;
        o2[n - 1] = b2;
        o3[n - 1] = b3;
    }
    [o0, o1, o2, o3]
}

/// Two lanes. On a 16-core part running every SMT thread, four lanes raise package power
/// and the sustained clocks fall. Two lanes hide the RC4 dependency with less port pressure.
#[inline(never)]
fn rc4_k_bytes2(pool: &[u8; 256], t1: u64, t2: [u64; 2]) -> [[u8; 32]; 2] {
    let t1b = (t1 as u32).to_le_bytes();
    let t2b = [(t2[0] as u32).to_le_bytes(), (t2[1] as u32).to_le_bytes()];

    let mut s0 = IDENTITY_S;
    let mut s1 = IDENTITY_S;
    let mut j0 = 0u8;
    let mut j1 = 0u8;

    for i in 0..4 {
        let kb = pool[i] ^ t1b[i];
        ksa_step!(&mut s0, j0, i, kb);
        ksa_step!(&mut s1, j1, i, kb);
    }
    for i in 4..8 {
        let b = pool[i];
        let o = i - 4;
        ksa_step!(&mut s0, j0, i, b ^ t2b[0][o]);
        ksa_step!(&mut s1, j1, i, b ^ t2b[1][o]);
    }
    for i in 8..256 {
        let kb = pool[i];
        ksa_step!(&mut s0, j0, i, kb);
        ksa_step!(&mut s1, j1, i, kb);
    }

    let mut o0 = [0u8; 32];
    let mut o1 = [0u8; 32];
    let (mut p0, mut q0) = (0u8, 0u8);
    let (mut p1, mut q1) = (0u8, 0u8);
    for n in 0..33 {
        let b0 = prga_step!(&mut s0, p0, q0);
        let b1 = prga_step!(&mut s1, p1, q1);
        if n == 0 {
            continue;
        }
        o0[n - 1] = b0;
        o1[n - 1] = b1;
    }
    [o0, o1]
}

#[inline]
fn mod_n_minus_1(bytes: [u8; 32]) -> [u8; 32] {
    if bytes < N_MINUS_1 {
        return bytes;
    }
    let mut r = [0u8; 32];
    let mut borrow = 0i16;
    for i in (0..32).rev() {
        let d = bytes[i] as i16 - N_MINUS_1[i] as i16 - borrow;
        if d < 0 {
            r[i] = (d + 256) as u8;
            borrow = 1;
        } else {
            r[i] = d as u8;
            borrow = 0;
        }
    }
    r
}

#[inline(always)]
fn finish_k(raw: [u8; 32]) -> [u8; 32] {
    let mut r = mod_n_minus_1(raw);
    let mut carry = 1u16;
    for i in (0..32).rev() {
        let sum = r[i] as u16 + carry;
        r[i] = (sum & 0xFF) as u8;
        carry = sum >> 8;
        if carry == 0 {
            break;
        }
    }
    r
}

#[inline(always)]
pub fn k_from_with_pool(mut pool: [u8; 256], t1: u64, t2: u64) -> [u8; 32] {
    xor_seed_int(&mut pool, t1, 0);
    xor_seed_int(&mut pool, t2, 4);
    finish_k(rc4_k_bytes(&pool))
}

#[inline(never)]
pub fn k_from_with_pool4(pool: &[u8; 256], t1: u64, t2: [u64; 4]) -> [[u8; 32]; 4] {
    let raw = rc4_k_bytes4(pool, t1, t2);
    [
        finish_k(raw[0]),
        finish_k(raw[1]),
        finish_k(raw[2]),
        finish_k(raw[3]),
    ]
}

#[inline(never)]
pub fn k_from_with_pool2(pool: &[u8; 256], t1: u64, t2: [u64; 2]) -> [[u8; 32]; 2] {
    let raw = rc4_k_bytes2(pool, t1, t2);
    [finish_k(raw[0]), finish_k(raw[1])]
}

pub fn decimal_to_bytes32(s: &str) -> [u8; 32] {
    let s = s.trim();
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        panic!("target is not a decimal integer: {s}");
    }
    let mut r = [0u8; 32];
    let mut digits: Vec<u8> = s.bytes().map(|b| b - b'0').collect();
    for pos in (0..32).rev() {
        let mut rem: u32 = 0;
        let mut q: Vec<u8> = Vec::with_capacity(digits.len());
        let mut started = false;
        for &d in &digits {
            let cur = rem * 10 + d as u32;
            let qb = (cur / 256) as u8;
            rem = cur % 256;
            if qb != 0 || started {
                q.push(qb);
                started = true;
            }
        }
        r[pos] = rem as u8;
        digits = q;
        if digits.is_empty() {
            break;
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::{
        build_pool_lcg, decimal_to_bytes32, k_from_with_pool, k_from_with_pool2, k_from_with_pool4,
    };
    use std::hint::black_box;

    #[test]
    fn known_k_vector() {
        let seed: u64 = 1_357_547_742_969_009;
        let t1: u64 = 1_357_547_742_973;
        let t2: u64 = 1_357_547_742_975;
        let pool = build_pool_lcg(seed);
        let k = k_from_with_pool(pool, t1, t2);
        let expected = decimal_to_bytes32(
            "77247748162685796795114933782076509477039801169580166410346076439798910650135",
        );
        assert_eq!(k, expected);
    }

    #[test]
    fn x4_matches_scalar() {
        let pool = build_pool_lcg(1_357_547_742_969_009);
        let t1 = 1_357_547_742_973u64;
        let samples = [
            1_357_547_742_975u64,
            1_357_547_742_976,
            0,
            u64::MAX,
            200,
            399,
        ];
        for base in samples {
            let t2 = [base, base.wrapping_add(1), base.wrapping_add(2), base.wrapping_add(3)];
            let got = k_from_with_pool4(&pool, t1, t2);
            for i in 0..4 {
                assert_eq!(got[i], k_from_with_pool(pool, t1, t2[i]), "t2={}", t2[i]);
            }
            let pair = k_from_with_pool2(&pool, t1, [t2[0], t2[1]]);
            assert_eq!(pair[0], k_from_with_pool(pool, t1, t2[0]));
            assert_eq!(pair[1], k_from_with_pool(pool, t1, t2[1]));
        }
    }

    #[test]
    #[ignore]
    fn speed_x4() {
        let pool = build_pool_lcg(1_357_547_742_969_009);
        let t1 = 1_357_547_742_973u64;
        let n = 1_600_000u64;
        let start = std::time::Instant::now();
        let mut acc = 0u8;
        for i in 0..n {
            let k = k_from_with_pool(pool, t1, t1.wrapping_add(i));
            acc ^= black_box(k)[0];
        }
        let scalar = start.elapsed();
        let start = std::time::Instant::now();
        let mut i = 0u64;
        while i < n {
            let t2 = [
                t1.wrapping_add(i),
                t1.wrapping_add(i + 1),
                t1.wrapping_add(i + 2),
                t1.wrapping_add(i + 3),
            ];
            let ks = k_from_with_pool4(&pool, t1, t2);
            for k in ks {
                acc ^= black_box(k)[0];
            }
            i += 4;
        }
        let wide = start.elapsed();
        let start = std::time::Instant::now();
        let mut i = 0u64;
        while i < n {
            let ks = k_from_with_pool2(&pool, t1, [t1.wrapping_add(i), t1.wrapping_add(i + 1)]);
            for k in ks {
                acc ^= black_box(k)[0];
            }
            i += 2;
        }
        let two = start.elapsed();
        black_box(acc);
        eprintln!(
            "scalar {:.2} M/s | x2 {:.2} M/s ({:.2}x) | x4 {:.2} M/s ({:.2}x)",
            n as f64 / scalar.as_secs_f64() / 1e6,
            n as f64 / two.as_secs_f64() / 1e6,
            scalar.as_secs_f64() / two.as_secs_f64(),
            n as f64 / wide.as_secs_f64() / 1e6,
            scalar.as_secs_f64() / wide.as_secs_f64()
        );
    }
}