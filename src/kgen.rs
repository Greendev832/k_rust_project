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
pub fn k_from_with_pool(mut pool: [u8; 256], t1: u64, t2: u64) -> [u8; 32] {
    xor_seed_int(&mut pool, t1, 0);
    xor_seed_int(&mut pool, t2, 4);
    let mut r = mod_n_minus_1(rc4_k_bytes(&pool));
    let mut carry = 1u16;
    for i in (0..32).rev() {
        let s = r[i] as u16 + carry;
        r[i] = (s & 0xFF) as u8;
        carry = s >> 8;
        if carry == 0 {
            break;
        }
    }
    r
}

pub fn decimal_to_bytes32(s: &str) -> [u8; 32] {
    let s = s.trim();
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
    use super::{build_pool_lcg, decimal_to_bytes32, k_from_with_pool};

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
}