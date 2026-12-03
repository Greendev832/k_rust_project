#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Block {
    pub start: u64,
    pub end: u64,
}

impl Block {
    pub fn len(&self) -> u64 {
        self.end - self.start
    }
}

/// Split `[range_start, range_end)` into `n_chunks` roughly equal blocks.
/// Every block is `[start, end)`. The last block may differ by at most 1.
pub fn enumerate_blocks(range_start: u64, range_end: u64, n_chunks: u64) -> Vec<Block> {
    let len = range_end.saturating_sub(range_start);
    if len == 0 {
        return Vec::new();
    }
    let n = n_chunks.max(1).min(len);
    let base = len / n;
    let extra = len % n;
    let mut out = Vec::with_capacity(n as usize);
    let mut cur = range_start;
    for i in 0..n {
        let size = base + if i < extra { 1 } else { 0 };
        out.push(Block { start: cur, end: cur + size });
        cur += size;
    }
    debug_assert_eq!(cur, range_end);
    out
}