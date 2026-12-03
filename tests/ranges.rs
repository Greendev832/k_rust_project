use k_rust_project::blocks::enumerate_blocks;

#[test]
fn even_split() {
    let bs = enumerate_blocks(0, 100, 10);
    assert_eq!(bs.len(), 10);
    assert!(bs.iter().all(|b| b.len() == 10));
    assert_eq!(bs[0].start, 0);
    assert_eq!(bs[9].end, 100);
}

#[test]
fn uneven_split() {
    let bs = enumerate_blocks(0, 103, 10);
    assert_eq!(bs.len(), 10);
    assert_eq!(bs.iter().map(|b| b.len()).sum::<u64>(), 103);
    for w in bs.windows(2) {
        assert_eq!(w[0].end, w[1].start);
        assert!((w[0].len() as i64 - w[1].len() as i64).abs() <= 1);
    }
}

#[test]
fn empty_range() {
    assert!(enumerate_blocks(10, 10, 5).is_empty());
}

#[test]
fn fewer_than_chunks() {
    let bs = enumerate_blocks(0, 3, 10);
    assert_eq!(bs.len(), 3);
    assert!(bs.iter().all(|b| b.len() == 1));
}

#[test]
fn range_boundaries_exact() {
    let bs = enumerate_blocks(1000, 1000 + 7777, 13);
    assert_eq!(bs.iter().map(|b| b.len()).sum::<u64>(), 7777);
    assert_eq!(bs[0].start, 1000);
    assert_eq!(bs.last().unwrap().end, 1000 + 7777);
}