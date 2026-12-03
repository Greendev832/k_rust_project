use rayon::prelude::*;
use k_rust_project::blocks::{enumerate_blocks, Block};
use k_rust_project::checkpoint::{
    ensure_target_progress, mark_target_completed_if_complete, record_blocks_done,
    spawn_flusher, Checkpoint, SharedCheckpoint,
};
use k_rust_project::gpu::{self, GpuCtx};
use k_rust_project::kgen;
use k_rust_project::lock::InstanceLock;
use k_rust_project::monitor::MemoryMonitor;
use k_rust_project::result::{ResultWriter, RESULT_FILE};
use serde::Deserialize;
use k_rust_project::signal;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

const LOG_INTERVAL_SECS: u64 = 60;
const BATCH_SIZE: usize = 2_000_000;
const _: () = assert!(BATCH_SIZE % 2 == 0);
const MEM_LIMIT_MB: u64 = 8 * 1024;

#[derive(Debug, Deserialize)]
struct TargetEntry {
    label: String,
    time: u64,
    target: Vec<serde_json::Value>,
    #[serde(default)]
    speed: u8,
    backtime: u64
}

fn load_targets(path: &str) -> Vec<(String, u64, Vec<[u8; 32]>, u8, u64)> {
    let data = std::fs::read_to_string(path).expect("failed to read tar_addresses.json");
    let entries: Vec<TargetEntry> =
        serde_json::from_str(&data).expect("failed to parse tar_addresses.json");
    entries
        .into_iter()
        .map(|e| {
            let targets: Vec<[u8; 32]> = e
                .target
                .iter()
                .map(|v| {
                    let s = match v {
                        serde_json::Value::Number(n) => n.to_string(),
                        serde_json::Value::String(s) => s.clone(),
                        _ => panic!("target entries must be numbers or strings"),
                    };
                    kgen::decimal_to_bytes32(&s)
                })
                .collect();
            (e.label, e.time, targets, e.speed, e.backtime)
        })
        .collect()
}

struct GpuBatch {
    block_start: u64,
    /// True for the final batch of a block (all k for this block have been sent).
    is_last: bool,
    /// True if the CPU abandoned the block midway (memory/stop). GPU treats it as Failed.
    abandoned: bool,
    scalars: Vec<u8>,
    ks: Vec<[u8; 32]>,
}

struct GpuResult {
    k: [u8; 32],
    r: [u8; 32],
    persisted: bool,
}

struct ScanJob {
    out: Vec<u8>,
    count: usize,
    ks: Vec<[u8; 32]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockStatus {
    Ok,
    GpuFailed,
    Abandoned,
}

struct GpuWorkerOut {
    processed: u64,
    unrecoverable: bool,
}

#[allow(clippy::too_many_arguments)]
fn flush_progress(
    delta: u64,
    progress: &AtomicU64,
    last_log: &AtomicU64,
    start: Instant,
    total_base: u64,
    blocks_done: u64,
    blocks_total: u64,
) {
    if delta > 0 {
        progress.fetch_add(delta, Ordering::Relaxed);
    }
    let slot = start.elapsed().as_secs() / LOG_INTERVAL_SECS;
    if slot == 0 {
        return;
    }
    loop {
        let logged = last_log.load(Ordering::Relaxed);
        if slot <= logged {
            break;
        }
        if last_log
            .compare_exchange(logged, slot, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            let session = progress.load(Ordering::Relaxed);
            let elapsed = start.elapsed();
            let rate = session as f64 / elapsed.as_secs_f64();
            let pct = if blocks_total > 0 {
                (blocks_done as f64 / blocks_total as f64) * 100.0
            } else {
                0.0
            };
            println!(
                "  [progress] session={} total={} | blocks {}/{} ({:.1}%) | {:?} | {:.0}/s",
                session,
                total_base + session,
                blocks_done,
                blocks_total,
                pct,
                elapsed,
                rate
            );
            break;
        }
    }
}

struct CorePlan {
    /// One logical CPU per physical core. RC4 stays off the sibling thread.
    worker_cpu: Vec<usize>,
    /// Sibling CPUs reserved for each GPU lane. Empty when topology is unknown.
    lane_cpus: Vec<Vec<usize>>,
}

fn core_plan(nlanes: usize) -> CorePlan {
    #[cfg(target_os = "linux")]
    {
        let groups = physical_core_cpus();
        let mut lane_cpus: Vec<Vec<usize>> = groups
            .iter()
            .rev()
            .filter(|g| g.len() >= 2)
            .take(nlanes)
            .map(|g| vec![g[1]])
            .collect();
        if lane_cpus.len() == nlanes && !groups.is_empty() {
            lane_cpus.reverse();
            return CorePlan {
                worker_cpu: groups.iter().map(|g| g[0]).collect(),
                lane_cpus,
            };
        }
    }
    let _ = nlanes;
    CorePlan {
        worker_cpu: Vec::new(),
        lane_cpus: Vec::new(),
    }
}

/// Logical CPUs of one physical core, in CPU-id order. The first runs RC4.
/// The second stays free so a lane can wake without preempting that RC4.
#[cfg(target_os = "linux")]
fn physical_core_cpus() -> Vec<Vec<usize>> {
    let mut map: std::collections::BTreeMap<(String, String), Vec<usize>> =
        std::collections::BTreeMap::new();
    let Ok(cpus) = std::fs::read_dir("/sys/devices/system/cpu") else {
        return Vec::new();
    };
    for ent in cpus.flatten() {
        let name = ent.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("cpu") || !name[3..].bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(id) = name[3..].parse::<usize>() else {
            continue;
        };
        let core = std::fs::read_to_string(ent.path().join("topology/core_id"));
        let pkg = std::fs::read_to_string(ent.path().join("topology/physical_package_id"));
        if let (Ok(core), Ok(pkg)) = (core, pkg) {
            map.entry((pkg.trim().to_owned(), core.trim().to_owned()))
                .or_default()
                .push(id);
        }
    }
    let mut groups: Vec<Vec<usize>> = map.into_values().collect();
    for g in &mut groups {
        g.sort_unstable();
    }
    groups
}

fn pin_current(cpus: &[usize]) {
    #[cfg(target_os = "linux")]
    unsafe {
        if cpus.is_empty() {
            return;
        }
        let mut set = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in cpus {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpus;
    }
}

/// One RC4 worker per physical core, pinned to that core's first thread.
/// SMT plus a second RC4 shares the same store ports and lowers the clocks.
fn init_worker_threads(worker_cpus: &[usize]) -> usize {
    let n = if worker_cpus.is_empty() {
        physical_core_count()
    } else {
        worker_cpus.len()
    };
    let built = if worker_cpus.is_empty() {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global()
    } else {
        let cpus = worker_cpus.to_vec();
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .spawn_handler(move |thread| {
                let cpu = cpus.get(thread.index()).copied();
                std::thread::Builder::new().spawn(move || {
                    if let Some(cpu) = cpu {
                        pin_current(&[cpu]);
                    }
                    thread.run();
                })?;
                Ok(())
            })
            .build_global()
    };
    match built {
        Ok(()) => n,
        Err(_) => rayon::current_num_threads(),
    }
}

fn physical_core_count() -> usize {
    #[cfg(target_os = "linux")]
    {
        let mut ids = std::collections::BTreeSet::new();
        let Ok(cpus) = std::fs::read_dir("/sys/devices/system/cpu") else {
            return logical_cpus();
        };
        for ent in cpus.flatten() {
            let name = ent.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("cpu") || !name[3..].bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            let core = std::fs::read_to_string(ent.path().join("topology/core_id"));
            let pkg = std::fs::read_to_string(ent.path().join("topology/physical_package_id"));
            if let (Ok(core), Ok(pkg)) = (core, pkg) {
                ids.insert((pkg.trim().to_owned(), core.trim().to_owned()));
            }
        }
        if ids.is_empty() {
            logical_cpus()
        } else {
            ids.len()
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        logical_cpus()
    }
}

fn logical_cpus() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn x_buckets(targets: &[[u8; 32]]) -> [Vec<[u8; 32]>; 256] {
    let mut buckets: [Vec<[u8; 32]>; 256] = std::array::from_fn(|_| Vec::new());
    for t in targets {
        buckets[t[0] as usize].push(*t);
    }
    buckets
}

fn for_each_x_hit(out: &[u8], count: usize, buckets: &[Vec<[u8; 32]>; 256], mut f: impl FnMut(usize, [u8; 32])) {
    let n = count.min(out.len() / 33);
    for i in 0..n {
        let start = i * 33 + 1;
        let bucket = &buckets[out[start] as usize];
        if bucket.is_empty() {
            continue;
        }
        let r = &out[start..start + 32];
        if let Some(t) = bucket.iter().find(|t| t.as_slice() == r) {
            f(i, *t);
        }
    }
}

fn take_recycled<T>(rx: &Mutex<mpsc::Receiver<Vec<T>>>, cap: usize) -> Vec<T> {
    if let Ok(guard) = rx.lock() {
        if let Ok(mut v) = guard.try_recv() {
            v.clear();
            if v.capacity() < cap {
                v.reserve(cap);
            }
            return v;
        }
    }
    Vec::with_capacity(cap)
}

fn spawn_gpu_lane(
    gpu: Arc<GpuCtx>,
    batch_rx: mpsc::Receiver<GpuBatch>,
    block_tx: mpsc::SyncSender<(u64, BlockStatus)>,
    match_tx: mpsc::Sender<GpuResult>,
    target_r: Vec<[u8; 32]>,
    label: Arc<String>,
    rw: Arc<ResultWriter>,
    scalar_tx: mpsc::SyncSender<Vec<u8>>,
    ks_tx: mpsc::SyncSender<Vec<[u8; 32]>>,
    lane_cpus: Vec<usize>,
) -> std::thread::JoinHandle<GpuWorkerOut> {
    std::thread::spawn(move || {
        pin_current(&lane_cpus);
        // One spare pubkey buffer: the next multiply runs while this batch is compared.
        // The compare is a first-byte filter plus a full 32-byte check on the few that pass.
        let (job_tx, job_rx) = mpsc::sync_channel::<ScanJob>(1);
        let (buf_tx, buf_rx) = mpsc::sync_channel::<Vec<u8>>(1);
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let _ = buf_tx.send(vec![0u8; BATCH_SIZE * 33]);
        let scan_tx = match_tx.clone();
        let ks_back = ks_tx.clone();
        let scanner_cpus = lane_cpus.clone();
        let scanner = std::thread::spawn(move || {
            pin_current(&scanner_cpus);
            let buckets = x_buckets(&target_r);
            while let Ok(job) = job_rx.recv() {
                let ks = job.ks;
                let count = job.count;
                for_each_x_hit(&job.out, count, &buckets, |i, r_arr| {
                    let k_arr = ks[i];
                    let persisted = rw.persist(&label, &k_arr, &r_arr);
                    let _ = scan_tx.send(GpuResult {
                        k: k_arr,
                        r: r_arr,
                        persisted,
                    });
                });
                let _ = ks_back.try_send(ks);
                let _ = buf_tx.send(job.out);
                let _ = done_tx.send(());
            }
        });

        let mut out_buf = vec![0u8; BATCH_SIZE * 33];
        let mut processed: u64 = 0;
        let mut submitted: u64 = 0;
        let mut finished: u64 = 0;
        let mut open: HashMap<u64, bool> = HashMap::new();
        let mut unrecoverable = false;

        loop {
            let mut batch = match batch_rx.recv() {
                Ok(b) => b,
                Err(_) => break,
            };
            while done_rx.try_recv().is_ok() {
                finished += 1;
            }
            let block_start = batch.block_start;
            let is_last = batch.is_last;
            let abandoned = batch.abandoned;
            let mut gpu_failed = open.get(&block_start).copied().unwrap_or(false);
            let count = batch.ks.len();
            if count > 0 {
                let scalars_ok = count.checked_mul(32) == Some(batch.scalars.len());
                let out_bytes = count.checked_mul(33);
                if !scalars_ok || out_bytes.is_none() {
                    eprintln!(
                        "WARNING: malformed GPU batch on block {block_start} (count={count})"
                    );
                    gpu_failed = true;
                } else {
                    let need = out_bytes.unwrap();
                    if out_buf.len() < need {
                        out_buf.resize(need, 0);
                    }
                    let mut ret = gpu.mul_batch(batch.scalars.as_ptr(), count, out_buf.as_mut_ptr());
                    if ret != 0 {
                        eprintln!(
                            "WARNING: GPU batch failed (ret={ret}) on block {block_start} — retrying"
                        );
                        ret = gpu.mul_batch(batch.scalars.as_ptr(), count, out_buf.as_mut_ptr());
                    }
                    if ret != 0 {
                        eprintln!(
                            "WARNING: GPU batch failed (ret={ret}) on block {block_start}"
                        );
                        gpu_failed = true;
                        if !gpu.maybe_recover() {
                            unrecoverable = true;
                        }
                    } else {
                        gpu.report_success();
                        let filled = std::mem::take(&mut out_buf);
                        if job_tx
                            .send(ScanJob {
                                out: filled,
                                count,
                                ks: std::mem::take(&mut batch.ks),
                            })
                            .is_err()
                        {
                            unrecoverable = true;
                        } else {
                            submitted += 1;
                            match buf_rx.recv() {
                                Ok(buf) => out_buf = buf,
                                Err(_) => unrecoverable = true,
                            }
                        }
                    }
                }
                processed += count as u64;
            }
            if batch.scalars.capacity() > 0 {
                let _ = scalar_tx.try_send(std::mem::take(&mut batch.scalars));
            }
            if batch.ks.capacity() > 0 {
                let _ = ks_tx.try_send(std::mem::take(&mut batch.ks));
            }

            if is_last && !unrecoverable {
                // The block is recorded only after this batch's matches are on disk.
                while finished < submitted {
                    if done_rx.recv().is_err() {
                        unrecoverable = true;
                        break;
                    }
                    finished += 1;
                }
            }
            if unrecoverable {
                open.insert(block_start, true);
                break;
            }
            if is_last {
                open.remove(&block_start);
                let st = if gpu_failed {
                    BlockStatus::GpuFailed
                } else if abandoned {
                    BlockStatus::Abandoned
                } else {
                    BlockStatus::Ok
                };
                let _ = block_tx.send((block_start, st));
            } else {
                open.insert(block_start, gpu_failed);
            }
        }

        drop(job_tx);
        let _ = scanner.join();
        for (block, gpu_failed) in open.drain() {
            let st = if gpu_failed {
                BlockStatus::GpuFailed
            } else {
                BlockStatus::Abandoned
            };
            let _ = block_tx.send((block, st));
        }
        GpuWorkerOut {
            processed,
            unrecoverable,
        }
    })
}

fn main() {
    let _lock = match InstanceLock::acquire() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            return;
        }
    };

    let gpu = match GpuCtx::new() {
        Ok(g) => Arc::new(g),
        Err(e) => {
            eprintln!("ERROR: GPU init failed: {}", e);
            return;
        }
    };

    println!("=== GPU self-test ===");
    if !gpu::self_test(&gpu) {
        eprintln!("ERROR: GPU self-test FAILED — aborting");
        return;
    }
    println!("INFO: GPU self-test PASSED\n");

    // Two calls still leave SMs idle during each call's copy. A third call
    // keeps a kernel resident through that gap. Same device, same multiply.
    let mut extra_gpus = Vec::new();
    for n in 2..=3 {
        match gpu.another() {
            Ok(g) => extra_gpus.push(Arc::new(g)),
            Err(e) => {
                eprintln!(
                    "WARNING: GPU context {n} unavailable ({e}) — {} lane(s)",
                    1 + extra_gpus.len()
                );
                break;
            }
        }
    }

    let targets = load_targets("tar_addresses.json");
    let lane_count = 1 + extra_gpus.len();
    let plan = core_plan(lane_count);
    let thread_count = init_worker_threads(&plan.worker_cpu);
    if plan.lane_cpus.is_empty() {
        println!(
            "INFO: Rayon threads: {} (physical cores), GPU lanes: {}",
            thread_count, lane_count
        );
    } else {
        println!(
            "INFO: Rayon threads: {} (one per core), GPU lanes: {}, lane cpus: {:?}",
            thread_count, lane_count, plan.lane_cpus
        );
    }

    let cp_initial = Checkpoint::load();
    if cp_initial.current.is_some() || !cp_initial.completed_labels.is_empty() {
        println!(
            "INFO: resuming — {} completed target(s), current={:?}, cumulative computed={}",
            cp_initial.completed_labels.len(),
            cp_initial.current.as_ref().map(|c| &c.label),
            cp_initial.total_computed,
        );
    } else {
        println!("INFO: fresh start (no checkpoint)");
    }
    let shared_cp = SharedCheckpoint::new(cp_initial);
    let flusher = spawn_flusher(Arc::clone(&shared_cp));
    // install_signals(Arc::clone(&shared_cp));
    signal::install(Arc::clone(&shared_cp));

    let mem = MemoryMonitor::new(MEM_LIMIT_MB);
    let mem_handle = mem.spawn();

    let result_writer = Arc::new(ResultWriter::new(RESULT_FILE));
    let mut stopped_early = false;

    for (label, end_time, target_r, speed, backtime) in targets {
        if shared_cp.should_stop() {
            break;
        }
        if shared_cp.snapshot().completed_labels.contains(&label) {
            println!("=== Skipping (already completed): {} ===", label);
            continue;
        }

        println!("=== Processing: {} ===", label);
        let label_arc = Arc::new(label.clone());

        let temp_ms: u64 = backtime * 60 * 1000;
        let t1_start: u64 = 10;
        let t1_end: u64 = 110;
        let (t2_start, t2_end) = if speed == 1 {
            (20u64, 100u64)
        } else {
            (200u64, 400u64)
        };
        let start_time_base = end_time - temp_ms;
        let start = Instant::now();

        let start_usize = start_time_base as usize;
        let end_usize = end_time as usize;
        let range_len = end_usize.saturating_sub(start_usize) as u64;
        if range_len == 0 {
            println!("  WARNING: empty range for this target, skipping\n");
            continue;
        }

        let n_chunks = (thread_count as u64 * 8).min(range_len).max(1);
        let blocks = Arc::new(enumerate_blocks(start_time_base, end_time, n_chunks));
        let blocks_total = blocks.len() as u64;

        let seed_to_k_factor = 1000u64 * (t1_end - t1_start) * (t2_end - t2_start);

        let (resumed, was_resumed) = ensure_target_progress(
            &shared_cp,
            &label,
            start_time_base,
            end_time,
            n_chunks,
        );
        if was_resumed {
            println!(
                "  resuming: {}/{} block(s) done ({:.1}%)",
                resumed.total(),
                blocks_total,
                (resumed.total() as f64 / blocks_total as f64) * 100.0,
            );
        }
        shared_cp.mark_dirty();
        shared_cp.flush_if_dirty();

        let resumed_arc = Arc::new(resumed);

        // One batch is 128MB. Depth 6 keeps three lanes fed without holding gigabytes.
        let (batch_tx, batch_rx) = mpsc::sync_channel::<GpuBatch>(6);
        // Matches are rare. An unbounded channel cannot stall the GPU thread
        // while the main thread is still joining it.
        let (match_tx, match_rx) = mpsc::channel::<GpuResult>();
        let (block_tx, block_rx) = mpsc::sync_channel::<(u64, BlockStatus)>(4096);

        let mut lanes: Vec<Arc<GpuCtx>> = vec![Arc::clone(&gpu)];
        lanes.extend(extra_gpus.iter().cloned());
        let nlanes = lanes.len();
        let mut lane_tx = Vec::with_capacity(nlanes);
        let mut lane_rx = Vec::with_capacity(nlanes);
        for _ in 0..nlanes {
            let (tx, rx) = mpsc::sync_channel::<GpuBatch>(2);
            lane_tx.push(tx);
            lane_rx.push(rx);
        }
        let router = std::thread::spawn(move || {
            let mut assign: HashMap<u64, usize> = HashMap::new();
            let mut next_lane = 0usize;
            while let Ok(batch) = batch_rx.recv() {
                let lane = if let Some(&lane) = assign.get(&batch.block_start) {
                    lane
                } else {
                    let lane = next_lane % nlanes;
                    next_lane = next_lane.wrapping_add(1);
                    assign.insert(batch.block_start, lane);
                    lane
                };
                if batch.is_last {
                    assign.remove(&batch.block_start);
                }
                if lane_tx[lane].send(batch).is_err() {
                    break;
                }
            }
        });
        // Reuse the 64MB scalar and key buffers. A fresh allocation faults
        // 128MB per batch and leaves a lane with nothing to multiply.
        let (scalar_tx, scalar_rx) = mpsc::sync_channel::<Vec<u8>>(16);
        let (ks_tx, ks_rx) = mpsc::sync_channel::<Vec<[u8; 32]>>(16);
        let scalar_rx = Arc::new(Mutex::new(scalar_rx));
        let ks_rx = Arc::new(Mutex::new(ks_rx));
        let mut gpu_handles = Vec::with_capacity(nlanes);
        for (lane_i, (lane_gpu, rx)) in lanes.into_iter().zip(lane_rx).enumerate() {
            let lane_cpus = plan.lane_cpus.get(lane_i).cloned().unwrap_or_default();
            gpu_handles.push(spawn_gpu_lane(
                lane_gpu,
                rx,
                block_tx.clone(),
                match_tx.clone(),
                target_r.clone(),
                Arc::clone(&label_arc),
                Arc::clone(&result_writer),
                scalar_tx.clone(),
                ks_tx.clone(),
                lane_cpus,
            ));
        }
        drop(block_tx);
        drop(match_tx);

        let progress = Arc::new(AtomicU64::new(0));
        let last_log = Arc::new(AtomicU64::new(0));
        let blocks_done = Arc::new(AtomicU64::new(resumed_arc.total()));
        let progress_start = start;
        let total_base = shared_cp.snapshot().total_computed;

        let batch_tx_ref = &batch_tx;
        let progress_ref = &progress;
        let last_log_ref = &last_log;
        let blocks_done_ref = &blocks_done;
        let resumed_ref = Arc::clone(&resumed_arc);
        let cp_for_stop = Arc::clone(&shared_cp);
        let mem_ref = Arc::clone(&mem);

        let cp_apply = Arc::clone(&shared_cp);
        let label_apply = label.clone();
        let blocks_done_apply = Arc::clone(&blocks_done);
        let apply_handle = std::thread::spawn(move || -> (u64, u64, u64) {
            let mut ok_count = 0u64;
            let mut gpu_fail = 0u64;
            let mut abandoned = 0u64;
            for (block_start, status) in block_rx {
                match status {
                    BlockStatus::Ok => {
                        record_blocks_done(&cp_apply, &label_apply, &[block_start]);
                        ok_count += 1;
                        blocks_done_apply.fetch_add(1, Ordering::Relaxed);
                    }
                    BlockStatus::GpuFailed => gpu_fail += 1,
                    BlockStatus::Abandoned => abandoned += 1,
                }
            }
            (ok_count, gpu_fail, abandoned)
        });

        let total_count: u64 = blocks
            .par_iter()
            .map(|b: &Block| -> u64 {
                if cp_for_stop.should_stop() || mem_ref.is_over() {
                    return 0;
                }
                if resumed_ref.contains(b.start) {
                    return 0;
                }

                let mut local: u64 = 0;
                let mut unflushed: u64 = 0;
                let mut scalars: Vec<u8> = take_recycled(&scalar_rx, BATCH_SIZE * 32);
                let mut ks: Vec<[u8; 32]> = take_recycled(&ks_rx, BATCH_SIZE);

                let seeds_in_block = b.end - b.start;
                let Some(total_k_in_block) = seeds_in_block.checked_mul(seed_to_k_factor) else {
                    eprintln!("ERROR: k count overflow for block {}", b.start);
                    return 0;
                };
                let mut sent_k: u64 = 0;
                let mut abandoned = false;

                // Every timestamp in the block is a seed base. `total_k_in_block`
                // counts exactly these iterations.
                'outer: for ts in b.start..b.end {
                    for seed_temp in 0..1000u64 {
                        let seed = ts.wrapping_mul(1000).wrapping_add(seed_temp);
                        let base_pool = kgen::build_pool_lcg(seed);
                        for t1_off in t1_start..t1_end {
                            let t1 = ts.wrapping_add(t1_off);
                            let mut t2_off = t2_start;
                            while t2_off < t2_end {
                                if local % (BATCH_SIZE as u64 * 10) == 0
                                    && (mem_ref.is_over() || cp_for_stop.should_stop())
                                {
                                    abandoned = true;
                                    break 'outer;
                                }
                                let mut emit = |k: [u8; 32]| -> bool {
                                    scalars.extend_from_slice(&k);
                                    ks.push(k);
                                    local += 1;
                                    unflushed += 1;
                                    if ks.len() >= BATCH_SIZE {
                                        sent_k += ks.len() as u64;
                                        let is_last = sent_k == total_k_in_block;
                                        let batch = GpuBatch {
                                            block_start: b.start,
                                            is_last,
                                            abandoned: false,
                                            scalars: std::mem::take(&mut scalars),
                                            ks: std::mem::take(&mut ks),
                                        };
                                        scalars = take_recycled(&scalar_rx, BATCH_SIZE * 32);
                                        ks = take_recycled(&ks_rx, BATCH_SIZE);
                                        flush_progress(
                                            unflushed,
                                            progress_ref,
                                            last_log_ref,
                                            progress_start,
                                            total_base,
                                            blocks_done_ref.load(Ordering::Relaxed),
                                            blocks_total,
                                        );
                                        unflushed = 0;
                                        if batch_tx_ref.send(batch).is_err() {
                                            return false;
                                        }
                                    }
                                    true
                                };
                                if t2_end - t2_off >= 2 {
                                    let produced = kgen::k_from_with_pool2(
                                        &base_pool,
                                        t1,
                                        [
                                            t1.wrapping_add(t2_off),
                                            t1.wrapping_add(t2_off + 1),
                                        ],
                                    );
                                    t2_off += 2;
                                    for k in produced {
                                        if !emit(k) {
                                            return local;
                                        }
                                    }
                                } else {
                                    let k = kgen::k_from_with_pool(
                                        base_pool,
                                        t1,
                                        t1.wrapping_add(t2_off),
                                    );
                                    t2_off += 1;
                                    if !emit(k) {
                                        return local;
                                    }
                                }
                            }
                        }
                    }
                }

                if abandoned {
                    if sent_k > 0 || !ks.is_empty() {
                        let batch = GpuBatch {
                            block_start: b.start,
                            is_last: true,
                            abandoned: true,
                            scalars: std::mem::take(&mut scalars),
                            ks: std::mem::take(&mut ks),
                        };
                        let _ = batch_tx_ref.send(batch);
                    }
                    flush_progress(
                        unflushed,
                        progress_ref,
                        last_log_ref,
                        progress_start,
                        total_base,
                        blocks_done_ref.load(Ordering::Relaxed),
                        blocks_total,
                    );
                    return local;
                }

                if !ks.is_empty() || sent_k != total_k_in_block {
                    if !ks.is_empty() {
                        sent_k += ks.len() as u64;
                    }
                    let complete = sent_k == total_k_in_block;
                    if !complete {
                        eprintln!(
                            "ERROR: block {} produced {} k, expected {}",
                            b.start, sent_k, total_k_in_block
                        );
                    }
                    let batch = GpuBatch {
                        block_start: b.start,
                        is_last: true,
                        abandoned: !complete,
                        scalars: std::mem::take(&mut scalars),
                        ks: std::mem::take(&mut ks),
                    };
                    if batch_tx_ref.send(batch).is_err() {
                        flush_progress(
                            unflushed,
                            progress_ref,
                            last_log_ref,
                            progress_start,
                            total_base,
                            blocks_done_ref.load(Ordering::Relaxed),
                            blocks_total,
                        );
                        return local;
                    }
                }
                flush_progress(
                    unflushed,
                    progress_ref,
                    last_log_ref,
                    progress_start,
                    total_base,
                    blocks_done_ref.load(Ordering::Relaxed),
                    blocks_total,
                );
                local
            })
            .sum();

        drop(batch_tx);

        let mut gpu_out = GpuWorkerOut {
            processed: 0,
            unrecoverable: false,
        };
        for handle in gpu_handles {
            match handle.join() {
                Ok(part) => {
                    gpu_out.processed += part.processed;
                    gpu_out.unrecoverable |= part.unrecoverable;
                }
                Err(_) => {
                    let _ = router.join();
                    let _ = apply_handle.join();
                    eprintln!("ERROR: GPU worker panicked — flushing checkpoint and exiting");
                    shared_cp.mark_dirty();
                    shared_cp.flush_if_dirty();
                    std::process::exit(1);
                }
            }
        }
        let _ = router.join();
        let (ok_blocks, gpu_fail_blocks, abandoned_blocks) = match apply_handle.join() {
            Ok(v) => v,
            Err(_) => {
                eprintln!("ERROR: checkpoint thread panicked — flushing and exiting");
                shared_cp.mark_dirty();
                shared_cp.flush_if_dirty();
                std::process::exit(1);
            }
        };

        let mut found = 0usize;
        for res in match_rx.iter() {
            found += 1;
            println!(
                "  MATCH found: k={} r={} (persisted={})",
                hex::encode(res.k),
                hex::encode(res.r),
                res.persisted
            );
            if !res.persisted {
                if result_writer.persist(&label, &res.k, &res.r) {
                    println!("    recovered on retry");
                } else {
                    eprintln!(
                        "ERROR: unrecoverable match loss (k={})",
                        hex::encode(res.k)
                    );
                }
            }
        }
        if found == 0 {
            println!("  no match found");
        }

        let elapsed = start.elapsed();
        let secs = elapsed.as_secs_f64();
        println!(
            "  cpu={} gpu={} ok_blocks={} gpu_failed={} abandoned={}",
            total_count, gpu_out.processed, ok_blocks, gpu_fail_blocks, abandoned_blocks
        );
        println!(
            "  elapsed {:?} | {:.0}/s",
            elapsed,
            if secs > 0.0 {
                gpu_out.processed as f64 / secs
            } else {
                0.0
            }
        );

        if gpu_out.unrecoverable || gpu_fail_blocks > 0 {
            eprintln!(
                "ERROR: '{}' had {} GPU-failed block(s) — NOT marking completed",
                label, gpu_fail_blocks
            );
            shared_cp.mark_dirty();
            shared_cp.flush_if_dirty();
            std::process::exit(1);
        }

        let done_now = shared_cp
            .snapshot()
            .current
            .as_ref()
            .filter(|p| p.label == label)
            .map(|p| p.completed.total())
            .unwrap_or(0);

        if abandoned_blocks == 0 && done_now == blocks_total {
            // Previous runs never added this target's k count; add it once, in full.
            let new_k = range_len.saturating_mul(seed_to_k_factor);
            let ok = mark_target_completed_if_complete(&shared_cp, &label, new_k, blocks_total);
            if !ok || !shared_cp.flush_if_dirty() {
                eprintln!("ERROR: failed to persist completion of '{}'", label);
                shared_cp.mark_dirty();
                shared_cp.flush_if_dirty();
                std::process::exit(1);
            }
            println!("  target '{}' completed\n", label);
            if mem.is_over() {
                eprintln!("WARNING: memory over limit — graceful restart");
                std::process::exit(75);
            }
            if shared_cp.should_stop() {
                stopped_early = true;
                break;
            }
        } else if mem.is_over() || shared_cp.should_stop() {
            eprintln!(
                "INFO: '{}' paused at {}/{} block(s) — resume will continue",
                label, done_now, blocks_total
            );
            shared_cp.mark_dirty();
            shared_cp.flush_if_dirty();
            if mem.is_over() {
                eprintln!("WARNING: memory over limit — graceful restart");
                std::process::exit(75);
            }
            stopped_early = true;
            break;
        } else {
            eprintln!(
                "ERROR: '{}' incomplete ({}/{} blocks, abandoned={}) — exiting for restart",
                label, done_now, blocks_total, abandoned_blocks
            );
            shared_cp.mark_dirty();
            shared_cp.flush_if_dirty();
            std::process::exit(1);
        }
    }

    shared_cp.request_stop();
    let _ = flusher.join();
    mem.stop();
    let _ = mem_handle.join();

    if stopped_early {
        println!(
            "INFO: stopped early. total_computed={}",
            shared_cp.snapshot().total_computed
        );
    } else {
        println!(
            "INFO: all targets processed. total_computed={}",
            shared_cp.snapshot().total_computed
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn target_integer_keeps_all_digits() {
        let raw = "73367080099344083293992746835864818055288105393289750662136480888952169315241";
        let v: serde_json::Value = serde_json::from_str(raw).unwrap();
        let s = match v {
            serde_json::Value::Number(n) => n.to_string(),
            _ => panic!("expected number"),
        };
        assert_eq!(s, raw);
        let bytes = crate::kgen::decimal_to_bytes32(&s);
        assert_ne!(bytes, [0u8; 32]);
    }

    #[test]
    fn x_hit_finds_only_exact_target() {
        let target = [0x11u8; 32];
        let mut near = target;
        near[31] = 0x22;
        let other = [0x33u8; 32];
        let buckets = super::x_buckets(&[target]);
        let mut out = vec![0u8; 33 * 3];
        out[1..33].copy_from_slice(&near);
        out[33] = 0x02;
        out[34..66].copy_from_slice(&target);
        out[67..99].copy_from_slice(&other);
        let mut hits = Vec::new();
        super::for_each_x_hit(&out, 3, &buckets, |i, r| hits.push((i, r)));
        assert_eq!(hits, vec![(1, target)]);
    }

    #[test]
    fn k_count_matches_seed_factor() {
        let t1_start = 10u64;
        let t1_end = 110u64;
        let (t2_start, t2_end) = (20u64, 100u64);
        let factor = 1000 * (t1_end - t1_start) * (t2_end - t2_start);
        let (start, end) = (1_000u64, 1_003u64);
        let mut n = 0u64;
        for _ts in start..end {
            for _seed_temp in 0..1000u64 {
                for _t1 in t1_start..t1_end {
                    for _t2 in t2_start..t2_end {
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, (end - start) * factor);
    }
}