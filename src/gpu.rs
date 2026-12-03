use crate::ffi::*;
use std::ffi::CStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub struct GpuCtx {
    inner: Mutex<*mut ufsecp_gpu_ctx>,
    backend_id: u32,
    device_index: u32,
    consecutive_failures: AtomicU64,
}

unsafe impl Send for GpuCtx {}
unsafe impl Sync for GpuCtx {}

impl Drop for GpuCtx {
    fn drop(&mut self) {
        let mut g = self.inner.lock().unwrap();
        if !g.is_null() {
            unsafe {
                ufsecp_gpu_ctx_destroy(*g);
            }
            *g = std::ptr::null_mut();
        }
    }
}

impl GpuCtx {
    pub fn new() -> Result<Self, String> {
        let (ctx, backend_id, device_index) = create_auto()?;
        Ok(GpuCtx {
            inner: Mutex::new(ctx),
            backend_id,
            device_index,
            consecutive_failures: AtomicU64::new(0),
        })
    }

    /// Second context on the same device. Independent calls can overlap a copy
    /// on one context with a multiply on the other.
    pub fn another(&self) -> Result<Self, String> {
        unsafe {
            let mut ctx: *mut ufsecp_gpu_ctx = std::ptr::null_mut();
            let ret = ufsecp_gpu_ctx_create(&mut ctx, self.backend_id, self.device_index);
            if ret == 0 && !ctx.is_null() {
                println!(
                    "INFO: second GPU context on backend {} device {}",
                    self.backend_id, self.device_index
                );
                return Ok(GpuCtx {
                    inner: Mutex::new(ctx),
                    backend_id: self.backend_id,
                    device_index: self.device_index,
                    consecutive_failures: AtomicU64::new(0),
                });
            }
            Err(format!("second GPU context failed (ret={ret})"))
        }
    }

    /// Returns 0 on success, non-zero error code from the FFI otherwise.
    pub fn mul_batch(&self, scalars: *const u8, count: usize, out: *mut u8) -> i32 {
        let g = self.inner.lock().unwrap();
        if g.is_null() {
            return -1;
        }
        unsafe { ufsecp_gpu_generator_mul_batch(*g, scalars, count, out) }
    }

    pub fn report_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
    }

    /// Counts a failed batch. On the third consecutive failure the context is
    /// recreated. Returns false only when that recreation fails; the caller
    /// must then flush the checkpoint and exit.
    pub fn maybe_recover(&self) -> bool {
        let fails = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if fails < 3 {
            return true;
        }

        eprintln!(
            "WARNING: GPU had {} consecutive failures — recreating context",
            fails
        );
        let mut g = self.inner.lock().unwrap();
        unsafe {
            if !g.is_null() {
                ufsecp_gpu_ctx_destroy(*g);
                *g = std::ptr::null_mut();
            }
            let mut new_ctx: *mut ufsecp_gpu_ctx = std::ptr::null_mut();
            let ret = ufsecp_gpu_ctx_create(&mut new_ctx, self.backend_id, self.device_index);
            if ret == 0 && !new_ctx.is_null() {
                *g = new_ctx;
                self.consecutive_failures.store(0, Ordering::Relaxed);
                eprintln!("INFO: GPU context recreated successfully");
                return true;
            }
            eprintln!("ERROR: GPU context recreation failed (ret={})", ret);
            false
        }
    }
}

fn create_auto() -> Result<(*mut ufsecp_gpu_ctx, u32, u32), String> {
    let mut ids = [0u32; 8];
    let count = unsafe { ufsecp_gpu_backend_count(ids.as_mut_ptr(), 8) };
    if count == 0 {
        return Err("no GPU backends were compiled into the DLL".into());
    }
    println!("GPU backends found: {}", count);
    for i in 0..count as usize {
        let id = ids[i];
        let name = unsafe { CStr::from_ptr(ufsecp_gpu_backend_name(id)) }
            .to_string_lossy()
            .to_string();
        let avail = unsafe { ufsecp_gpu_is_available(id) } == 1;
        println!("  [{}] {} (available: {})", id, name, avail);
        if avail {
            let mut ctx: *mut ufsecp_gpu_ctx = std::ptr::null_mut();
            let ret = unsafe { ufsecp_gpu_ctx_create(&mut ctx, id, 0) };
            if ret == 0 && !ctx.is_null() {
                println!("INFO: using backend '{}' device 0", name);
                return Ok((ctx, id, 0));
            }
            eprintln!("WARNING: context creation failed for '{}' (ret={})", name, ret);
        }
    }
    Err("no usable GPU backend found".into())
}

pub fn self_test(ctx: &GpuCtx) -> bool {
    use crate::kgen::{build_pool_lcg, decimal_to_bytes32, k_from_with_pool};
    let seed: u64 = 1_357_547_742_969_009;
    let t1: u64 = 1_357_547_742_973;
    let t2: u64 = 1_357_547_742_975;
    let pool = build_pool_lcg(seed);
    let k = k_from_with_pool(pool, t1, t2);
    let exp_k = decimal_to_bytes32(
        "77247748162685796795114933782076509477039801169580166410346076439798910650135",
    );
    let k_ok = k == exp_k;
    println!("  k match: {}", k_ok);

    let mut pubkey = [0u8; 33];
    let ret = ctx.mul_batch(k.as_ptr(), 1, pubkey.as_mut_ptr());
    if ret != 0 {
        eprintln!("  generator_mul_batch failed (ret={})", ret);
        return false;
    }
    let exp_r = decimal_to_bytes32(
        "31377193596046528925429296695223430708536095592179081003538257255037454761525",
    );
    let r_ok = pubkey[1..33] == exp_r;
    println!("  r match: {}", r_ok);
    k_ok && r_ok
}