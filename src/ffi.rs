use std::os::raw::{c_char, c_int, c_uchar};

#[repr(C)]
pub struct ufsecp_gpu_ctx {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn ufsecp_gpu_ctx_create(
        ctx_out: *mut *mut ufsecp_gpu_ctx,
        backend_id: u32,
        device_index: u32,
    ) -> c_int;
    pub fn ufsecp_gpu_ctx_destroy(ctx: *mut ufsecp_gpu_ctx);
    pub fn ufsecp_gpu_generator_mul_batch(
        ctx: *const ufsecp_gpu_ctx,
        scalars32: *const c_uchar,
        count: usize,
        out_pubkeys33: *mut c_uchar,
    ) -> c_int;
    pub fn ufsecp_gpu_backend_count(ids: *mut u32, max_count: usize) -> u32;
    pub fn ufsecp_gpu_backend_name(backend_id: u32) -> *const c_char;
    pub fn ufsecp_gpu_is_available(backend_id: u32) -> c_int;
}