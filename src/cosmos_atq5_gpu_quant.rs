//! Dynamic-loaded (`dlopen("libcuda.so.1")`) Dual-GPU PTX Accelerator & Full-Model Streaming
//! `ATQ-05` Quantizer (`GLM-5.3-Flash` / sharded SafeTensors -> `.atq5` shards).
//!
//! Zero compile-time CUDA linkage (`ZERO_CUDA_LDD = 0`): loads `libcuda.so.1` at runtime only
//! when `--gpu <id>` is requested, while running the exact `#![no_std]` `CosmosEngine`, `BEC`,
//! `SpaceFold`, `Conformal Riemannian Water-Filling`, `tbl.rank_ext`, and `rANS` codec pipeline.

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::fs;
use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use cosmos_field_engine::{CompositionOrder, CosmosEngine, SLOTS};

use crate::cosmos_leech24_codec::extract_dual_views;
use crate::cosmos_proj_leech24_codec::{
    encode_chunk_atq5_with_metric_accel, encode_matrix_atq5_accel, Atq5CodecConfig,
    Atq5LatticeAccel, Atq5StreamWriter, ProjectiveMetric,
};
use crate::safetensors::{read_tensor_bytes, ModelIndex};

static ATQ5_PTX_BYTES: &[u8] = include_bytes!("../kernels/atq5_leech24.ptx");

// ─────────────────────── Dynamic POSIX `dlopen` + CUDA Driver API FFI ───────────────────────

const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;

type FnCuInit = unsafe extern "C" fn(c_uint) -> CuResult;
type FnCuDeviceGet = unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult;
type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult;
type FnCuCtxCreate = unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult;
type FnCuCtxDestroy = unsafe extern "C" fn(CuContext) -> CuResult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuMemAlloc = unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "C" fn(CuDevicePtr) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "C" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoH = unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "C" fn() -> CuResult;

struct CudaDriver {
    cu_init: FnCuInit,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_ctx_create: FnCuCtxCreate,
    cu_ctx_destroy: FnCuCtxDestroy,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_ctx_sync: FnCuCtxSynchronize,
}

unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let ptr = dlsym(lib, cname.as_ptr());
    if ptr.is_null() {
        let err = dlerror();
        let msg = if err.is_null() {
            "symbol missing".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        return Err(format!("dlsym({name}) failed: {msg}"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

impl CudaDriver {
    fn load() -> Result<Self, String> {
        unsafe {
            let lib_name = CString::new("libcuda.so.1").unwrap();
            let lib = dlopen(lib_name.as_ptr(), RTLD_NOW);
            if lib.is_null() {
                let err = dlerror();
                let msg = if err.is_null() {
                    "dlopen returned null".to_string()
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                };
                return Err(format!("dlopen(libcuda.so.1) failed: {msg}"));
            }
            Ok(Self {
                cu_init: load_sym(lib, "cuInit")?,
                cu_device_get: load_sym(lib, "cuDeviceGet")?,
                cu_device_get_name: load_sym(lib, "cuDeviceGetName")?,
                cu_ctx_create: load_sym(lib, "cuCtxCreate_v2")?,
                cu_ctx_destroy: load_sym(lib, "cuCtxDestroy_v2")?,
                cu_module_load_data: load_sym(lib, "cuModuleLoadData")?,
                cu_module_get_function: load_sym(lib, "cuModuleGetFunction")?,
                cu_mem_alloc: load_sym(lib, "cuMemAlloc_v2")?,
                cu_mem_free: load_sym(lib, "cuMemFree_v2")?,
                cu_memcpy_htod: load_sym(lib, "cuMemcpyHtoD_v2")?,
                cu_memcpy_dtoh: load_sym(lib, "cuMemcpyDtoH_v2")?,
                cu_launch_kernel: load_sym(lib, "cuLaunchKernel")?,
                cu_ctx_sync: load_sym(lib, "cuCtxSynchronize")?,
            })
        }
    }
}

fn cu_check(code: CuResult, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("CUDA driver error {code} during {what}"))
    }
}

struct DevBuf {
    ptr: CuDevicePtr,
    cap_bytes: usize,
}

impl DevBuf {
    fn empty() -> Self {
        Self {
            ptr: 0,
            cap_bytes: 0,
        }
    }

    fn ensure(&mut self, drv: &CudaDriver, bytes: usize) -> Result<CuDevicePtr, String> {
        let need = bytes.max(16);
        if self.cap_bytes >= need && self.ptr != 0 {
            return Ok(self.ptr);
        }
        unsafe {
            if self.ptr != 0 {
                let _ = (drv.cu_mem_free)(self.ptr);
                self.ptr = 0;
                self.cap_bytes = 0;
            }
            let mut p: CuDevicePtr = 0;
            cu_check((drv.cu_mem_alloc)(&mut p, need), "cuMemAlloc_v2")?;
            self.ptr = p;
            self.cap_bytes = need;
            Ok(p)
        }
    }

    fn free(&mut self, drv: &CudaDriver) {
        if self.ptr != 0 {
            unsafe {
                let _ = (drv.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
            self.cap_bytes = 0;
        }
    }
}

pub struct Atq5GpuContext {
    drv: CudaDriver,
    ctx: CuContext,
    _module: CuModule,
    fn_flat: CuFunction,
    fn_oblique: CuFunction,
    fn_g_mmse: CuFunction,
    pub device_id: i32,
    pub device_name: String,

    // Persistent metric buffers (`K_b` + `U_H`) uploaded once per `ProjectiveMetric`
    oblique_dim_loaded: Option<usize>,
    d_k_flat: DevBuf,
    d_k_offsets: DevBuf,
    d_uh: DevBuf,

    // Reusable per-chunk scratch buffers
    d_work: DevBuf,
    d_qrec: DevBuf,
    d_block_delta: DevBuf,
    d_block_hg: DevBuf,
    d_block_temp: DevBuf,
    d_shell_entropy: DevBuf,
    d_out_z: DevBuf,
    d_out_meta: DevBuf,
    d_out_dwq: DevBuf,
    d_out_dqq: DevBuf,
    d_out_dots: DevBuf,
}

impl Atq5GpuContext {
    pub fn new(device_id: i32) -> Result<Self, String> {
        let drv = CudaDriver::load()?;
        unsafe {
            cu_check((drv.cu_init)(0), "cuInit")?;
            let mut dev: CuDevice = 0;
            cu_check((drv.cu_device_get)(&mut dev, device_id), "cuDeviceGet")?;
            let mut name_buf = [0u8; 128];
            cu_check(
                (drv.cu_device_get_name)(name_buf.as_mut_ptr() as *mut c_char, 128, dev),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();

            let mut ctx: CuContext = std::ptr::null_mut();
            cu_check((drv.cu_ctx_create)(&mut ctx, 0, dev), "cuCtxCreate_v2")?;

            let mut ptx_z = Vec::with_capacity(ATQ5_PTX_BYTES.len() + 1);
            ptx_z.extend_from_slice(ATQ5_PTX_BYTES);
            ptx_z.push(0);
            let mut module: CuModule = std::ptr::null_mut();
            cu_check(
                (drv.cu_module_load_data)(&mut module, ptx_z.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;

            let get_fn = |sym: &str| -> Result<CuFunction, String> {
                let cs = CString::new(sym).unwrap();
                let mut f: CuFunction = std::ptr::null_mut();
                cu_check(
                    (drv.cu_module_get_function)(&mut f, module, cs.as_ptr()),
                    sym,
                )?;
                Ok(f)
            };
            let fn_flat = get_fn("atq5_leech24_flat_kernel")?;
            let fn_oblique = get_fn("atq5_leech24_oblique_kernel")?;
            let fn_g_mmse = get_fn("atq5_g_mmse_uh_kernel")?;

            Ok(Self {
                drv,
                ctx,
                _module: module,
                fn_flat,
                fn_oblique,
                fn_g_mmse,
                device_id,
                device_name,
                oblique_dim_loaded: None,
                d_k_flat: DevBuf::empty(),
                d_k_offsets: DevBuf::empty(),
                d_uh: DevBuf::empty(),
                d_work: DevBuf::empty(),
                d_qrec: DevBuf::empty(),
                d_block_delta: DevBuf::empty(),
                d_block_hg: DevBuf::empty(),
                d_block_temp: DevBuf::empty(),
                d_shell_entropy: DevBuf::empty(),
                d_out_z: DevBuf::empty(),
                d_out_meta: DevBuf::empty(),
                d_out_dwq: DevBuf::empty(),
                d_out_dqq: DevBuf::empty(),
                d_out_dots: DevBuf::empty(),
            })
        }
    }

    pub fn upload_oblique_metric(&mut self, pm: &ProjectiveMetric) -> Result<(), String> {
        if pm.is_identity {
            self.oblique_dim_loaded = None;
            return Ok(());
        }
        let mut k_offsets = Vec::with_capacity(pm.k_blocks.len());
        let total_k: usize = pm.k_blocks.iter().map(|b| b.len()).sum();
        let mut k_flat = Vec::with_capacity(total_k);
        for kb in &pm.k_blocks {
            k_offsets.push(k_flat.len() as u64);
            for &v in kb {
                k_flat.push(v as f32);
            }
        }
        let uh_f32: Vec<f32> = pm.uh.iter().map(|&v| v as f32).collect();

        let pk = self
            .d_k_flat
            .ensure(&self.drv, k_flat.len() * std::mem::size_of::<f32>())?;
        let po = self
            .d_k_offsets
            .ensure(&self.drv, k_offsets.len() * std::mem::size_of::<u64>())?;
        let pu = self
            .d_uh
            .ensure(&self.drv, uh_f32.len() * std::mem::size_of::<f32>())?;

        unsafe {
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    pk,
                    k_flat.as_ptr() as *const c_void,
                    k_flat.len() * std::mem::size_of::<f32>(),
                ),
                "HtoD k_flat",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    po,
                    k_offsets.as_ptr() as *const c_void,
                    k_offsets.len() * std::mem::size_of::<u64>(),
                ),
                "HtoD k_offsets",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    pu,
                    uh_f32.as_ptr() as *const c_void,
                    uh_f32.len() * std::mem::size_of::<f32>(),
                ),
                "HtoD uh",
            )?;
        }
        self.oblique_dim_loaded = Some(pm.dim);
        Ok(())
    }
}

impl Drop for Atq5GpuContext {
    fn drop(&mut self) {
        self.d_k_flat.free(&self.drv);
        self.d_k_offsets.free(&self.drv);
        self.d_uh.free(&self.drv);
        self.d_work.free(&self.drv);
        self.d_qrec.free(&self.drv);
        self.d_block_delta.free(&self.drv);
        self.d_block_hg.free(&self.drv);
        self.d_block_temp.free(&self.drv);
        self.d_shell_entropy.free(&self.drv);
        self.d_out_z.free(&self.drv);
        self.d_out_meta.free(&self.drv);
        self.d_out_dwq.free(&self.drv);
        self.d_out_dqq.free(&self.drv);
        self.d_out_dots.free(&self.drv);
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.drv.cu_ctx_destroy)(self.ctx);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

impl Atq5LatticeAccel for Atq5GpuContext {
    fn oblique_dim(&self) -> Option<usize> {
        self.oblique_dim_loaded
    }

    fn quantize_flat(
        &mut self,
        work: &[f32],
        block_delta: &[f32],
        block_hg: &[f32],
        block_temp: &[f32],
        shell_entropy: &[f32],
        c_rows: usize,
        cols: usize,
        num_blocks: usize,
        g_est: f32,
        use_helmholtz: bool,
    ) -> Result<(Vec<i16>, Vec<u16>, Vec<f32>, Vec<f32>), String> {
        let total = num_blocks * c_rows;
        let mut p_work = self.d_work.ensure(&self.drv, work.len() * 4)?;
        let mut p_bd = self.d_block_delta.ensure(&self.drv, block_delta.len() * 4)?;
        let mut p_bhg = self.d_block_hg.ensure(&self.drv, block_hg.len() * 4)?;
        let mut p_bt = self.d_block_temp.ensure(&self.drv, block_temp.len() * 4)?;
        let mut p_se = self
            .d_shell_entropy
            .ensure(&self.drv, shell_entropy.len() * 4)?;
        let mut p_oz = self.d_out_z.ensure(&self.drv, total * 24 * 2)?;
        let mut p_om = self.d_out_meta.ensure(&self.drv, total * 2)?;
        let mut p_dwq = self.d_out_dwq.ensure(&self.drv, total * 4)?;
        let mut p_dqq = self.d_out_dqq.ensure(&self.drv, total * 4)?;

        unsafe {
            cu_check(
                (self.drv.cu_memcpy_htod)(p_work, work.as_ptr() as *const c_void, work.len() * 4),
                "HtoD work",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_bd,
                    block_delta.as_ptr() as *const c_void,
                    block_delta.len() * 4,
                ),
                "HtoD block_delta",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_bhg,
                    block_hg.as_ptr() as *const c_void,
                    block_hg.len() * 4,
                ),
                "HtoD block_hg",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_bt,
                    block_temp.as_ptr() as *const c_void,
                    block_temp.len() * 4,
                ),
                "HtoD block_temp",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_se,
                    shell_entropy.as_ptr() as *const c_void,
                    shell_entropy.len() * 4,
                ),
                "HtoD shell_entropy",
            )?;

            let mut c_rows_i = c_rows as c_int;
            let mut cols_i = cols as c_int;
            let mut nb_i = num_blocks as c_int;
            let mut g_f = g_est;
            let mut uh_i: c_int = if use_helmholtz { 1 } else { 0 };

            let mut params: [*mut c_void; 14] = [
                &mut p_work as *mut _ as *mut c_void,
                &mut p_bd as *mut _ as *mut c_void,
                &mut p_bhg as *mut _ as *mut c_void,
                &mut p_bt as *mut _ as *mut c_void,
                &mut p_se as *mut _ as *mut c_void,
                &mut c_rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &mut nb_i as *mut _ as *mut c_void,
                &mut g_f as *mut _ as *mut c_void,
                &mut uh_i as *mut _ as *mut c_void,
                &mut p_oz as *mut _ as *mut c_void,
                &mut p_om as *mut _ as *mut c_void,
                &mut p_dwq as *mut _ as *mut c_void,
                &mut p_dqq as *mut _ as *mut c_void,
            ];
            let block_x = 128u32;
            let grid_x = (total as u32).div_ceil(block_x);
            cu_check(
                (self.drv.cu_launch_kernel)(
                    self.fn_flat,
                    grid_x,
                    1,
                    1,
                    block_x,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "launch atq5_leech24_flat_kernel",
            )?;
            cu_check((self.drv.cu_ctx_sync)(), "sync flat")?;

            let mut out_z = vec![0i16; total * 24];
            let mut out_meta = vec![0u16; total];
            let mut out_dwq = vec![0.0f32; total];
            let mut out_dqq = vec![0.0f32; total];
            cu_check(
                (self.drv.cu_memcpy_dtoh)(out_z.as_mut_ptr() as *mut c_void, p_oz, total * 24 * 2),
                "DtoH out_z",
            )?;
            cu_check(
                (self.drv.cu_memcpy_dtoh)(out_meta.as_mut_ptr() as *mut c_void, p_om, total * 2),
                "DtoH out_meta",
            )?;
            cu_check(
                (self.drv.cu_memcpy_dtoh)(out_dwq.as_mut_ptr() as *mut c_void, p_dwq, total * 4),
                "DtoH out_dwq",
            )?;
            cu_check(
                (self.drv.cu_memcpy_dtoh)(out_dqq.as_mut_ptr() as *mut c_void, p_dqq, total * 4),
                "DtoH out_dqq",
            )?;
            Ok((out_z, out_meta, out_dwq, out_dqq))
        }
    }

    fn quantize_oblique(
        &mut self,
        work: &[f32],
        block_delta: &[f32],
        block_hg: &[f32],
        block_temp: &[f32],
        shell_entropy: &[f32],
        c_rows: usize,
        cols: usize,
        num_blocks: usize,
        g_loop: f32,
        damp_fb: f32,
        use_helmholtz: bool,
        stride_r: usize,
    ) -> Result<(Vec<i16>, Vec<u16>, f64, f64), String> {
        if self.oblique_dim_loaded != Some(cols) {
            return Err(format!(
                "oblique GPU metric dim {:?} != cols {cols}",
                self.oblique_dim_loaded
            ));
        }
        let total = num_blocks * c_rows;
        let n_samp = (0..c_rows).step_by(stride_r.max(1)).count().max(1);

        let mut p_work = self.d_work.ensure(&self.drv, work.len() * 4)?;
        let mut p_qrec = self.d_qrec.ensure(&self.drv, work.len() * 4)?;
        let mut p_bd = self.d_block_delta.ensure(&self.drv, block_delta.len() * 4)?;
        let mut p_bhg = self.d_block_hg.ensure(&self.drv, block_hg.len() * 4)?;
        let mut p_bt = self.d_block_temp.ensure(&self.drv, block_temp.len() * 4)?;
        let mut p_se = self
            .d_shell_entropy
            .ensure(&self.drv, shell_entropy.len() * 4)?;
        let mut p_oz = self.d_out_z.ensure(&self.drv, total * 24 * 2)?;
        let mut p_om = self.d_out_meta.ensure(&self.drv, total * 2)?;
        let mut p_dots = self.d_out_dots.ensure(&self.drv, n_samp * 2 * 8)?;
        let mut p_k_flat = self.d_k_flat.ptr;
        let mut p_k_off = self.d_k_offsets.ptr;
        let mut p_uh = self.d_uh.ptr;

        unsafe {
            cu_check(
                (self.drv.cu_memcpy_htod)(p_work, work.as_ptr() as *const c_void, work.len() * 4),
                "HtoD work",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_bd,
                    block_delta.as_ptr() as *const c_void,
                    block_delta.len() * 4,
                ),
                "HtoD block_delta",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_bhg,
                    block_hg.as_ptr() as *const c_void,
                    block_hg.len() * 4,
                ),
                "HtoD block_hg",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_bt,
                    block_temp.as_ptr() as *const c_void,
                    block_temp.len() * 4,
                ),
                "HtoD block_temp",
            )?;
            cu_check(
                (self.drv.cu_memcpy_htod)(
                    p_se,
                    shell_entropy.as_ptr() as *const c_void,
                    shell_entropy.len() * 4,
                ),
                "HtoD shell_entropy",
            )?;

            let mut c_rows_i = c_rows as c_int;
            let mut cols_i = cols as c_int;
            let mut nb_i = num_blocks as c_int;
            let mut gl_f = g_loop;
            let mut dfb_f = damp_fb;
            let mut uh_i: c_int = if use_helmholtz { 1 } else { 0 };

            let mut params_ob: [*mut c_void; 16] = [
                &mut p_work as *mut _ as *mut c_void,
                &mut p_k_flat as *mut _ as *mut c_void,
                &mut p_k_off as *mut _ as *mut c_void,
                &mut p_bd as *mut _ as *mut c_void,
                &mut p_bhg as *mut _ as *mut c_void,
                &mut p_bt as *mut _ as *mut c_void,
                &mut p_se as *mut _ as *mut c_void,
                &mut c_rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &mut nb_i as *mut _ as *mut c_void,
                &mut gl_f as *mut _ as *mut c_void,
                &mut dfb_f as *mut _ as *mut c_void,
                &mut uh_i as *mut _ as *mut c_void,
                &mut p_oz as *mut _ as *mut c_void,
                &mut p_om as *mut _ as *mut c_void,
                &mut p_qrec as *mut _ as *mut c_void,
            ];
            cu_check(
                (self.drv.cu_launch_kernel)(
                    self.fn_oblique,
                    c_rows as u32,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params_ob.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "launch atq5_leech24_oblique_kernel",
            )?;

            let mut stride_i = stride_r.max(1) as c_int;
            let mut nsamp_i = n_samp as c_int;
            let mut params_g: [*mut c_void; 8] = [
                &mut p_work as *mut _ as *mut c_void,
                &mut p_qrec as *mut _ as *mut c_void,
                &mut p_uh as *mut _ as *mut c_void,
                &mut c_rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &mut stride_i as *mut _ as *mut c_void,
                &mut nsamp_i as *mut _ as *mut c_void,
                &mut p_dots as *mut _ as *mut c_void,
            ];
            cu_check(
                (self.drv.cu_launch_kernel)(
                    self.fn_g_mmse,
                    n_samp as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    params_g.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "launch atq5_g_mmse_uh_kernel",
            )?;
            cu_check((self.drv.cu_ctx_sync)(), "sync oblique+g_mmse")?;

            let mut out_z = vec![0i16; total * 24];
            let mut out_meta = vec![0u16; total];
            let mut dots = vec![0.0f64; n_samp * 2];
            cu_check(
                (self.drv.cu_memcpy_dtoh)(out_z.as_mut_ptr() as *mut c_void, p_oz, total * 24 * 2),
                "DtoH out_z",
            )?;
            cu_check(
                (self.drv.cu_memcpy_dtoh)(out_meta.as_mut_ptr() as *mut c_void, p_om, total * 2),
                "DtoH out_meta",
            )?;
            cu_check(
                (self.drv.cu_memcpy_dtoh)(
                    dots.as_mut_ptr() as *mut c_void,
                    p_dots,
                    n_samp * 2 * 8,
                ),
                "DtoH dots",
            )?;
            let mut dot_wq = 0.0f64;
            let mut dot_qq = 0.0f64;
            for s in 0..n_samp {
                dot_wq += dots[2 * s];
                dot_qq += dots[2 * s + 1];
            }
            Ok((out_z, out_meta, dot_wq, dot_qq))
        }
    }
}

// ─────────────────────── Data-Free Embed-Tokens Riemannian Metric ───────────────────────

fn find_embed_tensor_name(idx: &ModelIndex) -> Option<String> {
    let candidates = [
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
        "transformer.wte.weight",
    ];
    for c in candidates {
        if idx.weight_map.contains_key(c) {
            return Some(c.to_string());
        }
    }
    idx.weight_map
        .keys()
        .find(|k| k.contains("embed_tokens.weight"))
        .cloned()
}

pub fn load_or_build_embed_metric(
    idx: &mut ModelIndex,
    cache_path: &Path,
    threads: usize,
) -> Result<ProjectiveMetric, String> {
    if cache_path.exists() {
        eprintln!(
            "[pm_emb] loading cached data-free Riemannian metric from {}",
            cache_path.display()
        );
        return ProjectiveMetric::load_cache(cache_path);
    }
    let embed_name = find_embed_tensor_name(idx)
        .ok_or_else(|| "embed_tokens.weight not present in model index".to_string())?;
    let t0 = Instant::now();
    let sample_rows = 15_872usize;
    let slice_rows = 2048usize;
    let mut cols = 0usize;
    let mut h_gram: Vec<f64> = Vec::new();
    let mut total_n = 0usize;
    let mut r = 0usize;

    while r < sample_rows {
        let cr = slice_rows.min(sample_rows - r);
        let (buf, ar, c) = idx.read_2d_row_chunk(&embed_name, r, cr)?;
        if cols == 0 {
            cols = c;
            h_gram = vec![0.0f64; cols * cols];
        }
        let nw = threads.clamp(1, 24).min(cols);
        let rpw = cols.div_ceil(nw);
        let buf_ref = &buf;
        let mut parts: Vec<(usize, usize, Vec<f64>)> = Vec::with_capacity(nw);
        std::thread::scope(|s| {
            let mut hs = Vec::with_capacity(nw);
            for tid in 0..nw {
                let i0 = tid * rpw;
                if i0 >= cols {
                    break;
                }
                let i1 = (i0 + rpw).min(cols);
                hs.push(s.spawn(move || {
                    let mut loc = vec![0.0f64; (i1 - i0) * cols];
                    for row_idx in 0..ar {
                        let row = &buf_ref[row_idx * cols..(row_idx + 1) * cols];
                        for li in 0..(i1 - i0) {
                            let gi = i0 + li;
                            let vi = row[gi] as f64;
                            let dst = &mut loc[li * cols..(li + 1) * cols];
                            for j in gi..cols {
                                dst[j] += vi * (row[j] as f64);
                            }
                        }
                    }
                    (i0, i1, loc)
                }));
            }
            for h in hs {
                parts.push(h.join().unwrap());
            }
        });
        for (i0, i1, loc) in parts {
            for li in 0..(i1 - i0) {
                let gi = i0 + li;
                for j in gi..cols {
                    h_gram[gi * cols + j] += loc[li * cols + j];
                }
            }
        }
        total_n += ar;
        r += ar;
        if ar < cr {
            break;
        }
    }
    let inv_n = 1.0 / (total_n.max(1) as f64);
    for i in 0..cols {
        h_gram[i * cols + i] *= inv_n;
        for j in (i + 1)..cols {
            let v = h_gram[i * cols + j] * inv_n;
            h_gram[i * cols + j] = v;
            h_gram[j * cols + i] = v;
        }
    }
    eprintln!(
        "[pm_emb] built {cols}x{cols} Gram from {total_n} rows of {embed_name} in {:.2}s; factoring Reverse-Cholesky + 24D Schur projectors...",
        t0.elapsed().as_secs_f64()
    );
    let pm = ProjectiveMetric::from_empirical_gram(&h_gram, cols, total_n, 0.02, threads)?;
    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    pm.save_cache(cache_path)?;
    eprintln!(
        "[pm_emb] factored & cached to {} in {:.2}s (rmt_tau={:.5})",
        cache_path.display(),
        t0.elapsed().as_secs_f64(),
        pm.rmt_tau
    );
    Ok(pm)
}

// ─────────────────────── Thermal Guard & Tensor Classification ───────────────────────

pub(crate) fn query_gpu_temp_c(gpu_id: i32) -> Option<i32> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            &gpu_id.to_string(),
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .ok()
        .map(|v| v.round() as i32)
}

pub(crate) fn thermal_guard(gpu_id: i32) -> Result<(), String> {
    if let Some(t) = query_gpu_temp_c(gpu_id) {
        if t >= 82 {
            return Err(format!(
                "GPU {gpu_id} thermal abort: {t} C >= 82 C limit"
            ));
        }
        if t >= 74 {
            eprintln!("[gpu {gpu_id}] thermal pause: {t} C >= 74 C; cooling 15s...");
            std::thread::sleep(Duration::from_secs(15));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TensorPolicy {
    RawLossless,
    Atq5HighFidelity,
    Atq5RoutedExpert,
}

fn classify_tensor(name: &str, shape: &[usize]) -> TensorPolicy {
    if shape.len() != 2 {
        return TensorPolicy::RawLossless;
    }
    let (rows, cols) = (shape[0], shape[1]);
    if rows < 128 || cols < 128 || cols % 16 != 0 {
        return TensorPolicy::RawLossless;
    }
    // Keep MoE routers (`mlp.gate.weight`) and hyper-connection weights lossless (`< 100 MiB` total).
    if name.ends_with(".mlp.gate.weight") || name.contains("hc_attn") || name.contains("indexer") {
        return TensorPolicy::RawLossless;
    }
    if name.contains(".experts.") {
        TensorPolicy::Atq5RoutedExpert
    } else {
        TensorPolicy::Atq5HighFidelity
    }
}

// ─────────────────────── GPU-vs-CPU Parity Verification ───────────────────────

fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-18)
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        y[r] = acc as f32;
    }
    y
}

fn swiglu_forward(gate: &[f32], up: &[f32], down: &[f32], x: &[f32]) -> Vec<f32> {
    let g = matvec(gate, x, 2048, 4096);
    let u = matvec(up, x, 2048, 4096);
    let mut h = vec![0.0f32; 2048];
    for i in 0..2048 {
        let gv = g[i] as f64;
        let silu = gv / (1.0 + (-gv).exp());
        h[i] = (silu * (u[i] as f64)) as f32;
    }
    matvec(down, &h, 4096, 2048)
}

fn run_parity_check(
    model_dir: &Path,
    out_dir: &Path,
    gpu_id: i32,
    threads: usize,
) -> Result<String, String> {
    let mut idx = ModelIndex::open(model_dir)?;
    let pm_cache = out_dir.join("_pm_emb.bin");
    let pm_emb = load_or_build_embed_metric(&mut idx, &pm_cache, threads)?;

    let mut gpu = Atq5GpuContext::new(gpu_id)?;
    gpu.upload_oblique_metric(&pm_emb)?;
    eprintln!(
        "[parity] initialized GPU {}: {} (oblique metric {}D uploaded)",
        gpu.device_id, gpu.device_name, pm_emb.dim
    );

    let prefix = "model.language_model.layers.10.mlp.experts.0";
    let (gate, gr, gc) = idx.read_2d_full(&format!("{prefix}.gate_proj.weight"))?;
    let (up, ur, uc) = idx.read_2d_full(&format!("{prefix}.up_proj.weight"))?;
    let (down, dr, dc) = idx.read_2d_full(&format!("{prefix}.down_proj.weight"))?;

    // Real embed_tokens probes (`rows 16000..16016`, disjoint from `0..15872` used for `pm_emb`)
    let embed_name = find_embed_tensor_name(&idx).unwrap();
    let (probes_flat, pn, pc) = idx.read_2d_row_chunk(&embed_name, 16_000, 16)?;
    let mut probes: Vec<Vec<f32>> = Vec::with_capacity(pn);
    for i in 0..pn {
        probes.push(probes_flat[i * pc..(i + 1) * pc].to_vec());
    }
    let refs: Vec<Vec<f32>> = probes
        .iter()
        .map(|x| swiglu_forward(&gate, &up, &down, x))
        .collect();

    let cfg = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.374, 0.110, 42);

    // 1) CPU reference
    let t_cpu = Instant::now();
    let mut eng_c = CosmosEngine::new(cfg.engine_cfg);
    let gm_c = encode_matrix_atq5_accel("gate", &gate, gr, gc, 256, &cfg, &mut eng_c, None, Some(&pm_emb), threads, None)?;
    let um_c = encode_matrix_atq5_accel("up", &up, ur, uc, 256, &cfg, &mut eng_c, None, Some(&pm_emb), threads, None)?;
    let dm_c = encode_matrix_atq5_accel("down", &down, dr, dc, 256, &cfg, &mut eng_c, None, None, threads, None)?;
    let cpu_sec = t_cpu.elapsed().as_secs_f64();

    // 2) GPU accelerated
    let t_gpu = Instant::now();
    let mut eng_g = CosmosEngine::new(cfg.engine_cfg);
    let gm_g = encode_matrix_atq5_accel("gate", &gate, gr, gc, 256, &cfg, &mut eng_g, None, Some(&pm_emb), threads, Some(&mut gpu))?;
    let um_g = encode_matrix_atq5_accel("up", &up, ur, uc, 256, &cfg, &mut eng_g, None, Some(&pm_emb), threads, Some(&mut gpu))?;
    let dm_g = encode_matrix_atq5_accel("down", &down, dr, dc, 256, &cfg, &mut eng_g, None, None, threads, Some(&mut gpu))?;
    let gpu_sec = t_gpu.elapsed().as_secs_f64();

    let eval = |gm: &crate::cosmos_proj_leech24_codec::Atq5Matrix,
                um: &crate::cosmos_proj_leech24_codec::Atq5Matrix,
                dm: &crate::cosmos_proj_leech24_codec::Atq5Matrix| -> Result<(f64, f64, usize), String> {
        let gd = gm.decode_dense()?;
        let ud = um.decode_dense()?;
        let dd = dm.decode_dense()?;
        let mut sw_cos = 0.0f64;
        for (x, r) in probes.iter().zip(&refs) {
            let y = swiglu_forward(&gd, &ud, &dd, x);
            sw_cos += cosine_f64(r, &y);
        }
        sw_cos /= probes.len() as f64;
        let tot_b = gm.wire_bytes() + um.wire_bytes() + dm.wire_bytes();
        let tot_p = gr * gc + ur * uc + dr * dc;
        let bpw = (tot_b as f64 * 8.0) / (tot_p as f64);
        let escs = gm.diagnostics.escape_count + um.diagnostics.escape_count + dm.diagnostics.escape_count;
        Ok((sw_cos, bpw, escs))
    };

    let (cpu_cos, cpu_bpw, cpu_esc) = eval(&gm_c, &um_c, &dm_c)?;
    let (gpu_cos, gpu_bpw, gpu_esc) = eval(&gm_g, &um_g, &dm_g)?;
    let diff = (gpu_cos - cpu_cos).abs();
    let speedup = cpu_sec / gpu_sec.max(1e-6);

    let report = serde_json::json!({
        "gpu_id": gpu.device_id,
        "gpu_name": gpu.device_name,
        "expert": prefix,
        "cpu_swiglu_cos": cpu_cos,
        "gpu_swiglu_cos": gpu_cos,
        "abs_cos_diff": diff,
        "cpu_bpw": cpu_bpw,
        "gpu_bpw": gpu_bpw,
        "cpu_escapes": cpu_esc,
        "gpu_escapes": gpu_esc,
        "cpu_sec": cpu_sec,
        "gpu_sec": gpu_sec,
        "speedup_x": speedup,
        "est_full_model_single_gpu_min": (gpu_sec * 12384.0) / 60.0,
        "parity_pass": diff < 0.001 && gpu_esc == 0,
    });
    if diff >= 0.001 {
        return Err(format!(
            "GPU/CPU parity diff {diff:.6} >= 0.001 (cpu={cpu_cos:.5}, gpu={gpu_cos:.5})"
        ));
    }
    Ok(serde_json::to_string_pretty(&report).unwrap())
}

// ─────────────────────── Full-Model Streaming Quantizer ───────────────────────

fn list_model_shards(model_dir: &Path) -> Result<Vec<String>, String> {
    let mut shards = Vec::new();
    for entry in fs::read_dir(model_dir).map_err(|e| format!("read_dir {}: {e}", model_dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("model-") && name.ends_with(".safetensors") {
            shards.push(name);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(format!("no model-*.safetensors shards in {}", model_dir.display()));
    }
    Ok(shards)
}

fn copy_metadata_files(model_dir: &Path, out_dir: &Path) {
    let meta_files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ];
    for f in meta_files {
        let src = model_dir.join(f);
        let dst = out_dir.join(f);
        if src.exists() && !dst.exists() {
            let _ = fs::copy(&src, &dst);
        }
    }
}

fn write_atq5_index_if_complete(model_dir: &Path, out_dir: &Path, shards: &[String]) {
    let all_done = shards.iter().all(|s| {
        let out_name = s.replace(".safetensors", ".atq5");
        out_dir.join(&out_name).exists()
    });
    if !all_done {
        return;
    }
    let idx_path = model_dir.join("model.safetensors.index.json");
    let Ok(txt) = fs::read_to_string(&idx_path) else {
        return;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return;
    };
    let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) else {
        return;
    };
    let mut new_wm: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in wm {
        if k.ends_with("_scale_inv") {
            continue;
        }
        if let Some(s) = v.as_str() {
            new_wm.insert(k.clone(), s.replace(".safetensors", ".atq5"));
        }
    }
    let mut total_atq5_bytes = 0u64;
    for s in shards {
        let out_name = s.replace(".safetensors", ".atq5");
        if let Ok(m) = fs::metadata(out_dir.join(&out_name)) {
            total_atq5_bytes += m.len();
        }
    }
    let idx_json = serde_json::json!({
        "format": "ATQ5",
        "version": 5,
        "metadata": {
            "total_size_bytes": total_atq5_bytes,
            "num_shards": shards.len(),
            "routed_expert_policy": "ATQ-05 (delta=0.374, helmholtz=0.110, ~2.04 bpw, data-free pm_emb oblique on 4096D)",
            "sensitive_2d_policy": "ATQ-05 High-Fidelity (delta=0.242, helmholtz=0.065, ~2.53 bpw, data-free pm_emb oblique on 4096D)",
            "non_2d_and_routers_policy": "Lossless raw frame (tag=3)",
        },
        "weight_map": new_wm,
    });
    let out_idx = out_dir.join("model.atq5.index.json");
    let tmp_idx = out_dir.join("model.atq5.index.json.tmp");
    if let Ok(pretty) = serde_json::to_string_pretty(&idx_json) {
        if fs::write(&tmp_idx, pretty).is_ok() {
            let _ = fs::rename(&tmp_idx, &out_idx);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quantize_single_shard(
    idx: &mut ModelIndex,
    shard_name: &str,
    out_path: &Path,
    pm_emb: &ProjectiveMetric,
    cfg_expert: &Atq5CodecConfig,
    cfg_hi: &Atq5CodecConfig,
    threads: usize,
    mut gpu: Option<&mut Atq5GpuContext>,
) -> Result<(u64, u64, usize, usize, usize), String> {
    let shard_path = idx.model_dir.join(shard_name);
    let src_bytes = fs::metadata(&shard_path).map(|m| m.len()).unwrap_or(0);
    let hdr = idx.header_for_shard(shard_name)?.clone();
    let mut names: Vec<String> = hdr
        .tensors
        .keys()
        .filter(|k| !k.ends_with("_scale_inv"))
        .cloned()
        .collect();
    names.sort();

    let tmp_path = out_path.with_extension("atq5.tmp");
    let mut wr = Atq5StreamWriter::create(&tmp_path)?;
    let mut eng_expert = CosmosEngine::new(cfg_expert.engine_cfg);
    let mut eng_hi = CosmosEngine::new(cfg_hi.engine_cfg);

    let mut n_expert = 0usize;
    let mut n_hi = 0usize;
    let mut n_raw = 0usize;
    let chunk_rows = 256usize;
    let id_cache_zero = ProjectiveMetric::identity(1);
    let _ = &id_cache_zero;

    for (ti, name) in names.iter().enumerate() {
        let meta = hdr.tensors.get(name).unwrap();
        let policy = classify_tensor(name, &meta.shape);
        match policy {
            TensorPolicy::RawLossless => {
                let raw = read_tensor_bytes(&shard_path, &hdr, name)?;
                wr.write_raw_tensor(name, &meta.dtype, &meta.shape, &raw)?;
                n_raw += 1;
            }
            TensorPolicy::Atq5RoutedExpert | TensorPolicy::Atq5HighFidelity => {
                let (rows, cols) = (meta.shape[0], meta.shape[1]);
                let (cfg, eng) = if policy == TensorPolicy::Atq5RoutedExpert {
                    n_expert += 1;
                    (cfg_expert, &mut eng_expert)
                } else {
                    n_hi += 1;
                    (cfg_hi, &mut eng_hi)
                };
                let use_pm = cols == pm_emb.dim;
                let id_metric = if use_pm {
                    None
                } else {
                    Some(ProjectiveMetric::identity(cols))
                };
                let metric_ref: &ProjectiveMetric = if use_pm {
                    pm_emb
                } else {
                    id_metric.as_ref().unwrap()
                };

                wr.write_tensor_header(name, rows, cols)?;
                let do_fold = cfg.use_cosmos_engine && cfg.engine_cfg.domains.space_fold;
                let do_rf = cfg.use_cosmos_engine && cfg.engine_cfg.domains.rf_dispersion;

                if rows <= 16_384 {
                    let (w, r_actual, c_actual) = idx.read_2d_full(name)?;
                    let mut row_angles_fixed = [0.0f64; SLOTS];
                    if cfg.use_cosmos_engine && (do_fold || do_rf) {
                        let pr = chunk_rows.min(r_actual);
                        let (va0, vb0) = extract_dual_views(&w[..pr * c_actual], pr, c_actual);
                        let mut ep = eng.clone();
                        if let Ok(o0) = ep.step(&va0, &vb0) {
                            row_angles_fixed = o0.transport_angles;
                        }
                    }
                    let mut r = 0usize;
                    while r < r_actual {
                        let cr = chunk_rows.min(r_actual - r);
                        let sub = &w[r * c_actual..(r + cr) * c_actual];
                        let accel_opt: Option<&mut dyn Atq5LatticeAccel> = match gpu.as_deref_mut() {
                            Some(g) => Some(g),
                            None => None,
                        };
                        let (ch, _, _) = encode_chunk_atq5_with_metric_accel(
                            sub,
                            r,
                            cr,
                            c_actual,
                            cfg,
                            eng,
                            &row_angles_fixed,
                            0,
                            metric_ref,
                            threads,
                            accel_opt,
                        )?;
                        wr.write_chunk(&ch)?;
                        r += cr;
                    }
                } else {
                    // Giant matrix (e.g. `154880 x 4096` `embed_tokens` / `lm_head`):
                    // stream `256`-row slices straight off disk (`<= 16 MiB` host RAM!).
                    let mut row_angles_fixed = [0.0f64; SLOTS];
                    let mut r = 0usize;
                    while r < rows {
                        let cr = chunk_rows.min(rows - r);
                        let (sub, ar, c_actual) = idx.read_2d_row_chunk(name, r, cr)?;
                        if r == 0 && cfg.use_cosmos_engine && (do_fold || do_rf) {
                            let (va0, vb0) = extract_dual_views(&sub, ar, c_actual);
                            let mut ep = eng.clone();
                            if let Ok(o0) = ep.step(&va0, &vb0) {
                                row_angles_fixed = o0.transport_angles;
                            }
                        }
                        let accel_opt: Option<&mut dyn Atq5LatticeAccel> = match gpu.as_deref_mut() {
                            Some(g) => Some(g),
                            None => None,
                        };
                        let (ch, _, _) = encode_chunk_atq5_with_metric_accel(
                            &sub,
                            r,
                            ar,
                            c_actual,
                            cfg,
                            eng,
                            &row_angles_fixed,
                            0,
                            metric_ref,
                            threads,
                            accel_opt,
                        )?;
                        wr.write_chunk(&ch)?;
                        r += ar;
                        if r % (chunk_rows * 64) == 0 {
                            eprintln!(
                                "  [stream] {name}: {r}/{rows} rows ({:.1}%)",
                                (r as f64 * 100.0) / (rows as f64)
                            );
                        }
                    }
                }
            }
        }
        if (ti + 1) % 150 == 0 {
            eprintln!("  [{shard_name}] {}/{} tensors...", ti + 1, names.len());
        }
    }

    let out_bytes = wr.finish()?;
    fs::rename(&tmp_path, out_path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), out_path.display()))?;
    Ok((src_bytes, out_bytes, n_expert, n_hi, n_raw))
}

pub fn run_quantize_model_atq5(args: &[String]) -> Result<String, String> {
    let mut model_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-Uncensored-FP8");
    let mut out_dir = PathBuf::from("/media/jesse/Disk3/GLM-5.3-Flash-ATQ5");
    let mut gpu_id: Option<i32> = None;
    let mut shard_start: usize = 1;
    let mut shard_end: usize = usize::MAX;
    let mut threads: usize = 12;
    let mut verify_parity = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = PathBuf::from(args.get(i).ok_or("--model-dir needs path")?);
            }
            "--out-dir" => {
                i += 1;
                out_dir = PathBuf::from(args.get(i).ok_or("--out-dir needs path")?);
            }
            "--gpu" => {
                i += 1;
                gpu_id = Some(
                    args.get(i)
                        .ok_or("--gpu needs device id")?
                        .parse()
                        .map_err(|_| "invalid --gpu id")?,
                );
            }
            "--shard-start" => {
                i += 1;
                shard_start = args
                    .get(i)
                    .ok_or("--shard-start needs 1-based index")?
                    .parse()
                    .map_err(|_| "invalid --shard-start")?;
            }
            "--shard-end" => {
                i += 1;
                shard_end = args
                    .get(i)
                    .ok_or("--shard-end needs 1-based index")?
                    .parse()
                    .map_err(|_| "invalid --shard-end")?;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("--threads needs integer")?
                    .parse()
                    .map_err(|_| "invalid --threads")?;
            }
            "--verify-parity" => {
                verify_parity = true;
            }
            other => return Err(format!("unknown quantize-model-atq5 arg {other}")),
        }
        i += 1;
    }

    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", out_dir.display()))?;

    if verify_parity {
        let gid = gpu_id.unwrap_or(0);
        return run_parity_check(&model_dir, &out_dir, gid, threads);
    }

    let shards = list_model_shards(&model_dir)?;
    let n_shards = shards.len();
    let s0 = shard_start.max(1);
    let s1 = shard_end.min(n_shards);
    if s0 > s1 {
        return Err(format!("empty shard range {s0}..={s1} (total {n_shards})"));
    }

    copy_metadata_files(&model_dir, &out_dir);
    let mut idx = ModelIndex::open(&model_dir)?;
    let pm_cache = out_dir.join("_pm_emb.bin");
    let pm_emb = load_or_build_embed_metric(&mut idx, &pm_cache, threads)?;

    let mut gpu = if let Some(gid) = gpu_id {
        let mut g = Atq5GpuContext::new(gid)?;
        g.upload_oblique_metric(&pm_emb)?;
        eprintln!(
            "[quant-atq5] GPU {}: {} ready | shards {s0}..={s1} of {n_shards} | threads={threads}",
            g.device_id, g.device_name
        );
        Some(g)
    } else {
        eprintln!(
            "[quant-atq5] CPU mode | shards {s0}..={s1} of {n_shards} | threads={threads}"
        );
        None
    };

    let cfg_expert = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.374, 0.110, 42);
    let cfg_hi = Atq5CodecConfig::principal(CompositionOrder::OrderA, 0.242, 0.065, 42);

    let t_all = Instant::now();
    let mut done_now = 0usize;
    let mut skipped = 0usize;
    let mut total_src = 0u64;
    let mut total_out = 0u64;

    for s_idx in s0..=s1 {
        let shard_name = &shards[s_idx - 1];
        let out_name = shard_name.replace(".safetensors", ".atq5");
        let out_path = out_dir.join(&out_name);
        if out_path.exists() {
            skipped += 1;
            eprintln!("[{s_idx:02}/{n_shards}] SKIP existing {out_name}");
            continue;
        }
        if let Some(gid) = gpu_id {
            thermal_guard(gid)?;
        }
        let ts = Instant::now();
        let (sb, ob, ne, nh, nr) = quantize_single_shard(
            &mut idx,
            shard_name,
            &out_path,
            &pm_emb,
            &cfg_expert,
            &cfg_hi,
            threads,
            gpu.as_mut(),
        )?;
        let dt = ts.elapsed().as_secs_f64();
        done_now += 1;
        total_src += sb;
        total_out += ob;
        let ratio = (sb as f64) / (ob.max(1) as f64);
        let temp_str = gpu_id
            .and_then(query_gpu_temp_c)
            .map(|t| format!("{t}C"))
            .unwrap_or_else(|| "CPU".into());
        let rem_shards = s1 - s_idx;
        let avg_s = t_all.elapsed().as_secs_f64() / (done_now as f64);
        let eta_min = (rem_shards as f64 * avg_s) / 60.0;
        eprintln!(
            "[{s_idx:02}/{n_shards}] DONE {out_name}: {:.2} GiB -> {:.2} GiB ({ratio:.2}x) | exp={ne} hi={nh} raw={nr} | {dt:.1}s | {temp_str} | ETA {eta_min:.1}m",
            sb as f64 / 1073741824.0,
            ob as f64 / 1073741824.0,
        );
    }

    write_atq5_index_if_complete(&model_dir, &out_dir, &shards);
    let summary = serde_json::json!({
        "model_dir": model_dir.display().to_string(),
        "out_dir": out_dir.display().to_string(),
        "gpu_id": gpu_id,
        "shard_range": [s0, s1],
        "shards_quantized": done_now,
        "shards_skipped": skipped,
        "src_gib": total_src as f64 / 1073741824.0,
        "out_gib": total_out as f64 / 1073741824.0,
        "ratio_x": (total_src as f64) / (total_out.max(1) as f64),
        "elapsed_sec": t_all.elapsed().as_secs_f64(),
    });
    Ok(serde_json::to_string_pretty(&summary).unwrap())
}
