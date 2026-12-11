//! Pure-Rust out-of-core streaming `safetensors` reader with exact OCP
//! `F8_E4M3FN` + `128x128` `weight_scale_inv`, `BF16`, `F16`, and `F32` decoding.

#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: u64,
    pub data_end: u64,
}

#[derive(Clone, Debug)]
pub struct SafeTensorsFile {
    pub path: PathBuf,
    pub data_base: u64,
    pub tensors: HashMap<String, TensorMeta>,
}

#[derive(Clone, Debug)]
pub struct ModelIndex {
    pub model_dir: PathBuf,
    pub weight_map: HashMap<String, String>,
    pub shard_headers: HashMap<String, SafeTensorsFile>,
}

/// Exact OCP `E4M3FN` byte -> `f32` decoder (`exp=15, mant=7` is NaN -> `0.0` flagged).
#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> (f32, bool) {
    let sign = (b & 0x80) != 0;
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 15 && (b & 0x07) == 7 {
        return (0.0, true);
    }
    let mag = if exp == 0 {
        mant * (1.0f32 / 512.0f32)
    } else {
        let pow2 = 2.0f32.powi(exp - 7);
        (1.0f32 + mant * 0.125f32) * pow2
    };
    (if sign { -mag } else { mag }, false)
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x03ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mant = m;
            let mut exp = 127i32 - 14;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03ff;
            (s << 31) | ((exp as u32) << 23) | (mant << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    if !x.is_finite() {
        return if x.is_nan() {
            0x7e00
        } else if x.is_sign_negative() {
            0xfbff
        } else {
            0x7bff
        };
    }
    let clamped = x.clamp(-65504.0, 65504.0);
    let b = clamped.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x007f_ffff;
    if exp <= 101 {
        return s;
    }
    if exp < 113 {
        let m = 0x0080_0000 | mant;
        let shift = 113 - exp;
        let round_bit = 1u32 << (12 + shift);
        let mut frac = m >> (13 + shift);
        let rem = m & ((1u32 << (13 + shift)) - 1);
        if rem > round_bit || (rem == round_bit && (frac & 1) != 0) {
            frac += 1;
        }
        if frac >= 0x0400 {
            return s | (1 << 10);
        }
        return s | (frac as u16);
    }
    let e_h = exp - 112;
    if e_h >= 31 {
        return s | 0x7bff;
    }
    let mut frac = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (frac & 1) != 0) {
        frac += 1;
        if frac >= 0x0400 {
            if e_h + 1 >= 31 {
                return s | 0x7bff;
            }
            return s | (((e_h as u16) + 1) << 10);
        }
    }
    s | ((e_h as u16) << 10) | (frac as u16)
}

#[inline]
pub fn dtype_bytes(dtype: &str) -> Result<usize, String> {
    match dtype {
        "F8_E4M3" | "U8" | "I8" => Ok(1),
        "BF16" | "F16" => Ok(2),
        "F32" | "I32" | "U32" => Ok(4),
        other => Err(format!("unsupported safetensors dtype {other}")),
    }
}

fn parse_safetensors_json(s: &str) -> Result<HashMap<String, TensorMeta>, String> {
    let val: serde_json::Value =
        serde_json::from_str(s).map_err(|e| format!("parse safetensors header json: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "safetensors header must be a JSON object".to_string())?;
    let mut out = HashMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let m = v
            .as_object()
            .ok_or_else(|| format!("header entry for {k} must be an object"))?;
        let dtype = m
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("missing dtype for {k}"))?
            .to_string();
        let shape_arr = m
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("missing shape for {k}"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            let dv = d
                .as_u64()
                .ok_or_else(|| format!("non-integer shape dim for {k}"))?;
            shape.push(dv as usize);
        }
        let offs = m
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("missing data_offsets for {k}"))?;
        if offs.len() != 2 {
            return Err(format!("bad data_offsets len for {k}"));
        }
        let start = offs[0]
            .as_u64()
            .ok_or_else(|| format!("bad start offset for {k}"))?;
        let end = offs[1]
            .as_u64()
            .ok_or_else(|| format!("bad end offset for {k}"))?;
        if end < start {
            return Err(format!("invalid offsets {start}..{end} for {k}"));
        }
        out.insert(
            k.clone(),
            TensorMeta {
                dtype,
                shape,
                data_start: start,
                data_end: end,
            },
        );
    }
    Ok(out)
}

pub fn read_safetensors_header(path: &Path) -> Result<SafeTensorsFile, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len {}: {e}", path.display()))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len > 64 * 1024 * 1024 {
        return Err(format!(
            "header too large ({hdr_len} B) in {}",
            path.display()
        ));
    }
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let s = std::str::from_utf8(&hdr_bytes).map_err(|e| format!("utf8 header: {e}"))?;
    let tensors = parse_safetensors_json(s)?;
    Ok(SafeTensorsFile {
        path: path.to_path_buf(),
        data_base: 8 + hdr_len,
        tensors,
    })
}

pub fn read_tensor_bytes_range(
    path: &Path,
    file: &SafeTensorsFile,
    name: &str,
    byte_offset: u64,
    byte_len: usize,
) -> Result<Vec<u8>, String> {
    let meta = file
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let total_len = meta.data_end - meta.data_start;
    if byte_offset + (byte_len as u64) > total_len {
        return Err(format!(
            "tensor {name} range {}..{} exceeds tensor length {}",
            byte_offset,
            byte_offset + byte_len as u64,
            total_len
        ));
    }
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    f.seek(SeekFrom::Start(file.data_base + meta.data_start + byte_offset))
        .map_err(|e| format!("seek {name}: {e}"))?;
    let mut buf = vec![0u8; byte_len];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read {name}: {e}"))?;
    Ok(buf)
}

pub fn read_tensor_bytes(
    path: &Path,
    file: &SafeTensorsFile,
    name: &str,
) -> Result<Vec<u8>, String> {
    let meta = file
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let len = usize::try_from(meta.data_end - meta.data_start)
        .map_err(|_| format!("tensor {name} byte length overflows usize"))?;
    read_tensor_bytes_range(path, file, name, 0, len)
}

pub fn dequant_fp8_block128_rows(
    fp8: &[u8],
    scale_inv_stripe: &[f32],
    start_row: usize,
    actual_rows: usize,
    cols: usize,
    scale_start_br: usize,
    bc_cnt: usize,
) -> Result<(Vec<f32>, usize), String> {
    if fp8.len() != actual_rows * cols {
        return Err(format!(
            "fp8 chunk len {} != {}*{}",
            fp8.len(),
            actual_rows,
            cols
        ));
    }
    let mut out = vec![0.0f32; actual_rows * cols];
    let mut nan_cnt = 0usize;
    for r_loc in 0..actual_rows {
        let br_global = (start_row + r_loc) >> 7;
        if br_global < scale_start_br {
            return Err("scale block row underflow".into());
        }
        let br_loc = br_global - scale_start_br;
        let s_row = br_loc * bc_cnt;
        let row_off = r_loc * cols;
        for c in 0..cols {
            let bc = c >> 7;
            let s = *scale_inv_stripe
                .get(s_row + bc)
                .ok_or_else(|| "scale_inv stripe out of bounds".to_string())?;
            let (v, is_nan) = fp8_e4m3fn_to_f32(fp8[row_off + c]);
            if is_nan {
                nan_cnt += 1;
            }
            out[row_off + c] = v * s;
        }
    }
    Ok((out, nan_cnt))
}

impl ModelIndex {
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let idx_text = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("read {}: {e}", index_path.display()))?;
        let val: serde_json::Value =
            serde_json::from_str(&idx_text).map_err(|e| format!("parse index json: {e}"))?;
        let wm = val
            .get("weight_map")
            .and_then(|x| x.as_object())
            .ok_or_else(|| "index missing weight_map object".to_string())?;
        let mut weight_map = HashMap::with_capacity(wm.len());
        for (k, v) in wm {
            if let Some(s) = v.as_str() {
                weight_map.insert(k.clone(), s.to_string());
            }
        }
        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            weight_map,
            shard_headers: HashMap::new(),
        })
    }

    pub fn open_single_shard(shard_path: &Path) -> Result<(SafeTensorsFile, Vec<String>), String> {
        let st = read_safetensors_header(shard_path)?;
        let mut names: Vec<String> = st.tensors.keys().cloned().collect();
        names.sort();
        Ok((st, names))
    }

    pub fn shard_for_tensor(&self, name: &str) -> Result<&str, String> {
        self.weight_map
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| format!("tensor {name} not present in model index"))
    }

    pub fn header_for_shard(&mut self, shard_rel: &str) -> Result<&SafeTensorsFile, String> {
        if !self.shard_headers.contains_key(shard_rel) {
            let p = self.model_dir.join(shard_rel);
            let hdr = read_safetensors_header(&p)?;
            self.shard_headers.insert(shard_rel.to_string(), hdr);
        }
        Ok(self.shard_headers.get(shard_rel).unwrap())
    }

    /// Reads ONLY `[start_row .. start_row + chunk_rows)` of a 2D tensor into `Vec<f32>`,
    /// reading only the exact file byte slice and matching `128`-row scale stripe.
    pub fn read_2d_row_chunk(
        &mut self,
        tensor_name: &str,
        start_row: usize,
        chunk_rows: usize,
    ) -> Result<(Vec<f32>, usize, usize), String> {
        let shard = self.shard_for_tensor(tensor_name)?.to_string();
        self.header_for_shard(&shard)?;
        let (rows, cols, dtype, path, hdr) = {
            let hdr = self.shard_headers.get(&shard).unwrap();
            let meta = hdr
                .tensors
                .get(tensor_name)
                .ok_or_else(|| format!("missing tensor {tensor_name} in {shard}"))?;
            if meta.shape.len() != 2 {
                return Err(format!("tensor {tensor_name} shape {:?} is not 2D", meta.shape));
            }
            (
                meta.shape[0],
                meta.shape[1],
                meta.dtype.clone(),
                hdr.path.clone(),
                hdr.clone(),
            )
        };
        if start_row >= rows {
            return Err(format!("start_row {start_row} >= rows {rows} for {tensor_name}"));
        }
        let actual_rows = (rows - start_row).min(chunk_rows);
        let model_dir = self.model_dir.clone();
        read_2d_row_chunk_from_file(&model_dir, &path, &hdr, Some(self), tensor_name, rows, cols, &dtype, start_row, actual_rows)
    }

    pub fn read_2d_full(&mut self, tensor_name: &str) -> Result<(Vec<f32>, usize, usize), String> {
        let shard = self.shard_for_tensor(tensor_name)?.to_string();
        let rows = {
            let hdr = self.header_for_shard(&shard)?;
            let meta = hdr
                .tensors
                .get(tensor_name)
                .ok_or_else(|| format!("missing tensor {tensor_name}"))?;
            if meta.shape.len() != 2 {
                return Err(format!("tensor {tensor_name} is not 2D"));
            }
            meta.shape[0]
        };
        self.read_2d_row_chunk(tensor_name, 0, rows)
    }

    pub fn load_glm_expert(
        &mut self,
        layer: usize,
        expert: usize,
    ) -> Result<GlmExpertWeights, String> {
        let prefix = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
        let (gate, gr, gc) = self.read_2d_full(&format!("{prefix}.gate_proj.weight"))?;
        let (up, ur, uc) = self.read_2d_full(&format!("{prefix}.up_proj.weight"))?;
        let (down, dr, dc) = self.read_2d_full(&format!("{prefix}.down_proj.weight"))?;
        if gate.iter().chain(&up).chain(&down).any(|x| !x.is_finite()) {
            return Err(format!("nonfinite values decoded in L{layer}.E{expert}"));
        }
        Ok(GlmExpertWeights {
            layer,
            expert,
            gate,
            gate_shape: (gr, gc),
            up,
            up_shape: (ur, uc),
            down,
            down_shape: (dr, dc),
        })
    }
}

#[derive(Clone, Debug)]
pub struct GlmExpertWeights {
    pub layer: usize,
    pub expert: usize,
    pub gate: Vec<f32>,
    pub gate_shape: (usize, usize),
    pub up: Vec<f32>,
    pub up_shape: (usize, usize),
    pub down: Vec<f32>,
    pub down_shape: (usize, usize),
}

/// Decodes `[start_row .. start_row + actual_rows)` of a 2D tensor directly from `hdr`.
#[allow(clippy::too_many_arguments)]
pub fn read_2d_row_chunk_from_file(
    _model_dir: &Path,
    path: &Path,
    hdr: &SafeTensorsFile,
    mut opt_index: Option<&mut ModelIndex>,
    tensor_name: &str,
    rows: usize,
    cols: usize,
    dtype: &str,
    start_row: usize,
    actual_rows: usize,
) -> Result<(Vec<f32>, usize, usize), String> {
    let eb = dtype_bytes(dtype)?;
    let byte_off = (start_row * cols * eb) as u64;
    let byte_len = actual_rows * cols * eb;
    let raw = read_tensor_bytes_range(path, hdr, tensor_name, byte_off, byte_len)?;

    match dtype {
        "F32" => {
            let mut out = Vec::with_capacity(actual_rows * cols);
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok((out, actual_rows, cols))
        }
        "BF16" => {
            let mut out = Vec::with_capacity(actual_rows * cols);
            for ch in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok((out, actual_rows, cols))
        }
        "F16" => {
            let mut out = Vec::with_capacity(actual_rows * cols);
            for ch in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok((out, actual_rows, cols))
        }
        "F8_E4M3" => {
            let scale_name = format!("{tensor_name}_scale_inv");
            let br_total = rows.div_ceil(128);
            let bc_cnt = cols.div_ceil(128);
            let br_start = start_row >> 7;
            let br_end = (start_row + actual_rows - 1) >> 7;
            let s_rows = br_end - br_start + 1;
            let s_off = (br_start * bc_cnt * 4) as u64;
            let s_len = s_rows * bc_cnt * 4;

            let scale_bytes = if let Some(smeta) = hdr.tensors.get(&scale_name) {
                if smeta.dtype != "F32" || smeta.shape != [br_total, bc_cnt] {
                    return Err(format!(
                        "unexpected scale_inv meta ({}, {:?}) for {tensor_name}",
                        smeta.dtype, smeta.shape
                    ));
                }
                read_tensor_bytes_range(path, hdr, &scale_name, s_off, s_len)?
            } else if let Some(idx) = opt_index.as_mut() {
                let s_shard = idx.shard_for_tensor(&scale_name)?.to_string();
                let s_hdr = idx.header_for_shard(&s_shard)?.clone();
                let spath = s_hdr.path.clone();
                read_tensor_bytes_range(&spath, &s_hdr, &scale_name, s_off, s_len)?
            } else {
                return Err(format!("missing {scale_name} in shard for {tensor_name}"));
            };
            let mut scale_inv = Vec::with_capacity(s_rows * bc_cnt);
            for ch in scale_bytes.chunks_exact(4) {
                scale_inv.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            let (out, nan_cnt) = dequant_fp8_block128_rows(
                &raw,
                &scale_inv,
                start_row,
                actual_rows,
                cols,
                br_start,
                bc_cnt,
            )?;
            if nan_cnt > 0 {
                return Err(format!("decoded {nan_cnt} FP8 NaN bytes in {tensor_name}"));
            }
            Ok((out, actual_rows, cols))
        }
        other => Err(format!("unsupported dtype {other} for {tensor_name}")),
    }
}

/// Reads any arbitrary-rank small tensor (`1D`, `3D`, etc.) cleanly into `Vec<f32>`.
pub fn read_small_tensor_f32(
    path: &Path,
    hdr: &SafeTensorsFile,
    tensor_name: &str,
) -> Result<(Vec<f32>, Vec<usize>), String> {
    let meta = hdr
        .tensors
        .get(tensor_name)
        .ok_or_else(|| format!("missing tensor {tensor_name}"))?;
    let raw = read_tensor_bytes(path, hdr, tensor_name)?;
    let out = match meta.dtype.as_str() {
        "F32" => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        "BF16" => raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        "F16" => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        other => return Err(format!("small tensor {tensor_name} unsupported dtype {other}")),
    };
    Ok((out, meta.shape.clone()))
}

/// Groups shard-local tensor names cleanly sorted (weights before misc, omitting `weight_scale_inv`).
pub fn classify_shard_tensors(hdr: &SafeTensorsFile) -> (Vec<String>, Vec<String>) {
    let mut mat_2d = BTreeMap::<String, ()>::new();
    let mut other = BTreeMap::<String, ()>::new();
    for (name, meta) in &hdr.tensors {
        if name.ends_with(".weight_scale_inv") {
            continue;
        }
        if meta.shape.len() == 2 {
            mat_2d.insert(name.clone(), ());
        } else {
            other.insert(name.clone(), ());
        }
    }
    (mat_2d.into_keys().collect(), other.into_keys().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_bf16_f16_and_chunked_dequant_are_exact() {
        let (z, zn) = fp8_e4m3fn_to_f32(0x00);
        assert_eq!(z, 0.0);
        assert!(!zn);
        let (one, on) = fp8_e4m3fn_to_f32(0x38); // sign=0 exp=7 mant=0 => 1.0
        assert_eq!(one, 1.0);
        assert!(!on);
        let (neg, nn) = fp8_e4m3fn_to_f32(0xB8);
        assert_eq!(neg, -1.0);
        assert!(!nn);
        let (nan_v, is_nan) = fp8_e4m3fn_to_f32(0x7F);
        assert_eq!(nan_v, 0.0);
        assert!(is_nan);

        // f16 round-trip across normal & subnormal range.
        for &v in &[0.0f32, 1.0, -1.5, 0.015625, 123.5, 65504.0, -0.0005] {
            let h = f32_to_f16(v);
            let dec = f16_to_f32(h);
            assert!((dec - v).abs() <= v.abs() * 1e-3 + 1e-4, "v={v} dec={dec}");
        }

        // Full vs chunked 128x128 FP8 dequant equivalence across 300x256 matrix.
        let rows = 300usize;
        let cols = 256usize;
        let fp8: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 37) % 120) as u8) & 0x76)
            .collect();
        let br_cnt = rows.div_ceil(128); // 3
        let bc_cnt = cols.div_ceil(128); // 2
        let scales: Vec<f32> = (0..br_cnt * bc_cnt)
            .map(|k| 0.05 + 0.03 * (k as f32))
            .collect();
        let (full, nan0) =
            dequant_fp8_block128_rows(&fp8, &scales, 0, rows, cols, 0, bc_cnt).unwrap();
        assert_eq!(nan0, 0);

        let mut chunk_cat = Vec::new();
        let mut r = 0;
        let chunk_rows = 96; // intentionally unaligned to 128!
        while r < rows {
            let act = (rows - r).min(chunk_rows);
            let br_s = r >> 7;
            let br_e = (r + act - 1) >> 7;
            let (ch, n) = dequant_fp8_block128_rows(
                &fp8[r * cols..(r + act) * cols],
                &scales[br_s * bc_cnt..(br_e + 1) * bc_cnt],
                r,
                act,
                cols,
                br_s,
                bc_cnt,
            )
            .unwrap();
            assert_eq!(n, 0);
            chunk_cat.extend_from_slice(&ch);
            r += act;
        }
        assert_eq!(full, chunk_cat);
    }
}
