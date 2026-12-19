//! Shared codec primitives for Atom Quantizer.
//!
//! The public modules are shared by the main adaptive codec and the separate
//! Q2 composer research binary. OQ03 includes complete decoder recipes while
//! the reader retains explicitly labeled legacy OQ02 support.

pub mod a22;
pub mod allocation;
pub mod atq;
pub mod atq_bench;
pub mod calibration;
pub mod cosmos_atq5_gguf;
pub mod cosmos_atq5_gpu_quant;
pub mod cosmos_bench;
pub mod cosmos_bench_atq5;
pub mod cosmos_bw16_codec;
pub mod cosmos_codec;
pub mod cosmos_leech24_codec;
pub mod cosmos_proj_leech24_codec;
#[cfg(feature = "cuda")]
pub mod cuda_backend;
pub mod encoded;
pub mod gguf;
pub mod metrics;
pub mod oq;
pub mod safetensors;
pub mod stacks;
pub mod thermostate_quant;
pub mod wq;
