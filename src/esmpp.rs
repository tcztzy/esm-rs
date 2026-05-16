use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use candle_nn::{Embedding, Init, Linear, Module, VarBuilder, embedding, linear_no_bias};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use mlx_rs::ops::indexing::IndexOp;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use mlx_rs::{Array, Dtype as MlxDtype};
use serde_json::Value;

use crate::{Error, Result};

// ── Constants ──────────────────────────────────────────────────────

const ESMPP_PAD_TOKEN_ID: u32 = 1;
const ESMPP_CLS_TOKEN_ID: u32 = 0;
const ESMPP_EOS_TOKEN_ID: u32 = 2;
const ESMPP_UNK_TOKEN_ID: u32 = 3;
const ESMPP_MASK_TOKEN_ID: u32 = 32;

const EXPANSION_RATIO_NUM: usize = 8;
const EXPANSION_RATIO_DEN: usize = 3;
const LAYER_NORM_EPS: f64 = 1e-5;
const ROPE_BASE: f64 = 10000.0;

// ── Helpers ────────────────────────────────────────────────────────

fn read_str<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidData(format!("config.json is missing string field {key:?}")))
}

fn read_usize(value: &Value, key: &str) -> Result<usize> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| Error::InvalidData(format!("config.json is missing integer field {key:?}")))
}

fn candle_err(err: candle_core::Error) -> Error {
    Error::InvalidData(format!("candle error: {err}"))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn mlx_err(err: impl std::fmt::Display) -> Error {
    Error::InvalidData(format!("mlx error: {err}"))
}

// ── EsmppConfig ────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EsmppConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub vocab_size: usize,
    pub pad_token_id: u32,
    pub cls_token_id: u32,
    pub eos_token_id: u32,
    pub unk_token_id: u32,
    pub mask_token_id: u32,
}

impl EsmppConfig {
    pub fn from_checkpoint(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let config_path = path
            .parent()
            .map(|parent| parent.join("config.json"))
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "checkpoint path {:?} has no parent directory for config.json lookup",
                    path
                ))
            })?;
        let raw = std::fs::read_to_string(&config_path)?;
        let value: Value = serde_json::from_str(&raw).map_err(|err| {
            Error::InvalidData(format!("failed to parse {:?} as json: {err}", config_path))
        })?;
        let model_type = read_str(&value, "model_type")?;
        if model_type != "ESMplusplus" {
            return Err(Error::Unsupported(format!(
                "unsupported model_type {model_type:?}; expected \"ESMplusplus\""
            )));
        }
        Ok(Self {
            d_model: read_usize(&value, "hidden_size")?,
            n_heads: read_usize(&value, "num_attention_heads")?,
            n_layers: read_usize(&value, "num_hidden_layers")?,
            vocab_size: read_usize(&value, "vocab_size")?,
            pad_token_id: ESMPP_PAD_TOKEN_ID,
            cls_token_id: ESMPP_CLS_TOKEN_ID,
            eos_token_id: ESMPP_EOS_TOKEN_ID,
            unk_token_id: ESMPP_UNK_TOKEN_ID,
            mask_token_id: ESMPP_MASK_TOKEN_ID,
        })
    }

    fn core_config(&self) -> EsmppCoreConfig {
        EsmppCoreConfig {
            d_model: self.d_model,
            n_heads: self.n_heads,
            n_layers: self.n_layers,
            vocab_size: self.vocab_size,
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn residue_scaling_factor(&self) -> f64 {
        (self.n_layers as f64 / 36.0).sqrt()
    }
}

// ── EsmppCoreConfig (crate-internal) ───────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EsmppCoreConfig {
    pub(crate) d_model: usize,
    pub(crate) n_heads: usize,
    pub(crate) n_layers: usize,
    pub(crate) vocab_size: usize,
}

impl EsmppCoreConfig {
    fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    fn ff_hidden_dim(&self) -> usize {
        let expanded = self.d_model * EXPANSION_RATIO_NUM;
        let rounded = expanded.div_ceil(EXPANSION_RATIO_DEN);
        rounded.div_ceil(256) * 256
    }

    fn residue_scaling_factor(&self) -> f64 {
        (self.n_layers as f64 / 36.0).sqrt()
    }
}

// ── EsmppCoreTokenizer (crate-internal) ────────────────────────────

#[derive(Debug, Clone)]
pub(crate) struct EsmppCoreTokenizer {
    vocab: HashMap<char, u32>,
    start_token_id: u32,
    eos_token_id: u32,
    unk_token_id: Option<u32>,
}

impl EsmppCoreTokenizer {
    pub(crate) fn new(start_token_id: u32, eos_token_id: u32, unk_token_id: Option<u32>) -> Self {
        let tokens = [
            'L', 'A', 'G', 'V', 'S', 'E', 'R', 'T', 'I', 'D', 'P', 'K', 'Q', 'N', 'F', 'Y', 'M',
            'H', 'W', 'C', 'X', 'B', 'U', 'Z', 'O', '.', '-', '|',
        ];
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (idx, token) in tokens.into_iter().enumerate() {
            vocab.insert(token, idx as u32 + 4);
        }
        Self {
            vocab,
            start_token_id,
            eos_token_id,
            unk_token_id,
        }
    }

    pub(crate) fn encode(&self, sequence: &str) -> Result<Vec<u32>> {
        let mut tokens = Vec::with_capacity(sequence.len() + 2);
        tokens.push(self.start_token_id);
        for aa in sequence.chars() {
            let aa = aa.to_ascii_uppercase();
            let token_id = self
                .vocab
                .get(&aa)
                .copied()
                .or(self.unk_token_id)
                .ok_or_else(|| {
                    Error::InvalidArgument(format!("unsupported amino acid token {aa:?}"))
                })?;
            tokens.push(token_id);
        }
        tokens.push(self.eos_token_id);
        Ok(tokens)
    }
}

// ── EsmppSequenceTokenizer ─────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct EsmppSequenceTokenizer {
    inner: EsmppCoreTokenizer,
}

impl EsmppSequenceTokenizer {
    pub fn new(config: &EsmppConfig) -> Self {
        Self {
            inner: EsmppCoreTokenizer::new(
                config.cls_token_id,
                config.eos_token_id,
                Some(config.unk_token_id),
            ),
        }
    }

    pub fn encode(&self, sequence: &str) -> Vec<u32> {
        self.inner
            .encode(sequence)
            .expect("ESM++ tokenizer maps unknown tokens to UNK")
    }
}

// ── MLX inner model (macOS aarch64) ─────────────────────────────────

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
struct MlxEsmppInner {
    config: EsmppConfig,
    tokenizer: EsmppSequenceTokenizer,
    weights: HashMap<String, Array>,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl MlxEsmppInner {
    fn weight(&self, name: &str) -> Result<&Array> {
        self.weights
            .get(name)
            .ok_or_else(|| Error::InvalidData(format!("missing MLX tensor {name:?}")))
    }

    fn layer_norm(&self, x: &Array, prefix: &str, bias: bool) -> Result<Array> {
        let weight = self.weight(&format!("{prefix}.weight"))?;
        let bias = if bias {
            Some(self.weight(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        mlx_rs::fast::layer_norm(x, Some(weight), bias, LAYER_NORM_EPS as f32).map_err(mlx_err)
    }

    fn linear(&self, x: &Array, weight: &str) -> Result<Array> {
        x.matmul(self.weight(weight)?.t()).map_err(mlx_err)
    }

    fn attention(&self, x: &Array, prefix: &str) -> Result<Array> {
        let x = self.layer_norm(x, &format!("{prefix}.layernorm_qkv.0"), true)?;
        let qkv = self.linear(&x, &format!("{prefix}.layernorm_qkv.1.weight"))?;
        let chunks = qkv.split(3, -1).map_err(mlx_err)?;
        let q = self.layer_norm(&chunks[0], &format!("{prefix}.q_ln"), false)?;
        let k = self.layer_norm(&chunks[1], &format!("{prefix}.k_ln"), false)?;
        let v = chunks[2].clone();
        let seq_len = q.dim(1);
        let n_heads = self.config.n_heads as i32;
        let head_dim = (self.config.d_model / self.config.n_heads) as i32;

        let q = q
            .reshape(&[1, seq_len, n_heads, head_dim])
            .and_then(|t| t.transpose_axes(&[0, 2, 1, 3]))
            .map_err(mlx_err)?;
        let k = k
            .reshape(&[1, seq_len, n_heads, head_dim])
            .and_then(|t| t.transpose_axes(&[0, 2, 1, 3]))
            .map_err(mlx_err)?;
        let v = v
            .reshape(&[1, seq_len, n_heads, head_dim])
            .and_then(|t| t.transpose_axes(&[0, 2, 1, 3]))
            .map_err(mlx_err)?;
        let q = mlx_rs::fast::rope(&q, head_dim, false, ROPE_BASE as f32, 1.0, 0, None)
            .map_err(mlx_err)?;
        let k = mlx_rs::fast::rope(&k, head_dim, false, ROPE_BASE as f32, 1.0, 0, None)
            .map_err(mlx_err)?;
        let att = mlx_rs::fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            1.0 / (head_dim as f32).sqrt(),
            None,
        )
        .map_err(mlx_err)?;
        let att = att
            .transpose_axes(&[0, 2, 1, 3])
            .and_then(|t| t.reshape(&[1, seq_len, self.config.d_model as i32]))
            .map_err(mlx_err)?;
        self.linear(&att, &format!("{prefix}.out_proj.weight"))
    }

    fn feed_forward(&self, x: &Array, prefix: &str) -> Result<Array> {
        let x = self.layer_norm(x, &format!("{prefix}.0"), true)?;
        let x = self.linear(&x, &format!("{prefix}.1.weight"))?;
        let chunks = x.split(2, -1).map_err(mlx_err)?;
        let x = mlx_rs::nn::silu(&chunks[0])
            .map(|s| s * &chunks[1])
            .map_err(mlx_err)?;
        self.linear(&x, &format!("{prefix}.3.weight"))
    }

    fn block(&self, x: &Array, idx: usize) -> Result<Array> {
        let prefix = format!("transformer.blocks.{idx}");
        let scale = self.config.residue_scaling_factor() as f32;
        let attn = self.attention(x, &format!("{prefix}.attn"))? / scale;
        let x = x + &attn;
        let ffn = self.feed_forward(&x, &format!("{prefix}.ffn"))? / scale;
        Ok(x + ffn)
    }

    fn forward_sequence(&self, sequence: &str) -> Result<(Array, usize)> {
        let tokens = self
            .tokenizer
            .encode(sequence)
            .into_iter()
            .map(|token| token as i32)
            .collect::<Vec<_>>();
        let residue_count = tokens.len().saturating_sub(2);
        let token_tensor = Array::from_slice(&tokens, &[1, tokens.len() as i32]);
        let mut x = self
            .weight("embed.weight")?
            .index(&token_tensor)
            .as_dtype(MlxDtype::Float32)
            .map_err(mlx_err)?;
        for idx in 0..self.config.n_layers {
            x = self.block(&x, idx)?;
        }
        x = self.layer_norm(&x, "transformer.norm", false)?;
        let residues = x.index((0, 1..residue_count as i32 + 1, ..));
        Ok((residues, residue_count))
    }

    fn embed_sequence(&self, sequence: &str) -> Result<Vec<Vec<f32>>> {
        let (x, residue_count) = self.forward_sequence(sequence)?;
        let values = x.as_slice::<f32>().to_vec();
        let dim = self.config.d_model;
        Ok(values
            .chunks(dim)
            .take(residue_count)
            .map(|row| row.to_vec())
            .collect())
    }

    fn mean_pooled_embedding(&self, sequence: &str) -> Result<Vec<f32>> {
        let (x, residue_count) = self.forward_sequence(sequence)?;
        if residue_count == 0 {
            return Ok(vec![0.0; self.config.d_model]);
        }
        let pooled = x.mean_axis(0, None).map_err(mlx_err)?;
        Ok(pooled.as_slice::<f32>().to_vec())
    }
}

// ── Candle rotary embedding ────────────────────────────────────────

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    fn new(dim: usize, seq_len: usize, dev: &Device, dtype: DType) -> Result<Self> {
        let half_dim = dim / 2;
        let inv_freq = (0..half_dim)
            .map(|i| 1f32 / (ROPE_BASE.powf((2 * i) as f64 / dim as f64) as f32))
            .collect::<Vec<_>>();
        let positions = (0..seq_len).map(|i| i as f32).collect::<Vec<_>>();
        let inv_freq = Tensor::from_vec(inv_freq, half_dim, dev).map_err(candle_err)?;
        let positions = Tensor::from_vec(positions, seq_len, dev).map_err(candle_err)?;
        let freqs = positions
            .reshape((seq_len, 1))
            .and_then(|p| p.broadcast_mul(&inv_freq.reshape((1, half_dim))?))
            .map_err(candle_err)?;
        let cos = freqs
            .cos()
            .and_then(|t| t.to_dtype(dtype))
            .map_err(candle_err)?;
        let sin = freqs
            .sin()
            .and_then(|t| t.to_dtype(dtype))
            .map_err(candle_err)?;
        Ok(Self { cos, sin })
    }

    fn apply(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((
            profile("attn.rope_q", q.device(), || {
                candle_nn::rotary_emb::rope_thd(
                    &q.contiguous().map_err(candle_err)?,
                    &self.cos,
                    &self.sin,
                )
                .map_err(candle_err)
            })?,
            profile("attn.rope_k", k.device(), || {
                candle_nn::rotary_emb::rope_thd(
                    &k.contiguous().map_err(candle_err)?,
                    &self.cos,
                    &self.sin,
                )
                .map_err(candle_err)
            })?,
        ))
    }
}

// ── Candle layer norm ──────────────────────────────────────────────

#[derive(Debug)]
struct EsmppLayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl EsmppLayerNorm {
    fn load(size: usize, has_bias: bool, vb: VarBuilder<'_>) -> Result<Self> {
        let weight = vb
            .get_with_hints(size, "weight", Init::Const(1.0))
            .map_err(candle_err)?;
        let bias = if has_bias {
            vb.get_with_hints(size, "bias", Init::Const(0.0))
                .map_err(candle_err)?
        } else {
            Tensor::zeros(size, vb.dtype(), vb.device()).map_err(candle_err)?
        };
        Ok(Self { weight, bias })
    }
}

impl Module for EsmppLayerNorm {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let x = if x.is_contiguous() {
            x.clone()
        } else {
            x.contiguous()?
        };
        candle_nn::ops::layer_norm(&x, &self.weight, &self.bias, LAYER_NORM_EPS as f32)
    }
}

// ── Candle attention ───────────────────────────────────────────────

#[derive(Debug)]
struct EsmppCoreAttention {
    layernorm_qkv_ln: EsmppLayerNorm,
    layernorm_qkv_proj: Linear,
    q_ln: EsmppLayerNorm,
    k_ln: EsmppLayerNorm,
    out_proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl EsmppCoreAttention {
    fn load(config: &EsmppCoreConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let layernorm_qkv_ln =
            EsmppLayerNorm::load(config.d_model, true, vb.pp("layernorm_qkv.0"))?;
        let layernorm_qkv_proj =
            linear_no_bias(config.d_model, config.d_model * 3, vb.pp("layernorm_qkv.1"))
                .map_err(candle_err)?;
        let q_ln = EsmppLayerNorm::load(config.d_model, false, vb.pp("q_ln"))?;
        let k_ln = EsmppLayerNorm::load(config.d_model, false, vb.pp("k_ln"))?;
        let out_proj = linear_no_bias(config.d_model, config.d_model, vb.pp("out_proj"))
            .map_err(candle_err)?;
        Ok(Self {
            layernorm_qkv_ln,
            layernorm_qkv_proj,
            q_ln,
            k_ln,
            out_proj,
            n_heads: config.n_heads,
            head_dim: config.head_dim(),
        })
    }

    fn forward(&self, x: &Tensor, rotary: &RotaryEmbedding) -> Result<Tensor> {
        let x = profile("attn.ln_qkv", x.device(), || {
            self.layernorm_qkv_ln.forward(x).map_err(candle_err)
        })?;
        let qkv = profile("attn.qkv_proj", x.device(), || {
            self.layernorm_qkv_proj.forward(&x).map_err(candle_err)
        })?;
        let chunks = qkv.chunk(3, candle_core::D::Minus1).map_err(candle_err)?;
        let q = profile("attn.q_ln", x.device(), || {
            self.q_ln.forward(&chunks[0]).map_err(candle_err)
        })?;
        let k = profile("attn.k_ln", x.device(), || {
            self.k_ln.forward(&chunks[1]).map_err(candle_err)
        })?;
        let v = chunks[2].clone();
        let (batch, seq_len, _) = q.dims3().map_err(candle_err)?;
        let q = q
            .reshape((batch, seq_len, self.n_heads, self.head_dim))
            .map_err(candle_err)?;
        let k = k
            .reshape((batch, seq_len, self.n_heads, self.head_dim))
            .map_err(candle_err)?;
        let v = v
            .reshape((batch, seq_len, self.n_heads, self.head_dim))
            .map_err(candle_err)?;
        let (q, k) = rotary.apply(&q, &k)?;
        let q = profile("attn.q_transpose", q.device(), || {
            q.transpose(1, 2)
                .and_then(|t| t.contiguous())
                .map_err(candle_err)
        })?;
        let k = profile("attn.k_transpose", k.device(), || {
            k.transpose(1, 2)
                .and_then(|t| t.contiguous())
                .map_err(candle_err)
        })?;
        let v = profile("attn.v_transpose", v.device(), || {
            v.transpose(1, 2)
                .and_then(|t| t.contiguous())
                .map_err(candle_err)
        })?;
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        let att = profile("attn.sdpa", q.device(), || {
            crate::attention::scaled_dot_product_attention(&q, &k, &v, scale)
        })?;
        let att = profile("attn.merge", att.device(), || {
            att.transpose(1, 2)
                .and_then(|t| t.reshape((batch, seq_len, self.n_heads * self.head_dim)))
                .map_err(candle_err)
        })?;
        profile("attn.out_proj", att.device(), || {
            self.out_proj.forward(&att).map_err(candle_err)
        })
    }
}

// ── Candle feed-forward ────────────────────────────────────────────

#[derive(Debug)]
struct EsmppCoreFeedForward {
    ln: EsmppLayerNorm,
    in_proj: Linear,
    out_proj: Linear,
}

impl EsmppCoreFeedForward {
    fn load(config: &EsmppCoreConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let ln = EsmppLayerNorm::load(config.d_model, true, vb.pp("0"))?;
        let in_proj = linear_no_bias(config.d_model, config.ff_hidden_dim() * 2, vb.pp("1"))
            .map_err(candle_err)?;
        let out_proj = linear_no_bias(config.ff_hidden_dim(), config.d_model, vb.pp("3"))
            .map_err(candle_err)?;
        Ok(Self {
            ln,
            in_proj,
            out_proj,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = profile("ffn.ln", x.device(), || {
            self.ln.forward(x).map_err(candle_err)
        })?;
        let x = profile("ffn.in_proj", x.device(), || {
            self.in_proj.forward(&x).map_err(candle_err)
        })?;
        let x = profile("ffn.swiglu", x.device(), || {
            candle_nn::ops::swiglu(&x).map_err(candle_err)
        })?;
        profile("ffn.out_proj", x.device(), || {
            self.out_proj.forward(&x).map_err(candle_err)
        })
    }
}

// ── Candle transformer block ───────────────────────────────────────

#[derive(Debug)]
struct EsmppCoreBlock {
    attn: EsmppCoreAttention,
    ffn: EsmppCoreFeedForward,
    scaling_factor: f64,
}

impl EsmppCoreBlock {
    fn load(config: &EsmppCoreConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            attn: EsmppCoreAttention::load(config, vb.pp("attn"))?,
            ffn: EsmppCoreFeedForward::load(config, vb.pp("ffn"))?,
            scaling_factor: config.residue_scaling_factor(),
        })
    }

    fn forward(&self, x: &Tensor, rotary: &RotaryEmbedding) -> Result<Tensor> {
        let attn = self.attn.forward(x, rotary)?;
        let attn = profile("block.attn_scale", x.device(), || {
            attn.affine(1.0 / self.scaling_factor, 0.0)
                .map_err(candle_err)
        })?;
        let x = profile("block.attn_residual", x.device(), || {
            x.broadcast_add(&attn).map_err(candle_err)
        })?;
        let ffn = self.ffn.forward(&x)?;
        let ffn = profile("block.ffn_scale", x.device(), || {
            ffn.affine(1.0 / self.scaling_factor, 0.0)
                .map_err(candle_err)
        })?;
        profile("block.ffn_residual", x.device(), || {
            x.broadcast_add(&ffn).map_err(candle_err)
        })
    }
}

// ── Profiling infrastructure ───────────────────────────────────────

#[derive(Debug, Clone, Copy, Default)]
struct ProfileEntry {
    count: usize,
    ms: f64,
}

static PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();
static PROFILE: OnceLock<Mutex<BTreeMap<&'static str, ProfileEntry>>> = OnceLock::new();

fn profile_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| std::env::var_os("ESM_RS_PROFILE").is_some())
}

fn profile<T>(name: &'static str, device: &Device, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if !profile_enabled() {
        return f();
    }
    device.synchronize().map_err(candle_err)?;
    let start = Instant::now();
    let value = f()?;
    device.synchronize().map_err(candle_err)?;
    let mut profile = PROFILE
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .expect("profile mutex");
    let entry = profile.entry(name).or_default();
    entry.count += 1;
    entry.ms += start.elapsed().as_secs_f64() * 1_000.0;
    Ok(value)
}

fn print_and_reset_profile() {
    if !profile_enabled() {
        return;
    }
    let mut profile = PROFILE
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .expect("profile mutex");
    let total_ms = profile.values().map(|entry| entry.ms).sum::<f64>();
    eprintln!("esm-rs-profile total_sync_ms={total_ms:.3}");
    for (name, entry) in profile.iter() {
        let pct = if total_ms > 0.0 {
            entry.ms * 100.0 / total_ms
        } else {
            0.0
        };
        eprintln!(
            "esm-rs-profile {name} count={} total_ms={:.3} avg_ms={:.3} pct={pct:.1}",
            entry.count,
            entry.ms,
            entry.ms / entry.count as f64
        );
    }
    profile.clear();
}

// ── CandleEsmppCore (crate-internal) ───────────────────────────────

#[derive(Debug)]
pub(crate) struct CandleEsmppCore {
    config: EsmppCoreConfig,
    tokenizer: EsmppCoreTokenizer,
    embed: Embedding,
    blocks: Vec<EsmppCoreBlock>,
    norm: EsmppLayerNorm,
    device: Device,
    dtype: DType,
    rotary_cache: RefCell<HashMap<usize, RotaryEmbedding>>,
}

impl CandleEsmppCore {
    pub(crate) fn load(
        path: impl AsRef<Path>,
        config: EsmppCoreConfig,
        tokenizer: EsmppCoreTokenizer,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let path = path.as_ref();
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device) }
            .map_err(candle_err)?;
        let embed =
            embedding(config.vocab_size, config.d_model, vb.pp("embed")).map_err(candle_err)?;
        let mut blocks = Vec::with_capacity(config.n_layers);
        for idx in 0..config.n_layers {
            blocks.push(EsmppCoreBlock::load(
                &config,
                vb.pp(format!("transformer.blocks.{idx}")),
            )?);
        }
        let norm = EsmppLayerNorm::load(config.d_model, false, vb.pp("transformer.norm"))?;
        Ok(Self {
            config,
            tokenizer,
            embed,
            blocks,
            norm,
            device: device.clone(),
            dtype,
            rotary_cache: RefCell::new(HashMap::new()),
        })
    }

    fn rotary(&self, seq_len: usize) -> Result<RotaryEmbedding> {
        if let Some(rotary) = self.rotary_cache.borrow().get(&seq_len) {
            return Ok(rotary.clone());
        }
        let rotary =
            RotaryEmbedding::new(self.config.head_dim(), seq_len, &self.device, self.dtype)?;
        self.rotary_cache
            .borrow_mut()
            .insert(seq_len, rotary.clone());
        Ok(rotary)
    }

    pub(crate) fn tokenize_batch_tensor(&self, sequences: &[String]) -> Result<Tensor> {
        let first = sequences.first().ok_or_else(|| {
            Error::InvalidArgument("batch must contain at least one sequence".into())
        })?;
        let residue_count = first.len();
        if sequences
            .iter()
            .any(|sequence| sequence.len() != residue_count)
        {
            return Err(Error::InvalidArgument(
                "uniform benchmark batches require equal sequence lengths".into(),
            ));
        }
        let token_len = residue_count + 2;
        let mut tokens = Vec::with_capacity(sequences.len() * token_len);
        for sequence in sequences {
            tokens.extend(self.tokenizer.encode(sequence)?);
        }
        Tensor::from_vec(tokens, (sequences.len(), token_len), &self.device).map_err(candle_err)
    }

    fn forward_sequence(&self, sequence: &str) -> Result<(Tensor, usize)> {
        let tokens = self.tokenizer.encode(sequence)?;
        let residue_count = tokens.len().saturating_sub(2);
        let token_tensor =
            Tensor::from_vec(tokens, (1, residue_count + 2), &self.device).map_err(candle_err)?;
        self.forward_token_tensor(&token_tensor, residue_count)
    }

    pub(crate) fn forward_token_tensor(
        &self,
        token_tensor: &Tensor,
        residue_count: usize,
    ) -> Result<(Tensor, usize)> {
        let (batch, token_len) = token_tensor.dims2().map_err(candle_err)?;
        if token_len != residue_count + 2 {
            return Err(Error::InvalidArgument(format!(
                "token tensor length {token_len} does not match residue_count {residue_count}"
            )));
        }
        let mut x = profile("embed", &self.device, || {
            self.embed.forward(token_tensor).map_err(candle_err)
        })?;
        let rotary = self.rotary(residue_count + 2)?;
        for block in &self.blocks {
            x = block.forward(&x, &rotary)?;
        }
        let x = profile("final.norm", &self.device, || {
            self.norm.forward(&x).map_err(candle_err)
        })?;
        let x = profile("final.narrow", &self.device, || {
            x.narrow(1, 1, residue_count).map_err(candle_err)
        })?;
        let (rows, cols, _) = x.dims3().map_err(candle_err)?;
        debug_assert_eq!(rows, batch);
        debug_assert_eq!(cols, residue_count);
        print_and_reset_profile();
        Ok((x, residue_count))
    }

    pub(crate) fn embed_sequence(&self, sequence: &str) -> Result<Vec<Vec<f32>>> {
        let (x, residue_count) = self.forward_sequence(sequence)?;
        let x = x
            .reshape((residue_count, self.config.d_model))
            .map_err(candle_err)?;
        x.to_dtype(DType::F32)
            .and_then(|x| x.to_vec2::<f32>())
            .map_err(candle_err)
    }

    pub(crate) fn mean_pooled_embedding(&self, sequence: &str) -> Result<Vec<f32>> {
        let (residues, residue_count) = self.forward_sequence(sequence)?;
        if residue_count == 0 {
            return Ok(vec![0.0; self.config.d_model]);
        }
        let residues = residues
            .reshape((residue_count, self.config.d_model))
            .map_err(candle_err)?;
        let pooled =
            (residues.sum(0).map_err(candle_err)? / residue_count as f64).map_err(candle_err)?;
        pooled
            .to_dtype(DType::F32)
            .and_then(|pooled| pooled.to_vec1::<f32>())
            .map_err(candle_err)
    }

    pub(crate) fn mean_pooled_batch_from_tokens(
        &self,
        token_tensor: &Tensor,
        residue_count: usize,
    ) -> Result<Tensor> {
        let (residues, _) = self.forward_token_tensor(token_tensor, residue_count)?;
        if residue_count == 0 {
            return Tensor::zeros(
                (
                    token_tensor.dim(0).map_err(candle_err)?,
                    self.config.d_model,
                ),
                self.dtype,
                &self.device,
            )
            .map_err(candle_err);
        }
        (residues.sum(1).map_err(candle_err)? / residue_count as f64).map_err(candle_err)
    }

    pub(crate) fn mean_pooled_batch_tensor(&self, sequences: &[String]) -> Result<Tensor> {
        let token_tensor = self.tokenize_batch_tensor(sequences)?;
        let residue_count = sequences
            .first()
            .map(|sequence| sequence.len())
            .unwrap_or(0);
        self.mean_pooled_batch_from_tokens(&token_tensor, residue_count)
    }
}

// ── Unified EsmppModel ─────────────────────────────────────────────

enum EsmppBackend {
    Candle {
        model: CandleEsmppCore,
    },
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    Mlx {
        model: MlxEsmppInner,
    },
}

/// Unified ESM++ model. Use [`EsmppModel::load_candle`] or
/// [`EsmppModel::load_mlx`] to construct with the desired backend.
pub struct EsmppModel {
    backend: EsmppBackend,
}

impl EsmppModel {
    /// Explicit Candle backend with device and dtype control.
    pub fn load_candle(path: impl AsRef<Path>, device: &Device, dtype: DType) -> Result<Self> {
        let path = path.as_ref();
        let config = EsmppConfig::from_checkpoint(path)?;
        let tokenizer = EsmppCoreTokenizer::new(
            config.cls_token_id,
            config.eos_token_id,
            Some(config.unk_token_id),
        );
        let model = CandleEsmppCore::load(path, config.core_config(), tokenizer, device, dtype)?;
        Ok(Self {
            backend: EsmppBackend::Candle { model },
        })
    }

    /// Explicit MLX backend (macOS aarch64 only).
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn load_mlx(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let config = EsmppConfig::from_checkpoint(path)?;
        let tokenizer = EsmppSequenceTokenizer::new(&config);
        let weights = Array::load_safetensors(path).map_err(mlx_err)?;
        Ok(Self {
            backend: EsmppBackend::Mlx {
                model: MlxEsmppInner {
                    config,
                    tokenizer,
                    weights,
                },
            },
        })
    }

    /// Name of the active backend: `"candle"` or `"mlx"`.
    pub fn backend_name(&self) -> &'static str {
        match &self.backend {
            EsmppBackend::Candle { .. } => "candle",
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            EsmppBackend::Mlx { .. } => "mlx",
        }
    }

    pub fn embed_sequence(&self, sequence: &str) -> Result<Vec<Vec<f32>>> {
        match &self.backend {
            EsmppBackend::Candle { model } => model.embed_sequence(sequence),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            EsmppBackend::Mlx { model } => model.embed_sequence(sequence),
        }
    }

    pub fn mean_pooled_embedding(&self, sequence: &str) -> Result<Vec<f32>> {
        match &self.backend {
            EsmppBackend::Candle { model } => model.mean_pooled_embedding(sequence),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            EsmppBackend::Mlx { model } => model.mean_pooled_embedding(sequence),
        }
    }

    /// Batch tensor tokenization (Candle-only; MLX returns `Err(Unsupported)`).
    pub fn tokenize_batch_tensor(&self, sequences: &[String]) -> Result<Tensor> {
        match &self.backend {
            EsmppBackend::Candle { model } => model.tokenize_batch_tensor(sequences),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            EsmppBackend::Mlx { .. } => Err(Error::Unsupported(
                "batch tensor methods are only available with the Candle backend".into(),
            )),
        }
    }

    /// Mean-pooled batch embeddings from token tensor (Candle-only).
    pub fn mean_pooled_batch_from_tokens(
        &self,
        token_tensor: &Tensor,
        residue_count: usize,
    ) -> Result<Tensor> {
        match &self.backend {
            EsmppBackend::Candle { model } => {
                model.mean_pooled_batch_from_tokens(token_tensor, residue_count)
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            EsmppBackend::Mlx { .. } => Err(Error::Unsupported(
                "batch tensor methods are only available with the Candle backend".into(),
            )),
        }
    }

    /// Mean-pooled batch embeddings from string sequences (Candle-only).
    pub fn mean_pooled_batch_tensor(&self, sequences: &[String]) -> Result<Tensor> {
        match &self.backend {
            EsmppBackend::Candle { model } => model.mean_pooled_batch_tensor(sequences),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            EsmppBackend::Mlx { .. } => Err(Error::Unsupported(
                "batch tensor methods are only available with the Candle backend".into(),
            )),
        }
    }
}

// ── Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_adds_special_tokens() {
        let config = EsmppConfig {
            d_model: 1152,
            n_heads: 18,
            n_layers: 36,
            vocab_size: 64,
            pad_token_id: ESMPP_PAD_TOKEN_ID,
            cls_token_id: ESMPP_CLS_TOKEN_ID,
            eos_token_id: ESMPP_EOS_TOKEN_ID,
            unk_token_id: ESMPP_UNK_TOKEN_ID,
            mask_token_id: ESMPP_MASK_TOKEN_ID,
        };
        let tokenizer = EsmppSequenceTokenizer::new(&config);
        let encoded = tokenizer.encode("LAG|?");
        assert_eq!(
            encoded,
            vec![
                ESMPP_CLS_TOKEN_ID,
                4,
                5,
                6,
                31,
                ESMPP_UNK_TOKEN_ID,
                ESMPP_EOS_TOKEN_ID
            ]
        );
    }
}
