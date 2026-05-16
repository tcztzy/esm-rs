use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, LayerNorm, Linear, Module, VarBuilder, embedding, layer_norm, linear};
use serde_json::Value;

use crate::{Error, Result};

const ESM_PAD_TOKEN_ID: u32 = 1;
const ESM_CLS_TOKEN_ID: u32 = 0;
const ESM_EOS_TOKEN_ID: u32 = 2;
const ESM_UNK_TOKEN_ID: u32 = 3;
const ESM_MASK_TOKEN_ID: u32 = 32;
const ESM_LAYER_NORM_EPS: f64 = 1e-5;
const ESM_ROPE_BASE: f64 = 10000.0;
const ESM_MASK_RATIO_TRAIN: f64 = 0.15 * 0.8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PositionEmbeddingType {
    Absolute,
    Rotary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EsmConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub pad_token_id: u32,
    pub cls_token_id: u32,
    pub eos_token_id: u32,
    pub unk_token_id: u32,
    pub mask_token_id: u32,
    position_embedding_type: PositionEmbeddingType,
    emb_layer_norm_before: bool,
    token_dropout: bool,
}

impl EsmConfig {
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
        if !matches!(model_type, "esm" | "fast_esm") {
            return Err(Error::Unsupported(format!(
                "unsupported model_type {model_type:?}; expected \"esm\" or \"fast_esm\""
            )));
        }
        let position_embedding_type = match value
            .get("position_embedding_type")
            .and_then(Value::as_str)
            .unwrap_or("absolute")
        {
            "absolute" => PositionEmbeddingType::Absolute,
            "rotary" => PositionEmbeddingType::Rotary,
            other => {
                return Err(Error::Unsupported(format!(
                    "unsupported position_embedding_type {other:?}"
                )));
            }
        };
        Ok(Self {
            d_model: read_usize(&value, "hidden_size")?,
            n_heads: read_usize(&value, "num_attention_heads")?,
            n_layers: read_usize(&value, "num_hidden_layers")?,
            intermediate_size: read_usize(&value, "intermediate_size")?,
            vocab_size: read_usize(&value, "vocab_size")?,
            pad_token_id: read_u32(&value, "pad_token_id").unwrap_or(ESM_PAD_TOKEN_ID),
            cls_token_id: ESM_CLS_TOKEN_ID,
            eos_token_id: read_u32(&value, "eos_token_id").unwrap_or(ESM_EOS_TOKEN_ID),
            unk_token_id: ESM_UNK_TOKEN_ID,
            mask_token_id: read_u32(&value, "mask_token_id").unwrap_or(ESM_MASK_TOKEN_ID),
            position_embedding_type,
            emb_layer_norm_before: read_bool(&value, "emb_layer_norm_before").unwrap_or(false),
            token_dropout: read_bool(&value, "token_dropout").unwrap_or(false),
        })
    }

    fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

#[derive(Debug, Clone)]
pub struct EsmSequenceTokenizer {
    vocab: HashMap<char, u32>,
    cls_token_id: u32,
    eos_token_id: u32,
    unk_token_id: u32,
}

impl EsmSequenceTokenizer {
    pub fn new(config: &EsmConfig) -> Self {
        let tokens = [
            'L', 'A', 'G', 'V', 'S', 'E', 'R', 'T', 'I', 'D', 'P', 'K', 'Q', 'N', 'F', 'Y', 'M',
            'H', 'W', 'C', 'X', 'B', 'U', 'Z', 'O', '.', '-',
        ];
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (idx, token) in tokens.into_iter().enumerate() {
            vocab.insert(token, idx as u32 + 4);
        }
        Self {
            vocab,
            cls_token_id: config.cls_token_id,
            eos_token_id: config.eos_token_id,
            unk_token_id: config.unk_token_id,
        }
    }

    pub fn encode(&self, sequence: &str) -> Vec<u32> {
        let mut tokens = Vec::with_capacity(sequence.len() + 2);
        tokens.push(self.cls_token_id);
        for aa in sequence.chars() {
            let aa = aa.to_ascii_uppercase();
            tokens.push(self.vocab.get(&aa).copied().unwrap_or(self.unk_token_id));
        }
        tokens.push(self.eos_token_id);
        tokens
    }
}

#[derive(Debug, Clone)]
struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    fn new(dim: usize, seq_len: usize, dev: &Device, dtype: DType) -> Result<Self> {
        let half_dim = dim / 2;
        let inv_freq = (0..half_dim)
            .map(|i| 1f32 / (ESM_ROPE_BASE.powf((2 * i) as f64 / dim as f64) as f32))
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
            apply_rotary(q, &self.cos, &self.sin)?,
            apply_rotary(k, &self.cos, &self.sin)?,
        ))
    }
}

fn apply_rotary(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (batch, heads, seq_len, head_dim) = x.dims4().map_err(candle_err)?;
    let half = head_dim / 2;
    let x1 = x.narrow(3, 0, half).map_err(candle_err)?;
    let x2 = x.narrow(3, half, half).map_err(candle_err)?;
    let cos = cos
        .narrow(0, 0, seq_len)
        .and_then(|t| t.reshape((1, 1, seq_len, half)))
        .map_err(candle_err)?;
    let sin = sin
        .narrow(0, 0, seq_len)
        .and_then(|t| t.reshape((1, 1, seq_len, half)))
        .map_err(candle_err)?;
    let rot1 = (&x1.broadcast_mul(&cos).map_err(candle_err)?
        - &x2.broadcast_mul(&sin).map_err(candle_err)?)
        .map_err(candle_err)?;
    let rot2 = (&x2.broadcast_mul(&cos).map_err(candle_err)?
        + &x1.broadcast_mul(&sin).map_err(candle_err)?)
        .map_err(candle_err)?;
    Tensor::cat(&[&rot1, &rot2], 3)
        .and_then(|t| t.reshape((batch, heads, seq_len, head_dim)))
        .map_err(candle_err)
}

fn gelu(x: &Tensor) -> Result<Tensor> {
    let cdf = (x / std::f64::consts::SQRT_2)
        .map_err(candle_err)?
        .erf()
        .and_then(|t| t.affine(1.0, 1.0))
        .and_then(|t| t * 0.5)
        .map_err(candle_err)?;
    x.broadcast_mul(&cdf).map_err(candle_err)
}

#[derive(Debug)]
struct EsmAttention {
    ln: LayerNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    out_proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl EsmAttention {
    fn load(config: &EsmConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            ln: layer_norm(config.d_model, ESM_LAYER_NORM_EPS, vb.pp("LayerNorm"))
                .map_err(candle_err)?,
            query: linear(config.d_model, config.d_model, vb.pp("self.query"))
                .map_err(candle_err)?,
            key: linear(config.d_model, config.d_model, vb.pp("self.key")).map_err(candle_err)?,
            value: linear(config.d_model, config.d_model, vb.pp("self.value"))
                .map_err(candle_err)?,
            out_proj: linear(config.d_model, config.d_model, vb.pp("output.dense"))
                .map_err(candle_err)?,
            n_heads: config.n_heads,
            head_dim: config.head_dim(),
        })
    }

    fn forward(&self, x: &Tensor, rotary: Option<&RotaryEmbedding>) -> Result<Tensor> {
        let residual = x;
        let x = self.ln.forward(x).map_err(candle_err)?;
        let (_, seq_len, _) = x.dims3().map_err(candle_err)?;
        let q = self
            .query
            .forward(&x)
            .and_then(|t| t.reshape((1, seq_len, self.n_heads, self.head_dim)))
            .and_then(|t| t.transpose(1, 2))
            .map_err(candle_err)?
            .affine(1.0 / (self.head_dim as f64).sqrt(), 0.0)
            .map_err(candle_err)?;
        let k = self
            .key
            .forward(&x)
            .and_then(|t| t.reshape((1, seq_len, self.n_heads, self.head_dim)))
            .and_then(|t| t.transpose(1, 2))
            .map_err(candle_err)?;
        let v = self
            .value
            .forward(&x)
            .and_then(|t| t.reshape((1, seq_len, self.n_heads, self.head_dim)))
            .and_then(|t| t.transpose(1, 2))
            .map_err(candle_err)?;
        let q = q.contiguous().map_err(candle_err)?;
        let k = k.contiguous().map_err(candle_err)?;
        let v = v.contiguous().map_err(candle_err)?;
        let (q, k) = match rotary {
            Some(rotary) => rotary.apply(&q, &k)?,
            None => (q, k),
        };
        let att = crate::attention::scaled_dot_product_attention(&q, &k, &v, 1.0)?;
        let att = att
            .transpose(1, 2)
            .and_then(|t| t.reshape((1, seq_len, self.n_heads * self.head_dim)))
            .map_err(candle_err)?;
        let att = self.out_proj.forward(&att).map_err(candle_err)?;
        residual.broadcast_add(&att).map_err(candle_err)
    }
}

#[derive(Debug)]
struct EsmFeedForward {
    ln: LayerNorm,
    in_proj: Linear,
    out_proj: Linear,
}

impl EsmFeedForward {
    fn load(config: &EsmConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            ln: layer_norm(config.d_model, ESM_LAYER_NORM_EPS, vb.pp("LayerNorm"))
                .map_err(candle_err)?,
            in_proj: linear(
                config.d_model,
                config.intermediate_size,
                vb.pp("intermediate.dense"),
            )
            .map_err(candle_err)?,
            out_proj: linear(
                config.intermediate_size,
                config.d_model,
                vb.pp("output.dense"),
            )
            .map_err(candle_err)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let residual = x;
        let x = self.ln.forward(x).map_err(candle_err)?;
        let x = self.in_proj.forward(&x).map_err(candle_err)?;
        let x = gelu(&x)?;
        let x = self.out_proj.forward(&x).map_err(candle_err)?;
        residual.broadcast_add(&x).map_err(candle_err)
    }
}

#[derive(Debug)]
struct EsmBlock {
    attn: EsmAttention,
    ffn: EsmFeedForward,
}

impl EsmBlock {
    fn load(config: &EsmConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            attn: EsmAttention::load(config, vb.pp("attention"))?,
            ffn: EsmFeedForward::load(config, vb)?,
        })
    }

    fn forward(&self, x: &Tensor, rotary: Option<&RotaryEmbedding>) -> Result<Tensor> {
        let x = self.attn.forward(x, rotary)?;
        self.ffn.forward(&x)
    }
}

#[derive(Debug)]
pub struct CandleEsmModel {
    config: EsmConfig,
    tokenizer: EsmSequenceTokenizer,
    embed: Embedding,
    position_embeddings: Option<Embedding>,
    embed_norm: Option<LayerNorm>,
    blocks: Vec<EsmBlock>,
    norm: LayerNorm,
    device: Device,
    dtype: DType,
    rotary_cache: RefCell<HashMap<usize, RotaryEmbedding>>,
}

impl CandleEsmModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::load_on_device(path, &Device::Cpu)
    }

    pub fn load_on_device(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        Self::load_on_device_with_dtype(path, device, DType::F32)
    }

    pub fn load_on_device_with_dtype(
        path: impl AsRef<Path>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let path = path.as_ref();
        let config = EsmConfig::from_checkpoint(path)?;
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device) }
            .map_err(candle_err)?;
        let embed = embedding(
            config.vocab_size,
            config.d_model,
            vb.pp("esm.embeddings.word_embeddings"),
        )
        .map_err(candle_err)?;
        let position_embeddings = match config.position_embedding_type {
            PositionEmbeddingType::Absolute => Some(
                embedding(
                    config.vocab_size.max(1026),
                    config.d_model,
                    vb.pp("esm.embeddings.position_embeddings"),
                )
                .map_err(candle_err)?,
            ),
            PositionEmbeddingType::Rotary => None,
        };
        let embed_norm = if config.emb_layer_norm_before {
            Some(
                layer_norm(
                    config.d_model,
                    ESM_LAYER_NORM_EPS,
                    vb.pp("esm.embeddings.layer_norm"),
                )
                .map_err(candle_err)?,
            )
        } else {
            None
        };
        let norm = layer_norm(
            config.d_model,
            ESM_LAYER_NORM_EPS,
            vb.pp("esm.encoder.emb_layer_norm_after"),
        )
        .map_err(candle_err)?;
        let mut blocks = Vec::with_capacity(config.n_layers);
        for idx in 0..config.n_layers {
            blocks.push(EsmBlock::load(
                &config,
                vb.pp(format!("esm.encoder.layer.{idx}")),
            )?);
        }
        Ok(Self {
            tokenizer: EsmSequenceTokenizer::new(&config),
            config,
            embed,
            position_embeddings,
            embed_norm,
            blocks,
            norm,
            device: device.clone(),
            dtype,
            rotary_cache: RefCell::new(HashMap::new()),
        })
    }

    fn rotary(&self, seq_len: usize) -> Result<Option<RotaryEmbedding>> {
        if self.config.position_embedding_type != PositionEmbeddingType::Rotary {
            return Ok(None);
        }
        if let Some(rotary) = self.rotary_cache.borrow().get(&seq_len) {
            return Ok(Some(rotary.clone()));
        }
        let rotary =
            RotaryEmbedding::new(self.config.head_dim(), seq_len, &self.device, self.dtype)?;
        self.rotary_cache
            .borrow_mut()
            .insert(seq_len, rotary.clone());
        Ok(Some(rotary))
    }

    fn forward_sequence(&self, sequence: &str) -> Result<(Tensor, usize)> {
        let tokens = self.tokenizer.encode(sequence);
        let seq_len = tokens.len();
        let residue_count = seq_len.saturating_sub(2);
        let mask_count = tokens
            .iter()
            .filter(|&&token| token == self.config.mask_token_id)
            .count();
        let token_tensor =
            Tensor::from_vec(tokens, (1, seq_len), &self.device).map_err(candle_err)?;
        let mut x = self.embed.forward(&token_tensor).map_err(candle_err)?;
        if self.config.token_dropout {
            let observed_mask_ratio = mask_count as f64 / seq_len as f64;
            let scale = (1.0 - ESM_MASK_RATIO_TRAIN) / (1.0 - observed_mask_ratio);
            x = x.affine(scale, 0.0).map_err(candle_err)?;
        }
        if let Some(position_embeddings) = &self.position_embeddings {
            let positions = (0..seq_len)
                .map(|idx| idx as u32 + self.config.pad_token_id + 1)
                .collect::<Vec<_>>();
            let position_tensor =
                Tensor::from_vec(positions, (1, seq_len), &self.device).map_err(candle_err)?;
            let position_x = position_embeddings
                .forward(&position_tensor)
                .map_err(candle_err)?;
            x = x.broadcast_add(&position_x).map_err(candle_err)?;
        }
        if let Some(embed_norm) = &self.embed_norm {
            x = embed_norm.forward(&x).map_err(candle_err)?;
        }
        let rotary = self.rotary(seq_len)?;
        for block in &self.blocks {
            x = block.forward(&x, rotary.as_ref())?;
        }
        let x = self.norm.forward(&x).map_err(candle_err)?;
        let x = x.i((0, 1..residue_count + 1, ..)).map_err(candle_err)?;
        Ok((x, residue_count))
    }

    pub fn embed_sequence(&self, sequence: &str) -> Result<Vec<Vec<f32>>> {
        let (x, _) = self.forward_sequence(sequence)?;
        x.to_dtype(DType::F32)
            .and_then(|x| x.to_vec2::<f32>())
            .map_err(candle_err)
    }

    pub fn mean_pooled_embedding(&self, sequence: &str) -> Result<Vec<f32>> {
        let (residues, residue_count) = self.forward_sequence(sequence)?;
        if residue_count == 0 {
            return Ok(vec![0.0; self.config.d_model]);
        }
        let pooled =
            (residues.sum(0).map_err(candle_err)? / residue_count as f64).map_err(candle_err)?;
        pooled
            .to_dtype(DType::F32)
            .and_then(|pooled| pooled.to_vec1::<f32>())
            .map_err(candle_err)
    }
}

fn read_bool(value: &Value, key: &str) -> Result<bool> {
    value
        .get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| Error::InvalidData(format!("config.json is missing boolean field {key:?}")))
}

fn read_str<'a>(value: &'a Value, key: &str) -> Result<&'a str> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidData(format!("config.json is missing string field {key:?}")))
}

fn read_u32(value: &Value, key: &str) -> Result<u32> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| Error::InvalidData(format!("config.json is missing integer field {key:?}")))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_adds_special_tokens() {
        let tokenizer = EsmSequenceTokenizer::new(&EsmConfig {
            d_model: 320,
            n_heads: 20,
            n_layers: 6,
            intermediate_size: 1280,
            vocab_size: 33,
            pad_token_id: ESM_PAD_TOKEN_ID,
            cls_token_id: ESM_CLS_TOKEN_ID,
            eos_token_id: ESM_EOS_TOKEN_ID,
            unk_token_id: ESM_UNK_TOKEN_ID,
            mask_token_id: ESM_MASK_TOKEN_ID,
            position_embedding_type: PositionEmbeddingType::Rotary,
            emb_layer_norm_before: false,
            token_dropout: true,
        });
        let encoded = tokenizer.encode("LAG");
        assert_eq!(encoded, vec![ESM_CLS_TOKEN_ID, 4, 5, 6, ESM_EOS_TOKEN_ID]);
    }

    #[test]
    fn tokenizer_uses_unk_for_unknown_tokens() {
        let tokenizer = EsmSequenceTokenizer::new(&EsmConfig {
            d_model: 320,
            n_heads: 20,
            n_layers: 6,
            intermediate_size: 1280,
            vocab_size: 33,
            pad_token_id: ESM_PAD_TOKEN_ID,
            cls_token_id: ESM_CLS_TOKEN_ID,
            eos_token_id: ESM_EOS_TOKEN_ID,
            unk_token_id: ESM_UNK_TOKEN_ID,
            mask_token_id: ESM_MASK_TOKEN_ID,
            position_embedding_type: PositionEmbeddingType::Rotary,
            emb_layer_norm_before: false,
            token_dropout: true,
        });
        let encoded = tokenizer.encode("J");
        assert_eq!(
            encoded,
            vec![ESM_CLS_TOKEN_ID, ESM_UNK_TOKEN_ID, ESM_EOS_TOKEN_ID]
        );
    }

    #[test]
    fn config_accepts_synthyra_fast_esm() {
        let root =
            std::env::temp_dir().join(format!("esm-rs-fast-esm-config-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create temp dir");
        std::fs::write(
            root.join("config.json"),
            r#"{
                "model_type": "fast_esm",
                "hidden_size": 320,
                "num_attention_heads": 20,
                "num_hidden_layers": 6,
                "intermediate_size": 1280,
                "vocab_size": 33,
                "pad_token_id": 1,
                "eos_token_id": 2,
                "mask_token_id": 32,
                "position_embedding_type": "rotary",
                "emb_layer_norm_before": false,
                "token_dropout": true
            }"#,
        )
        .expect("write config");

        let config =
            EsmConfig::from_checkpoint(root.join("model.safetensors")).expect("fast_esm config");
        assert_eq!(config.d_model, 320);
        assert_eq!(config.n_layers, 6);
        assert_eq!(
            config.position_embedding_type,
            PositionEmbeddingType::Rotary
        );

        std::fs::remove_dir_all(root).expect("remove temp dir");
    }

    #[test]
    fn config_accepts_esm1_absolute_variants() {
        for (name, emb_layer_norm_before) in [("esm1b", true), ("esm1v", false)] {
            let root =
                std::env::temp_dir().join(format!("esm-rs-{name}-config-{}", std::process::id()));
            std::fs::create_dir_all(&root).expect("create temp dir");
            std::fs::write(
                root.join("config.json"),
                format!(
                    r#"{{
                        "model_type": "esm",
                        "hidden_size": 1280,
                        "num_attention_heads": 20,
                        "num_hidden_layers": 33,
                        "intermediate_size": 5120,
                        "vocab_size": 33,
                        "pad_token_id": 1,
                        "eos_token_id": 2,
                        "mask_token_id": 32,
                        "position_embedding_type": "absolute",
                        "emb_layer_norm_before": {emb_layer_norm_before},
                        "token_dropout": true
                    }}"#
                ),
            )
            .expect("write config");

            let config =
                EsmConfig::from_checkpoint(root.join("model.safetensors")).expect("esm1 config");
            assert_eq!(config.d_model, 1280);
            assert_eq!(config.n_layers, 33);
            assert_eq!(
                config.position_embedding_type,
                PositionEmbeddingType::Absolute
            );
            assert_eq!(config.emb_layer_norm_before, emb_layer_norm_before);

            std::fs::remove_dir_all(root).expect("remove temp dir");
        }
    }
}
