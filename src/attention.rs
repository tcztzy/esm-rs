use candle_core::Tensor;

use crate::{Error, Result};

pub(crate) fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
) -> Result<Tensor> {
    if q.device().is_cpu() {
        return eager_attention(q, k, v, scale);
    }
    if q.device().is_metal() {
        return candle_nn::ops::sdpa(q, k, v, scale, 1.0).map_err(candle_err);
    }
    #[cfg(feature = "cuda")]
    if q.device().is_cuda() {
        return cuda_flash_attention(q, k, v, scale);
    }
    eager_attention(q, k, v, scale)
}

#[cfg(feature = "cuda")]
fn cuda_flash_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor> {
    let q = q.transpose(1, 2).map_err(candle_err)?;
    let k = k.transpose(1, 2).map_err(candle_err)?;
    let v = v.transpose(1, 2).map_err(candle_err)?;
    candle_flash_attn::flash_attn(&q, &k, &v, scale, false)
        .and_then(|att| att.transpose(1, 2))
        .map_err(candle_err)
}

fn eager_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor> {
    let kt = k
        .transpose(2, 3)
        .and_then(|t| t.contiguous())
        .map_err(candle_err)?;
    let scores = q.broadcast_matmul(&kt).map_err(candle_err)?;
    let scores = if scale == 1.0 {
        scores
    } else {
        (scores * scale as f64).map_err(candle_err)?
    };
    let att = candle_nn::ops::softmax(&scores, candle_core::D::Minus1).map_err(candle_err)?;
    att.broadcast_matmul(v).map_err(candle_err)
}

fn candle_err(err: candle_core::Error) -> Error {
    Error::InvalidData(format!("candle error: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn cpu_attention_matches_eager_attention() {
        let dev = Device::Cpu;
        let q = Tensor::from_vec(
            (0..24).map(|v| v as f32 / 20.0).collect::<Vec<_>>(),
            (1, 2, 3, 4),
            &dev,
        )
        .expect("q tensor");
        let k = Tensor::from_vec(
            (0..24).map(|v| (23 - v) as f32 / 25.0).collect::<Vec<_>>(),
            (1, 2, 3, 4),
            &dev,
        )
        .expect("k tensor");
        let v = Tensor::from_vec(
            (0..24).map(|v| (v % 7) as f32 / 10.0).collect::<Vec<_>>(),
            (1, 2, 3, 4),
            &dev,
        )
        .expect("v tensor");

        let fused = scaled_dot_product_attention(&q, &k, &v, 0.5).expect("attention");
        let eager = eager_attention(&q, &k, &v, 0.5).expect("eager attention");
        let fused = fused.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let eager = eager.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (fused, eager) in fused.iter().zip(eager.iter()) {
            assert!((fused - eager).abs() < 1e-5, "{fused} {eager}");
        }
    }
}
