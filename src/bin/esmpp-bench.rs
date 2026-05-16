use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::DType;
use clap::{Parser, ValueEnum};
use esm_rs::EsmppModel;

const AAS: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";
const MODEL_ID: &str = "Synthyra/ESMplusplus_large";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DeviceArg {
    Cuda,
    Mps,
}

impl DeviceArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Mps => "mps",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum DtypeArg {
    Float32,
    Float16,
    Bfloat16,
}

impl DtypeArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Float16 => "float16",
            Self::Bfloat16 => "bfloat16",
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    version = env!("CARGO_PKG_VERSION"),
    about = "Benchmark batched ESM++ inference with the candle implementation"
)]
struct Args {
    #[arg(value_name = "CHECKPOINT")]
    checkpoint: PathBuf,

    #[arg(long, value_enum)]
    device: DeviceArg,

    #[arg(long, value_enum)]
    dtype: DtypeArg,

    #[arg(long = "seq-len")]
    seq_len: usize,

    #[arg(long = "batch-size")]
    batch_size: usize,

    #[arg(long = "warmup-batches", default_value_t = 10)]
    warmup_batches: usize,

    #[arg(long = "timed-batches", default_value_t = 100)]
    timed_batches: usize,

    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[ERROR]\x1b[1;31m {err}\x1b[0m");
            std::process::ExitCode::from(1)
        }
    }
}

fn run() -> esm_rs::Result<()> {
    let args = Args::parse();
    if args.seq_len == 0 {
        return Err(esm_rs::Error::InvalidArgument(
            "--seq-len must be greater than zero".into(),
        ));
    }
    if args.batch_size == 0 {
        return Err(esm_rs::Error::InvalidArgument(
            "--batch-size must be greater than zero".into(),
        ));
    }
    if args.timed_batches == 0 {
        return Err(esm_rs::Error::InvalidArgument(
            "--timed-batches must be greater than zero".into(),
        ));
    }

    let sequences = generate_sequences(args.batch_size, args.seq_len, args.seed);
    let device = esm_rs::candle_device(args.device.as_str())?;
    let dtype = esm_rs::candle_dtype(args.dtype.as_str())?;

    let load_start = Instant::now();
    let model = EsmppModel::load_candle(&args.checkpoint, &device, dtype)?;
    esm_rs::synchronize_candle_device(&device)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1_000.0;
    let batch_tokens = model.tokenize_batch_tensor(&sequences)?;
    esm_rs::synchronize_candle_device(&device)?;

    let warmup_start = Instant::now();
    let mut last = None;
    for _ in 0..args.warmup_batches {
        let pooled = model.mean_pooled_batch_from_tokens(&batch_tokens, args.seq_len)?;
        black_box(&pooled);
        last = Some(pooled);
    }
    if last.is_none() {
        last = Some(model.mean_pooled_batch_from_tokens(&batch_tokens, args.seq_len)?);
    }
    esm_rs::synchronize_candle_device(&device)?;
    let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1_000.0;

    let last = last.expect("warmup or validation output");
    let output_shape = last.dims().to_vec();
    let hidden_dim = output_shape.get(1).copied().unwrap_or(0);
    let output = last
        .to_dtype(DType::F32)
        .map_err(|err| esm_rs::Error::InvalidData(format!("candle error: {err}")))?
        .to_vec2::<f32>()
        .map_err(|err| esm_rs::Error::InvalidData(format!("candle error: {err}")))?;
    let finite = output.iter().flatten().all(|value| value.is_finite());
    if !finite {
        return Err(esm_rs::Error::InvalidData(
            "project output contains NaN or Inf".into(),
        ));
    }

    let timed_start = Instant::now();
    for _ in 0..args.timed_batches {
        let pooled = model.mean_pooled_batch_from_tokens(&batch_tokens, args.seq_len)?;
        black_box(&pooled);
    }
    esm_rs::synchronize_candle_device(&device)?;
    let timed_ms = timed_start.elapsed().as_secs_f64() * 1_000.0;
    let timed_batches = args.timed_batches as f64;
    let batch_size = args.batch_size as f64;
    let model_tokens = ((args.seq_len + 2) * args.batch_size * args.timed_batches) as f64;
    let residue_tokens = (args.seq_len * args.batch_size * args.timed_batches) as f64;
    let elapsed_sec = timed_ms / 1_000.0;

    println!(
        "{}",
        serde_json::json!({
            "schema": "esm-rs.esmc-bench.v1",
            "status": "ok",
            "scheme": "project",
            "backend": "candle",
            "model": MODEL_ID,
            "checkpoint": args.checkpoint,
            "device": args.device.as_str(),
            "dtype": args.dtype.as_str(),
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "warmup_batches": args.warmup_batches,
            "timed_batches": args.timed_batches,
            "seed": args.seed,
            "load_ms": load_ms,
            "warmup_ms": warmup_ms,
            "timed_ms": timed_ms,
            "ms_per_batch": timed_ms / timed_batches,
            "ms_per_sequence": timed_ms / (timed_batches * batch_size),
            "tokens_per_sec_model": model_tokens / elapsed_sec,
            "tokens_per_sec_residue": residue_tokens / elapsed_sec,
            "output_shape": output_shape,
            "hidden_dim": hidden_dim,
            "finite": true,
            "peak_memory_bytes": null,
            "env": {
                "command": std::env::args().collect::<Vec<_>>(),
                "platform": std::env::consts::OS,
                "arch": std::env::consts::ARCH,
            },
        })
    );
    Ok(())
}

fn generate_sequences(batch_size: usize, seq_len: usize, seed: u64) -> Vec<String> {
    let mut state = seed;
    (0..batch_size)
        .map(|_| {
            let mut sequence = String::with_capacity(seq_len);
            for _ in 0..seq_len {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                sequence.push(AAS[(state % AAS.len() as u64) as usize] as char);
            }
            sequence
        })
        .collect()
}
