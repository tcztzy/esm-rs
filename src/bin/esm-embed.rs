use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};
use esm_rs::CandleEsmModel;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum DeviceArg {
    Cpu,
    Cuda,
    Mps,
}

impl DeviceArg {
    fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Mps => "mps",
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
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
    about = "Generate ESM embeddings with the candle implementation"
)]
struct Args {
    #[arg(value_name = "CHECKPOINT")]
    checkpoint: PathBuf,

    #[arg(value_name = "SEQUENCE", required = true)]
    sequences: Vec<String>,

    #[arg(long = "mean-pooled")]
    mean_pooled: bool,

    #[arg(
        long,
        value_enum,
        help = "Candle device. Default: mps (Metal) on macOS, cpu elsewhere."
    )]
    device: Option<DeviceArg>,

    #[arg(long, value_enum, default_value_t = DtypeArg::Float32)]
    dtype: DtypeArg,

    #[arg(long, default_value_t = 1)]
    repeat: usize,

    #[arg(long = "timing-only")]
    timing_only: bool,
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
    if args.timing_only && args.sequences.len() != 1 {
        return Err(esm_rs::Error::InvalidArgument(
            "--timing-only only supports a single sequence".to_owned(),
        ));
    }
    let load_start = Instant::now();
    let device_name = args
        .device
        .map_or_else(esm_rs::default_candle_device_name, DeviceArg::as_str);
    let device = esm_rs::candle_device(device_name)?;
    let dtype = esm_rs::candle_dtype(args.dtype.as_str())?;
    let model = CandleEsmModel::load_on_device_with_dtype(&args.checkpoint, &device, dtype)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1_000.0;

    let infer_start = Instant::now();
    if args.mean_pooled {
        let mut last = Vec::new();
        let mut last_many = Vec::new();
        for _ in 0..args.repeat {
            if args.sequences.len() == 1 {
                last = model.mean_pooled_embedding(&args.sequences[0])?;
                esm_rs::synchronize_candle_device(&device)?;
                black_box(&last);
            } else {
                last_many = args
                    .sequences
                    .iter()
                    .map(|sequence| model.mean_pooled_embedding(sequence))
                    .collect::<esm_rs::Result<Vec<_>>>()?;
                esm_rs::synchronize_candle_device(&device)?;
                black_box(&last_many);
            }
        }
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1_000.0;
        if args.timing_only {
            println!(
                "{}",
                serde_json::json!({
                    "mode": "mean_pooled",
                    "backend": "candle",
                    "device": device_name,
                    "dtype": args.dtype.as_str(),
                    "sequence_len": args.sequences[0].len(),
                    "repeat": args.repeat,
                    "load_ms": load_ms,
                    "infer_total_ms": infer_ms,
                    "infer_avg_ms": infer_ms / args.repeat as f64,
                    "output_dim": last.len(),
                })
            );
        } else if args.sequences.len() == 1 {
            let json = serde_json::to_string(&last).expect("serialize pooled embedding");
            println!("{json}");
        } else {
            let json = serde_json::to_string(&last_many).expect("serialize pooled embeddings");
            println!("{json}");
        }
    } else {
        let mut last = Vec::new();
        let mut last_many = Vec::new();
        for _ in 0..args.repeat {
            if args.sequences.len() == 1 {
                last = model.embed_sequence(&args.sequences[0])?;
                esm_rs::synchronize_candle_device(&device)?;
                black_box(&last);
            } else {
                last_many = args
                    .sequences
                    .iter()
                    .map(|sequence| model.embed_sequence(sequence))
                    .collect::<esm_rs::Result<Vec<_>>>()?;
                esm_rs::synchronize_candle_device(&device)?;
                black_box(&last_many);
            }
        }
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1_000.0;
        if args.timing_only {
            let output_dim = last.first().map_or(0, Vec::len);
            println!(
                "{}",
                serde_json::json!({
                    "mode": "per_residue",
                    "backend": "candle",
                    "device": device_name,
                    "dtype": args.dtype.as_str(),
                    "sequence_len": args.sequences[0].len(),
                    "repeat": args.repeat,
                    "load_ms": load_ms,
                    "infer_total_ms": infer_ms,
                    "infer_avg_ms": infer_ms / args.repeat as f64,
                    "residue_count": last.len(),
                    "output_dim": output_dim,
                })
            );
        } else if args.sequences.len() == 1 {
            let json = serde_json::to_string(&last).expect("serialize residue embeddings");
            println!("{json}");
        } else {
            let json = serde_json::to_string(&last_many).expect("serialize residue embeddings");
            println!("{json}");
        }
    }
    Ok(())
}
