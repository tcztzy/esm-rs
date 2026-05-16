use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, ValueEnum};
use esm_rs::EsmppModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BackendArg {
    Auto,
    Candle,
    Mlx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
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
    about = "Generate ESM++ embeddings with the candle or MLX implementation"
)]
struct Args {
    #[arg(value_name = "CHECKPOINT")]
    checkpoint: PathBuf,

    #[arg(value_name = "SEQUENCE", required = true)]
    sequences: Vec<String>,

    #[arg(long = "mean-pooled")]
    mean_pooled: bool,

    #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
    backend: BackendArg,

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

struct Resolved {
    model: EsmppModel,
    backend: &'static str,
    device: &'static str,
    dtype: &'static str,
    sync_device: Option<candle_core::Device>,
}

fn load_candle(
    checkpoint: &Path,
    device: &'static str,
    dtype: DtypeArg,
) -> esm_rs::Result<Resolved> {
    let dev = esm_rs::candle_device(device)?;
    let dt = esm_rs::candle_dtype(dtype.as_str())?;
    let model = EsmppModel::load_candle(checkpoint, &dev, dt)?;
    Ok(Resolved {
        model,
        backend: "candle",
        device,
        dtype: dtype.as_str(),
        sync_device: Some(dev),
    })
}

fn sync_candle_device(device: Option<&candle_core::Device>) -> esm_rs::Result<()> {
    if let Some(device) = device {
        esm_rs::synchronize_candle_device(device)?;
    }
    Ok(())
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
    let device_name = args
        .device
        .map_or_else(esm_rs::default_candle_device_name, DeviceArg::as_str);

    let load_start = Instant::now();
    let Resolved {
        model,
        backend,
        device,
        dtype,
        sync_device,
    } = match args.backend {
        BackendArg::Auto => {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                Resolved {
                    model: EsmppModel::load_mlx(&args.checkpoint)?,
                    backend: "mlx",
                    device: "mps",
                    dtype: "float32",
                    sync_device: None,
                }
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            {
                load_candle(&args.checkpoint, device_name, args.dtype)?
            }
        }
        BackendArg::Candle => load_candle(&args.checkpoint, device_name, args.dtype)?,
        BackendArg::Mlx => {
            if device_name != "mps" {
                return Err(esm_rs::Error::InvalidArgument(
                    "MLX backend only supports --device mps".to_owned(),
                ));
            }
            if args.dtype != DtypeArg::Float32 {
                return Err(esm_rs::Error::InvalidArgument(
                    "MLX backend currently only supports --dtype float32".to_owned(),
                ));
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            {
                Resolved {
                    model: EsmppModel::load_mlx(&args.checkpoint)?,
                    backend: "mlx",
                    device: "mps",
                    dtype: "float32",
                    sync_device: None,
                }
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            {
                return Err(esm_rs::Error::Unsupported(
                    "MLX backend requires macOS Apple Silicon".to_owned(),
                ));
            }
        }
    };
    let load_ms = load_start.elapsed().as_secs_f64() * 1_000.0;

    sync_candle_device(sync_device.as_ref())?;

    let infer_start = Instant::now();
    if args.mean_pooled {
        let mut last = Vec::new();
        let mut last_many = Vec::new();
        for _ in 0..args.repeat {
            if args.sequences.len() == 1 {
                last = model.mean_pooled_embedding(&args.sequences[0])?;
                sync_candle_device(sync_device.as_ref())?;
                black_box(&last);
            } else {
                last_many = args
                    .sequences
                    .iter()
                    .map(|sequence| model.mean_pooled_embedding(sequence))
                    .collect::<esm_rs::Result<Vec<_>>>()?;
                sync_candle_device(sync_device.as_ref())?;
                black_box(&last_many);
            }
        }
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1_000.0;
        if args.timing_only {
            println!(
                "{}",
                serde_json::json!({
                    "mode": "mean_pooled",
                    "backend": backend,
                    "device": device,
                    "dtype": dtype,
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
                sync_candle_device(sync_device.as_ref())?;
                black_box(&last);
            } else {
                last_many = args
                    .sequences
                    .iter()
                    .map(|sequence| model.embed_sequence(sequence))
                    .collect::<esm_rs::Result<Vec<_>>>()?;
                sync_candle_device(sync_device.as_ref())?;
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
                    "backend": backend,
                    "device": device,
                    "dtype": dtype,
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
