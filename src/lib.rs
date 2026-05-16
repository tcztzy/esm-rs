mod attention;
mod esm;
mod esmpp;

pub use esm::{CandleEsmModel, EsmConfig, EsmSequenceTokenizer};
pub use esmpp::{EsmppConfig, EsmppModel, EsmppSequenceTokenizer};

pub type Result<T> = std::result::Result<T, Error>;

pub fn default_candle_device_name() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "mps"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "cpu"
    }
}

pub fn candle_device(name: &str) -> Result<candle_core::Device> {
    match name {
        "cpu" => Ok(candle_core::Device::Cpu),
        "cuda" => candle_core::Device::new_cuda(0)
            .map_err(|err| Error::Unsupported(format!("failed to initialize candle cuda: {err}"))),
        "mps" => candle_core::Device::new_metal(0)
            .map_err(|err| Error::Unsupported(format!("failed to initialize candle mps: {err}"))),
        other => Err(Error::InvalidArgument(format!(
            "unsupported candle device {other:?}; expected cpu, cuda, or mps"
        ))),
    }
}

pub fn candle_dtype(name: &str) -> Result<candle_core::DType> {
    match name {
        "float32" => Ok(candle_core::DType::F32),
        "float16" => Ok(candle_core::DType::F16),
        "bfloat16" => Ok(candle_core::DType::BF16),
        other => Err(Error::InvalidArgument(format!(
            "unsupported candle dtype {other:?}; expected float32, float16, or bfloat16"
        ))),
    }
}

pub fn synchronize_candle_device(device: &candle_core::Device) -> Result<()> {
    device
        .synchronize()
        .map_err(|err| Error::InvalidData(format!("failed to synchronize candle device: {err}")))
}

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    InvalidArgument(String),
    InvalidData(String),
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => err.fmt(f),
            Self::InvalidArgument(msg) | Self::InvalidData(msg) | Self::Unsupported(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

#[cfg(test)]
mod tests;
