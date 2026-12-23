//! Windows ultra-low-latency audio ring, fast text injection, and 0ms active-app context cache.

pub mod audio_ring;
pub mod context_cache;
pub mod fast_paste;

pub use audio_ring::{PcmRingBuffer, StreamingDownsampler16k};
pub use context_cache::{ActiveAppContext, AppProfile, ForegroundContextCache};
pub use fast_paste::{send_ctrl_v, FastInjector, InjectStrategy, InjectionReport};
