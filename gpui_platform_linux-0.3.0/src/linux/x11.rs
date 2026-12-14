mod client;
mod clipboard;
mod display;
mod event;
mod window;
mod xim_handler;

pub(crate) use client::*;
pub(crate) use clipboard::wait_for_clipboard_handovers;
pub(crate) use display::*;
pub(crate) use event::*;
pub(crate) use window::*;
pub(crate) use xim_handler::*;

/// Perf-only: `GPUI_UNCAPPED_FRAMES=1` presents with `Immediate` and runs the refresh loop
/// back to back, so frame intervals measure frame cost instead of the display refresh rate.
pub(crate) fn uncapped_frames() -> bool {
    static UNCAPPED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *UNCAPPED.get_or_init(|| std::env::var_os("GPUI_UNCAPPED_FRAMES").is_some_and(|v| v == "1"))
}
