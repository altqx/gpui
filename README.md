# altqx/gpui

Patched gpui 0.3.0 for HikariSub: GPU YUV video primitive; offered upstream at https://github.com/zed-industries/gpui/discussions/355.

## Release notes

### v0.3.0-hikari.14

- New `CursorStyle::None`: no pointer over an element, and `CursorStyle::AllScroll`: move in any direction. Both on X11, Wayland and Windows.
- **Building for macOS or the web needs two more match arms.** `gpui_platform_macos` 0.3.0 (`native_cursor` in `src/window.rs`) and `gpui_platform_web` 0.3.0 (`set_cursor_style` in `src/platform.rs`) list every `CursorStyle`, and this fork doesn't carry them yet, so the published crates don't compile against it. Needed for HikariSub's macOS packages: https://github.com/altqx/hikari/issues/1655.
