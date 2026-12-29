# altqx/gpui

Patched gpui 0.3.0 for HikariSub: GPU YUV video primitive; offered upstream at https://github.com/zed-industries/gpui/discussions/355.

## Release notes

### v0.3.0-hikari.28

- Fixes the bugs found in a full code audit of this fork, in every crate it carries. [#3](https://github.com/altqx/gpui/pull/3) lists them all.
- Cached views: a reused view keeps its window control hitboxes, so a cached title bar still drags the window on Windows.
- Windows: wrapped right-to-left text uses the same paragraph direction as DirectWrite, so rows, clicks and the caret line up.
- Linux X11: a paste takes the text and the image when the clipboard holds both.
- Removes unused and duplicated code from our own patches.

### v0.3.0-hikari.27

- Cached views draw again when an entity they read notifies, when the rem size changes or when the system appearance changes.

### v0.3.0-hikari.26

- Windows D3D11: bind `path_curves` and `path_paints` (`t2` and `t3`) inside `draw_paths` instead of once in `upload_scene_buffers`. `draw_video_frames` binds and then unbinds pixel-shader slots `t0`–`t2`, which cleared `path_curves` (`PS t2`) and made stroked/curved paths painted after a video frame invisible.

### v0.3.0-hikari.25

- Windows: rasterize every DirectWrite glyph run with the exact `IDWriteFontFace3` DirectWrite shaped it with instead of re-resolving by family name and weight or caching unpinned COM pointer addresses in `font_info_cache`. Fixes missing/tofu glyphs when a fallback face shares `(family, weight, style)` with another face or reuses a freed COM address.
- Windows: `generate_font_fallbacks` searches `custom_font_collection` (fonts registered with `add_fonts`) before `system_font_collection`, and `add_fonts` invalidates `font_to_font_id` and cached fallback chains.
- New `TextSystem::set_default_fallbacks` (and `PlatformTextSystem::set_default_fallbacks`) on Windows and Linux: appends application-wide fallback families after each font's own fallbacks and before OS fallbacks, and invalidates cached font lookups and line layouts. Linux `CosmicTextSystem` also falls back for ASCII when a script-only primary font lacks it and resolves variable fallback faces at the shaped glyph weight.

### v0.3.0-hikari.24

- Windows: a maximized floating window ends above the taskbar. Windows maximizes such windows over the whole monitor, so their lowest part, often the buttons, lay under the taskbar.
- X11: a mouse that sends moves faster than the window handles them no longer keeps it from drawing. Waiting moves become one, and input gives way to drawing after 4 ms.

### v0.3.0-hikari.23

- Windows: a window that opens in full screen covers the taskbar. Such a window went full screen while it waited, hidden, for its first frame, and Windows left the taskbar on top of it.

### v0.3.0-hikari.22

- Linux: Orca reads the entries of a menu, list or dialog that opens again. AccessKit's signals for added and removed accessible nodes had a form that libatspi ignores, so everything that had closed once stayed "gone" for it. Drop-down lists also report their value.

### v0.3.0-hikari.21

- New `aria_overlay_focus` on elements: a menu that takes its keys with an interceptor and leaves the keyboard focus behind it can report its highlighted row to screen readers. `aria_active_descendant` only counts inside the focused element, so such menus were silent.

### v0.3.0-hikari.20

- `Window::show_window_menu` works on Windows: it opens the system's window menu, with the entries that don't apply to the window greyed out.

### v0.3.0-hikari.19

- Linux: the first text in a new font style no longer opens every installed font file on the UI thread. `cosmic-text` 0.19.0 is now part of this fork; it looks for a variable weight only in fonts of the wanted family, once per font. Patch `cosmic-text` to this fork too.

### v0.3.0-hikari.18

- New on `ShapedLine`, for text fields with Arabic or Hebrew: `caret_x_for_index`, `closest_caret_index_for_x`, `x_spans_for_range` and `has_right_to_left`. They give the caret, the character under a click and the boxes of a selection where the text is drawn. `x_for_index` and `closest_index_for_x` count from the left edge and stay as they were; a line without right-to-left text gets the same values from both.

### v0.3.0-hikari.17

- On Windows a press on an element in the title bar holds the mouse until the button is let go, as a press elsewhere in the window does. A tab dragged out of the title bar and let go outside the window was never told about it.

### v0.3.0-hikari.16

- New `Window::redraw_before_present`: an element that measured a size its layout depends on has the frame drawn again before it is shown, so the window doesn't pass through half-finished layouts. At most two redraws for one frame.
- On X11 a window no longer turns active and inactive again for a moment when another window of the app closes under the pointer. A list that opened in that moment closed at once.
- A modifier key held while a window becomes active or inactive no longer counts as a tap when it is let go. After Alt+Tab back to a window, letting go of Alt put the keyboard on the app's menu bar.
- Narrator follows the focus from the first window on. On Windows it stayed silent until the user left the window and came back, because UI Automation drops a window's focus events until Windows has announced a focus change there. Also covers windows that open in the background, as in https://github.com/zed-industries/zed/pull/66631.

### v0.3.0-hikari.15

- Video frames can be written straight into upload memory: `Window::video_uploads` lends up to four `VideoUpload` buffers, a decoder fills one on its own thread, and `VideoFrameData::upload` draws it without another copy. Vulkan and Direct3D 11; `None` elsewhere. `VideoFrameData` has a new field, so code that builds one needs `upload: None`.
- X11 and Windows windows draw as soon as something changes instead of on the next timer tick; frames that follow each other still keep the display's pace. Only macOS repeats the last frame for a second after fast input.
- Tables work with Orca's table keys: `accesskit_unix` 0.22.1 and `accesskit_atspi_common` 0.19.1 are now part of this fork and give an element with a row and column count the AT-SPI Table interface, and its cells TableCell. Patch both crates to this fork too.
- On Linux, screen readers learn whether a drop-down list or a group is open, and when that changes. `accesskit_atspi_common` never passed on the expanded state.
- On X11 a window stays active while another program handles its global shortcut. Orca announced the whole window again after each of its keys.
- On Linux a number shaped inside right-to-left text no longer appears turned around in left-to-right text, or the other way round.
- `cx.notify()` in a focus listener (`on_focus`, `on_blur`, `on_focus_in`, `on_focus_out`, `on_focus_lost`) draws the window again and reaches observers. Both were dropped, because those listeners run while the window draws.
- On Windows, raising a window no longer fakes an Alt press, which put the keyboard on an app's own menu bar. It sends an empty mouse event instead.
- `TextLayout::index_for_position` and `position_for_index` follow the text alignment. Clicks on centered or right-aligned text landed on the wrong character, because both functions counted from the left edge.

### v0.3.0-hikari.14

- New `CursorStyle::None`: no pointer over an element, and `CursorStyle::AllScroll`: move in any direction. Both on X11, Wayland and Windows.
- Tables work with Narrator's table keys: `accesskit_windows` 0.34.0 is now part of this fork and gives an element with a row and column count the UI Automation Grid and Table patterns, and its cells GridItem and TableItem. Patch `accesskit_windows` to this fork too.
- Linux windows open faster: windows on one GPU share their pipelines, and OpenGL only starts when Vulkan alone can't decide the GPU.
- **Building for macOS or the web needs two more match arms.** `gpui_platform_macos` 0.3.0 (`native_cursor` in `src/window.rs`) and `gpui_platform_web` 0.3.0 (`set_cursor_style` in `src/platform.rs`) list every `CursorStyle`, and this fork doesn't carry them yet, so the published crates don't compile against it. Needed for HikariSub's macOS packages: https://github.com/altqx/hikari/issues/1655.
