use anyhow::{Context as _, Ok, Result};
use cosmic_text::{
    Attrs, AttrsList, Ellipsize, Family, Font as CosmicTextFont,
    FontFeatures as CosmicFontFeatures, FontSystem, ShapeBuffer, ShapeLine, Stretch, Style, Weight,
};
use gpui::{
    Bounds, DevicePixels, FallbackFontClass, Font, FontFallbacks, FontFeatures, FontId,
    FontMetrics, FontRun, GlyphId, IsZero as _, LineLayout, MissingGlyph, MissingGlyphSink, Pixels,
    PlatformTextSystem, RenderGlyphParams, SUBPIXEL_VARIANTS_X, SUBPIXEL_VARIANTS_Y, ShapedGlyph,
    ShapedRun, SharedString, Size, TextRenderingMode, point, size,
};

use gpui_util::collections::FxHashMap;
use itertools::Itertools;
use parking_lot::RwLock;
use smallvec::SmallVec;
use std::{borrow::Cow, ops::Range, sync::Arc};
use swash::{
    scale::{Render, ScaleContext, Source, StrikeWith},
    zeno::{Format, Vector},
};
use unicode_segmentation::UnicodeSegmentation;

pub struct CosmicTextSystem(RwLock<CosmicTextSystemState>);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FontKey {
    family: SharedString,
    features: FontFeatures,
    fallbacks: Option<FontFallbacks>,
}

impl FontKey {
    fn new(family: SharedString, features: FontFeatures, fallbacks: Option<FontFallbacks>) -> Self {
        Self {
            family,
            features,
            fallbacks,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LoadedFontKey {
    database_id: cosmic_text::fontdb::ID,
    font: FontKey,
}

struct CosmicTextSystemState {
    font_system: FontSystem,
    scratch: ShapeBuffer,
    swash_scale_context: ScaleContext,
    pending_glyph_images: FxHashMap<RenderGlyphParams, swash::scale::image::Image>,
    /// Contains all already loaded fonts, including all faces. Indexed by `FontId`.
    loaded_fonts: Vec<LoadedFont>,
    loaded_font_ids_by_key: FxHashMap<LoadedFontKey, FontId>,
    /// Caches the `FontId`s associated with a specific family to avoid iterating the font database
    /// for every font face in a family.
    font_ids_by_family_cache: FxHashMap<FontKey, SmallVec<[FontId; 4]>>,
    /// A variable face drawn at a weight other than its default, keyed by the face's `FontId`.
    weight_instances: FxHashMap<(FontId, u16), FontId>,
    default_fallbacks: Option<FontFallbacks>,
    system_font_fallback: String,
    missing_glyph_sink: Option<Arc<dyn MissingGlyphSink>>,
    layouts_since_shape_cache_trim: u32,
    whole_pixel_advances: bool,
    #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
    fontconfig_fallbacks:
        FxHashMap<(SharedString, unicode_script::Script), Arc<[(FontId, SharedString)]>>,
}

/// Lines laid out between trims of cosmic-text's per-word shape cache; a trim drops
/// words not shaped during the last two intervals.
const SHAPE_RUN_CACHE_TRIM_INTERVAL: u32 = 2048;

struct LoadedFont {
    font: Arc<CosmicTextFont>,
    features: CosmicFontFeatures,
    has_color_glyphs: bool,
    /// resolved at load time so `layout_line` shares one chain across faces.
    /// `Arc` keeps clone cheap on the per-run hot path.
    user_fallback_chain: Arc<[(FontId, SharedString)]>,
    weight: Weight,
    /// The `wght` instance of a variable face; empty for a face drawn as it is.
    coords: Arc<[swash::NormalizedCoord]>,
}

struct FontMatchProperties {
    primary_family_name: SharedString,
    stretch: Stretch,
    style: Style,
    weight: Weight,
    features: CosmicFontFeatures,
    fallback_chain: Arc<[(FontId, SharedString)]>,
}

impl FontMatchProperties {
    fn attributes<'a>(&'a self, font_id: FontId, family_name: &'a str) -> Attrs<'a> {
        Attrs::new()
            .metadata(font_id.0)
            .family(Family::Name(family_name))
            .stretch(self.stretch)
            .style(self.style)
            .weight(self.weight)
            .font_features(self.features.clone())
    }
}

impl CosmicTextSystem {
    /// Returns the selected face's weight and style, which may differ from the request.
    pub fn font_weight_and_style(
        &self,
        font_id: FontId,
    ) -> Result<(gpui::FontWeight, gpui::FontStyle)> {
        let state = self.0.read();
        let font = state
            .loaded_fonts
            .get(font_id.0)
            .context("invalid font ID")?;
        let face = state
            .font_system
            .db()
            .face(font.font.id())
            .context("font face not found")?;
        let style = match face.style {
            cosmic_text::Style::Normal => gpui::FontStyle::Normal,
            cosmic_text::Style::Italic => gpui::FontStyle::Italic,
            cosmic_text::Style::Oblique => gpui::FontStyle::Oblique,
        };
        Ok((gpui::FontWeight(font.weight.0 as f32), style))
    }

    /// Builds reports for unresolved source indices after an outer text system
    /// has applied its own fallback.
    pub fn missing_glyphs(
        &self,
        text: &str,
        font_runs: &[FontRun],
        missing_text_indices: impl IntoIterator<Item = usize>,
    ) -> Vec<MissingGlyph> {
        self.0
            .read()
            .missing_glyphs(text, font_runs, missing_text_indices)
    }

    pub fn new(system_font_fallback: &str) -> Self {
        let font_system = FontSystem::new();

        Self(RwLock::new(CosmicTextSystemState {
            font_system,
            scratch: ShapeBuffer::default(),
            swash_scale_context: ScaleContext::new(),
            pending_glyph_images: FxHashMap::default(),
            loaded_fonts: Vec::new(),
            loaded_font_ids_by_key: FxHashMap::default(),
            font_ids_by_family_cache: FxHashMap::default(),
            weight_instances: FxHashMap::default(),
            default_fallbacks: None,
            system_font_fallback: system_font_fallback.to_string(),
            missing_glyph_sink: None,
            layouts_since_shape_cache_trim: 0,
            whole_pixel_advances: false,
            #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
            fontconfig_fallbacks: FxHashMap::default(),
        }))
    }

    pub fn new_without_system_fonts(system_font_fallback: &str) -> Self {
        let font_system = FontSystem::new_with_locale_and_db(
            "en-US".to_string(),
            cosmic_text::fontdb::Database::new(),
        );

        Self(RwLock::new(CosmicTextSystemState {
            font_system,
            scratch: ShapeBuffer::default(),
            swash_scale_context: ScaleContext::new(),
            pending_glyph_images: FxHashMap::default(),
            loaded_fonts: Vec::new(),
            loaded_font_ids_by_key: FxHashMap::default(),
            font_ids_by_family_cache: FxHashMap::default(),
            weight_instances: FxHashMap::default(),
            default_fallbacks: None,
            system_font_fallback: system_font_fallback.to_string(),
            missing_glyph_sink: None,
            layouts_since_shape_cache_trim: 0,
            whole_pixel_advances: false,
            #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
            fontconfig_fallbacks: FxHashMap::default(),
        }))
    }
}

fn round_half_up(value: f32) -> f32 {
    (value + 0.5).floor()
}

impl PlatformTextSystem for CosmicTextSystem {
    fn add_fonts(&self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.0.write().add_fonts(fonts)
    }

    fn set_default_fallbacks(&self, fallbacks: Option<FontFallbacks>) {
        let mut state = self.0.write();
        state.default_fallbacks = fallbacks;
        state.font_ids_by_family_cache.clear();
        state.font_system.shape_run_cache = Default::default();
    }

    fn set_missing_glyph_sink(&self, sink: Option<Arc<dyn MissingGlyphSink>>) {
        self.0.write().missing_glyph_sink = sink;
    }

    fn set_whole_pixel_advances(&self, enabled: bool) {
        self.0.write().whole_pixel_advances = enabled;
    }

    fn all_font_names(&self) -> Vec<String> {
        let mut result = self
            .0
            .read()
            .font_system
            .db()
            .faces()
            .filter_map(|face| face.families.first().map(|family| family.0.clone()))
            .collect_vec();
        result.sort_unstable();
        result.dedup();
        result
    }

    fn font_id(&self, font: &Font) -> Result<FontId> {
        let mut state = self.0.write();
        let effective_fallbacks =
            merge_fallbacks(font.fallbacks.as_ref(), state.default_fallbacks.as_ref());
        let key = FontKey::new(
            font.family.clone(),
            font.features.clone(),
            effective_fallbacks,
        );
        let candidates = state.family_font_ids(&key)?;
        #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
        let candidates = if candidates.is_empty()
            && let Some(matched) = crate::fontconfig_fallback::matched_family(&font.family)
        {
            state.family_font_ids(&FontKey {
                family: matched.into(),
                ..key
            })?
        } else {
            candidates
        };

        let ix = find_best_match(font, &candidates, &state)?;
        let font_id = candidates[ix];
        let weight = Weight(font.weight.0.round().clamp(1.0, 1000.0) as u16);

        Ok(state.weight_instance(font_id, weight).unwrap_or(font_id))
    }

    fn prewarm_fonts(&self, font_ids: &[FontId]) {
        self.0.write().prewarm_fonts(font_ids);
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        let state = self.0.read();
        let loaded_font = state.loaded_font(font_id);
        let metrics = loaded_font.font.as_swash().metrics(&loaded_font.coords);

        FontMetrics {
            units_per_em: metrics.units_per_em as u32,
            ascent: metrics.ascent,
            descent: -metrics.descent,
            line_gap: metrics.leading,
            underline_position: metrics.underline_offset,
            underline_thickness: metrics.stroke_size,
            cap_height: metrics.cap_height,
            x_height: metrics.x_height,
            bounding_box: Bounds {
                origin: point(0.0, 0.0),
                size: size(metrics.max_width, metrics.ascent + metrics.descent),
            },
        }
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        let lock = self.0.read();
        let loaded_font = lock.loaded_font(font_id);
        let glyph_metrics = loaded_font
            .font
            .as_swash()
            .glyph_metrics(&loaded_font.coords);
        let glyph_id = glyph_id.0 as u16;
        Ok(Bounds {
            origin: point(0.0, 0.0),
            size: size(
                glyph_metrics.advance_width(glyph_id),
                glyph_metrics.advance_height(glyph_id),
            ),
        })
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.0.read().advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.0.read().glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        self.0.write().raster_bounds(params)
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.0.write().rasterize_glyph(params, raster_bounds)
    }

    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        self.0.write().layout_line(text, font_size, runs)
    }

    fn recommended_rendering_mode(
        &self,
        _font_id: FontId,
        _font_size: Pixels,
    ) -> TextRenderingMode {
        TextRenderingMode::Subpixel
    }
}

impl CosmicTextSystemState {
    fn loaded_font(&self, font_id: FontId) -> &LoadedFont {
        &self.loaded_fonts[font_id.0]
    }

    fn font_match_properties(&self, font_id: FontId) -> Option<FontMatchProperties> {
        let loaded_font = self.loaded_font(font_id);
        let Some(face) = self.font_system.db().face(loaded_font.font.id()) else {
            log::warn!("font face not found in database for font_id {:?}", font_id);
            return None;
        };
        let Some(first_family) = face.families.first() else {
            log::warn!("font face has no family names for font_id {:?}", font_id);
            return None;
        };

        Some(FontMatchProperties {
            primary_family_name: first_family.0.clone().into(),
            stretch: face.stretch,
            style: face.style,
            weight: loaded_font.weight,
            features: loaded_font.features.clone(),
            fallback_chain: Arc::clone(&loaded_font.user_fallback_chain),
        })
    }

    #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
    fn with_fontconfig_fallbacks(
        &mut self,
        run_text: &str,
        primary: FontId,
        mut properties: FontMatchProperties,
    ) -> FontMatchProperties {
        use unicode_script::UnicodeScript as _;

        let mut uncovered_scripts = SmallVec::<[unicode_script::Script; 2]>::new();
        for ch in run_text.chars() {
            if ch.is_whitespace() || ch.is_control() {
                continue;
            }
            let covered = std::iter::once(primary)
                .chain(
                    properties
                        .fallback_chain
                        .iter()
                        .map(|(font_id, _)| *font_id),
                )
                .any(|font_id| charmap_covers(&self.loaded_fonts, font_id, ch));
            if !covered && !uncovered_scripts.contains(&ch.script()) {
                uncovered_scripts.push(ch.script());
            }
        }
        if uncovered_scripts.is_empty() {
            return properties;
        }
        let mut chain = properties.fallback_chain.to_vec();
        for script in uncovered_scripts {
            for entry in self
                .fontconfig_fallbacks(&properties.primary_family_name, script)
                .iter()
            {
                if !chain.iter().any(|(font_id, _)| *font_id == entry.0) {
                    chain.push(entry.clone());
                }
            }
        }
        properties.fallback_chain = chain.into();
        properties
    }

    #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
    fn fontconfig_fallbacks(
        &mut self,
        family: &SharedString,
        script: unicode_script::Script,
    ) -> Arc<[(FontId, SharedString)]> {
        let key = (family.clone(), script);
        if let Some(chain) = self.fontconfig_fallbacks.get(&key) {
            return Arc::clone(chain);
        }
        let mut chain = Vec::new();
        for name in crate::fontconfig_fallback::fallback_families(family, script) {
            if name == family.as_ref() {
                continue;
            }
            let Some(font_ids) = self.load_family(&name, &FontFeatures::default(), None).ok()
            else {
                continue;
            };
            if let Some(&font_id) = font_ids.first() {
                chain.push((font_id, SharedString::from(name)));
            }
        }
        let chain: Arc<[(FontId, SharedString)]> = chain.into();
        self.fontconfig_fallbacks.insert(key, Arc::clone(&chain));
        chain
    }

    fn prewarm_fonts(&mut self, font_ids: &[FontId]) {
        for &font_id in font_ids {
            let Some(properties) = self.font_match_properties(font_id) else {
                continue;
            };
            let primary_attributes =
                properties.attributes(font_id, &properties.primary_family_name);
            self.font_system.get_font_matches(&primary_attributes);

            for (fallback_id, fallback_name) in &*properties.fallback_chain {
                let fallback_attributes = properties
                    .attributes(*fallback_id, fallback_name)
                    .weight(self.weight_within_axis(*fallback_id, properties.weight));
                self.font_system.get_font_matches(&fallback_attributes);
            }
        }
    }

    #[profiling::function]
    fn add_fonts(&mut self, fonts: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.font_ids_by_family_cache.clear();
        #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
        self.fontconfig_fallbacks.clear();
        self.font_system.shape_run_cache = Default::default();
        let db = self.font_system.db_mut();
        for bytes in fonts {
            db.load_font_source(cosmic_text::fontdb::Source::Binary(Arc::new(bytes)));
        }
        Ok(())
    }

    fn family_font_ids(&mut self, key: &FontKey) -> Result<SmallVec<[FontId; 4]>> {
        if let Some(font_ids) = self.font_ids_by_family_cache.get(key) {
            return Ok(font_ids.clone());
        }
        let font_ids = self.load_family(&key.family, &key.features, key.fallbacks.as_ref())?;
        self.font_ids_by_family_cache
            .insert(key.clone(), font_ids.clone());
        Ok(font_ids)
    }

    #[profiling::function]
    fn load_family(
        &mut self,
        name: &str,
        features: &FontFeatures,
        fallbacks: Option<&FontFallbacks>,
    ) -> Result<SmallVec<[FontId; 4]>> {
        let loaded_font_key = FontKey::new(
            SharedString::from(name.to_owned()),
            features.clone(),
            fallbacks.cloned(),
        );

        // recurse with `fallbacks = None` so a fallback family cannot pull in
        // another chain. missing fallback families are dropped so a typo in
        // settings still lets the primary family load.
        let user_fallback_chain: Arc<[(FontId, SharedString)]> = match fallbacks {
            Some(fallbacks) if !fallbacks.fallback_list().is_empty() => {
                let mut chain: Vec<(FontId, SharedString)> = Vec::new();
                for fallback_name in fallbacks.fallback_list() {
                    let fb_key = FontKey::new(
                        SharedString::from(fallback_name.clone()),
                        features.clone(),
                        None,
                    );
                    let fb_ids = self.family_font_ids(&fb_key)?;
                    let Some(&fb_id) = fb_ids.first() else {
                        continue;
                    };
                    let db_id = self.loaded_fonts[fb_id.0].font.id();
                    if let Some(face) = self.font_system.db().face(db_id)
                        && let Some(family) = face.families.first()
                    {
                        chain.push((fb_id, SharedString::from(family.0.clone())));
                    }
                }
                Arc::from(chain)
            }
            _ => Arc::from(Vec::new()),
        };

        let name = gpui::font_name_with_fallbacks(name, &self.system_font_fallback);

        let families = self
            .font_system
            .db()
            .faces()
            .filter(|face| face.families.iter().any(|family| *name == family.0))
            .map(|face| face.id)
            .collect::<SmallVec<[_; 4]>>();

        let cosmic_features = cosmic_font_features(features)?;

        let mut loaded_font_ids = SmallVec::new();
        for database_id in families {
            let key = LoadedFontKey {
                database_id,
                font: loaded_font_key.clone(),
            };
            if let Some(&font_id) = self.loaded_font_ids_by_key.get(&key) {
                self.loaded_fonts[font_id.0].user_fallback_chain = Arc::clone(&user_fallback_chain);
                loaded_font_ids.push(font_id);
                continue;
            }

            let font = self
                .font_system
                .get_font(database_id, cosmic_text::Weight::NORMAL)
                .context("Could not load font")?;

            let font_id = FontId(self.loaded_fonts.len());
            loaded_font_ids.push(font_id);
            self.loaded_fonts.push(LoadedFont {
                font,
                features: cosmic_features.clone(),
                has_color_glyphs: has_color_glyphs(self.font_system.db(), database_id),
                user_fallback_chain: Arc::clone(&user_fallback_chain),
                weight: face_weight(self.font_system.db(), database_id),
                coords: Arc::from([]),
            });
            self.loaded_font_ids_by_key.insert(key, font_id);
        }

        Ok(loaded_font_ids)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        let loaded_font = self.loaded_font(font_id);
        let glyph_metrics = loaded_font
            .font
            .as_swash()
            .glyph_metrics(&loaded_font.coords);
        Ok(Size {
            width: glyph_metrics.advance_width(glyph_id.0 as u16),
            height: glyph_metrics.advance_height(glyph_id.0 as u16),
        })
    }

    fn scaled_advance(&self, font_id: FontId, glyph_id: u16, font_size: f32) -> f32 {
        let loaded_font = self.loaded_font(font_id);
        loaded_font
            .font
            .as_swash()
            .glyph_metrics(&loaded_font.coords)
            .scale(font_size)
            .advance_width(glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        let glyph_id = self.loaded_font(font_id).font.as_swash().charmap().map(ch);
        if glyph_id == 0 {
            None
        } else {
            Some(GlyphId(glyph_id.into()))
        }
    }

    fn raster_bounds(&mut self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        let Some(image) = self.render_glyph_image(params)? else {
            return Ok(Bounds::default());
        };
        let bounds = Bounds {
            origin: point(image.placement.left.into(), (-image.placement.top).into()),
            size: size(image.placement.width.into(), image.placement.height.into()),
        };
        if !bounds.is_zero() {
            self.pending_glyph_images.insert(params.clone(), image);
        }
        Ok(bounds)
    }

    #[profiling::function]
    fn rasterize_glyph(
        &mut self,
        params: &RenderGlyphParams,
        glyph_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        if glyph_bounds.size.width.0 == 0 || glyph_bounds.size.height.0 == 0 {
            anyhow::bail!("glyph bounds are empty");
        }

        let mut image = match self.pending_glyph_images.remove(params) {
            Some(image) => image,
            None => self
                .render_glyph_image(params)?
                .context("no glyph image for nonempty raster bounds")?,
        };
        let bitmap_size = glyph_bounds.size;
        match image.content {
            swash::scale::image::Content::Color | swash::scale::image::Content::SubpixelMask => {
                // Convert from RGBA to BGRA.
                for pixel in image.data.chunks_exact_mut(4) {
                    pixel.swap(0, 2);
                }
                Ok((bitmap_size, image.data))
            }
            swash::scale::image::Content::Mask => {
                if params.subpixel_rendering || params.is_emoji {
                    // We must always return RGBA data for subpixel rendering and emoji.
                    let expanded = image.data.iter().flat_map(|&a| [a, a, a, a]).collect();
                    Ok((bitmap_size, expanded))
                } else {
                    Ok((bitmap_size, image.data))
                }
            }
        }
    }

    fn render_glyph_image(
        &mut self,
        params: &RenderGlyphParams,
    ) -> Result<Option<swash::scale::image::Image>> {
        let loaded_font = &self.loaded_fonts[params.font_id.0];
        let font_ref = loaded_font.font.as_swash();
        let pixel_size = f32::from(params.font_size);

        let subpixel_offset = Vector::new(
            params.subpixel_variant.x as f32 / SUBPIXEL_VARIANTS_X as f32 / params.scale_factor,
            params.subpixel_variant.y as f32 / SUBPIXEL_VARIANTS_Y as f32 / params.scale_factor,
        );

        let mut scaler = self
            .swash_scale_context
            .builder(font_ref)
            .size(pixel_size * params.scale_factor)
            .hint(true)
            .normalized_coords(loaded_font.coords.iter())
            .build();

        let sources: &[Source] = if params.is_emoji {
            &[
                Source::ColorOutline(0),
                Source::ColorBitmap(StrikeWith::BestFit),
                Source::Outline,
            ]
        } else {
            &[Source::Bitmap(StrikeWith::ExactSize), Source::Outline]
        };

        let mut renderer = Render::new(sources);
        if params.subpixel_rendering {
            // There seems to be a bug in Swash where the B and R values are swapped.
            renderer
                .format(Format::subpixel_bgra())
                .offset(subpixel_offset);
        } else {
            renderer.format(Format::Alpha).offset(subpixel_offset);
        }

        let glyph_id: u16 = params.glyph_id.0.try_into()?;
        Ok(renderer.render(&mut scaler, glyph_id))
    }

    /// This is used when cosmic_text has chosen a fallback font instead of using the requested
    /// font, typically to handle some unicode characters. When this happens, `loaded_fonts` may not
    /// yet have an entry for this fallback font, and so one is added.
    ///
    /// Note that callers shouldn't use this `FontId` somewhere that will retrieve the corresponding
    /// `LoadedFont.features`, as it will have an arbitrarily chosen or empty value. The only
    /// current use of this field is for the *input* of `layout_line`, and so it's fine to use
    /// `font_id_for_cosmic_id` when computing the *output* of `layout_line`.
    fn font_id_for_cosmic_id(
        &mut self,
        id: cosmic_text::fontdb::ID,
        weight: Weight,
    ) -> Result<FontId> {
        let face_font_id =
            if let Some(ix) = self.loaded_fonts.iter().position(|loaded_font| {
                loaded_font.font.id() == id && loaded_font.coords.is_empty()
            }) {
                FontId(ix)
            } else {
                let font = self
                    .font_system
                    .get_font(id, cosmic_text::Weight::NORMAL)
                    .context("failed to get fallback font from cosmic-text font system")?;
                let font_id = FontId(self.loaded_fonts.len());
                self.loaded_fonts.push(LoadedFont {
                    font,
                    features: CosmicFontFeatures::new(),
                    has_color_glyphs: has_color_glyphs(self.font_system.db(), id),
                    user_fallback_chain: Arc::from(Vec::new()),
                    weight: face_weight(self.font_system.db(), id),
                    coords: Arc::from([]),
                });
                font_id
            };
        Ok(self
            .weight_instance(face_font_id, weight)
            .unwrap_or(face_font_id))
    }

    /// The `FontId` that draws `face_font_id`'s variable face at `weight`, or `None` when the
    /// face has no `wght` axis or `weight` is the one it is drawn at already.
    fn matchable_weight(&self, font_id: FontId, requested: f32) -> f32 {
        let loaded_font = self.loaded_font(font_id);
        match loaded_font.font.as_swash().variations().find_by_tag(WGHT) {
            Some(axis) if (axis.min_value()..=axis.max_value()).contains(&requested) => requested,
            _ => f32::from(loaded_font.weight.0),
        }
    }

    fn weight_within_axis(&self, font_id: FontId, weight: Weight) -> Weight {
        let variations = self.loaded_font(font_id).font.as_swash().variations();
        variations.find_by_tag(WGHT).map_or(weight, |axis| {
            let value = f32::from(weight.0)
                .min(axis.max_value())
                .max(axis.min_value());
            Weight(value.round() as u16)
        })
    }

    fn weight_instance(&mut self, face_font_id: FontId, weight: Weight) -> Option<FontId> {
        let weight = self.weight_within_axis(face_font_id, weight);
        if self.loaded_fonts[face_font_id.0].weight == weight {
            return None;
        }
        if let Some(&font_id) = self.weight_instances.get(&(face_font_id, weight.0)) {
            self.loaded_fonts[font_id.0].user_fallback_chain =
                Arc::clone(&self.loaded_fonts[face_font_id.0].user_fallback_chain);
            return Some(font_id);
        }
        let face = &self.loaded_fonts[face_font_id.0];
        let variations = face.font.as_swash().variations();
        variations.find_by_tag(WGHT)?;
        let coords: Arc<[swash::NormalizedCoord]> = variations
            .normalized_coords([(WGHT, f32::from(weight.0))])
            .collect();
        let database_id = face.font.id();
        let features = face.features.clone();
        let has_color_glyphs = face.has_color_glyphs;
        let user_fallback_chain = Arc::clone(&face.user_fallback_chain);
        let font = self.font_system.get_font(database_id, weight)?;
        let instance = LoadedFont {
            font,
            features,
            has_color_glyphs,
            user_fallback_chain,
            weight,
            coords,
        };
        let font_id = FontId(self.loaded_fonts.len());
        self.loaded_fonts.push(instance);
        self.weight_instances
            .insert((face_font_id, weight.0), font_id);
        Some(font_id)
    }

    #[profiling::function]
    fn layout_line(&mut self, text: &str, font_size: Pixels, font_runs: &[FontRun]) -> LineLayout {
        self.layouts_since_shape_cache_trim += 1;
        if self.layouts_since_shape_cache_trim >= SHAPE_RUN_CACHE_TRIM_INTERVAL {
            self.layouts_since_shape_cache_trim = 0;
            self.font_system.shape_run_cache.trim(1);
        }
        if contains_paragraph_separator(text) {
            self.layout_line_with_separators(text, font_size, font_runs)
        } else {
            self.layout_line_no_separators(text, font_size, font_runs)
        }
    }

    fn layout_line_with_separators(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> LineLayout {
        let mut layout = LineLayout {
            font_size,
            len: text.len(),
            ..Default::default()
        };
        let mut paragraph_start = 0;

        for (separator_start, separator) in text
            .char_indices()
            .filter(|(_, character)| is_paragraph_separator(*character))
        {
            let separator_end = separator_start + separator.len_utf8();
            self.shape_segment(
                text,
                paragraph_start..separator_start,
                font_size,
                font_runs,
                &mut layout,
            );
            self.shape_segment(
                text,
                separator_start..separator_end,
                font_size,
                font_runs,
                &mut layout,
            );
            paragraph_start = separator_end;
        }

        self.shape_segment(
            text,
            paragraph_start..text.len(),
            font_size,
            font_runs,
            &mut layout,
        );

        layout
    }

    fn shape_segment(
        &mut self,
        text: &str,
        range: Range<usize>,
        font_size: Pixels,
        font_runs: &[FontRun],
        layout: &mut LineLayout,
    ) {
        if range.is_empty() {
            return;
        }

        let segment_font_runs = clip_font_runs(font_runs, range.clone());
        let segment =
            self.layout_line_no_separators(&text[range.clone()], font_size, &segment_font_runs);

        for mut run in segment.runs {
            run.glyphs.translate(range.start, layout.width);
            if let Some(same_run) = layout
                .runs
                .last_mut()
                .filter(|last| last.font_id == run.font_id)
            {
                same_run.glyphs.append(&mut run.glyphs);
            } else {
                layout.runs.push(run);
            }
        }

        layout.width += segment.width;
        layout.ascent = layout.ascent.max(segment.ascent);
        layout.descent = layout.descent.max(segment.descent);
    }

    fn layout_line_no_separators(
        &mut self,
        text: &str,
        font_size: Pixels,
        font_runs: &[FontRun],
    ) -> LineLayout {
        let mut attrs_list = AttrsList::new(&Attrs::new());
        let mut offs = 0;
        for run in font_runs {
            let run_end = offs + run.len;

            let Some(properties) = self.font_match_properties(run.font_id) else {
                offs = run_end;
                continue;
            };
            #[cfg(all(feature = "font-kit", any(target_os = "linux", target_os = "freebsd")))]
            let properties =
                self.with_fontconfig_fallbacks(&text[offs..run_end], run.font_id, properties);

            let primary_attrs = properties.attributes(run.font_id, &properties.primary_family_name);
            let fallback_attrs: SmallVec<[Attrs<'_>; 4]> = properties
                .fallback_chain
                .iter()
                .map(|(font_id, family_name)| {
                    properties
                        .attributes(*font_id, family_name)
                        .weight(self.weight_within_axis(*font_id, properties.weight))
                })
                .collect();

            let spans = if properties.fallback_chain.is_empty() {
                let mut spans = SmallVec::<[RunSpan; 4]>::new();
                spans.push(RunSpan {
                    start: offs,
                    end: run_end,
                    slot: None,
                    font_id: run.font_id,
                });
                spans
            } else {
                let loaded_fonts = &self.loaded_fonts;
                let covers = |id: FontId, ch: char| charmap_covers(loaded_fonts, id, ch);
                compute_run_spans(
                    text,
                    offs,
                    run.len,
                    run.font_id,
                    &properties.fallback_chain,
                    &covers,
                )
            };

            for span in spans {
                let attrs = match span.slot {
                    None => &primary_attrs,
                    Some(ix) => &fallback_attrs[ix],
                };
                attrs_list.add_span(span.start..span.end, attrs);
            }
            offs = run_end;
        }
        mark_right_to_left(text, &mut attrs_list);

        let line = ShapeLine::new(
            &mut self.font_system,
            text,
            &attrs_list,
            cosmic_text::Shaping::Advanced,
            4,
        );
        let mut layout_lines = Vec::with_capacity(1);
        line.layout_to_buffer(
            &mut self.scratch,
            f32::from(font_size),
            None, // We do our own wrapping
            cosmic_text::Wrap::None,
            Ellipsize::None,
            None,
            &mut layout_lines,
            None,
            cosmic_text::Hinting::Disabled,
        );

        let Some(layout) = layout_lines.first() else {
            return LineLayout {
                font_size,
                width: Pixels::ZERO,
                ascent: Pixels::ZERO,
                descent: Pixels::ZERO,
                runs: Vec::new(),
                len: text.len(),
            };
        };

        let missing_glyphs = self.missing_glyph_sink.as_ref().map(|_| {
            self.missing_glyphs(
                text,
                font_runs,
                layout
                    .glyphs
                    .iter()
                    .filter(|glyph| glyph.glyph_id == 0)
                    .map(|glyph| glyph.start),
            )
        });

        // cosmic-text lists a right-to-left run's glyphs in logical order; gpui lays glyphs out
        // left to right.
        let mut glyphs_in_visual_order: SmallVec<[_; 64]> = layout.glyphs.iter().collect();
        if !glyphs_in_visual_order.is_sorted_by(|a, b| a.x <= b.x) {
            glyphs_in_visual_order.sort_by(|a, b| a.x.total_cmp(&b.x));
        }

        let font_size_f32 = f32::from(font_size);
        let mut whole_pixel_pen = 0.0_f32;
        let mut base_x = 0.0_f32;
        let mut base_pen = 0.0_f32;
        let mut runs: Vec<ShapedRun> = Vec::new();
        for glyph in glyphs_in_visual_order {
            let requested_font_id = FontId(glyph.metadata & !RIGHT_TO_LEFT);
            let mut font_id = Some(requested_font_id);
            let requested = self.loaded_font(requested_font_id);
            if requested.font.id() != glyph.font_id || requested.weight != glyph.font_weight {
                font_id = match self.font_id_for_cosmic_id(glyph.font_id, glyph.font_weight) {
                    std::result::Result::Ok(resolved_id) => Some(resolved_id),
                    Err(error) => {
                        log::warn!(
                            "failed to resolve cosmic font id {:?}: {error:#}",
                            glyph.font_id
                        );
                        None
                    }
                };
            }
            let x_offset = glyph.x_offset * font_size_f32;
            let x = if self.whole_pixel_advances {
                let own_advance = font_id.map_or(glyph.w, |font_id| {
                    self.scaled_advance(font_id, glyph.glyph_id, font_size_f32)
                });
                let is_mark_on_base = glyph.w == 0.0 && glyph.x == base_x;
                if !is_mark_on_base {
                    base_x = glyph.x;
                    base_pen = whole_pixel_pen;
                }
                let x = base_pen + round_half_up(x_offset);
                whole_pixel_pen +=
                    round_half_up(round_half_up(own_advance) + glyph.w - own_advance);
                x
            } else {
                glyph.x + x_offset
            };
            let Some(font_id) = font_id else {
                continue;
            };
            let loaded_font = self.loaded_font(font_id);
            let shaped_glyph = ShapedGlyph {
                id: GlyphId(glyph.glyph_id as u32),
                position: point(x.into(), (glyph.y - glyph.y_offset * font_size_f32).into()),
                index: glyph.start,
                is_emoji: loaded_font.has_color_glyphs
                    && has_color_glyph(self.font_system.db(), &loaded_font.font, glyph.glyph_id),
            };

            if let Some(last_run) = runs
                .last_mut()
                .filter(|last_run| last_run.font_id == font_id)
            {
                last_run.glyphs.push(shaped_glyph);
            } else {
                runs.push(ShapedRun {
                    font_id,
                    glyphs: gpui::ShapedGlyphs::from_vec(vec![shaped_glyph]),
                });
            }
        }

        if let Some((sink, missing_glyphs)) = self.missing_glyph_sink.as_ref().zip(missing_glyphs) {
            sink.report(missing_glyphs);
        }

        let width = if self.whole_pixel_advances {
            whole_pixel_pen
        } else {
            layout.w
        };
        LineLayout {
            font_size,
            width: width.into(),
            ascent: layout.max_ascent.into(),
            descent: layout.max_descent.into(),
            runs,
            len: text.len(),
        }
    }

    fn missing_glyphs(
        &self,
        text: &str,
        font_runs: &[FontRun],
        missing_text_indices: impl IntoIterator<Item = usize>,
    ) -> Vec<MissingGlyph> {
        let mut missing_text_indices = missing_text_indices.into_iter().peekable();
        if missing_text_indices.peek().is_none() {
            return Vec::new();
        }
        let mut missing_text_indices = missing_text_indices.collect::<Vec<_>>();
        missing_text_indices.sort_unstable();
        missing_text_indices.dedup();

        let mut font_run_index = 0;
        let mut font_run_end = font_runs.first().map_or(0, |font_run| font_run.len);
        let mut missing_glyphs = Vec::new();
        let mut missing_index = 0;
        for (grapheme_start, grapheme) in text.grapheme_indices(true) {
            let grapheme_end = grapheme_start + grapheme.len();
            while missing_text_indices
                .get(missing_index)
                .is_some_and(|text_index| *text_index < grapheme_start)
            {
                missing_index += 1;
            }
            let Some(&text_index) = missing_text_indices.get(missing_index) else {
                break;
            };
            if text_index >= grapheme_end {
                continue;
            }

            while font_run_end <= text_index && font_run_index + 1 < font_runs.len() {
                font_run_index += 1;
                let Some(font_run) = font_runs.get(font_run_index) else {
                    break;
                };
                font_run_end += font_run.len;
            }
            let font_class = self.fallback_font_class(
                font_runs
                    .get(font_run_index)
                    .or_else(|| font_runs.last())
                    .map(|font_run| font_run.font_id),
            );
            missing_glyphs.push(MissingGlyph::new(grapheme.into(), font_class));
            while missing_text_indices
                .get(missing_index)
                .is_some_and(|text_index| *text_index < grapheme_end)
            {
                missing_index += 1;
            }
        }
        missing_glyphs
    }

    fn fallback_font_class(&self, font_id: Option<FontId>) -> FallbackFontClass {
        let Some(font_id) = font_id else {
            return FallbackFontClass::Proportional;
        };
        let loaded_font = self.loaded_font(font_id);
        let is_monospace = self
            .font_system
            .db()
            .face(loaded_font.font.id())
            .is_some_and(|face| face.monospaced);
        if is_monospace {
            FallbackFontClass::Monospace
        } else {
            FallbackFontClass::Proportional
        }
    }
}

#[inline(always)]
fn is_paragraph_separator(character: char) -> bool {
    unicode_bidi::bidi_class(character) == unicode_bidi::BidiClass::B
}

fn contains_paragraph_separator(text: &str) -> bool {
    if text
        .bytes()
        .any(|byte| matches!(byte, b'\n' | b'\r' | 0x1c | 0x1d | 0x1e))
    {
        return true;
    }

    !text.is_ascii() && text.chars().any(is_paragraph_separator)
}

/// cosmic-text's shape run cache compares metadata but not the direction a word was shaped in.
const RIGHT_TO_LEFT: usize = 1 << (usize::BITS - 1);

fn mark_right_to_left(text: &str, attrs_list: &mut AttrsList) {
    if !text.chars().any(starts_right_to_left) {
        return;
    }
    let levels = unicode_bidi::BidiInfo::new(text, None).levels;
    let mut marked = Vec::new();
    for (range, attrs) in attrs_list.spans_iter() {
        let mut start = range.start;
        for run in levels[range.clone()].chunk_by(|a, b| a.is_rtl() == b.is_rtl()) {
            let end = start + run.len();
            if run[0].is_rtl() {
                marked.push((start..end, attrs.clone()));
            }
            start = end;
        }
    }
    for (range, attrs) in marked {
        let attrs = attrs.as_attrs();
        let metadata = attrs.metadata | RIGHT_TO_LEFT;
        attrs_list.add_span(range, &attrs.metadata(metadata));
    }
}

fn starts_right_to_left(character: char) -> bool {
    use unicode_bidi::BidiClass::{AL, R, RLE, RLI, RLO};
    character >= '\u{590}'
        && matches!(
            unicode_bidi::bidi_class(character),
            AL | R | RLE | RLI | RLO
        )
}

fn clip_font_runs(font_runs: &[FontRun], range: Range<usize>) -> SmallVec<[FontRun; 4]> {
    let mut clipped = SmallVec::new();
    let mut offs = 0;
    for run in font_runs {
        let run_start = offs;
        offs += run.len;
        if offs <= range.start {
            continue;
        }
        if run_start >= range.end {
            break;
        }
        let start = run_start.max(range.start);
        let end = offs.min(range.end);
        if start < end {
            clipped.push(FontRun {
                len: end - start,
                font_id: run.font_id,
            });
        }
    }
    clipped
}

#[cfg(feature = "font-kit")]
fn find_best_match(
    font: &Font,
    candidates: &[FontId],
    state: &CosmicTextSystemState,
) -> Result<usize> {
    let candidate_properties = candidates
        .iter()
        .map(|font_id| {
            let database_id = state.loaded_font(*font_id).font.id();
            let face_info = state
                .font_system
                .db()
                .face(database_id)
                .context("font face not found in database")?;
            let mut properties = face_info_into_properties(face_info);
            properties.weight =
                font_kit::properties::Weight(state.matchable_weight(*font_id, font.weight.0));
            Ok(properties)
        })
        .collect::<Result<SmallVec<[_; 4]>>>()?;

    let ix =
        font_kit::matching::find_best_match(&candidate_properties, &font_into_properties(font))
            .context("requested font family contains no font matching the other parameters")?;

    Ok(ix)
}

#[cfg(not(feature = "font-kit"))]
fn find_best_match(
    font: &Font,
    candidates: &[FontId],
    state: &CosmicTextSystemState,
) -> Result<usize> {
    if candidates.is_empty() {
        anyhow::bail!("requested font family contains no font matching the other parameters");
    }
    if candidates.len() == 1 {
        return Ok(0);
    }

    let target_weight = font.weight.0;
    let target_italic = matches!(
        font.style,
        gpui::FontStyle::Italic | gpui::FontStyle::Oblique
    );

    let mut best_index = 0;
    let mut best_score = u32::MAX;

    for (index, font_id) in candidates.iter().enumerate() {
        let database_id = state.loaded_font(*font_id).font.id();
        let face_info = state
            .font_system
            .db()
            .face(database_id)
            .context("font face not found in database")?;

        let is_italic = matches!(
            face_info.style,
            cosmic_text::Style::Italic | cosmic_text::Style::Oblique
        );
        let style_penalty: u32 = if is_italic == target_italic { 0 } else { 1000 };
        let weight_diff =
            (state.matchable_weight(*font_id, target_weight) - target_weight).abs() as u32;
        let score = style_penalty + weight_diff;

        if score < best_score {
            best_score = score;
            best_index = index;
        }
    }

    Ok(best_index)
}

/// one contiguous slice of a `FontRun` that maps to a single slot. `slot` is
/// `None` for the primary font and `Some(ix)` for `fallback_chain[ix]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunSpan {
    start: usize,
    end: usize,
    slot: Option<usize>,
    font_id: FontId,
}

/// walks `text[run_offset..run_offset + run_len]` and groups codepoints into
/// spans. inheriting codepoints stay in the current span so shaping clusters
/// like emoji zwj sequences and combining marks are not torn apart.
fn compute_run_spans(
    text: &str,
    run_offset: usize,
    run_len: usize,
    primary: FontId,
    fallback_chain: &[(FontId, SharedString)],
    covers: &impl Fn(FontId, char) -> bool,
) -> SmallVec<[RunSpan; 4]> {
    let mut spans = SmallVec::new();
    let run_end = run_offset + run_len;
    if run_end <= run_offset {
        return spans;
    }
    if fallback_chain.is_empty() {
        spans.push(RunSpan {
            start: run_offset,
            end: run_end,
            slot: None,
            font_id: primary,
        });
        return spans;
    }
    let run_text = &text[run_offset..run_end];
    let mut span_start = run_offset;
    let mut span_slot: Option<usize> = None;
    let mut span_font_id = primary;
    for (grapheme_idx, grapheme) in run_text.grapheme_indices(true) {
        let abs = run_offset + grapheme_idx;
        let ch = grapheme.chars().next().unwrap_or('\0');
        let next_slot = pick_covering_slot(ch, span_slot, primary, fallback_chain, covers);
        if next_slot == span_slot {
            continue;
        }
        if abs > span_start {
            spans.push(RunSpan {
                start: span_start,
                end: abs,
                slot: span_slot,
                font_id: span_font_id,
            });
        }
        span_start = abs;
        span_slot = next_slot;
        span_font_id = slot_font_id(next_slot, primary, fallback_chain);
    }
    if span_start < run_end {
        spans.push(RunSpan {
            start: span_start,
            end: run_end,
            slot: span_slot,
            font_id: span_font_id,
        });
    }
    spans
}

fn slot_font_id(
    slot: Option<usize>,
    primary: FontId,
    fallback_chain: &[(FontId, SharedString)],
) -> FontId {
    match slot {
        None => primary,
        Some(ix) => fallback_chain[ix].0,
    }
}

fn pick_covering_slot(
    ch: char,
    current: Option<usize>,
    primary: FontId,
    fallback_chain: &[(FontId, SharedString)],
    covers: &impl Fn(FontId, char) -> bool,
) -> Option<usize> {
    if ch.is_ascii_control() {
        return None;
    }
    if covers(primary, ch) {
        return None;
    }
    let current_id = slot_font_id(current, primary, fallback_chain);
    if covers(current_id, ch) {
        return current;
    }

    fallback_chain
        .iter()
        .position(|(fb_id, _)| covers(*fb_id, ch))
}

fn charmap_covers(loaded_fonts: &[LoadedFont], id: FontId, ch: char) -> bool {
    loaded_fonts
        .get(id.0)
        .is_some_and(|loaded| loaded.font.as_swash().charmap().map(ch) != 0)
}

fn merge_fallbacks(
    explicit: Option<&FontFallbacks>,
    defaults: Option<&FontFallbacks>,
) -> Option<FontFallbacks> {
    let mut merged = Vec::new();
    for list in [explicit, defaults].into_iter().flatten() {
        for family in list.fallback_list() {
            if !merged.iter().any(|existing| existing == family) {
                merged.push(family.clone());
            }
        }
    }
    (!merged.is_empty()).then(|| FontFallbacks::from_fonts(merged))
}

fn cosmic_font_features(features: &FontFeatures) -> Result<CosmicFontFeatures> {
    let mut result = CosmicFontFeatures::new();
    for feature in features.0.iter() {
        let name_bytes: [u8; 4] = feature
            .0
            .as_bytes()
            .try_into()
            .context("Incorrect feature flag format")?;

        let tag = cosmic_text::FeatureTag::new(&name_bytes);

        result.set(tag, feature.1);
    }
    Ok(result)
}

#[cfg(feature = "font-kit")]
fn font_into_properties(font: &gpui::Font) -> font_kit::properties::Properties {
    font_kit::properties::Properties {
        style: match font.style {
            gpui::FontStyle::Normal => font_kit::properties::Style::Normal,
            gpui::FontStyle::Italic => font_kit::properties::Style::Italic,
            gpui::FontStyle::Oblique => font_kit::properties::Style::Oblique,
        },
        weight: font_kit::properties::Weight(font.weight.0),
        stretch: Default::default(),
    }
}

#[cfg(feature = "font-kit")]
fn face_info_into_properties(
    face_info: &cosmic_text::fontdb::FaceInfo,
) -> font_kit::properties::Properties {
    font_kit::properties::Properties {
        style: match face_info.style {
            cosmic_text::Style::Normal => font_kit::properties::Style::Normal,
            cosmic_text::Style::Italic => font_kit::properties::Style::Italic,
            cosmic_text::Style::Oblique => font_kit::properties::Style::Oblique,
        },
        weight: font_kit::properties::Weight(face_info.weight.0.into()),
        stretch: match face_info.stretch {
            cosmic_text::Stretch::Condensed => font_kit::properties::Stretch::CONDENSED,
            cosmic_text::Stretch::Expanded => font_kit::properties::Stretch::EXPANDED,
            cosmic_text::Stretch::ExtraCondensed => font_kit::properties::Stretch::EXTRA_CONDENSED,
            cosmic_text::Stretch::ExtraExpanded => font_kit::properties::Stretch::EXTRA_EXPANDED,
            cosmic_text::Stretch::Normal => font_kit::properties::Stretch::NORMAL,
            cosmic_text::Stretch::SemiCondensed => font_kit::properties::Stretch::SEMI_CONDENSED,
            cosmic_text::Stretch::SemiExpanded => font_kit::properties::Stretch::SEMI_EXPANDED,
            cosmic_text::Stretch::UltraCondensed => font_kit::properties::Stretch::ULTRA_CONDENSED,
            cosmic_text::Stretch::UltraExpanded => font_kit::properties::Stretch::ULTRA_EXPANDED,
        },
    }
}

const WGHT: swash::Tag = swash::tag_from_bytes(b"wght");

fn face_weight(db: &cosmic_text::fontdb::Database, id: cosmic_text::fontdb::ID) -> Weight {
    db.face(id).map_or(Weight::NORMAL, |face| face.weight)
}

fn has_color_glyphs(db: &cosmic_text::fontdb::Database, id: cosmic_text::fontdb::ID) -> bool {
    db.with_face_data(id, |data, face_index| {
        skrifa::FontRef::from_index(data, face_index)
            .map(|font| {
                [b"COLR", b"CBDT", b"sbix"]
                    .into_iter()
                    .any(|tag| font.table_data(skrifa::Tag::new(tag)).is_some())
            })
            .unwrap_or(false)
    })
    .unwrap_or(false)
}

fn has_color_glyph(
    db: &cosmic_text::fontdb::Database,
    font: &CosmicTextFont,
    glyph_id: u16,
) -> bool {
    use skrifa::{MetadataProvider as _, color::ColorGlyphFormat};

    let has_color_layers = db.with_face_data(font.id(), |data, face_index| {
        skrifa::FontRef::from_index(data, face_index).is_ok_and(|font| {
            font.color_glyphs()
                .get_with_format(glyph_id.into(), ColorGlyphFormat::ColrV0)
                .is_some()
        })
    });
    has_color_layers == Some(true)
        || font
            .as_swash()
            .color_strikes()
            .any(|strike| strike.contains(glyph_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "test-support")]
    use std::{cell::RefCell, rc::Rc};
    use std::{
        sync::mpsc,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn all_font_names_tracks_available_families() -> Result<()> {
        let text_system = gpui::TextSystem::new(Arc::new(
            CosmicTextSystem::new_without_system_fonts("IBM Plex Sans"),
        ));
        assert!(text_system.all_font_names().is_empty());

        text_system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../gpui-0.3.0/test_fonts/lilex/Lilex-Regular.ttf"
        ))])?;
        assert_eq!(text_system.all_font_names(), ["Lilex"]);

        text_system.add_fonts(vec![
            Cow::Borrowed(IBM_PLEX),
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/lilex/Lilex-Bold.ttf"
            )),
        ])?;
        assert_eq!(text_system.all_font_names(), ["IBM Plex Sans", "Lilex"]);
        Ok(())
    }

    #[test]
    fn a_variable_face_is_drawn_and_laid_out_at_the_requested_weight() -> Result<()> {
        let platform_text_system = Arc::new(CosmicTextSystem::new_without_system_fonts(
            "GpuiTestVariable",
        ));
        let text_system = gpui::TextSystem::new(platform_text_system.clone());
        text_system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../gpui-0.3.0/test_fonts/GpuiTestVariable.ttf"
        ))])?;
        let font_id = |weight: f32| {
            platform_text_system.font_id(&gpui::Font {
                weight: gpui::FontWeight(weight),
                ..gpui::font("GpuiTestVariable")
            })
        };
        let ink = |font_id: FontId| -> Result<u32> {
            let glyph_id = platform_text_system
                .glyph_for_char(font_id, 'm')
                .context("no glyph for m")?;
            let params = RenderGlyphParams {
                font_id,
                glyph_id,
                font_size: gpui::px(40.0),
                subpixel_variant: Default::default(),
                scale_factor: 1.0,
                is_emoji: false,
                subpixel_rendering: false,
                dilation: 0,
            };
            let bounds = platform_text_system.glyph_raster_bounds(&params)?;
            let (_, alpha) = platform_text_system.rasterize_glyph(&params, bounds)?;
            Ok(alpha.iter().map(|&a| u32::from(a)).sum())
        };

        let regular = font_id(400.0)?;
        let semibold = font_id(600.0)?;
        assert_ne!(regular, semibold);
        assert_eq!(font_id(600.0)?, semibold);
        assert_eq!(font_id(950.0)?, font_id(900.0)?);
        assert_eq!(
            platform_text_system.font_weight_and_style(semibold)?,
            (gpui::FontWeight(600.0), gpui::FontStyle::Normal)
        );
        assert!(ink(semibold)? > ink(regular)? * 5 / 4);

        let layout = platform_text_system.layout_line(
            "mm",
            gpui::px(16.0),
            &[gpui::FontRun {
                font_id: semibold,
                len: 2,
            }],
        );
        assert_eq!(layout.runs.len(), 1);
        assert_eq!(layout.runs[0].font_id, semibold);
        Ok(())
    }

    #[test]
    fn a_weight_instance_uses_a_fallback_family_added_after_it() -> Result<()> {
        let text_system = CosmicTextSystem::new_without_system_fonts("GpuiTestVariable");
        text_system.add_fonts(vec![
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/GpuiTestVariable.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/GpuiTestHebrew.ttf"
            )),
        ])?;
        let semibold = gpui::Font {
            weight: gpui::FontWeight::SEMIBOLD,
            fallbacks: Some(gpui::FontFallbacks::from_fonts(vec![
                "Noto Sans Hebrew".into(),
            ])),
            ..gpui::font("GpuiTestVariable")
        };
        text_system.font_id(&semibold)?;

        text_system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../gpui-0.3.0/test_fonts/GpuiTestHebrewSubset.ttf"
        ))])?;
        let fallback_id = text_system.font_id(&gpui::font("Noto Sans Hebrew"))?;
        let text = "\u{05d0}";
        let layout = text_system.layout_line(
            text,
            gpui::px(16.0),
            &[FontRun {
                font_id: text_system.font_id(&semibold)?,
                len: text.len(),
            }],
        );
        let state = text_system.0.read();
        let face = |font_id| state.loaded_font(font_id).font.id();
        assert_eq!(face(layout.runs[0].font_id), face(fallback_id));
        Ok(())
    }

    #[test]
    fn a_fallback_family_without_the_weight_takes_its_nearest_heavier_face() -> Result<()> {
        let platform_text_system = Arc::new(CosmicTextSystem::new_without_system_fonts(
            "Missing System Font",
        ));
        let text_system = gpui::TextSystem::new(platform_text_system.clone());
        text_system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/lilex/Lilex-Bold.ttf"
            )),
        ])?;

        for family in ["Lilex", "Missing Family"] {
            let font_id = text_system.resolve_font(&gpui::Font {
                weight: gpui::FontWeight::SEMIBOLD,
                ..gpui::font(family)
            });
            assert_eq!(
                platform_text_system.font_weight_and_style(font_id)?,
                (gpui::FontWeight::BOLD, gpui::FontStyle::Normal),
                "{family}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_family_without_latin_glyphs_is_used_by_name_and_latin_falls_back() -> Result<()> {
        let platform_text_system = text_system()?;
        platform_text_system.add_fonts(vec![Cow::Borrowed(include_bytes!(
            "../../gpui-0.3.0/test_fonts/GpuiTestHebrew.ttf"
        ))])?;

        let hebrew_id = platform_text_system.font_id(&gpui::font("GpuiTestHebrew"))?;
        let text = "\u{05d0}m";
        let layout = platform_text_system.layout_line(
            text,
            gpui::px(16.0),
            &[FontRun {
                font_id: hebrew_id,
                len: text.len(),
            }],
        );

        let glyph_fonts = layout
            .runs
            .iter()
            .flat_map(|run| {
                run.glyphs
                    .iter()
                    .map(move |glyph| (glyph.index, run.font_id))
            })
            .sorted_by_key(|(index, _)| *index)
            .map(|(_, font_id)| font_id)
            .collect_vec();
        assert_eq!(glyph_fonts.len(), 2);
        assert_eq!(glyph_fonts[0], hebrew_id);
        assert_ne!(glyph_fonts[1], hebrew_id);

        let text_system = gpui::TextSystem::new(Arc::new(platform_text_system));
        let size = gpui::px(16.0);
        let latin_id = text_system.resolve_font(&gpui::font("IBM Plex Sans"));
        let measures: [(
            &str,
            fn(&gpui::TextSystem, FontId, Pixels) -> Result<Pixels>,
        ); 4] = [
            ("em_width", gpui::TextSystem::em_width),
            ("em_advance", gpui::TextSystem::em_advance),
            ("ch_width", gpui::TextSystem::ch_width),
            ("ch_advance", gpui::TextSystem::ch_advance),
        ];
        for (name, measure) in measures {
            let hebrew = measure(&text_system, hebrew_id, size)?;
            let latin = measure(&text_system, latin_id, size)?;
            assert!(latin > Pixels::ZERO, "{name}");
            assert!(
                f32::from(hebrew - latin).abs() < 0.01,
                "{name}: {hebrew:?} vs {latin:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn default_fallbacks_apply_to_resolved_fonts_including_script_only_families() -> Result<()> {
        let platform_text_system =
            Arc::new(CosmicTextSystem::new_without_system_fonts("IBM Plex Sans"));
        let text_system = gpui::TextSystem::new(platform_text_system.clone());
        text_system.add_fonts(vec![
            Cow::Borrowed(IBM_PLEX),
            Cow::Borrowed(LILEX),
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/GpuiTestHebrew.ttf"
            )),
        ])?;

        let ibm_id = text_system.resolve_font(&gpui::font("IBM Plex Sans"));
        let lilex_id = text_system.resolve_font(&gpui::font("Lilex"));
        let text = "\u{05d0}a";

        for (fallback_name, expected_latin_id) in [("Lilex", lilex_id), ("IBM Plex Sans", ibm_id)] {
            text_system.set_default_fallbacks(Some(gpui::FontFallbacks::from_fonts(vec![
                fallback_name.into(),
            ])));
            let hebrew_id = text_system.resolve_font(&gpui::font("GpuiTestHebrew"));
            let layout = platform_text_system.layout_line(
                text,
                gpui::px(16.0),
                &[FontRun {
                    font_id: hebrew_id,
                    len: text.len(),
                }],
            );
            let glyphs: Vec<_> = layout
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(move |glyph| (run.font_id, glyph)))
                .sorted_by_key(|(_, glyph)| glyph.index)
                .collect();
            assert_eq!(glyphs.len(), 2);
            assert!(glyphs.iter().all(|(_, glyph)| glyph.id != GlyphId(0)));
            assert_eq!(glyphs[0].0, hebrew_id);
            assert_eq!(
                platform_text_system
                    .0
                    .read()
                    .loaded_font(glyphs[1].0)
                    .font
                    .id(),
                platform_text_system
                    .0
                    .read()
                    .loaded_font(expected_latin_id)
                    .font
                    .id(),
                "expected Latin fallback to {fallback_name}"
            );
        }

        // Explicit per-font fallbacks take precedence over default fallbacks.
        text_system.set_default_fallbacks(Some(gpui::FontFallbacks::from_fonts(vec![
            "IBM Plex Sans".into(),
        ])));
        let explicit_hebrew = gpui::Font {
            fallbacks: Some(gpui::FontFallbacks::from_fonts(vec!["Lilex".into()])),
            ..gpui::font("GpuiTestHebrew")
        };
        let explicit_id = text_system.resolve_font(&explicit_hebrew);
        let layout = platform_text_system.layout_line(
            text,
            gpui::px(16.0),
            &[FontRun {
                font_id: explicit_id,
                len: text.len(),
            }],
        );
        let latin_run = layout
            .runs
            .iter()
            .find(|run| run.glyphs.iter().any(|g| g.index == "\u{05d0}".len()))
            .context("missing Latin run")?;
        assert_eq!(
            platform_text_system
                .0
                .read()
                .loaded_font(latin_run.font_id)
                .font
                .id(),
            platform_text_system
                .0
                .read()
                .loaded_font(lilex_id)
                .font
                .id(),
        );
        Ok(())
    }

    #[test]
    fn color_glyph_support_is_detected_from_tables() -> Result<()> {
        let platform_text_system = Arc::new(CosmicTextSystem::new_without_system_fonts("Lilex"));
        let text_system = Arc::new(gpui::TextSystem::new(platform_text_system.clone()));
        text_system.add_fonts(vec![
            Cow::Borrowed(LILEX),
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/GpuiTestColor.ttf"
            )),
        ])?;

        let monochrome_id = platform_text_system.font_id(&gpui::font("Lilex"))?;
        let color_id = platform_text_system.font_id(&gpui::font("GpuiTestColor"))?;
        assert!(
            !platform_text_system
                .0
                .read()
                .loaded_font(monochrome_id)
                .has_color_glyphs
        );
        assert!(
            platform_text_system
                .0
                .read()
                .loaded_font(color_id)
                .has_color_glyphs
        );

        let layout = platform_text_system.layout_line(
            "Am",
            gpui::px(16.0),
            &[gpui::FontRun {
                font_id: color_id,
                len: 2,
            }],
        );
        let glyphs = layout
            .runs
            .iter()
            .flat_map(|run| &run.glyphs)
            .collect::<Vec<_>>();
        // The fixture maps 'm' to glyph 3, not to a variation selector.
        assert_eq!(
            glyphs
                .iter()
                .map(|glyph| (glyph.id.0, glyph.is_emoji))
                .collect::<Vec<_>>(),
            [(1, true), (3, false)]
        );

        let bounds = |glyph_id| {
            platform_text_system.glyph_raster_bounds(&RenderGlyphParams {
                font_id: color_id,
                glyph_id: GlyphId(glyph_id),
                font_size: gpui::px(16.0),
                subpixel_variant: Default::default(),
                scale_factor: 1.0,
                is_emoji: true,
                subpixel_rendering: false,
                dilation: 0,
            })
        };
        assert!(!bounds(1)?.is_zero());
        assert!(bounds(3)?.is_zero());

        Ok(())
    }

    fn fid(i: usize) -> FontId {
        FontId(i)
    }

    fn chain(ids: &[usize]) -> SmallVec<[(FontId, SharedString); 4]> {
        ids.iter()
            .map(|&i| (fid(i), SharedString::from(format!("fb{i}"))))
            .collect()
    }

    fn span(start: usize, end: usize, slot: Option<usize>, font_id: FontId) -> RunSpan {
        RunSpan {
            start,
            end,
            slot,
            font_id,
        }
    }

    const IBM_PLEX: &[u8] =
        include_bytes!("../../gpui-0.3.0/test_fonts/ibm-plex-sans/IBMPlexSans-Regular.ttf");
    const LILEX: &[u8] = include_bytes!("../../gpui-0.3.0/test_fonts/lilex/Lilex-Regular.ttf");

    /// Every code point of `Bidi_Class=B`, each of which starts a new bidi
    /// paragraph and so can split one line into mixed-direction paragraphs.
    const SEPARATORS: &[char] = &[
        '\u{000a}', '\u{000d}', '\u{001c}', '\u{001d}', '\u{001e}', '\u{0085}', '\u{2029}',
    ];

    fn text_system() -> Result<CosmicTextSystem> {
        let text_system = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");
        text_system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        Ok(text_system)
    }

    #[test]
    fn cached_font_resolution_does_not_wait_for_cold_lookups() -> Result<()> {
        for family in [".ZedSans", "Missing Font"] {
            let platform_text_system = Arc::new(text_system()?);
            let text_system = gpui::TextSystem::new(platform_text_system.clone());
            let cached = gpui::font(family);
            let expected = platform_text_system.font_id(&gpui::font(".ZedSans"))?;
            assert_eq!(text_system.resolve_font(&cached), expected);
            let (sender, receiver) = mpsc::channel();

            thread::scope(|scope| {
                let backend = platform_text_system.0.read();
                let deadline = Instant::now() + Duration::from_secs(5);
                let cold = scope.spawn(|| text_system.resolve_font(&cached.clone().bold()));
                while !platform_text_system.0.is_locked_exclusive() && Instant::now() < deadline {
                    thread::yield_now();
                }
                let cold_waiting = platform_text_system.0.is_locked_exclusive();
                let warm = scope.spawn(|| sender.send(text_system.resolve_font(&cached)));
                let result =
                    receiver.recv_timeout(deadline.saturating_duration_since(Instant::now()));
                drop(backend);
                let cold_result = cold.join();
                let warm_result = warm.join();

                assert!(cold_waiting);
                assert_eq!(result.expect("cached lookup blocked"), expected);
                assert_eq!(cold_result.expect("cold lookup panicked"), expected);
                warm_result
                    .expect("warm lookup panicked")
                    .expect("receiver dropped");
            });
        }
        Ok(())
    }

    #[test]
    fn adding_fonts_retries_cached_font_failures() -> Result<()> {
        let platform_text_system = Arc::new(CosmicTextSystem::new_without_system_fonts("Lilex"));
        let text_system = gpui::TextSystem::new(platform_text_system.clone());
        text_system.add_fonts(vec![Cow::Borrowed(IBM_PLEX)])?;
        let original_fallback = platform_text_system.font_id(&gpui::font(".ZedSans"))?;
        let requests = [
            gpui::Font::default(),
            gpui::font("Lilex"),
            gpui::font("Missing Font"),
        ];
        for requested in &requests {
            assert_eq!(text_system.resolve_font(requested), original_fallback);
        }
        assert_eq!(
            text_system.get_font_for_id(original_fallback),
            Some(gpui::font(".ZedSans"))
        );

        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        for (requested, resolved) in requests.iter().zip([".SystemUIFont", "Lilex", ".ZedMono"]) {
            let installed = platform_text_system.font_id(&gpui::font(resolved))?;
            assert_ne!(installed, original_fallback);
            assert_eq!(text_system.resolve_font(requested), installed);
        }
        Ok(())
    }

    #[test]
    fn font_properties_describe_the_selected_face() -> Result<()> {
        let text_system = text_system()?;
        let regular = gpui::font("IBM Plex Sans");
        let regular_id = text_system.font_id(&regular)?;
        for (weight, style) in [
            (gpui::FontWeight::MEDIUM, gpui::FontStyle::Normal),
            (gpui::FontWeight::BOLD, gpui::FontStyle::Italic),
            (gpui::FontWeight::NORMAL, gpui::FontStyle::Oblique),
        ] {
            let requested = Font {
                weight,
                style,
                ..regular.clone()
            };
            let font_id = text_system.font_id(&requested)?;
            assert_eq!(font_id, regular_id);
            assert_eq!(
                text_system.font_weight_and_style(font_id)?,
                (gpui::FontWeight::NORMAL, gpui::FontStyle::Normal)
            );
        }
        Ok(())
    }

    fn layout_text(text_system: &CosmicTextSystem, text: &str) -> Result<LineLayout> {
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let runs = [FontRun {
            len: text.len(),
            font_id,
        }];
        Ok(text_system.layout_line(text, gpui::px(14.0), &runs))
    }

    #[test]
    fn right_to_left_runs_are_laid_out_left_to_right() -> Result<()> {
        let platform_text_system = text_system()?;
        for text in [
            "\u{200f}\u{202e}[Open a subtitle file to start editing.]\u{202c}\u{200f}",
            "a \u{202e}bc de\u{202c} f",
        ] {
            let layout = layout_text(&platform_text_system, text)?;
            let glyphs: Vec<_> = layout.runs.iter().flat_map(|run| &run.glyphs).collect();
            assert!(
                glyphs
                    .windows(2)
                    .all(|pair| pair[0].position.x <= pair[1].position.x),
                "{text:?}"
            );
            assert!(
                glyphs.windows(2).any(|pair| pair[0].index > pair[1].index),
                "{text:?}"
            );
        }
        Ok(())
    }

    struct QtRow {
        range: Range<usize>,
        words_left_to_right: &'static [usize],
    }

    struct QtCase {
        name: &'static str,
        text: &'static str,
        width: f32,
        rows: &'static [QtRow],
    }

    const QT_BIDI_ROWS: &[QtCase] = include!("../../gpui-0.3.0/test_fonts/qt_bidi_rows.rs");

    struct QtWholePixelLine {
        text: &'static str,
        width: f32,
        x: &'static [f32],
    }

    const QT_WHOLE_PIXEL_LINES: &[QtWholePixelLine] =
        include!("../../gpui-0.3.0/test_fonts/qt_whole_pixel_advances.rs");

    #[test]
    fn whole_pixel_advances_place_glyphs_like_qt_full_hinting() -> Result<()> {
        let system = text_system()?;
        let font_id = system.font_id(&gpui::font("IBM Plex Sans"))?;
        let layout = |text: &str| {
            system.layout_line(
                text,
                gpui::px(13.0),
                &[FontRun {
                    len: text.len(),
                    font_id,
                }],
            )
        };

        system.set_whole_pixel_advances(true);
        for line in QT_WHOLE_PIXEL_LINES {
            let layout = layout(line.text);
            let x: Vec<f32> = layout
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter().map(|glyph| f32::from(glyph.position.x)))
                .collect();
            assert_eq!(
                (line.text, x.as_slice(), f32::from(layout.width)),
                (line.text, line.x, line.width)
            );
        }

        system.set_whole_pixel_advances(false);
        let fractional_width = f32::from(layout("Automation").width);
        assert!((fractional_width - 67.0).abs() > 0.25, "{fractional_width}");
        Ok(())
    }

    #[test]
    fn whole_pixel_advances_keep_marks_on_their_base_in_a_right_to_left_paragraph() -> Result<()> {
        let system = text_system()?;
        let text = "\u{200f}\u{202e}qx\u{301}q\u{202c}";
        let runs = [FontRun {
            len: text.len(),
            font_id: system.font_id(&gpui::font("IBM Plex Sans"))?,
        }];
        let positions = |whole_pixels| {
            system.set_whole_pixel_advances(whole_pixels);
            let layout = system.layout_line(text, gpui::px(32.0), &runs);
            layout
                .runs
                .iter()
                .flat_map(|run| &run.glyphs)
                .map(|glyph| (glyph.index, f32::from(glyph.position.x)))
                .collect_vec()
        };
        let (fractional, whole) = (positions(false), positions(true));
        assert_eq!(fractional.len(), whole.len());
        for (fractional, whole) in fractional.iter().zip(&whole) {
            assert_eq!(fractional.0, whole.0);
            assert!(
                (fractional.1 - whole.1).abs() < 4.0,
                "{fractional:?} {whole:?}"
            );
        }
        Ok(())
    }

    fn right_to_left_text_system() -> Result<(gpui::WindowTextSystem, gpui::Font)> {
        let platform_text_system = CosmicTextSystem::new_without_system_fonts("IBM Plex Sans");
        platform_text_system.add_fonts(vec![
            Cow::Borrowed(IBM_PLEX),
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/GpuiTestHebrewSubset.ttf"
            )),
            Cow::Borrowed(include_bytes!(
                "../../gpui-0.3.0/test_fonts/GpuiTestArabicSubset.ttf"
            )),
        ])?;
        let text_system = gpui::WindowTextSystem::new(Arc::new(gpui::TextSystem::new(Arc::new(
            platform_text_system,
        ))));
        let font = gpui::Font {
            fallbacks: Some(gpui::FontFallbacks::from_fonts(vec![
                "Noto Sans Hebrew".into(),
                "Noto Sans Arabic".into(),
            ])),
            ..gpui::font("IBM Plex Sans")
        };
        Ok((text_system, font))
    }

    #[test]
    fn wrapped_bidi_paragraphs_break_and_order_rows_like_qt() -> Result<()> {
        let (text_system, font) = right_to_left_text_system()?;

        for case in QT_BIDI_ROWS {
            let runs = [gpui::TextRun {
                len: case.text.len(),
                font: font.clone(),
                ..Default::default()
            }];
            let lines = text_system.shape_text(
                case.text.into(),
                gpui::px(16.),
                &runs,
                Some(gpui::px(case.width)),
                None,
            )?;
            let rows = lines[0].bidi_rows().context(case.name)?;
            let actual = rows
                .iter()
                .map(|row| (row.range.clone(), words_left_to_right(case.text, row)))
                .collect_vec();
            let expected = case
                .rows
                .iter()
                .map(|row| (row.range.clone(), row.words_left_to_right.to_vec()))
                .collect_vec();
            assert_eq!(actual, expected, "{}", case.name);
        }
        Ok(())
    }

    #[test]
    fn carets_clicks_and_spans_of_a_line_follow_right_to_left_text() -> Result<()> {
        let (text_system, font) = right_to_left_text_system()?;
        let shape = |text: &str| {
            let runs = [gpui::TextRun {
                len: text.len(),
                font: font.clone(),
                ..Default::default()
            }];
            text_system.shape_line(text.to_owned().into(), gpui::px(16.), &runs, None)
        };
        let text = |characters: &str| f32::from(shape(characters).width);
        let near = |a: gpui::Pixels, b: f32| (f32::from(a) - b).abs() < 0.1;

        let line = shape("نص عربي");
        let width = f32::from(line.width);
        assert!(near(line.caret_x_for_index(0), width));
        assert!(near(line.caret_x_for_index(line.len()), 0.));
        assert_eq!(line.closest_caret_index_for_x(line.width + gpui::px(5.)), 0);
        assert_eq!(line.closest_caret_index_for_x(gpui::px(-5.)), line.len());
        let first_word = line.x_spans_for_range(0.."نص".len());
        assert_eq!(first_word.len(), 1);
        assert!(near(first_word[0].start, width - text("نص")) && near(first_word[0].end, width));

        let content = "نص عربي";
        let runs = [gpui::TextRun {
            len: content.len(),
            font: font.clone(),
            ..Default::default()
        }];
        let unwrapped = text_system.shape_text(content.into(), gpui::px(16.), &runs, None, None)?;
        let start = unwrapped[0]
            .position_for_index(0, gpui::px(20.))
            .context("start of the unwrapped line")?;
        assert!(near(start.x, width));

        let (tags, arabic) = ("{\\an8}", "نص عربي");
        let line = shape(&format!("{tags}{arabic}"));
        let width = f32::from(line.width);
        assert!(near(line.caret_x_for_index(0), 0.));
        assert!(near(line.caret_x_for_index(line.len()), text(tags)));
        let all = line.x_spans_for_range(0..line.len());
        assert_eq!(all.len(), 1);
        assert!(near(all[0].start, 0.) && near(all[0].end, width));
        let across = line.x_spans_for_range(tags.len() - 1..tags.len() + "نص".len());
        assert_eq!(across.len(), 2);
        assert!(near(across[0].end, text(tags)) && near(across[1].end, width));

        let line = shape("نص 2026");
        let digits = "نص ".len();
        assert!(near(line.caret_x_for_index(digits + 1), text("2")));
        let year = line.x_spans_for_range(digits..line.len());
        assert_eq!(year.len(), 1);
        assert!(near(year[0].start, 0.) && near(year[0].end, text("2026")));

        let wrapped_row = "نص ";
        let line = shape(wrapped_row);
        let (width, space) = (f32::from(line.width), text(" "));
        assert!(near(line.caret_x_for_index(0), width));
        assert!(near(line.caret_x_for_index("نص".len()), space));
        assert!(near(line.caret_x_for_index(line.len()), 0.));
        let word = line.x_spans_for_range(0.."نص".len());
        assert_eq!(word.len(), 1);
        assert!(near(word[0].start, space) && near(word[0].end, width));

        let empty = shape("");
        assert_eq!(empty.caret_x_for_index(0), gpui::px(0.));
        assert_eq!(empty.closest_caret_index_for_x(gpui::px(9.)), 0);

        for characters in ["نص عربي", "{\\an8}نص", "نص 2026", "عربي"] {
            let line = shape(characters);
            for (index, _) in characters.char_indices() {
                let x = line.caret_x_for_index(index);
                let caret = line.caret_x_for_index(line.closest_caret_index_for_x(x));
                assert!(near(caret, f32::from(x)), "{characters:?} at {index}");
            }
        }
        Ok(())
    }

    #[test]
    fn truncation_measures_each_run_with_its_own_font() -> Result<()> {
        let platform_text_system = text_system()?;
        platform_text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;
        let text_system = Arc::new(gpui::TextSystem::new(Arc::new(platform_text_system)));
        let window_text_system = gpui::WindowTextSystem::new(text_system.clone());
        let font_size = gpui::px(16.);
        let shaped_width = |text: &str, runs: &[gpui::TextRun]| {
            window_text_system
                .shape_line(text.to_owned().into(), font_size, runs, None)
                .width
        };

        let text = "illicit filling";
        let runs = [("illicit ", "IBM Plex Sans"), ("filling", "Lilex")].map(|(part, family)| {
            gpui::TextRun {
                len: part.len(),
                font: gpui::font(family),
                ..Default::default()
            }
        });
        let available = shaped_width(text, &runs) - gpui::px(4.);
        let mut wrapper = text_system.line_wrapper(gpui::font("IBM Plex Sans"), font_size);
        for max_lines in [1, 2] {
            let line_breaks = "\n".repeat(max_lines - 1);
            let mut runs = runs.clone();
            runs[0].len += line_breaks.len();
            let (truncated, truncated_runs) = wrapper.truncate_wrapped_line(
                format!("{line_breaks}{text}").into(),
                available,
                max_lines,
                "…",
                &runs,
                gpui::TruncateFrom::End,
            );
            assert!(truncated.ends_with('…'), "{truncated:?}");
            let last_row = truncated.trim_start();
            let mut last_row_runs = truncated_runs.into_owned();
            last_row_runs[0].len -= truncated.len() - last_row.len();
            assert!(
                shaped_width(last_row, &last_row_runs) <= available,
                "{truncated:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_line_without_right_to_left_text_keeps_its_positions() -> Result<()> {
        let (text_system, font) = right_to_left_text_system()?;
        for text in ["", "A", "{\\an8}To office 2026", "日本語 v\u{0304}v"] {
            let runs = [gpui::TextRun {
                len: text.len(),
                font: font.clone(),
                ..Default::default()
            }];
            let line = text_system.shape_line(text.into(), gpui::px(16.), &runs, None);
            for index in 0..=text.len() {
                let x = line.x_for_index(index);
                assert_eq!(line.caret_x_for_index(index), x);
                let spans = line.x_spans_for_range(index..text.len());
                assert_eq!(spans.as_slice(), [x..line.x_for_index(text.len())]);
            }
            for x in -2..=f32::from(line.width) as i32 + 2 {
                let x = gpui::px(x as f32);
                assert_eq!(
                    line.closest_caret_index_for_x(x),
                    line.closest_index_for_x(x)
                );
            }
        }
        Ok(())
    }

    fn words_left_to_right(text: &str, row: &gpui::BidiRow) -> Vec<usize> {
        let mut words = Vec::new();
        let mut word_start = None;
        for (offset, character) in text[row.range.clone()]
            .char_indices()
            .map(|(offset, character)| (row.range.start + offset, Some(character)))
            .chain([(row.range.end, None)])
        {
            match (character, word_start) {
                (Some(' ') | None, Some(start)) => {
                    let carets = (start..=offset)
                        .filter(|index| text.is_char_boundary(*index))
                        .map(|index| f32::from(row.x_for_index(index)))
                        .collect_vec();
                    let left = carets.iter().copied().fold(f32::INFINITY, f32::min);
                    let right = carets.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    if right > left {
                        words.push(((left + right) / 2., start));
                    }
                    word_start = None;
                }
                (Some(' ') | None, None) => {}
                (Some(_), None) => word_start = Some(offset),
                (Some(_), Some(_)) => {}
            }
        }
        words.sort_by(|a, b| a.0.total_cmp(&b.0));
        words.into_iter().map(|(_, start)| start).collect()
    }

    #[test]
    fn shape_run_cache_reuse_matches_cold_shaping() -> Result<()> {
        let lines = [
            "AVA To office \u{2600}Line 123\u{2600} payload",
            "v\u{0304}v 0:01:23.45 ffi",
            "\u{05e9}\u{05dc}\u{05d5}\u{05dd} mixed AVA",
            "office AVA To",
        ];
        let cold = text_system()?;
        let expected = lines
            .iter()
            .map(|line| Ok(format!("{:?}", layout_text(&cold, line)?)))
            .collect::<Result<Vec<_>>>()?;

        let warm = text_system()?;
        for i in 0..SHAPE_RUN_CACHE_TRIM_INTERVAL + 16 {
            layout_text(&warm, &format!("office {i} AVA"))?;
            if i % 512 == 0 {
                for line in lines {
                    layout_text(&warm, line)?;
                }
            }
        }
        for (line, expected) in lines.iter().zip(&expected) {
            assert_eq!(
                &format!("{:?}", layout_text(&warm, line)?),
                expected,
                "{line}"
            );
        }
        Ok(())
    }

    #[test]
    fn words_cached_in_one_direction_are_not_drawn_in_the_other() -> Result<()> {
        for (first, then) in [
            ("\u{202e}20 a\u{202c}", "20"),
            ("20", "\u{202e}20 a\u{202c}"),
            ("20 \u{202e}20 a\u{202c}", "\u{202e}20 a\u{202c} 20"),
            (") a", ") \u{5d0}"),
        ] {
            let expected = layout_text(&text_system()?, then)?;
            let warm = text_system()?;
            layout_text(&warm, first)?;
            assert_eq!(
                format!("{:?}", layout_text(&warm, then)?),
                format!("{expected:?}"),
                "{then:?} after {first:?}"
            );
        }
        let layout = layout_text(&text_system()?, "20 \u{202e}20 a\u{202c}")?;
        let glyphs = layout.runs.iter().flat_map(|run| run.glyphs.iter());
        let digits: Vec<_> = glyphs
            .filter(|glyph| matches!(glyph.index, 0 | 1 | 6 | 7))
            .map(|glyph| glyph.id)
            .collect();
        assert_eq!(digits.len(), 4);
        assert_eq!((digits[0], digits[1]), (digits[3], digits[2]));
        Ok(())
    }

    #[test]
    fn adding_fonts_reshapes_words_cached_with_missing_glyphs() -> Result<()> {
        let text_system = text_system()?;
        let has_missing_glyph = |layout: &LineLayout| {
            layout
                .runs
                .iter()
                .flat_map(|run| run.glyphs.iter())
                .any(|glyph| glyph.id.0 == 0)
        };
        assert!(has_missing_glyph(&layout_text(&text_system, "a\u{2500}b")?));

        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;

        assert!(!has_missing_glyph(&layout_text(
            &text_system,
            "a\u{2500}b"
        )?));
        Ok(())
    }

    #[test]
    fn combining_marks_are_positioned_over_their_base() -> Result<()> {
        let text_system = text_system()?;
        let layout = layout_text(&text_system, "v\u{0304}v")?;
        let glyphs = layout
            .runs
            .iter()
            .flat_map(|run| run.glyphs.iter())
            .collect::<Vec<_>>();
        assert_eq!(glyphs.len(), 3);
        let base = glyphs[0].position;
        let mark = glyphs[1].position;
        let next = glyphs[2].position;
        assert!(mark.x > base.x);
        assert!(
            mark.x < next.x,
            "combining mark positioned after its base: mark.x={:?}, next.x={:?}",
            mark.x,
            next.x
        );
        Ok(())
    }

    /// Mirrors the original crash: mixed-direction text reaching the shaper
    /// through `shape_text`, which only splits lines on `\n`.
    #[test]
    fn shape_text_with_mixed_direction_paragraphs() -> Result<()> {
        let platform_text_system = Arc::new(text_system()?);
        let text_system = Arc::new(gpui::TextSystem::new(platform_text_system));
        let window_text_system = gpui::WindowTextSystem::new(text_system);

        let text: SharedString = "first line\n\u{05d0}\u{001c}A".into();
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("IBM Plex Sans"),
            ..Default::default()
        }];

        let lines = window_text_system.shape_text(text, gpui::px(14.0), &runs, None, None)?;

        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1].len(), "\u{05d0}\u{001c}A".len());
        assert!(lines[1].width() > Pixels::ZERO);
        Ok(())
    }

    #[cfg(feature = "test-support")]
    #[test]
    fn reports_graphemes_that_exhaust_font_fallback() -> Result<()> {
        let platform_text_system = Arc::new(text_system()?);
        let dispatcher = gpui::TestDispatcher::new(0);
        let cx =
            gpui::TestAppContext::build_with_text_system(dispatcher, None, platform_text_system);
        let observed = Rc::new(RefCell::new(Vec::new()));
        let _subscription = cx.update(|cx| {
            let observed = observed.clone();
            cx.on_missing_glyphs(move |missing_glyphs, _| {
                observed.borrow_mut().extend_from_slice(missing_glyphs);
            })
        });
        let text: SharedString = "界".into();

        cx.update(|cx| {
            let text_system = gpui::WindowTextSystem::new(cx.text_system().clone());
            let runs = [gpui::TextRun {
                len: text.len(),
                font: gpui::font("IBM Plex Sans"),
                ..Default::default()
            }];
            text_system.shape_line(text, gpui::px(14.0), &runs, None);
        });
        cx.run_until_parked();

        let observed = observed.borrow();
        assert_eq!(observed.len(), 1);
        assert_eq!(observed[0].grapheme(), "界");
        assert_eq!(
            observed[0].font_class(),
            gpui::FallbackFontClass::Proportional
        );
        Ok(())
    }

    #[test]
    fn combines_missing_glyphs_from_one_grapheme() -> Result<()> {
        let text_system = text_system()?;
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let text = "x\u{0301}";
        let runs = [FontRun {
            len: text.len(),
            font_id,
        }];

        let missing_glyphs = text_system
            .0
            .read()
            .missing_glyphs(text, &runs, [0, "x".len()]);

        assert_eq!(missing_glyphs.len(), 1);
        assert_eq!(missing_glyphs[0].grapheme(), text);
        Ok(())
    }

    #[test]
    fn adding_fonts_invalidates_cached_line_layouts() -> Result<()> {
        let platform_text_system = Arc::new(text_system()?);
        let text_system = Arc::new(gpui::TextSystem::new(platform_text_system.clone()));
        let window_text_system = gpui::WindowTextSystem::new(text_system.clone());
        let text: SharedString = "cached text".into();
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("IBM Plex Sans"),
            ..Default::default()
        }];

        let first_layout = window_text_system.shape_line(text.clone(), gpui::px(14.0), &runs, None);
        let cached_layout =
            window_text_system.shape_line(text.clone(), gpui::px(14.0), &runs, None);
        assert!(std::ptr::eq::<LineLayout>(
            &**first_layout,
            &**cached_layout
        ));
        let loaded_font_count = platform_text_system.0.read().loaded_fonts.len();

        text_system.add_fonts(vec![Cow::Borrowed(LILEX)])?;

        let refreshed_layout = window_text_system.shape_line(text, gpui::px(14.0), &runs, None);
        assert!(!std::ptr::eq::<LineLayout>(
            &**first_layout,
            &**refreshed_layout
        ));
        assert_eq!(
            platform_text_system.0.read().loaded_fonts.len(),
            loaded_font_count
        );
        Ok(())
    }

    #[test]
    fn layout_line_with_mixed_direction_paragraphs() -> Result<()> {
        let text_system = text_system()?;

        for separator in SEPARATORS {
            for text in [
                format!("\u{05d0}{separator}A"),
                format!("A{separator}\u{05d0}"),
            ] {
                let layout = layout_text(&text_system, &text)?;

                assert_eq!(layout.len, text.len(), "{text:?}");
                assert!(layout.width > Pixels::ZERO, "{text:?}");
                assert!(
                    layout.runs.iter().any(|run| !run.glyphs.is_empty()),
                    "{text:?}"
                );
            }
        }

        Ok(())
    }

    #[test]
    fn layout_line_with_separators_at_line_edges() -> Result<()> {
        let text_system = text_system()?;

        for text in [
            "\u{001c}",
            "\u{001c}\u{001c}",
            "\u{001c}\u{05d0}",
            "\u{05d0}\u{001c}",
            "\u{05d0}\u{001c}\u{001c}A",
            "\u{001c}\u{05d0}\u{001c}A\u{001c}",
        ] {
            let layout = layout_text(&text_system, text)?;
            assert_eq!(layout.len, text.len(), "{text:?}");
        }

        Ok(())
    }

    /// Glyph indices must stay absolute and positions ordered across segment
    /// boundaries, otherwise cursor placement and hit testing desync. Uses
    /// single-direction text so visual order matches logical order.
    #[test]
    fn layout_line_keeps_indices_and_positions_ordered_across_paragraphs() -> Result<()> {
        let text_system = text_system()?;
        let text = "ab\u{001c}cd\u{2029}ef";
        let layout = layout_text(&text_system, text)?;

        let glyphs: Vec<_> = layout.runs.iter().flat_map(|run| &run.glyphs).collect();
        assert!(!glyphs.is_empty());

        for glyph in &glyphs {
            assert!(glyph.index < text.len(), "{:?}", glyph.index);
            assert!(text.is_char_boundary(glyph.index), "{:?}", glyph.index);
        }
        for pair in glyphs.windows(2) {
            assert!(pair[0].index < pair[1].index);
            assert!(pair[0].position.x <= pair[1].position.x);
        }

        // Every segment contributes width, so the whole line is wider than its
        // leading paragraph alone.
        assert!(layout.width > layout_text(&text_system, "ab")?.width);
        Ok(())
    }

    /// A font run boundary that does not line up with a paragraph boundary must
    /// still be clipped to the right segments.
    #[test]
    fn layout_line_with_font_run_straddling_a_separator() -> Result<()> {
        let text_system = text_system()?;
        let font_id = text_system.font_id(&gpui::font("IBM Plex Sans"))?;
        let text = "ab\u{001c}\u{05d0}\u{05d1}";

        // The run boundary falls inside the trailing RTL paragraph.
        let runs = [
            FontRun {
                len: "ab\u{001c}\u{05d0}".len(),
                font_id,
            },
            FontRun {
                len: "\u{05d1}".len(),
                font_id,
            },
        ];
        let layout = text_system.layout_line(text, gpui::px(14.0), &runs);

        assert_eq!(layout.len, text.len());
        assert!(layout.width > Pixels::ZERO);
        Ok(())
    }

    /// Lines with no separator take the fast path and must be shaped exactly as
    /// they were before paragraph splitting existed.
    #[test]
    fn layout_line_without_separators_takes_fast_path() -> Result<()> {
        let text_system = text_system()?;

        for text in [
            "hello world",
            "\u{05d0}\u{05d1}\u{05d2}",
            "mixed \u{05d0}\u{05d1}",
        ] {
            assert!(!contains_paragraph_separator(text), "{text:?}");
            let layout = layout_text(&text_system, text)?;
            assert_eq!(layout.len, text.len(), "{text:?}");
            assert!(layout.width > Pixels::ZERO, "{text:?}");
        }

        Ok(())
    }

    /// cosmic-text sums word widths to get a line's width but accumulates glyph
    /// advances to position glyphs, so a trailing zero-advance glyph (here a
    /// zero-width space) can land a few ulps past the width. When that glyph is a
    /// wrap boundary, the row before it extends past the line's width, and hit
    /// testing in that sliver used to panic (ZED-BW8, ZED-75K, ZED-81Z).
    #[test]
    fn index_for_position_past_line_width() -> Result<()> {
        let text_system = Arc::new(gpui::TextSystem::new(Arc::new(text_system()?)));
        let window_text_system = gpui::WindowTextSystem::new(text_system);
        let text: SharedString = "Warning: this will delete files\u{200b}".into();
        let runs = [gpui::TextRun {
            len: text.len(),
            font: gpui::font("IBM Plex Sans"),
            ..Default::default()
        }];
        let lines =
            window_text_system.shape_text(text, gpui::px(14.), &runs, Some(gpui::px(4.)), None)?;
        let line = &lines[0];
        let width = line.unwrapped_layout.width;
        let boundary_glyph = |row: usize| {
            let boundary = line.wrap_boundaries()[row];
            &line.runs()[boundary.run_ix].glyphs[boundary.glyph_ix]
        };
        let row = (1..line.wrap_boundaries().len())
            .find(|row| boundary_glyph(*row).position.x > width)
            .expect("trailing zero-width space should be a wrap boundary past the line width");
        let row_start_x = f32::from(boundary_glyph(row - 1).position.x);
        let row_end = boundary_glyph(row);

        let mut x = f32::from(width) - row_start_x;
        while x + row_start_x < f32::from(width) {
            x = x.next_up();
        }
        assert!(gpui::px(x + row_start_x) < row_end.position.x);

        let line_height = gpui::px(20.);
        let position = gpui::point(gpui::px(x), line_height * row as f32 + gpui::px(1.));
        assert_eq!(
            line.index_for_position(position, line_height),
            Err(row_end.index)
        );
        Ok(())
    }

    #[test]
    fn paragraph_separator_detection() {
        for separator in SEPARATORS {
            assert!(is_paragraph_separator(*separator), "{separator:?}");
            assert!(contains_paragraph_separator(&format!("a{separator}b")));
        }

        for text in [
            "",
            "plain ascii",
            "\u{05d0}",
            "tab\there",
            "emoji \u{1f600}",
        ] {
            assert!(!contains_paragraph_separator(text), "{text:?}");
        }
    }

    #[test]
    fn font_runs_are_clipped_to_segment() {
        let runs = [
            FontRun {
                len: 3,
                font_id: fid(1),
            },
            FontRun {
                len: 4,
                font_id: fid(2),
            },
        ];

        assert_eq!(clip_font_runs(&runs, 0..7).as_slice(), &runs);
        assert_eq!(
            clip_font_runs(&runs, 2..5).as_slice(),
            &[
                FontRun {
                    len: 1,
                    font_id: fid(1)
                },
                FontRun {
                    len: 2,
                    font_id: fid(2)
                },
            ]
        );
        assert_eq!(
            clip_font_runs(&runs, 3..7).as_slice(),
            &[FontRun {
                len: 4,
                font_id: fid(2)
            }]
        );
        assert!(clip_font_runs(&runs, 5..5).is_empty());
    }

    #[test]
    fn primary_wins_over_current_fallback_when_primary_covers() {
        let primary = fid(0);
        let fb = chain(&[1, 2]);
        let covers = |id: FontId, _: char| id == fid(0) || id == fid(1);
        assert_eq!(
            pick_covering_slot('a', Some(0), primary, &fb, &covers),
            None
        );
    }

    #[test]
    fn primary_preferred_over_fallback_when_both_cover() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |_: FontId, _: char| true;
        assert_eq!(pick_covering_slot('a', None, primary, &fb, &covers), None);
    }

    #[test]
    fn falls_through_chain_in_order() {
        let primary = fid(0);
        let fb = chain(&[1, 2, 3]);
        // only fallback 2 at index 1 covers.
        let covers = |id: FontId, _: char| id == fid(2);
        assert_eq!(
            pick_covering_slot('字', None, primary, &fb, &covers),
            Some(1)
        );
    }

    #[test]
    fn no_coverage_returns_primary() {
        let primary = fid(0);
        let fb = chain(&[1, 2]);
        let covers = |_: FontId, _: char| false;
        // nothing covers. return `None` so the `cosmic-text` built in script
        // fallback can take over during shaping.
        assert_eq!(
            pick_covering_slot('\u{1F600}', Some(1), primary, &fb, &covers),
            None
        );
    }

    #[test]
    fn empty_chain_always_returns_primary() {
        let primary = fid(0);
        let fb: SmallVec<[(FontId, SharedString); 4]> = SmallVec::new();
        let covers = |_: FontId, _: char| false;
        assert_eq!(pick_covering_slot('a', None, primary, &fb, &covers), None);
    }

    #[test]
    fn slot_font_id_resolution() {
        let primary = fid(7);
        let fb = chain(&[10, 20]);
        assert_eq!(slot_font_id(None, primary, &fb), fid(7));
        assert_eq!(slot_font_id(Some(0), primary, &fb), fid(10));
        assert_eq!(slot_font_id(Some(1), primary, &fb), fid(20));
    }

    #[test]
    fn run_spans_with_no_chain_emit_one_primary_span() {
        let primary = fid(0);
        let fb: SmallVec<[(FontId, SharedString); 4]> = SmallVec::new();
        let covers = |_: FontId, _: char| false;
        let text = "hello";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), None, primary)]);
    }

    #[test]
    fn run_spans_use_byte_offsets_for_multibyte_chars() {
        let primary = fid(0);
        let fb = chain(&[1]);
        // primary covers ascii. fallback covers cjk.
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                !ch.is_ascii()
            }
        };
        let text = "a字b";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        // '字' is 3 bytes so split is at 1 then 4.
        assert_eq!(
            spans.as_slice(),
            &[
                span(0, 1, None, primary),
                span(1, 4, Some(0), fid(1)),
                span(4, 5, None, primary),
            ]
        );
    }

    #[test]
    fn run_spans_respect_run_offset() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                !ch.is_ascii()
            }
        };
        // outer text has a prefix that is not part of this run.
        let text = "xx字y";
        let run_offset = 2;
        let run_len = text.len() - run_offset;
        let spans = compute_run_spans(text, run_offset, run_len, primary, &fb, &covers);
        assert_eq!(
            spans.as_slice(),
            &[span(2, 5, Some(0), fid(1)), span(5, 6, None, primary)]
        );
    }

    #[test]
    fn run_spans_keep_combining_marks_with_base_in_fallback() {
        let primary = fid(0);
        let fb = chain(&[1]);
        // primary covers ascii only. fallback covers the base char.
        // combining mark must stay in the fallback span even when fallback
        // does not advertise coverage of it.
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                ch == '\u{0905}'
            }
        };
        // \u{0905} devanagari short a + \u{0902} candrabindu mark.
        let text = "\u{0905}\u{0902}";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_keep_zwj_inside_emoji_cluster() {
        let primary = fid(0);
        let fb = chain(&[1]);
        // only fallback covers the emoji codepoints. zwj must not split.
        let covers = |id: FontId, ch: char| id == fid(1) && ch != '\u{200D}';
        // family zwj sequence woman zwj girl.
        let text = "\u{1F469}\u{200D}\u{1F467}";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_collapse_adjacent_same_slot() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |id: FontId, ch: char| {
            if id == primary {
                ch.is_ascii()
            } else {
                !ch.is_ascii()
            }
        };
        let text = "字字字";
        let spans = compute_run_spans(text, 0, text.len(), primary, &fb, &covers);
        assert_eq!(spans.as_slice(), &[span(0, text.len(), Some(0), fid(1))]);
    }

    #[test]
    fn run_spans_empty_run_returns_no_spans() {
        let primary = fid(0);
        let fb = chain(&[1]);
        let covers = |_: FontId, _: char| true;
        let spans = compute_run_spans("anything", 3, 0, primary, &fb, &covers);
        assert!(spans.is_empty());
    }
}
