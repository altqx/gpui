use super::{LineLayout, LineWrapper, ShapedGlyph, ShapedGlyphs, ShapedRun, WrapBoundary};
use crate::{FontId, Pixels, px};
use smallvec::SmallVec;
use std::ops::Range;
use unicode_bidi::{BidiClass, BidiInfo, Direction, bidi_class, get_base_direction};

/// One wrapped row of a paragraph that contains right-to-left text.
#[derive(Clone, Debug, PartialEq)]
pub struct BidiRow {
    /// The bytes of the paragraph on this row, in logical order.
    pub range: Range<usize>,
    /// The row's single-direction runs, from left to right.
    pub visual_runs: SmallVec<[VisualRun; 2]>,
    clusters: Vec<Cluster>,
}

/// A run of one direction within a [`BidiRow`].
#[derive(Clone, Debug, PartialEq)]
pub struct VisualRun {
    /// The bytes of the run, in logical order.
    pub range: Range<usize>,
    /// Whether the run reads right to left.
    pub is_rtl: bool,
    /// The run's horizontal span, measured from the row's left edge.
    pub x: Range<Pixels>,
}

#[derive(Clone, Debug, PartialEq)]
struct Cluster {
    index: usize,
    x: Range<Pixels>,
    is_rtl: bool,
}

pub(crate) struct BidiWrap {
    pub layout: LineLayout,
    pub wrap_boundaries: SmallVec<[WrapBoundary; 1]>,
    pub rows: SmallVec<[BidiRow; 2]>,
}

pub(crate) fn has_right_to_left(text: &str) -> bool {
    text.chars().any(|character| {
        matches!(
            bidi_class(character),
            BidiClass::R
                | BidiClass::AL
                | BidiClass::AN
                | BidiClass::RLE
                | BidiClass::RLO
                | BidiClass::RLI
        )
    })
}

/// Whether the first strong character of `text` makes its paragraph run right to left.
pub fn is_right_to_left_paragraph(text: &str) -> bool {
    matches!(get_base_direction(text), Direction::Rtl)
}

struct Slot {
    font_id: FontId,
    glyph: ShapedGlyph,
    advance: Pixels,
}

pub(crate) fn wrap(
    text: &str,
    layout: &LineLayout,
    wrap_width: Pixels,
    max_lines: Option<usize>,
) -> BidiWrap {
    let slots = visual_slots(layout);
    let rows = break_rows(text, &slots, wrap_width, max_lines);
    let bidi_info = BidiInfo::new(text, None);

    let mut glyphs: Vec<(FontId, ShapedGlyph)> = Vec::with_capacity(slots.len());
    let mut row_starts = SmallVec::<[usize; 2]>::new();
    let mut bidi_rows = SmallVec::new();
    let mut row_x = px(0.);
    for range in rows {
        row_starts.push(glyphs.len());
        let visible_end = range.start + text[range.clone()].trim_end().len();
        let hangs_trailing_space = range.end < text.len()
            && slots
                .iter()
                .any(|slot| (range.start..visible_end).contains(&slot.glyph.index));
        let mut visual_runs = SmallVec::new();
        let mut clusters = Vec::new();
        let mut x = px(0.);
        for (run_range, is_rtl) in visual_level_runs(&bidi_info, range.clone()) {
            let (hanging_slots, run_slots): (Vec<&Slot>, Vec<&Slot>) = slots
                .iter()
                .filter(|slot| run_range.contains(&slot.glyph.index))
                .partition(|slot| {
                    hangs_trailing_space && is_rtl && slot.glyph.index >= visible_end
                });
            clusters.extend(hanging_slots.iter().map(|slot| Cluster {
                index: slot.glyph.index,
                x: x..x,
                is_rtl,
            }));
            let left = run_slots
                .iter()
                .map(|slot| slot.glyph.position.x)
                .fold(None, |min: Option<Pixels>, x| {
                    Some(min.map_or(x, |min| min.min(x)))
                });
            let run_start = x;
            if let Some(left) = left {
                let right = run_slots
                    .iter()
                    .map(|slot| slot.glyph.position.x + slot.advance)
                    .fold(left, Pixels::max);
                for slot in &run_slots {
                    let local_x = x + (slot.glyph.position.x - left);
                    let mut glyph = slot.glyph.clone();
                    glyph.position.x = row_x + local_x;
                    glyphs.push((slot.font_id, glyph));
                    clusters.push(Cluster {
                        index: slot.glyph.index,
                        x: local_x..local_x + slot.advance,
                        is_rtl,
                    });
                }
                x += right - left;
            }
            visual_runs.push(VisualRun {
                range: run_range,
                is_rtl,
                x: run_start..x,
            });
        }
        bidi_rows.push(
            BidiRow {
                range,
                visual_runs,
                clusters,
            }
            .with_whole_clusters(),
        );
        row_x += x;
    }

    let mut runs: Vec<ShapedRun> = Vec::new();
    let mut wrap_boundaries = SmallVec::new();
    let mut row_starts = row_starts.into_iter().skip(1).peekable();
    let mut run_glyphs = Vec::new();
    let mut run_font = None;
    for (position, (font_id, glyph)) in glyphs.into_iter().enumerate() {
        if let Some(current_font) = run_font
            && current_font != font_id
        {
            runs.push(ShapedRun {
                font_id: current_font,
                glyphs: ShapedGlyphs::from_vec(std::mem::take(&mut run_glyphs)),
            });
        }
        run_font = Some(font_id);
        while row_starts.next_if(|start| *start <= position).is_some() {
            wrap_boundaries.push(WrapBoundary {
                run_ix: runs.len(),
                glyph_ix: run_glyphs.len(),
            });
        }
        run_glyphs.push(glyph);
    }
    if let Some(font_id) = run_font {
        runs.push(ShapedRun {
            font_id,
            glyphs: ShapedGlyphs::from_vec(run_glyphs),
        });
    }
    wrap_boundaries.dedup();

    BidiWrap {
        layout: LineLayout {
            font_size: layout.font_size,
            width: row_x,
            ascent: layout.ascent,
            descent: layout.descent,
            runs,
            len: layout.len,
        },
        wrap_boundaries,
        rows: bidi_rows,
    }
}

pub(crate) fn single_row(text: &str, layout: &LineLayout) -> BidiRow {
    let bidi_info = BidiInfo::new(text, None);
    let slots = visual_slots(layout);
    let mut visual_runs = SmallVec::new();
    let mut clusters = Vec::new();
    for (range, is_rtl) in visual_level_runs(&bidi_info, 0..text.len()) {
        let run_slots: Vec<&Slot> = slots
            .iter()
            .filter(|slot| range.contains(&slot.glyph.index))
            .collect();
        let left = run_slots
            .iter()
            .map(|slot| slot.glyph.position.x)
            .fold(layout.width, Pixels::min);
        let right = run_slots
            .iter()
            .map(|slot| slot.glyph.position.x + slot.advance)
            .fold(left, Pixels::max);
        clusters.extend(run_slots.iter().map(|slot| Cluster {
            index: slot.glyph.index,
            x: slot.glyph.position.x..slot.glyph.position.x + slot.advance,
            is_rtl,
        }));
        visual_runs.push(VisualRun {
            range,
            is_rtl,
            x: left..right,
        });
    }
    BidiRow {
        range: 0..text.len(),
        visual_runs,
        clusters,
    }
    .with_whole_clusters()
}

fn visual_slots(layout: &LineLayout) -> Vec<Slot> {
    let mut slots: Vec<Slot> = layout
        .runs
        .iter()
        .flat_map(|run| {
            run.glyphs.iter().map(|glyph| Slot {
                font_id: run.font_id,
                glyph: glyph.clone(),
                advance: px(0.),
            })
        })
        .collect();
    slots.sort_by(|a, b| f32::from(a.glyph.position.x).total_cmp(&f32::from(b.glyph.position.x)));
    let next_xs: Vec<Pixels> = slots
        .iter()
        .skip(1)
        .map(|slot| slot.glyph.position.x)
        .chain([layout.width])
        .collect();
    for (slot, next_x) in slots.iter_mut().zip(next_xs) {
        slot.advance = (next_x - slot.glyph.position.x).max(px(0.));
    }
    slots
}

fn break_rows(
    text: &str,
    slots: &[Slot],
    wrap_width: Pixels,
    max_lines: Option<usize>,
) -> SmallVec<[Range<usize>; 2]> {
    let mut advances = vec![px(0.); text.len() + 1];
    let mut cluster_starts: Vec<usize> = slots.iter().map(|slot| slot.glyph.index).collect();
    for slot in slots {
        advances[slot.glyph.index] += slot.advance;
    }
    cluster_starts.sort_unstable();
    cluster_starts.dedup();
    let width_of = |range: Range<usize>| -> Pixels {
        advances[range]
            .iter()
            .fold(px(0.), |sum, advance| sum + *advance)
    };

    let mut segment_ends: Vec<usize> = LineWrapper::break_indices(text)
        .filter(|index| *index > 0 && cluster_starts.binary_search(index).is_ok())
        .collect();
    segment_ends.push(text.len());
    segment_ends.dedup();

    let max_rows = max_lines.unwrap_or(usize::MAX).max(1);
    let mut rows = SmallVec::new();
    let mut row_start = 0;
    let mut row_width = px(0.);
    let mut segment_start = 0;
    for segment_end in segment_ends {
        let visible_end = text[segment_start..segment_end].trim_end().len() + segment_start;
        let visible = width_of(segment_start..visible_end);
        if segment_start > row_start
            && row_width + visible > wrap_width
            && rows.len() + 1 < max_rows
        {
            rows.push(row_start..segment_start);
            row_start = segment_start;
            row_width = px(0.);
        }
        if segment_start == row_start && visible > wrap_width {
            let clusters = cluster_starts
                .iter()
                .copied()
                .filter(|start| (segment_start..segment_end).contains(start))
                .chain([segment_end])
                .collect::<Vec<_>>();
            for pair in clusters.windows(2) {
                let advance = width_of(pair[0]..pair[1]);
                if pair[0] > row_start
                    && row_width + advance > wrap_width
                    && rows.len() + 1 < max_rows
                {
                    rows.push(row_start..pair[0]);
                    row_start = pair[0];
                    row_width = px(0.);
                }
                row_width += advance;
            }
        } else {
            row_width += width_of(segment_start..segment_end);
        }
        segment_start = segment_end;
    }
    rows.push(row_start..text.len());
    rows
}

fn visual_level_runs(bidi_info: &BidiInfo, row: Range<usize>) -> Vec<(Range<usize>, bool)> {
    let mut runs = Vec::new();
    for paragraph in &bidi_info.paragraphs {
        let line = row.start.max(paragraph.range.start)..row.end.min(paragraph.range.end);
        if line.is_empty() {
            continue;
        }
        let (levels, level_runs) = bidi_info.visual_runs(paragraph, line);
        runs.extend(
            level_runs
                .into_iter()
                .map(|run| (run.clone(), levels[run.start].is_rtl())),
        );
    }
    runs
}

impl BidiRow {
    /// The x offset of the caret before the character at `index`, from the row's left edge.
    pub fn x_for_index(&self, index: usize) -> Pixels {
        if let Some(cluster) = self.cluster_at(index) {
            return if cluster.is_rtl {
                cluster.x.end
            } else {
                cluster.x.start
            };
        }
        match index
            .checked_sub(1)
            .and_then(|previous| self.cluster_at(previous))
        {
            Some(cluster) if cluster.is_rtl => cluster.x.start,
            Some(cluster) => cluster.x.end,
            None => px(0.),
        }
    }

    /// The character index under `x`, measured from the row's left edge. With `closest`, the
    /// index of the nearer caret position.
    pub fn index_for_x(&self, x: Pixels, closest: bool) -> Result<usize, usize> {
        let (Some(first), Some(last)) = (self.visual_runs.first(), self.visual_runs.last()) else {
            return Err(self.range.start);
        };
        if x < first.x.start {
            return Err(if first.is_rtl {
                first.range.end
            } else {
                first.range.start
            });
        }
        if x >= last.x.end {
            return Err(if last.is_rtl {
                last.range.start
            } else {
                last.range.end
            });
        }
        let Some(cluster) = self
            .clusters
            .iter()
            .find(|cluster| cluster.x.contains(&x))
            .or_else(|| self.clusters.last())
        else {
            return Err(self.range.start);
        };
        if !closest {
            return Ok(cluster.index);
        }
        let in_trailing_half = (x - cluster.x.start) * 2. >= cluster.x.end - cluster.x.start;
        Ok(if in_trailing_half != cluster.is_rtl {
            self.next_cluster_start(cluster.index)
        } else {
            cluster.index
        })
    }

    /// Joins the glyphs drawn for one character, such as a letter and its dots.
    fn with_whole_clusters(mut self) -> Self {
        self.clusters.dedup_by(|next, cluster| {
            let is_same = next.index == cluster.index;
            if is_same {
                cluster.x.end = next.x.end;
            }
            is_same
        });
        self
    }

    pub(crate) fn x_spans_for_range(&self, range: Range<usize>) -> SmallVec<[Range<Pixels>; 1]> {
        let mut starts: Vec<usize> = self.clusters.iter().map(|cluster| cluster.index).collect();
        starts.sort_unstable();
        let end_of = |start: usize| {
            let next = starts.partition_point(|other| *other <= start);
            starts.get(next).copied().unwrap_or(self.range.end)
        };
        let mut spans: SmallVec<[Range<Pixels>; 1]> = SmallVec::new();
        let mut joins_last = false;
        let drawn = self.clusters.iter().filter(|c| c.x.start < c.x.end);
        for cluster in drawn {
            let selected = cluster.index < range.end && end_of(cluster.index) > range.start;
            match spans.last_mut() {
                Some(last) if selected && joins_last => last.end = cluster.x.end,
                _ if selected => spans.push(cluster.x.clone()),
                _ => {}
            }
            joins_last = selected;
        }
        spans
    }

    fn cluster_at(&self, index: usize) -> Option<&Cluster> {
        self.clusters
            .iter()
            .filter(|cluster| cluster.index <= index)
            .max_by_key(|cluster| cluster.index)
            .filter(|cluster| self.next_cluster_start(cluster.index) > index)
    }

    fn next_cluster_start(&self, index: usize) -> usize {
        self.clusters
            .iter()
            .map(|cluster| cluster.index)
            .filter(|start| *start > index)
            .min()
            .unwrap_or(self.range.end)
    }
}
