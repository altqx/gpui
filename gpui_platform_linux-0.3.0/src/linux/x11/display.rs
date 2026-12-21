use anyhow::Context as _;
use uuid::Uuid;
use x11rb::{
    connection::Connection as _,
    protocol::{
        randr::ConnectionExt as _,
        xproto::{AtomEnum, ConnectionExt as _},
    },
    xcb_ffi::XCBConnection,
};

use gpui::{Bounds, DisplayId, Pixels, PlatformDisplay, Point, point, px, size};

const MONITORS_PER_SCREEN: u64 = 1 << 16;

#[derive(Debug)]
pub(crate) struct X11Display {
    id: u64,
    bounds: Bounds<Pixels>,
    visible_bounds: Bounds<Pixels>,
    uuid: Uuid,
}

impl X11Display {
    pub(crate) fn screen_index(id: DisplayId) -> usize {
        (u64::from(id) / MONITORS_PER_SCREEN) as usize
    }

    pub(crate) fn monitors(
        xcb: &XCBConnection,
        scale_factor: f32,
        x_screen_index: usize,
    ) -> anyhow::Result<Vec<Self>> {
        let screen = xcb
            .setup()
            .roots
            .get(x_screen_index)
            .with_context(|| format!("No screen found with index {x_screen_index}"))?;
        let to_logical = |x: i16, y: i16, width: u16, height: u16| Bounds {
            origin: point(px(x as f32 / scale_factor), px(y as f32 / scale_factor)),
            size: size(
                px(width as f32 / scale_factor),
                px(height as f32 / scale_factor),
            ),
        };
        let screen_bounds = to_logical(0, 0, screen.width_in_pixels, screen.height_in_pixels);
        let work_area = work_area(xcb, screen.root)
            .map(|(x, y, width, height)| to_logical(x, y, width, height))
            .unwrap_or(screen_bounds);
        let first_id = x_screen_index as u64 * MONITORS_PER_SCREEN;

        let mut monitors = randr_monitors(xcb, screen.root).unwrap_or_default();
        monitors.sort_by_key(|monitor| !monitor.primary);
        let displays: Vec<Self> = monitors
            .into_iter()
            .enumerate()
            .map(|(index, monitor)| {
                let bounds = to_logical(monitor.x, monitor.y, monitor.width, monitor.height);
                let name = xcb
                    .get_atom_name(monitor.name)
                    .ok()
                    .and_then(|cookie| cookie.reply().ok())
                    .map(|reply| reply.name)
                    .unwrap_or_default();
                Self {
                    id: first_id + index as u64,
                    bounds,
                    visible_bounds: visible_part(bounds, work_area),
                    uuid: Uuid::new_v5(&Uuid::NAMESPACE_OID, &name),
                }
            })
            .collect();
        if !displays.is_empty() {
            return Ok(displays);
        }
        Ok(vec![Self {
            id: first_id,
            bounds: screen_bounds,
            visible_bounds: visible_part(screen_bounds, work_area),
            uuid: Uuid::from_bytes([0; 16]),
        }])
    }

    pub(crate) fn containing(
        xcb: &XCBConnection,
        scale_factor: f32,
        x_screen_index: usize,
        point: Point<Pixels>,
    ) -> anyhow::Result<Self> {
        let mut monitors = Self::monitors(xcb, scale_factor, x_screen_index)?;
        let index = monitor_containing(&monitors, point);
        Ok(monitors.swap_remove(index))
    }
}

fn monitor_containing(monitors: &[X11Display], point: Point<Pixels>) -> usize {
    monitors
        .iter()
        .position(|monitor| monitor.bounds.contains(&point))
        .unwrap_or(0)
}

fn visible_part(bounds: Bounds<Pixels>, work_area: Bounds<Pixels>) -> Bounds<Pixels> {
    let visible = bounds.intersect(&work_area);
    if visible.size.width > px(0.) && visible.size.height > px(0.) {
        visible
    } else {
        bounds
    }
}

fn randr_monitors(
    xcb: &XCBConnection,
    root: u32,
) -> Option<Vec<x11rb::protocol::randr::MonitorInfo>> {
    let version = xcb.randr_query_version(1, 6).ok()?.reply().ok()?;
    if version.major_version < 1 || (version.major_version == 1 && version.minor_version < 5) {
        return None;
    }
    Some(
        xcb.randr_get_monitors(root, true)
            .ok()?
            .reply()
            .ok()?
            .monitors,
    )
}

// EWMH: _NET_WORKAREA holds x, y, width, height per desktop; the first is the current layout.
fn work_area(xcb: &XCBConnection, root: u32) -> Option<(i16, i16, u16, u16)> {
    let atom = xcb
        .intern_atom(true, b"_NET_WORKAREA")
        .ok()?
        .reply()
        .ok()?
        .atom;
    let reply = xcb
        .get_property(false, root, atom, AtomEnum::CARDINAL, 0, 4)
        .ok()?
        .reply()
        .ok()?;
    let values: Vec<u32> = reply.value32()?.collect();
    let [x, y, width, height] = values.get(..4)? else {
        return None;
    };
    Some((*x as i16, *y as i16, *width as u16, *height as u16))
}

impl PlatformDisplay for X11Display {
    fn refresh_interval(&self) -> Option<std::time::Duration> {
        None
    }

    fn id(&self) -> DisplayId {
        DisplayId::new(self.id)
    }

    fn uuid(&self) -> anyhow::Result<Uuid> {
        Ok(self.uuid)
    }

    fn bounds(&self) -> Bounds<Pixels> {
        self.bounds
    }

    fn visible_bounds(&self) -> Bounds<Pixels> {
        self.visible_bounds
    }
}

#[cfg(test)]
mod tests {
    use super::{X11Display, monitor_containing, visible_part};
    use gpui::{Bounds, point, px, size};
    use uuid::Uuid;

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Bounds<gpui::Pixels> {
        Bounds::new(point(px(x), px(y)), size(px(w), px(h)))
    }

    #[test]
    fn a_point_picks_its_monitor_and_panels_shrink_only_the_monitor_they_cover() {
        let monitor = |id, bounds| X11Display {
            id,
            bounds,
            visible_bounds: bounds,
            uuid: Uuid::nil(),
        };
        let monitors = [
            monitor(0, rect(0., 0., 800., 1000.)),
            monitor(1, rect(800., 0., 800., 1000.)),
        ];
        assert_eq!(monitor_containing(&monitors, point(px(1200.), px(500.))), 1);
        assert_eq!(monitor_containing(&monitors, point(px(100.), px(500.))), 0);
        assert_eq!(monitor_containing(&monitors, point(px(5000.), px(500.))), 0);

        let work_area = rect(0., 30., 1600., 970.);
        assert_eq!(
            visible_part(rect(800., 0., 800., 1000.), work_area),
            rect(800., 30., 800., 970.)
        );
        assert_eq!(
            visible_part(rect(1600., 0., 800., 1000.), work_area),
            rect(1600., 0., 800., 1000.)
        );
    }
}
