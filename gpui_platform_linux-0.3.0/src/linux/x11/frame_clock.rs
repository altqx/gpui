use std::{
    cell::Cell,
    time::{Duration, Instant},
};

/// Lets a window draw as soon as something changes, but never sooner than one refresh after
/// its last frame.
#[derive(Default)]
pub(crate) struct FrameClock {
    refresh_interval: Cell<Option<Duration>>,
    running_since: Cell<Option<Instant>>,
    last_frame: Cell<Option<Instant>>,
    early_frame_requested: Cell<bool>,
    early_frame_used: Cell<bool>,
}

impl FrameClock {
    /// `None` while the window is hidden, which stops early frames.
    pub fn set_refresh_interval(&self, interval: Option<Duration>) {
        self.refresh_interval.set(interval);
    }

    pub fn run_frame(&self, started: Instant, frame: impl FnOnce()) {
        self.running_since.set(Some(started));
        frame();
        self.running_since.set(None);
    }

    pub fn frame_drawn(&self) {
        let started = self.running_since.get().unwrap_or_else(Instant::now);
        self.last_frame.set(Some(started));
    }

    /// Starts the next refresh, or returns when `tick` has to run instead, because an early frame came before it.
    pub fn begin_tick(&self, tick: Instant) -> Option<Instant> {
        let postponed = self.next_frame_at().filter(|next| tick < *next);
        if postponed.is_none() {
            self.early_frame_used.set(false);
        }
        postponed
    }

    /// Returns whether the caller has to arrange a call to [`Self::take_early_frame`]. There is one
    /// for each tick, drawn or not: a throttled frame asks again for every window that waits.
    pub fn request_early_frame(&self, now: Instant) -> bool {
        self.running_since.get().is_none()
            && self.early_frame_allowed(now)
            && !self.early_frame_used.replace(true)
            && !self.early_frame_requested.replace(true)
    }

    pub fn take_early_frame(&self, now: Instant) -> bool {
        self.early_frame_requested.take() && self.early_frame_allowed(now)
    }

    fn early_frame_allowed(&self, now: Instant) -> bool {
        self.refresh_interval.get().is_some() && self.next_frame_at().is_none_or(|next| now >= next)
    }

    fn next_frame_at(&self) -> Option<Instant> {
        Some(self.last_frame.get()? + self.refresh_interval.get()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERVAL: Duration = Duration::from_millis(16);

    fn draw(clock: &FrameClock, at: Instant) {
        clock.run_frame(at, || clock.frame_drawn());
    }

    #[test]
    fn a_change_after_a_pause_draws_at_once_and_fast_changes_keep_the_refresh_rate() {
        let clock = FrameClock::default();
        clock.set_refresh_interval(Some(INTERVAL));
        let start = Instant::now();
        let mut frames = Vec::new();
        let mut tick = start;

        for microsecond in (0..200_000).step_by(100) {
            let now = start + Duration::from_micros(microsecond);
            if now >= tick {
                match clock.begin_tick(tick) {
                    Some(later) => tick = later,
                    None => {
                        if microsecond >= 5_000 {
                            draw(&clock, tick);
                            frames.push(tick);
                        }
                        tick += INTERVAL;
                    }
                }
            }
            if microsecond >= 5_000 && clock.request_early_frame(now) && clock.take_early_frame(now)
            {
                draw(&clock, now);
                frames.push(now);
            }
        }

        assert_eq!(frames[0], start + Duration::from_millis(5));
        assert!(frames.len() >= 12);
        assert!(frames.windows(2).all(|pair| pair[1] - pair[0] >= INTERVAL));
    }

    #[test]
    fn hidden_windows_and_running_frames_ask_for_no_early_frame() {
        let clock = FrameClock::default();
        let now = Instant::now();
        assert!(!clock.request_early_frame(now));

        clock.set_refresh_interval(Some(INTERVAL));
        clock.run_frame(now, || assert!(!clock.request_early_frame(now)));

        assert!(clock.request_early_frame(now));
        assert!(!clock.request_early_frame(now), "one wake-up is enough");
        clock.set_refresh_interval(None);
        assert!(!clock.take_early_frame(now), "hidden before its turn");
    }

    #[test]
    fn two_windows_that_may_not_draw_yet_wake_each_other_once_for_each_tick() {
        let clocks = [FrameClock::default(), FrameClock::default()];
        let start = Instant::now();
        for tick in 0..3 {
            let now = start + INTERVAL * tick;
            for clock in &clocks {
                clock.set_refresh_interval(Some(INTERVAL));
                assert_eq!(clock.begin_tick(now), None);
            }
            let mut early_frames = 0;
            clocks[0].run_frame(now, || {
                clocks[1].request_early_frame(now);
            });
            while let Some(window) = clocks.iter().position(|clock| clock.take_early_frame(now)) {
                early_frames += 1;
                assert!(early_frames <= 2, "a busy loop");
                clocks[window].run_frame(now, || {
                    clocks[1 - window].request_early_frame(now);
                });
            }
            assert_eq!(early_frames, 2);
        }
    }
}
