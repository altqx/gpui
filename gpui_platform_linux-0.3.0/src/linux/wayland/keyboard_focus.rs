/// The window the compositor gave the keyboard to, and the popups holding a grab on top of it.
///
/// The xdg-shell protocol says the topmost grabbing popup has the keyboard, but wlroots leaves the
/// focus on the parent, so the popup has to be found here.
#[derive(Debug)]
pub(crate) struct KeyboardFocus<Id> {
    seat: Option<Id>,
    grabs: Vec<PopupGrab<Id>>,
    deactivated: Option<Id>,
}

#[derive(Debug)]
struct PopupGrab<Id> {
    popup: Id,
    parent: Id,
}

impl<Id> Default for KeyboardFocus<Id> {
    fn default() -> Self {
        Self {
            seat: None,
            grabs: Vec::new(),
            deactivated: None,
        }
    }
}

impl<Id: Clone + PartialEq> KeyboardFocus<Id> {
    pub(crate) fn enter(&mut self, window: Id) {
        if !self.grabs.iter().any(|grab| grab.popup == window) {
            self.deactivated = None;
        }
        self.seat = Some(window);
    }

    /// Hyprland and Mutter leave the keyboard with a grabbing popup when they activate another app,
    /// and only tell the toplevel window under the popup. When its submenu closes, Mutter even gives
    /// the popup the keyboard again. Returns whether the target changed.
    pub(crate) fn set_toplevel_activated(&mut self, toplevel: &Id, activated: bool) -> bool {
        let before = self.target();
        if activated {
            self.deactivated.take_if(|window| window == toplevel);
        } else if self.grabs.iter().any(|grab| grab.parent == *toplevel) {
            self.deactivated = Some(toplevel.clone());
        }
        self.target() != before
    }

    pub(crate) fn leave(&mut self, window: &Id) {
        if self.seat.as_ref() == Some(window) {
            self.seat = None;
        }
    }

    pub(crate) fn popup_grabbed(&mut self, popup: Id, parent: Id) {
        self.grabs.push(PopupGrab { popup, parent });
    }

    pub(crate) fn window_closed(&mut self, window: &Id) {
        self.grabs.retain(|grab| grab.popup != *window);
        self.deactivated.take_if(|toplevel| toplevel == window);
        self.leave(window);
    }

    pub(crate) fn has_grabs(&self) -> bool {
        !self.grabs.is_empty()
    }

    pub(crate) fn seat(&self) -> Option<&Id> {
        self.seat.as_ref()
    }

    /// The window that key and input method events belong to.
    pub(crate) fn target(&self) -> Option<Id> {
        if self.deactivated.is_some() {
            return None;
        }
        let mut target = self.seat.as_ref()?;
        while let Some(grab) = self.grabs.iter().rfind(|grab| grab.parent == *target) {
            target = &grab.popup;
        }
        Some(target.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::KeyboardFocus;

    fn focused(window: &'static str) -> KeyboardFocus<&'static str> {
        let mut focus = KeyboardFocus::default();
        focus.enter(window);
        focus
    }

    #[test]
    fn the_topmost_grabbing_popup_gets_the_keys_and_each_close_hands_them_down() {
        let mut focus = focused("host");
        focus.popup_grabbed("menu", "host");
        assert_eq!(focus.target(), Some("menu"));
        focus.popup_grabbed("submenu", "menu");
        assert_eq!(focus.target(), Some("submenu"));

        focus.window_closed(&"submenu");
        assert_eq!(focus.target(), Some("menu"));
        focus.window_closed(&"menu");
        assert_eq!(focus.target(), Some("host"));
        assert!(!focus.has_grabs());
    }

    #[test]
    fn a_popup_never_takes_the_keyboard_from_another_app_or_window() {
        let mut focus = focused("host");
        focus.popup_grabbed("menu", "host");
        focus.leave(&"host");
        assert_eq!(focus.target(), None);
        focus.window_closed(&"menu");
        assert_eq!(focus.target(), None);

        let mut focus = focused("other");
        focus.popup_grabbed("menu", "host");
        assert_eq!(focus.target(), Some("other"));
    }

    #[test]
    fn popups_lose_the_keyboard_when_only_their_toplevel_hears_of_it() {
        let mut focus = focused("host");
        assert!(!focus.set_toplevel_activated(&"host", false));
        assert_eq!(focus.target(), Some("host"));

        focus.popup_grabbed("menu", "host");
        focus.popup_grabbed("submenu", "menu");
        assert!(!focus.set_toplevel_activated(&"other", false));
        assert_eq!(focus.target(), Some("submenu"));
        assert!(focus.set_toplevel_activated(&"host", false));
        assert_eq!(focus.target(), None);
        assert!(focus.set_toplevel_activated(&"host", true));
        assert_eq!(focus.target(), Some("submenu"));

        focus.set_toplevel_activated(&"host", false);
        focus.window_closed(&"submenu");
        focus.enter("menu");
        assert_eq!(focus.target(), None);
        focus.window_closed(&"menu");
        assert_eq!(focus.target(), None);
        focus.leave(&"host");
        focus.enter("host");
        assert_eq!(focus.target(), Some("host"));
    }

    #[test]
    fn a_compositor_that_focuses_the_popup_itself_keeps_the_same_target() {
        let mut focus = focused("host");
        focus.popup_grabbed("menu", "host");
        let before = focus.target();
        focus.leave(&"host");
        focus.enter("menu");
        assert_eq!(focus.target(), before);

        focus.leave(&"host");
        assert_eq!(focus.target(), Some("menu"));
        focus.window_closed(&"menu");
        assert_eq!(focus.target(), None);
        focus.enter("host");
        assert_eq!(focus.target(), Some("host"));
    }
}
