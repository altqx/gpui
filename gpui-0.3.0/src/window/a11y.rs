//! Accessibility support, provided by [AccessKit][accesskit].
//!
//! For a guide to making your app accessible, see the
//! [Accessibility chapter](https://gpui.rs/docs/app/accessibility/) of the GPUI
//! documentation.
//!
//! ## Architecture
//!
//! ```text
//!                              ┌────────────────────────────────┐   ┌─────────────────────┐
//!                           ┌─▶│ AccessKit Adapter (MacOS)      │◀─▶│ MacOS System APIs   │
//!                           │  └────────────────────────────────┘   └─────────────────────┘
//!                           │
//! ┌──────┐   ┌───────────┐  │  ┌────────────────────────────────┐   ┌─────────────────────┐
//! │ GPUI │◀─▶│ AccessKit │◀─┼─▶│ AccessKit Adapter (Windows)    │◀─▶│ Windows System APIs │
//! └──────┘   └───────────┘  │  └────────────────────────────────┘   └─────────────────────┘
//!                           │
//!                           │  ┌────────────────────────────────┐   ┌─────────────────────┐
//!                           └─▶│ AccessKit Adapter (Linux)      │◀─▶│ dbus                │
//!                              └────────────────────────────────┘   └─────────────────────┘
//! ```
//!
//! In order for GPUI apps to be usable for people using assistive technology,
//! we must do a few things:
//! - Inform the system when the UI changes meaningfully. This includes:
//!   - Reporting new/removed/changed UI elements
//!   - *Not* reporting irrelevant UI changes, e.g. an invisible `div()` being
//!     added.
//!   - Reporting the appearance and capabilities of each UI element. For example:
//!     - What does this piece of text say?
//!     - How far along is this progress bar?
//!     - Can this node be focused?
//!     - Can this node have a value directly assigned? (e.g. a slider)
//! - Allowing the system to interact with the UI by dispatching actions to
//!   nodes. Note that AccessKit has its own [`Action`] type, which is not the
//!   [`crate::Action`] trait.
//! - Activate and deactivate accessibility features when requested by the
//!   system.
//!
//! Activating and deactivating at the right time is trivial, so I won't go into
//! detail here. The other two are almost orthogonal in implementation.
//!
//! The state for both lives in the [`A11y`] struct in this module.
//!
//! ### Reporting UI changes
//!
//! Every frame, we build a [`TreeUpdate`] and send it to the platform-specific
//! adapter. A [`TreeUpdate`] is a representation of a subset of the UI tree.
//! When the adapter receives the update, it diffs it against the previous
//! update, and calls platform-specific APIs to inform screen readers about the
//! changes. Nodes may have been created, destroyed, or updated.
//!
//! Each node has an ID, and this ID *should* be stable across frames. If a
//! node's ID changes, then, from AccessKit's point of view, it is a different
//! node.
//!
//! We derive the node ID from the [`GlobalElementId`] in
//! [`GlobalElementId::accesskit_node_id`]. Nodes without [`GlobalElementId`]s
//! cannot produce an AccessKit [`NodeId`], and so are not included in the
//! accessibility tree. We try to warn when using accessibility APIs on
//! [`div()`] without setting an ID.
//!
//! This all happens in [`Drawable::prepaint`]. The [`A11y`] struct maintains a
//! stack of nodes during prepainting, which we can use to calculate the
//! [`NodeId`]s, and record parent-child relationships. Once all [`Element`]s in
//! a frame have been prepainted, we send the resulting [`TreeUpdate`] object to
//! the adapter and the screen reader can announce the changes.
//!
//! #### Synthetic children
//!
//! Additionally, some nodes can register "synthetic children" using
//! [`Element::a11y_synthetic_children`]. Normally, one accesskit node is pushed
//! for every [`Element`] with a role and id. However, sometimes a single
//! element may want to produce many accesskit nodes. These extra nodes are
//! referred to as "synthetic children" of the element providing a non-default
//! [`Element::a11y_synthetic_children`] implementation.
//!
//! The user is provided a builder-style API using [`A11ySubtreeBuilder`], which
//! allows them to create push nodes that are children of the current node, as
//! well as modify the current node itself.
//!
//! GPUI calls this callback *after* prepainting (and just before popping the
//! corresponding element), since this step may need prepaint information to be
//! available. In the future, we may want to add prepaint information more
//! generally to [`Element::write_a11y_info`], but for now that's not necessary.
//!
//! ### Responding to actions
//!
//! On adapter creation, we provide a callback to the adapter, which can be used
//! to dispatch actions. This callback forwards to [`A11y::action_listeners`], a
//! mapping from [`NodeId`]s to action handlers (basically just `Box<dyn
//! Fn()>`).
//!
//! This is populated in:
//! - [`Window::on_a11y_action`], which is called by:
//! - [`Interactivity::paint`], which is called by:
//! - [`StatefulInteractiveElement::on_a11y_action`], which is a public-facing API
//!
//! These are cleared at the start of a frame, and re-populated during painting.
//!
//! [`NodeId`]: accesskit::NodeId

use crate::*;

pub(crate) mod debug;

use crate::{App, Bounds, FocusId, Pixels, SharedString, Window};
use accesskit::{Action, NodeId, TreeUpdate};
use gpui_util::collections::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use std::hash::{Hash, Hasher};
use std::mem;
use std::ops::Range;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// The fixed AccessKit node ID used for the root of every window's a11y tree.
pub(crate) const ROOT_NODE_ID: NodeId = NodeId(0);

/// A listener for an accessibility action on a specific node.
pub(crate) type A11yActionListener =
    Box<dyn FnMut(Option<&accesskit::ActionData>, &mut Window, &mut App) + 'static>;

/// Per-window accessibility state.
///
/// Manages the AccessKit tree that is built each frame and the mappings
/// needed to dispatch incoming action requests back to the right elements.
pub(crate) struct A11y {
    /// Whether accessibility has been [forcibly disabled] for this window.
    ///
    /// [forcibly disabled]: crate::Application::new_inaccessible
    force_disabled: bool,
    /// Whether a11y features have been requested by the system.
    ///
    /// Updated by AccessKit using callbacks provided to the adapter. Can change
    /// halfway through a frame.
    active_flag: Arc<AtomicBool>,
    /// Whether a11y features are active for *this specific frame*.
    ///
    /// At the start of each frame, we load [`Self::active_flag`] (using
    /// [`Self::sync_active_flag`]) and use this to determine whether we
    /// should construct a [`TreeUpdate`] for this frame. It's important that
    /// this value is stable within a frame, because the builder API exposed by
    /// this type maintains a stack of nodes and each must be pushed and popped
    /// exactly once.
    ///
    /// At the end of the frame, we re-call [`Self::sync_active_flag`] to
    /// determine whether we should actually send the finished [`TreeUpdate`].
    active_this_frame: bool,
    pub(crate) nodes: A11yNodeBuilder,
    pub(crate) focus_ids: FxHashMap<NodeId, FocusId>,
    pub(crate) node_bounds: FxHashMap<NodeId, Bounds<Pixels>>,
    /// What this frame emitted, in emission order, so a cached view reused by
    /// the next frame can replay its slice of it.
    current: A11yFrameRecord,
    /// The record of the last frame, which cached-view ranges index into.
    previous: A11yFrameRecord,
    /// Whether [`Self::current`] covers a whole a11y-active frame, so the next
    /// frame may replay ranges from it.
    record_complete: bool,
    /// The window's title, used to label the root node so assistive
    /// technology can tell windows apart.
    window_title: Option<SharedString>,
    is_dialog: bool,
    /// The focus id we most recently reported as having no accessibility node,
    /// used to log at most once per focus change rather than every frame.
    last_focus_without_node: Option<FocusId>,
    /// Retains the last tree update (and, in debug builds, per-node provenance)
    /// so it can be dumped via [`crate::Window::debug_a11y_tree_json`].
    debug: debug::A11yDebug,
    /// Maps a view's [`EntityId`] to its `Render` type name
    #[cfg(debug_assertions)]
    pub(crate) view_type_names: FxHashMap<EntityId, &'static str>,
}

pub(crate) fn root_node(window_title: Option<&SharedString>, is_dialog: bool) -> accesskit::Node {
    let mut node = accesskit::Node::new(if is_dialog {
        accesskit::Role::Dialog
    } else {
        accesskit::Role::Window
    });
    if is_dialog {
        node.set_modal();
    }
    if let Some(title) = window_title {
        node.set_label(title.to_string());
    }
    node
}

impl A11y {
    pub(crate) fn new(
        active_flag: Arc<AtomicBool>,
        force_disabled: bool,
        window_title: Option<SharedString>,
        is_dialog: bool,
    ) -> Self {
        Self {
            force_disabled,
            active_flag,
            active_this_frame: false,
            nodes: A11yNodeBuilder::new(),
            focus_ids: FxHashMap::default(),
            node_bounds: FxHashMap::default(),
            current: A11yFrameRecord::default(),
            previous: A11yFrameRecord::default(),
            record_complete: false,
            window_title,
            is_dialog,
            last_focus_without_node: None,
            debug: debug::A11yDebug::default(),
            #[cfg(debug_assertions)]
            view_type_names: FxHashMap::default(),
        }
    }

    /// Logs (once per focus change) that the focused element is not exposed to
    /// assistive technology because it has no accessibility node. When this
    /// happens, screen readers fall back to announcing the whole window instead
    /// of the focused element. The fix is to give the element both an
    /// `.id(...)` and a `.role(...)`.
    pub(crate) fn note_focus_without_node(&mut self, focus_id: FocusId, reason: &str) {
        if self.last_focus_without_node != Some(focus_id) {
            self.last_focus_without_node = Some(focus_id);
            log::info!(
                "a11y: focused element ({focus_id:?}) has no accessibility node \
                 ({reason}); assistive technology will announce the whole window \
                 instead. Give it both an `.id(...)` and a `.role(...)` to expose it."
            );
        }
    }

    pub(crate) fn set_window_title(&mut self, title: impl Into<SharedString>) {
        self.window_title = Some(title.into());
    }

    /// Ensures that [`Self::is_active`] returns up to date information.
    ///
    /// See the docs for [`Self::active_flag`] and [`Self::active_this_frame`]
    /// for more commentary.
    pub(crate) fn sync_active_flag(&mut self) {
        self.active_this_frame = self.is_enabled() && self.active_flag.load(Ordering::SeqCst);
    }

    pub(crate) fn is_enabled(&self) -> bool {
        !self.force_disabled
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active_this_frame
    }

    pub(crate) fn set_focusable(&mut self, node_id: NodeId, focus_id: FocusId) {
        self.focus_ids.insert(node_id, focus_id);
        self.current.focusables.push((node_id, focus_id));
    }

    pub(crate) fn set_node_bounds(&mut self, node_id: NodeId, bounds: Bounds<Pixels>) {
        self.node_bounds.insert(node_id, bounds);
        self.current.bounds.push((node_id, bounds));
    }

    pub(crate) fn add_action_listener(
        &mut self,
        node_id: NodeId,
        action: Action,
        listener: A11yActionListener,
    ) {
        self.current
            .action_listeners
            .push((node_id, action, Some(listener)));
    }

    /// Report `node_id` as the currently-focused node, if it is present in the
    /// tree.
    ///
    /// Must only be called once per frame.
    pub(crate) fn set_focus(&mut self, node_id: NodeId) {
        // A focused node must have been registered as focusable this frame.
        if !self.focus_ids.contains_key(&node_id) {
            if cfg!(debug_assertions) {
                panic!("set_focus called for a node that was not registered with set_focusable");
            } else {
                log::warn!(
                    "a11y: set_focus called for a node that was not registered with \
                     set_focusable ({node_id:?})"
                );
            }
        }
        if self.nodes.has_node(node_id) {
            // The focused element is properly exposed; reset the dedup so a
            // later focus on a node-less element logs again.
            self.last_focus_without_node = None;
            self.nodes.set_focus(node_id);
        } else {
            // The element registered a focus handle and an id, but never got a
            // node because it has no role.
            if let Some(focus_id) = self.focus_ids.get(&node_id).copied() {
                self.note_focus_without_node(focus_id, "it has an id but no role");
            }
        }
    }

    pub(crate) fn set_overlay_focus(&mut self, node_id: NodeId) {
        self.current
            .active_descendant_claims
            .push(ActiveDescendantClaim::Overlay(node_id));
        if self.nodes.has_node(node_id) {
            self.nodes.overlay_focus = Some(node_id);
        }
    }

    pub(crate) fn set_active_descendant(&mut self, node_id: NodeId) {
        self.current
            .active_descendant_claims
            .push(ActiveDescendantClaim::InFocused(node_id));
        // The active descendant must be a descendant of the focused container,
        // not the focused node itself.
        if self.nodes.node_is_focused(node_id) {
            if cfg!(debug_assertions) {
                panic!("set_active_descendant called on the focused node");
            } else {
                log::warn!("a11y: set_active_descendant called on the focused node ({node_id:?})");
            }
            return;
        }
        if self.nodes.has_node(node_id) && self.nodes.focus_is_ancestor_of_current() {
            self.nodes.set_active_descendant(node_id);
        }
    }

    /// Clear per-frame state and push the root node to start a new frame.
    ///
    /// Returns whether the previous frame's record is complete. When it is
    /// not, cached views must re-render instead of replaying it.
    pub(crate) fn begin_frame(&mut self) -> bool {
        self.focus_ids.clear();
        self.node_bounds.clear();
        self.previous = mem::take(&mut self.current);
        self.nodes
            .begin_frame(root_node(self.window_title.as_ref(), self.is_dialog));
        mem::replace(&mut self.record_complete, false)
    }

    /// Drops the record when a frame is drawn without a11y.
    pub(crate) fn invalidate_record(&mut self) {
        self.current = A11yFrameRecord::default();
        self.previous = A11yFrameRecord::default();
        self.record_complete = false;
    }

    /// Finalize the tree and produce a [`TreeUpdate`] for the platform adapter.
    pub(crate) fn end_frame(&mut self, frame: debug::FrameDebugInfo) -> TreeUpdate {
        let update = self.nodes.finalize();
        self.debug.capture(
            &update,
            self.nodes.focus,
            self.nodes.overlay_focus.or(self.nodes.active_descendant),
            self.window_title.as_ref(),
            frame,
        );
        #[cfg(debug_assertions)]
        {
            self.debug.capture_node_info(&self.nodes.node_info);
            self.current.node_info = self.nodes.node_info.clone();
        }
        self.current.nodes = update.nodes.clone();
        self.previous = A11yFrameRecord::default();
        self.record_complete = true;
        update
    }

    pub(crate) fn prepaint_index(&self) -> A11yPrepaintIndex {
        A11yPrepaintIndex {
            nodes: self.nodes.all_nodes.len(),
            focusables: self.current.focusables.len(),
            bounds: self.current.bounds.len(),
            active_descendant_claims: self.current.active_descendant_claims.len(),
            focus: self.nodes.focus,
            active_descendant: self.nodes.active_descendant,
            overlay_focus: self.nodes.overlay_focus,
        }
    }

    pub(crate) fn truncate_prepaint(&mut self, index: A11yPrepaintIndex) {
        self.nodes.truncate(index);
        for (id, _) in self.current.focusables.drain(index.focusables..) {
            self.focus_ids.remove(&id);
        }
        for (id, _) in self.current.bounds.drain(index.bounds..) {
            self.node_bounds.remove(&id);
        }
        self.current
            .active_descendant_claims
            .truncate(index.active_descendant_claims);
    }

    pub(crate) fn paint_index(&self) -> usize {
        self.current.action_listeners.len()
    }

    /// Re-emits what a cached view emitted in the previous frame's
    /// `range`, attached to the node currently on top of the stack.
    ///
    /// Focus and the active descendant are evaluated against `focus`, the
    /// window's focus now, since it may have moved without the view
    /// re-rendering.
    pub(crate) fn reuse_prepaint(
        &mut self,
        range: Range<A11yPrepaintIndex>,
        focus: Option<FocusId>,
    ) {
        let previous = mem::take(&mut self.previous);
        self.replay_prepaint(&previous, range, focus);
        self.previous = previous;
    }

    fn replay_prepaint(
        &mut self,
        previous: &A11yFrameRecord,
        range: Range<A11yPrepaintIndex>,
        focus: Option<FocusId>,
    ) {
        let Some(nodes) = previous.nodes.get(range.start.nodes..range.end.nodes) else {
            return;
        };
        let mut parents = FxHashMap::default();
        for (id, node) in nodes {
            for child in node.children() {
                parents.insert(*child, *id);
            }
        }
        for (id, node) in nodes {
            if self.nodes.replay_node(*id, node, !parents.contains_key(id)) {
                #[cfg(debug_assertions)]
                if let Some(info) = previous.node_info.get(id) {
                    self.nodes.record_node_info(*id, info.clone());
                }
            }
        }

        for (id, bounds) in slice(&previous.bounds, range.start.bounds..range.end.bounds) {
            self.set_node_bounds(*id, *bounds);
        }
        for (id, focus_id) in slice(
            &previous.focusables,
            range.start.focusables..range.end.focusables,
        ) {
            self.set_focusable(*id, *focus_id);
            if focus == Some(*focus_id) && self.nodes.has_node(*id) {
                self.set_focus(*id);
            }
        }
        for claim in slice(
            &previous.active_descendant_claims,
            range.start.active_descendant_claims..range.end.active_descendant_claims,
        ) {
            let claim = match claim {
                ActiveDescendantClaim::Overlay(id) => {
                    self.set_overlay_focus(*id);
                    continue;
                }
                ActiveDescendantClaim::InFocused(id) => {
                    self.current
                        .active_descendant_claims
                        .push(ActiveDescendantClaim::InFocused(*id));
                    id
                }
            };
            let Some(focused) = self.nodes.focus else {
                continue;
            };
            if focused == *claim || !self.nodes.has_node(*claim) {
                continue;
            }
            let mut ancestor = parents.get(claim).copied();
            let focus_is_ancestor = loop {
                match ancestor {
                    Some(id) if id == focused => break true,
                    Some(id) => ancestor = parents.get(&id).copied(),
                    None => break self.nodes.ids_stack.contains(&focused),
                }
            };
            if focus_is_ancestor {
                self.nodes.set_active_descendant(*claim);
            }
        }
    }

    /// Moves the previous frame's action listeners in `range` into this frame.
    pub(crate) fn reuse_paint(&mut self, range: Range<usize>) {
        let Some(listeners) = self.previous.action_listeners.get_mut(range) else {
            return;
        };
        for (id, action, listener) in listeners {
            if let Some(listener) = listener.take() {
                self.current
                    .action_listeners
                    .push((*id, *action, Some(listener)));
            }
        }
    }

    /// Takes this frame's listeners for `request` out so they can borrow the
    /// window; hand them back with [`Self::restore_action_listeners`].
    pub(crate) fn take_action_listeners(
        &mut self,
        request: &accesskit::ActionRequest,
    ) -> Vec<(usize, A11yActionListener)> {
        self.current
            .action_listeners
            .iter_mut()
            .enumerate()
            .filter(|(_, (id, action, _))| *id == request.target_node && *action == request.action)
            .filter_map(|(ix, (_, _, listener))| Some((ix, listener.take()?)))
            .collect()
    }

    pub(crate) fn restore_action_listeners(&mut self, listeners: Vec<(usize, A11yActionListener)>) {
        for (ix, listener) in listeners {
            if let Some((_, _, slot @ None)) = self.current.action_listeners.get_mut(ix) {
                *slot = Some(listener);
            }
        }
    }

    pub(crate) fn debug_tree_json(&self) -> Option<String> {
        self.debug.to_json()
    }
}

fn slice<T>(items: &[T], range: Range<usize>) -> &[T] {
    items.get(range).unwrap_or_default()
}

/// Lengths of the per-frame a11y record, and the reported focus, at a point in prepaint.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct A11yPrepaintIndex {
    nodes: usize,
    focusables: usize,
    bounds: usize,
    active_descendant_claims: usize,
    focus: Option<NodeId>,
    active_descendant: Option<NodeId>,
    overlay_focus: Option<NodeId>,
}

/// A node that asked to be reported as focused instead of the focused element.
#[derive(Clone, Copy, Debug)]
enum ActiveDescendantClaim {
    InFocused(NodeId),
    Overlay(NodeId),
}

#[derive(Default)]
struct A11yFrameRecord {
    nodes: Vec<(NodeId, accesskit::Node)>,
    focusables: Vec<(NodeId, FocusId)>,
    bounds: Vec<(NodeId, Bounds<Pixels>)>,
    active_descendant_claims: Vec<ActiveDescendantClaim>,
    action_listeners: Vec<(NodeId, Action, Option<A11yActionListener>)>,
    #[cfg(debug_assertions)]
    node_info: FxHashMap<NodeId, debug::NodeDebugInfo>,
}

/// Builder API for synthetic children. See the docs for
/// [`Element::a11y_synthetic_children`].
pub struct A11ySubtreeBuilder<'a> {
    parent_id: NodeId,
    nodes: &'a mut A11yNodeBuilder,
    /// Provenance of the real element whose `a11y_synthetic_children` is
    /// running.
    #[cfg(debug_assertions)]
    creator: debug::NodeCreator,
}

impl<'a> A11ySubtreeBuilder<'a> {
    pub(crate) fn new(parent_id: NodeId, nodes: &'a mut A11yNodeBuilder) -> Self {
        Self {
            parent_id,
            nodes,
            #[cfg(debug_assertions)]
            creator: debug::NodeCreator::default(),
        }
    }

    #[cfg(debug_assertions)]
    pub(crate) fn with_creator(mut self, creator: debug::NodeCreator) -> Self {
        self.creator = creator;
        self
    }

    /// Derive a [`NodeId`] for a synthetic child.
    ///
    /// The generated ID is based on the hash of `key`, as well as the parent's
    /// ID. This means that `key`s must be unique within the same
    /// [`Element::a11y_synthetic_children`] call, but may be duplicated across
    /// different calls.
    pub fn synthetic_node_id(&self, key: impl Hash) -> NodeId {
        let mut hasher = std::hash::DefaultHasher::default();
        self.parent_id.0.hash(&mut hasher);
        key.hash(&mut hasher);
        NodeId(hasher.finish())
    }

    /// Append a synthetic leaf node as a child of this element's node.
    ///
    /// Returns `false` if a node with this id is already present in the tree,
    /// in which case the node is discarded.
    pub fn push_child(&mut self, id: NodeId, node: accesskit::Node) -> bool {
        let pushed = self.nodes.push_leaf(id, node);
        #[cfg(debug_assertions)]
        if pushed {
            self.nodes.record_node_info(
                id,
                debug::NodeDebugInfo {
                    synthetic: true,
                    view: self.creator.view,
                    element_id: self.creator.element_id.clone(),
                    source_location: self.creator.source_location,
                },
            );
        }
        pushed
    }

    /// A mutable reference to the parent node.
    pub fn parent_node(&mut self) -> &mut accesskit::Node {
        self.nodes
            .current_node_mut()
            .expect("A11ySubtreeBuilder exists only while its element's node is on the stack")
    }
}

pub(crate) struct A11yNodeBuilder {
    ids_stack: SmallVec<[NodeId; 16]>,
    nodes_stack: SmallVec<[accesskit::Node; 16]>,
    /// This is the exact type required by accesskit, so we can't just make it a
    /// `FxHashMap<NodeId, Node>` to remove the need for `seen_ids`
    all_nodes: Vec<(NodeId, accesskit::Node)>,
    seen_ids: FxHashSet<NodeId>,
    /// The node that GPUI considers focused. Note that this may be different to
    /// what is reported to accesskit - see [`Self::active_descendant`]
    focus: Option<NodeId>,
    /// If a node calls `.aria_active_descendant()`, AND an ancestor is focused,
    /// override it as the focused node. This supports the "active descendant"
    /// pattern, which allows a focused container to act as if a descendant is
    /// focused.
    active_descendant: Option<NodeId>,
    overlay_focus: Option<NodeId>,
    #[cfg(debug_assertions)]
    node_info: FxHashMap<NodeId, debug::NodeDebugInfo>,
}

impl A11yNodeBuilder {
    fn new() -> Self {
        Self {
            ids_stack: SmallVec::new(),
            nodes_stack: SmallVec::new(),
            all_nodes: Vec::new(),
            seen_ids: FxHashSet::default(),
            focus: None,
            active_descendant: None,
            overlay_focus: None,
            #[cfg(debug_assertions)]
            node_info: FxHashMap::default(),
        }
    }

    /// Records provenance for a node already pushed this frame. Debug builds only.
    #[cfg(debug_assertions)]
    pub(crate) fn record_node_info(&mut self, id: NodeId, info: debug::NodeDebugInfo) {
        self.node_info.insert(id, info);
    }

    #[must_use]
    fn can_push(&mut self, id: NodeId) -> bool {
        debug_assert!(!self.ids_stack.is_empty(), "node pushed before push_root");

        if !self.seen_ids.insert(id) {
            debug_assert!(
                false,
                "Duplicate a11y node id: {id:?}. In a release build, this node would be silently discarded from the a11y tree."
            );
            return false;
        }

        true
    }

    /// Push a new node onto the stack. It becomes a child of the current
    /// top-of-stack node.
    ///
    /// Returns `true` if the node was successfully pushed.
    pub(crate) fn push(&mut self, id: NodeId, node: accesskit::Node) -> bool {
        if !self.can_push(id) {
            return false;
        }

        if let Some(parent) = self.nodes_stack.last_mut() {
            parent.push_child(id);
        }
        self.ids_stack.push(id);
        self.nodes_stack.push(node);
        true
    }

    /// Add a leaf node as a child of the current top-of-stack node, without
    /// pushing it onto the stack. Semantically equivalent to a [`Self::push`]
    /// followed by a [`Self::pop`].
    ///
    /// Returns `true` if the node was successfully pushed.
    pub(crate) fn push_leaf(&mut self, id: NodeId, node: accesskit::Node) -> bool {
        if !self.can_push(id) {
            return false;
        }

        if let Some(parent) = self.nodes_stack.last_mut() {
            parent.push_child(id);
        }
        self.all_nodes.push((id, node));
        true
    }

    /// Re-adds a finished node from an earlier frame. A `top_level` node is
    /// attached to the node on top of the stack; others are already listed in
    /// a replayed parent's children.
    fn replay_node(&mut self, id: NodeId, node: &accesskit::Node, top_level: bool) -> bool {
        if !self.can_push(id) {
            return false;
        }
        if top_level && let Some(parent) = self.nodes_stack.last_mut() {
            parent.push_child(id);
        }
        self.all_nodes.push((id, node.clone()));
        true
    }

    pub(crate) fn current_node_mut(&mut self) -> Option<&mut accesskit::Node> {
        self.nodes_stack.last_mut()
    }

    /// Pop the current node off the stack and finalize it into the all_nodes
    /// list.
    pub(crate) fn pop(&mut self) {
        debug_assert!(self.ids_stack.len() > 1, "pop would remove the root node");

        if let (Some(id), Some(node)) = (self.ids_stack.pop(), self.nodes_stack.pop()) {
            self.all_nodes.push((id, node));
        }
    }

    fn truncate(&mut self, index: A11yPrepaintIndex) {
        self.focus = index.focus;
        self.active_descendant = index.active_descendant;
        self.overlay_focus = index.overlay_focus;
        if self.all_nodes.len() == index.nodes {
            return;
        }
        for (id, _) in self.all_nodes.drain(index.nodes..) {
            self.seen_ids.remove(&id);
            #[cfg(debug_assertions)]
            self.node_info.remove(&id);
        }
        if let Some(parent) = self.nodes_stack.last_mut() {
            let children: Vec<NodeId> = parent
                .children()
                .iter()
                .copied()
                .filter(|child| self.seen_ids.contains(child))
                .collect();
            parent.set_children(children);
        }
    }

    /// Push the root node to start a new frame.
    fn begin_frame(&mut self, root_node: accesskit::Node) {
        self.all_nodes.clear();
        self.ids_stack.clear();
        self.nodes_stack.clear();
        self.seen_ids.clear();
        #[cfg(debug_assertions)]
        self.node_info.clear();
        self.ids_stack.push(ROOT_NODE_ID);
        self.nodes_stack.push(root_node);
        self.focus = None;
        self.active_descendant = None;
        self.overlay_focus = None;
    }

    /// Returns whether a node with the given ID has been pushed in this frame.
    pub(crate) fn has_node(&self, id: NodeId) -> bool {
        id == ROOT_NODE_ID || self.seen_ids.contains(&id)
    }

    /// Returns whether `id` is the node currently reported as focused.
    pub(crate) fn node_is_focused(&self, id: NodeId) -> bool {
        self.focus == Some(id)
    }

    pub(crate) fn focus_is_ancestor_of_current(&self) -> bool {
        let Some(focus) = self.focus else {
            return false;
        };

        // The current node is on top of the stack; everything below it is an
        // ancestor.
        let ancestor_count = self.ids_stack.len().saturating_sub(1);
        self.ids_stack[..ancestor_count].contains(&focus)
    }

    pub(crate) fn set_active_descendant(&mut self, id: NodeId) {
        if self
            .active_descendant
            .is_some_and(|existing| existing != id)
        {
            if cfg!(debug_assertions) {
                panic!("active descendant claimed by multiple nodes in one frame");
            } else {
                log::warn!(
                    "a11y: multiple nodes claimed the active descendant this frame; \
                     using last-wins ({id:?})"
                );
            }
        }
        self.active_descendant = Some(id);
    }

    pub(crate) fn set_focus(&mut self, id: NodeId) {
        if self.focus.is_some() {
            if cfg!(debug_assertions) {
                panic!("set_focus called more than once in a single frame");
            } else {
                log::warn!(
                    "a11y: set_focus called more than once in a single frame; \
                     using last-wins ({id:?})"
                );
            }
        }
        self.focus = Some(id);
    }

    fn finalize(&mut self) -> TreeUpdate {
        // Stack should contain only the root node
        debug_assert_eq!(self.ids_stack.len(), 1);
        debug_assert_eq!(self.ids_stack[0], ROOT_NODE_ID);

        if self.ids_stack.len() != 1 {
            log::error!(
                "a11y: Stack imbalance at end of frame: expected 1 (root), got {}. \
                 Some elements may have pushed without popping.",
                self.ids_stack.len()
            );
        }

        // Pop remaining nodes (should just be the root).
        while !self.ids_stack.is_empty() {
            if let (Some(id), Some(node)) = (self.ids_stack.pop(), self.nodes_stack.pop()) {
                self.all_nodes.push((id, node));
            }
        }

        let focus = match self.overlay_focus.or(self.active_descendant) {
            Some(id) if self.has_node(id) => id,
            Some(id) => {
                if cfg!(debug_assertions) {
                    panic!("active_descendant set to {id:?}, which is not in the tree");
                } else {
                    log::warn!("active_descendant set to {id:?}, which is not in the tree");
                    self.focus.unwrap_or(ROOT_NODE_ID)
                }
            }

            _ => self.focus.unwrap_or(ROOT_NODE_ID),
        };

        let nodes = std::mem::take(&mut self.all_nodes);
        let update = TreeUpdate {
            nodes,
            tree: Some(accesskit::Tree::new(ROOT_NODE_ID)),
            tree_id: accesskit::TreeId::ROOT,
            focus,
        };

        Self::repair_tree_update(update)
    }

    /// Accesskit panics on invalid [`TreeUpdate`]s. This function defensively
    /// checks invariants that accesskit panics on, and tries to fix them.
    fn repair_tree_update(mut update: TreeUpdate) -> TreeUpdate {
        let node_ids: FxHashSet<NodeId> = update.nodes.iter().map(|(id, _)| *id).collect();

        // Focus must point to a node in the tree.
        if !node_ids.contains(&update.focus) {
            log::error!(
                "a11y: Focused node {:?} is not in the tree ({} nodes). \
                 Falling back to root. This is a bug in the a11y tree builder.",
                update.focus,
                update.nodes.len()
            );
            update.focus = ROOT_NODE_ID;
        }

        // Every child reference must point to a node in the update.
        for (id, node) in &mut update.nodes {
            let has_invalid_child = node
                .children()
                .iter()
                .any(|child_id| !node_ids.contains(child_id));
            if has_invalid_child {
                let children = node.children();
                let invalid_count = children
                    .iter()
                    .filter(|child_id| !node_ids.contains(child_id))
                    .count();
                log::error!(
                    "a11y: Node {:?} references {} children not present in the tree. \
                     Stripping invalid child references.",
                    id,
                    invalid_count
                );
                let valid: Vec<NodeId> = children
                    .iter()
                    .copied()
                    .filter(|child_id| node_ids.contains(child_id))
                    .collect();
                node.set_children(valid);
            }
        }

        update
    }
}

#[cfg(test)]
mod tests {
    // Import specific items rather than glob-importing `super`, which would pull
    // in gpui's own `test` attribute macro and shadow the standard one.
    use super::{A11y, A11yNodeBuilder, ROOT_NODE_ID, root_node};
    use crate::FocusId;
    use accesskit::{NodeId, Role};
    use std::cell::Cell;
    use std::rc::{Rc, Weak};
    use std::sync::{Arc, atomic::AtomicBool};

    fn test_node() -> accesskit::Node {
        accesskit::Node::new(Role::GenericContainer)
    }

    fn new_builder() -> A11yNodeBuilder {
        let mut builder = A11yNodeBuilder::new();
        builder.begin_frame(root_node(None, false));
        builder
    }

    fn new_a11y() -> A11y {
        let mut a11y = A11y::new(Arc::new(AtomicBool::new(true)), false, None, false);
        a11y.begin_frame();
        a11y
    }

    #[test]
    fn accessibility_enabled_is_independent_of_activation() {
        for force_disabled in [false, true] {
            for active in [false, true] {
                let mut a11y = A11y::new(
                    Arc::new(AtomicBool::new(active)),
                    force_disabled,
                    None,
                    false,
                );
                a11y.sync_active_flag();

                assert_eq!(a11y.is_enabled(), !force_disabled);
                assert_eq!(a11y.is_active(), !force_disabled && active);
            }
        }
    }

    #[test]
    fn active_descendant_honored_when_container_focused() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let item = NodeId(2);

        assert!(builder.push(container, test_node()));
        builder.set_focus(container);
        assert!(builder.push(item, test_node()));

        // The item is on top of the stack; the focused container is its
        // ancestor, so the claim is honored.
        assert!(builder.focus_is_ancestor_of_current());
        builder.set_active_descendant(item);

        builder.pop(); // item
        builder.pop(); // container
        let update = builder.finalize();
        assert_eq!(update.focus, item);
    }

    #[test]
    fn active_descendant_honored_for_deep_descendant() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let group = NodeId(2);
        let item = NodeId(3);

        assert!(builder.push(container, test_node()));
        builder.set_focus(container);
        assert!(builder.push(group, test_node()));
        assert!(builder.push(item, test_node()));

        // The item is a grandchild of the focused container; depth doesn't
        // matter, the focused ancestor is still on the stack.
        assert!(builder.focus_is_ancestor_of_current());
        builder.set_active_descendant(item);

        builder.pop(); // item
        builder.pop(); // group
        builder.pop(); // container
        let update = builder.finalize();
        assert_eq!(update.focus, item);
    }

    #[test]
    fn active_descendant_ignored_when_focus_in_other_subtree() {
        let mut builder = new_builder();
        let focused_container = NodeId(1);
        let focused_leaf = NodeId(2);
        let other_container = NodeId(3);
        let other_item = NodeId(4);

        // First subtree holds real focus.
        assert!(builder.push(focused_container, test_node()));
        assert!(builder.push(focused_leaf, test_node()));
        builder.set_focus(focused_leaf);
        builder.pop(); // focused_leaf
        builder.pop(); // focused_container

        // Second subtree: its item would claim the active descendant, but the
        // focus is not on any of its ancestors, so the gate rejects it.
        assert!(builder.push(other_container, test_node()));
        assert!(builder.push(other_item, test_node()));
        assert!(!builder.focus_is_ancestor_of_current());
        builder.pop(); // other_item
        builder.pop(); // other_container

        let update = builder.finalize();
        assert_eq!(update.focus, focused_leaf);
    }

    #[test]
    fn active_descendant_ignored_when_nothing_focused() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let item = NodeId(2);

        assert!(builder.push(container, test_node()));
        assert!(builder.push(item, test_node()));

        // Nothing is focused (focus defaults to the root window node), so the
        // gate rejects the claim.
        assert!(!builder.focus_is_ancestor_of_current());
        builder.pop();
        builder.pop();

        let update = builder.finalize();
        assert_eq!(update.focus, ROOT_NODE_ID);
    }

    #[test]
    fn regular_focus_used_when_no_active_descendant() {
        let mut builder = new_builder();
        let focused = NodeId(1);

        assert!(builder.push(focused, test_node()));
        builder.set_focus(focused);
        builder.pop();

        let update = builder.finalize();
        assert_eq!(update.focus, focused);
    }

    #[test]
    fn focus_is_ancestor_excludes_self_and_non_ancestors() {
        let mut builder = new_builder();
        let container = NodeId(1);
        let item = NodeId(2);

        assert!(builder.push(container, test_node()));
        builder.set_focus(container);

        // With the focused container itself on top, it is not its own (strict)
        // ancestor, so the gate is false.
        assert!(!builder.focus_is_ancestor_of_current());

        assert!(builder.push(item, test_node()));
        // Now the focused container is a strict ancestor of the item on top.
        assert!(builder.focus_is_ancestor_of_current());

        builder.pop();
        builder.pop();
    }

    // The double-claim guard panics only in debug builds; in release it falls
    // back to last-wins with a warning.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "active descendant claimed by multiple nodes")
    )]
    fn multiple_active_descendant_claims_panic_in_debug() {
        let mut builder = new_builder();
        builder.set_active_descendant(NodeId(1));
        builder.set_active_descendant(NodeId(2));
    }

    // Setting focus twice in one frame means two elements both claimed window
    // focus; that panics in debug and falls back to last-wins in release.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "set_focus called more than once")
    )]
    fn setting_focus_twice_panics_in_debug() {
        let mut builder = new_builder();
        builder.set_focus(NodeId(1));
        builder.set_focus(NodeId(2));
    }

    // Focusing a node that was never registered as focusable is a bug: panic in
    // debug, warn in release.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "was not registered with set_focusable")
    )]
    fn set_focus_without_set_focusable() {
        let mut a11y = new_a11y();
        let node = NodeId(1);
        assert!(a11y.nodes.push(node, test_node()));
        // set_focusable was never called for `node`.
        a11y.set_focus(node);
    }

    // The focused node cannot also be its own active descendant: panic in
    // debug, warn in release.
    #[test]
    #[cfg_attr(debug_assertions, should_panic(expected = "on the focused node"))]
    fn set_active_descendant_on_focused_node() {
        let mut a11y = new_a11y();
        let node = NodeId(1);
        assert!(a11y.nodes.push(node, test_node()));
        a11y.set_focusable(node, FocusId::default());
        a11y.set_focus(node);
        a11y.set_active_descendant(node);
    }

    // Two sibling children of a focused container both claim the active
    // descendant (both pass the focus gate). The second claim is a bug: panic
    // in debug, last-wins + warn in release.
    #[test]
    #[cfg_attr(
        debug_assertions,
        should_panic(expected = "active descendant claimed by multiple nodes")
    )]
    fn two_siblings_claiming_active_descendant() {
        let mut a11y = new_a11y();
        let container = NodeId(1);
        let first = NodeId(2);
        let second = NodeId(3);

        assert!(a11y.nodes.push(container, test_node()));
        a11y.set_focusable(container, FocusId::default());
        a11y.set_focus(container);

        assert!(a11y.nodes.push(first, test_node()));
        a11y.set_active_descendant(first);
        a11y.nodes.pop(); // first

        assert!(a11y.nodes.push(second, test_node()));
        a11y.set_active_descendant(second);
        a11y.nodes.pop(); // second

        a11y.nodes.pop(); // container
    }

    #[test]
    fn overlay_row_is_reported_while_focus_stays_behind_the_overlay() {
        let mut a11y = new_a11y();
        let [grid, line, menu, row] = [1, 2, 3, 4].map(NodeId);

        assert!(a11y.nodes.push(grid, test_node()));
        a11y.set_focusable(grid, FocusId::default());
        a11y.set_focus(grid);
        assert!(a11y.nodes.push(line, test_node()));
        a11y.set_active_descendant(line);
        a11y.nodes.pop(); // line
        a11y.nodes.pop(); // grid

        assert!(a11y.nodes.push(menu, test_node()));
        a11y.set_overlay_focus(menu);
        assert!(a11y.nodes.push(row, test_node()));
        a11y.set_overlay_focus(row);
        a11y.nodes.pop(); // row
        a11y.nodes.pop(); // menu

        assert_eq!(a11y.end_frame(Default::default()).focus, row);
    }

    // Node A is focused; node C (a child of the unfocused node B) claims the
    // active descendant. The final tree must still report A as focused.
    #[test]
    fn active_descendant_in_unfocused_subtree_keeps_real_focus() {
        let mut a11y = new_a11y();
        let a = NodeId(1);
        let b = NodeId(2);
        let c = NodeId(3);

        assert!(a11y.nodes.push(a, test_node()));
        a11y.set_focusable(a, FocusId::default());
        a11y.set_focus(a);
        a11y.nodes.pop(); // a

        assert!(a11y.nodes.push(b, test_node()));
        assert!(a11y.nodes.push(c, test_node()));
        a11y.set_active_descendant(c);
        a11y.nodes.pop(); // c
        a11y.nodes.pop(); // b

        let update = a11y.end_frame(Default::default());
        assert_eq!(update.focus, a);
    }

    #[test]
    fn action_listeners_are_released_when_their_element_or_accessibility_goes_away() {
        fn add_listener(a11y: &mut A11y) -> Weak<()> {
            let captured = Rc::new(());
            let weak = Rc::downgrade(&captured);
            a11y.add_action_listener(
                NodeId(1),
                accesskit::Action::Click,
                Box::new(move |_, _, _| {
                    let _ = &captured;
                }),
            );
            weak
        }

        let mut a11y = new_a11y();
        let removed = add_listener(&mut a11y);
        a11y.end_frame(Default::default());
        assert_eq!(removed.strong_count(), 1);
        a11y.begin_frame();
        let deactivated = add_listener(&mut a11y);
        a11y.end_frame(Default::default());
        assert_eq!(removed.strong_count(), 0);

        assert_eq!(deactivated.strong_count(), 1);
        a11y.invalidate_record();
        assert_eq!(deactivated.strong_count(), 0);
    }

    struct ReplayRoot {
        panel: crate::Entity<ReplayPanel>,
        status: crate::Entity<ReplayStatus>,
    }

    impl crate::Render for ReplayRoot {
        fn render(
            &mut self,
            _: &mut crate::Window,
            _: &mut crate::Context<Self>,
        ) -> impl crate::IntoElement {
            use crate::{ParentElement as _, Styled as _};
            crate::div()
                .size_full()
                .child(
                    self.panel
                        .clone()
                        .cached(crate::StyleRefinement::default().size(crate::px(100.))),
                )
                .child(self.status.clone())
        }
    }

    struct ReplayPanel {
        focus: crate::FocusHandle,
        renders: Rc<Cell<usize>>,
        clicks: Rc<Cell<usize>>,
    }

    impl crate::Render for ReplayPanel {
        fn render(
            &mut self,
            _: &mut crate::Window,
            _: &mut crate::Context<Self>,
        ) -> impl crate::IntoElement {
            use crate::{
                InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
            };
            self.renders.set(self.renders.get() + 1);
            let clicks = self.clicks.clone();
            crate::div()
                .id("panel")
                .role(Role::List)
                .aria_label("panel")
                .track_focus(&self.focus)
                .child(
                    crate::div()
                        .id("item")
                        .role(Role::ListItem)
                        .aria_label("item")
                        .aria_active_descendant()
                        .on_a11y_action(accesskit::Action::Click, move |_, _, _| {
                            clicks.set(clicks.get() + 1)
                        }),
                )
        }
    }

    struct ReplayStatus {
        text: crate::SharedString,
    }

    impl crate::Render for ReplayStatus {
        fn render(
            &mut self,
            _: &mut crate::Window,
            _: &mut crate::Context<Self>,
        ) -> impl crate::IntoElement {
            use crate::{InteractiveElement as _, StatefulInteractiveElement as _};
            crate::div()
                .id("status")
                .role(Role::Status)
                .aria_label(self.text.clone())
        }
    }

    struct RetriedList {
        focus: crate::FocusHandle,
    }

    impl RetriedList {
        fn prepaint_row(
            focus: &crate::FocusHandle,
            top: f32,
            window: &mut crate::Window,
            cx: &mut crate::App,
        ) {
            use crate::{
                InteractiveElement as _, IntoElement as _, StatefulInteractiveElement as _,
                Styled as _, px,
            };
            crate::div()
                .id("row")
                .role(Role::ListItem)
                .aria_label("row")
                .track_focus(focus)
                .size(px(20.))
                .into_any_element()
                .prepaint_as_root(
                    crate::point(px(0.), px(top)),
                    crate::AvailableSpace::min_size(),
                    window,
                    cx,
                );
        }
    }

    impl crate::Render for RetriedList {
        fn render(
            &mut self,
            _: &mut crate::Window,
            _: &mut crate::Context<Self>,
        ) -> impl crate::IntoElement {
            use crate::{
                InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
                Styled as _,
            };
            let focus = self.focus.clone();
            crate::div()
                .id("list")
                .role(Role::List)
                .aria_label("list")
                .size_full()
                .child(crate::canvas(
                    move |_, window, cx| {
                        let abandoned: Result<(), ()> = window.transact(|window| {
                            Self::prepaint_row(&focus, 50., window, cx);
                            Err(())
                        });
                        assert!(abandoned.is_err());
                        Self::prepaint_row(&focus, 10., window, cx);
                    },
                    |_, _, _, _| {},
                ))
        }
    }

    #[crate::test]
    fn abandoned_prepaint_leaves_no_nodes_behind(cx: &mut crate::TestAppContext) {
        let (list, cx) = cx.add_window_view(|_, cx| RetriedList {
            focus: cx.focus_handle(),
        });
        cx.simulate_accessibility_activation();
        cx.update(|window, cx| {
            let focus = list.read(cx).focus.clone();
            window.focus(&focus, cx);
            window.draw(cx).clear(cx);

            let (row, node) = node_labeled(window, "row").expect("row node");
            assert_eq!(node.bounds().expect("row bounds").y0, 20.);
            let (_, list) = node_labeled(window, "list").expect("list node");
            assert_eq!(list.children(), &[row]);
            assert_eq!(window.a11y.nodes.focus, Some(row));
        });
    }

    struct ClippedButton {
        clipped_clicks: usize,
        footer_clicks: usize,
    }

    impl crate::Render for ClippedButton {
        fn render(
            &mut self,
            _: &mut crate::Window,
            cx: &mut crate::Context<Self>,
        ) -> impl crate::IntoElement {
            use crate::{
                InteractiveElement as _, ParentElement as _, StatefulInteractiveElement as _,
                Styled as _, div, px,
            };
            div()
                .size_full()
                .child(
                    div()
                        .h(px(50.))
                        .overflow_hidden()
                        .child(div().h(px(60.)))
                        .child(
                            div()
                                .id("clipped")
                                .role(Role::Button)
                                .aria_label("clipped")
                                .h(px(20.))
                                .on_click(cx.listener(|this, _, _, _| this.clipped_clicks += 1)),
                        ),
                )
                .child(
                    div()
                        .id("footer")
                        .role(Role::Button)
                        .aria_label("footer")
                        .h(px(50.))
                        .on_click(cx.listener(|this, _, _, _| this.footer_clicks += 1)),
                )
        }
    }

    #[crate::test]
    fn assistive_click_reaches_its_target_unless_a_dialog_blocks_the_window(
        cx: &mut crate::TestAppContext,
    ) {
        use crate::AppContext as _;

        let (view, cx) = cx.add_window_view(|_, _| ClippedButton {
            clipped_clicks: 0,
            footer_clicks: 0,
        });
        cx.simulate_accessibility_activation();
        let click = |label: &str, cx: &mut crate::VisualTestContext| {
            cx.update(|window, cx| {
                window.draw(cx).clear(cx);
                let (target_node, _) = node_labeled(window, label).expect("button node");
                window.handle_a11y_action(
                    accesskit::ActionRequest {
                        action: accesskit::Action::Click,
                        target_tree: accesskit::TreeId::ROOT,
                        target_node,
                        data: None,
                    },
                    cx,
                );
            });
            view.read_with(cx, |view, _| (view.clipped_clicks, view.footer_clicks))
        };

        assert_eq!(click("clipped", cx), (1, 0));
        assert_eq!(click("footer", cx), (1, 1));

        cx.update(|_, cx| {
            cx.open_window_sync(
                crate::WindowOptions {
                    application_modal: true,
                    ..Default::default()
                },
                |_, cx| cx.new(|_| crate::Empty),
            )
            .expect("modal window opens");
        });
        assert_eq!(click("clipped", cx), (1, 1));
    }

    fn node_labeled(window: &crate::Window, label: &str) -> Option<(NodeId, accesskit::Node)> {
        window
            .a11y
            .current
            .nodes
            .iter()
            .find(|(_, node)| node.label() == Some(label))
            .cloned()
    }

    #[crate::test]
    fn cached_view_keeps_its_subtree_focus_and_actions_when_only_a_sibling_repaints(
        cx: &mut crate::TestAppContext,
    ) {
        use crate::AppContext as _;

        let renders = Rc::new(Cell::new(0));
        let clicks = Rc::new(Cell::new(0));
        let (root, cx) = cx.add_window_view(|_, cx| ReplayRoot {
            panel: cx.new(|cx| ReplayPanel {
                focus: cx.focus_handle(),
                renders: renders.clone(),
                clicks: clicks.clone(),
            }),
            status: cx.new(|_| ReplayStatus {
                text: "idle".into(),
            }),
        });
        cx.simulate_accessibility_activation();
        cx.update(|window, cx| {
            let focus = root.read(cx).panel.read(cx).focus.clone();
            window.focus(&focus, cx);
            window.draw(cx).clear(cx);
        });
        let renders_before = renders.get();
        let (item, _) = cx
            .update(|window, _| node_labeled(window, "item"))
            .expect("item node on a full render");

        cx.update(|window, cx| {
            let status = root.read(cx).status.clone();
            status.update(cx, |status, cx| {
                status.text = "busy".into();
                cx.notify();
            });
            window.draw(cx).clear(cx);
        });

        assert_eq!(
            renders.get(),
            renders_before,
            "panel must be reused from cache"
        );
        cx.update(|window, _| {
            assert!(node_labeled(window, "busy").is_some());
            let (panel, panel_node) = node_labeled(window, "panel").expect("panel replayed");
            assert_eq!(panel_node.children(), &[item]);
            assert!(node_labeled(window, "item").is_some());
            let root_children = window
                .a11y
                .current
                .nodes
                .iter()
                .find(|(id, _)| *id == ROOT_NODE_ID)
                .map(|(_, node)| node.children().to_vec())
                .expect("root node");
            assert!(root_children.contains(&panel));
            assert_eq!(window.a11y.focus_ids.len(), 1);
            assert_eq!(window.a11y.nodes.focus, Some(panel));
            assert_eq!(window.a11y.nodes.active_descendant, Some(item));
        });

        cx.update(|window, cx| {
            window.handle_a11y_action(
                accesskit::ActionRequest {
                    action: accesskit::Action::Click,
                    target_tree: accesskit::TreeId::ROOT,
                    target_node: item,
                    data: None,
                },
                cx,
            )
        });
        assert_eq!(clicks.get(), 1, "replayed action listener must run");
    }
}
