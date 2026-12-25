use crate::{
    AnyElement, AnyEntity, AnyWeakEntity, App, AvailableSpace, Bounds, ContentMask, Context,
    Element, ElementId, Entity, EntityId, GlobalElementId, InspectorElementId, IntoElement,
    LayoutId, PaintIndex, Pixels, PrepaintStateIndex, Render, RenderOnce, Size, Style,
    StyleRefinement, TextStyle, WeakEntity,
};
use crate::{Empty, Window};
use anyhow::Result;
use gpui_util::collections::FxHashSet;
use refineable::Refineable;
use std::mem;
use std::{
    any::{TypeId, type_name},
    fmt,
    ops::Range,
};

/// A dynamically-typed view handle that can be downcast to a specific `Entity<V>`.
///
/// This is the type-erased counterpart to [`ViewElement`]: it holds an entity plus
/// a function pointer to its render, and is itself a [`View`], so embedding it as an
/// element goes through the same [`ViewElement`] machinery as any other view.
#[derive(Clone, Debug)]
pub struct AnyView {
    entity: AnyEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl<V: Render> From<Entity<V>> for AnyView {
    fn from(value: Entity<V>) -> Self {
        AnyView {
            entity: value.into_any(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl AnyView {
    /// Embed this view as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is recycled from the previous frame unless
    /// [Context::notify] was called on the backing entity or any entity
    /// accessed while rendering, prepainting, or painting the subtree
    /// (or [Window::refresh] is called, which ignores caching).
    pub fn cached(self, style: StyleRefinement) -> ViewElement<AnyView> {
        self.into_element().cached(style)
    }

    /// Convert this to a weak handle.
    pub fn downgrade(&self) -> AnyWeakView {
        AnyWeakView {
            entity: self.entity.downgrade(),
            render: self.render,
            view_type_name: self.view_type_name,
        }
    }

    /// Convert this to a [Entity] of a specific type.
    /// If this handle does not contain a view of the specified type, returns itself in an `Err` variant.
    pub fn downcast<T: 'static>(self) -> Result<Entity<T>, Self> {
        match self.entity.downcast() {
            Ok(entity) => Ok(entity),
            Err(entity) => Err(Self {
                entity,
                render: self.render,
                view_type_name: self.view_type_name,
            }),
        }
    }

    /// Gets the [TypeId] of the underlying view.
    pub fn entity_type(&self) -> TypeId {
        self.entity.entity_type
    }

    /// The [`EntityId`] of this view.
    pub fn entity_id(&self) -> EntityId {
        self.entity.entity_id()
    }
}

impl PartialEq for AnyView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl Eq for AnyView {}

/// `AnyView` is the type-erased [`View`]: its `render` is a function pointer rather
/// than a concrete type, but it participates in the reactive graph exactly like any
/// other view via [`ViewElement`].
impl View for AnyView {
    fn entity_id(&self) -> Option<EntityId> {
        Some(self.entity.entity_id())
    }

    #[cfg(not(gpui_hot_reload))]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        (self.render)(&self, window, cx)
    }

    // The stored function pointer was captured from the original binary, so it must be looked up
    // in the jump table to reach the patched render.
    #[cfg(gpui_hot_reload)]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        subsecond::HotFn::current(self.render).call((&self, window, cx))
    }
}

impl<V: 'static + Render> IntoElement for Entity<V> {
    type Element = ViewElement<Entity<V>>;

    fn into_element(self) -> Self::Element {
        ViewElement::with_type_name(self, type_name::<V>())
    }

    #[inline(never)]
    fn into_any_element(self) -> AnyElement {
        self.into_element().into_any()
    }
}

impl IntoElement for AnyView {
    type Element = ViewElement<AnyView>;

    fn into_element(self) -> Self::Element {
        let view_type_name = self.view_type_name;
        ViewElement::with_type_name(self, view_type_name)
    }
}

/// A weak, dynamically-typed view handle.
pub struct AnyWeakView {
    entity: AnyWeakEntity,
    render: fn(&AnyView, &mut Window, &mut App) -> AnyElement,
    view_type_name: &'static str,
}

impl AnyWeakView {
    /// Upgrade to a strong `AnyView` handle, if the view is still alive.
    pub fn upgrade(&self) -> Option<AnyView> {
        let entity = self.entity.upgrade()?;
        Some(AnyView {
            entity,
            render: self.render,
            view_type_name: self.view_type_name,
        })
    }
}

impl<V: 'static + Render> From<WeakEntity<V>> for AnyWeakView {
    fn from(view: WeakEntity<V>) -> Self {
        AnyWeakView {
            entity: view.into(),
            render: any_view::render::<V>,
            view_type_name: type_name::<V>(),
        }
    }
}

impl PartialEq for AnyWeakView {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity
    }
}

impl std::fmt::Debug for AnyWeakView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnyWeakView")
            .field("entity_id", &self.entity.entity_id)
            .finish_non_exhaustive()
    }
}

mod any_view {
    use crate::{AnyElement, AnyView, App, IntoElement, Render, Window};

    pub(crate) fn render<V: 'static + Render>(
        view: &AnyView,
        window: &mut Window,
        cx: &mut App,
    ) -> AnyElement {
        let view = view.clone().downcast::<V>().unwrap();
        // Record the view's Render type name so the accessibility debug dump can
        // attribute nodes to the view that produced them.
        #[cfg(debug_assertions)]
        window
            .a11y
            .view_type_names
            .insert(view.entity_id(), std::any::type_name::<V>());
        view.update(cx, |view, cx| view.render(window, cx).into_any_element())
    }
}

/// A renderable that participates in GPUI's reactive graph — the unifying model
/// behind [`Render`] and [`RenderOnce`].
///
/// When `entity_id()` returns `Some`, that id becomes the view's identity: it gets
/// a unique element-id space (so internal `use_state` / `.id(..)` never collide
/// across siblings) and `cx.notify()` on that entity re-renders only this view's
/// subtree. `None` behaves like a stateless component.
///
/// You rarely implement `View` directly. `Entity<T: Render>` and any `T: RenderOnce`
/// get a blanket impl below; implement it by hand only when a component needs both
/// parent-supplied props *and* a backing entity for identity.
pub trait View: 'static + Sized {
    /// This view's identity, if it has one. A view typically holds the backing
    /// entity as a field and returns its [`EntityId`] here.
    ///
    /// The id becomes this view's [`ElementId`], so two views keyed on the same
    /// entity must not be rendered at the same position in the element tree
    /// (e.g. as siblings under the same parent): their internal element state
    /// (`use_state`, scroll offsets, etc.) would silently collide. Nesting is
    /// fine — the id is scoped by the parent path.
    fn entity_id(&self) -> Option<EntityId>;

    /// Render this view into an element tree, consuming `self`.
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement;
}

/// A stateless component (`RenderOnce`) is a `View` with no identity.
impl<T: RenderOnce> View for T {
    fn entity_id(&self) -> Option<EntityId> {
        None
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        RenderOnce::render(self, window, cx)
    }
}

/// An entity that renders itself (`Render`) is a `View` keyed on its own id.
impl<T: Render> View for Entity<T> {
    fn entity_id(&self) -> Option<EntityId> {
        Some(Entity::entity_id(self))
    }

    #[inline]
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        self.update(cx, |this, cx| {
            Render::render(this, window, cx).into_any_element()
        })
    }
}

impl<T: Render> Entity<T> {
    /// Embed this entity as a cached [`ViewElement`] laid out at `style`.
    ///
    /// The rendered subtree is reused until the entity or any entity accessed
    /// while drawing the subtree is notified (or the cached bounds / text style
    /// / rem size change). Caching requires a definite size: a cached view is
    /// laid out from `style` and is *not* measured from its contents. Use
    /// [`ViewElement::new`] (or `.child(entity)`) for the uncached case.
    #[track_caller]
    pub fn cached(self, style: StyleRefinement) -> ViewElement<Entity<T>> {
        ViewElement::with_type_name(self, type_name::<T>()).cached(style)
    }
}

/// The element type for [`View`] implementations. Wraps a `View` and hooks it
/// into layout, prepaint, and paint. Constructed via [`ViewElement::new`].
#[doc(hidden)]
pub struct ViewElement<V: View> {
    view: Option<V>,
    entity_id: Option<EntityId>,
    cached_style: Option<StyleRefinement>,
    #[cfg(feature = "profiler")]
    view_type_name: &'static str,
    #[cfg(debug_assertions)]
    source: &'static core::panic::Location<'static>,
}

impl<V: View> ViewElement<V> {
    /// Wrap a [`View`] as an element.
    #[track_caller]
    pub fn new(view: V) -> Self {
        Self::with_type_name(view, type_name::<V>())
    }

    /// Wraps a view whose draw time profiling attributes to `view_type_name`,
    /// such as an entity's type rather than [`Entity`]'s.
    #[track_caller]
    #[cfg_attr(not(feature = "profiler"), expect(unused_variables))]
    pub(crate) fn with_type_name(view: V, view_type_name: &'static str) -> Self {
        let entity_id = view.entity_id();
        ViewElement {
            entity_id,
            cached_style: None,
            #[cfg(feature = "profiler")]
            view_type_name,
            view: Some(view),
            #[cfg(debug_assertions)]
            source: core::panic::Location::caller(),
        }
    }

    /// Enable caching of this view's rendered subtree, laid out at `style`.
    /// The composer supplies the layout style because caching skips rendering
    /// the contents to measure them.
    ///
    /// Crate-private on purpose: caching is only sound for entity-backed views,
    /// where [`Context::notify`] is the contract that busts the cache. A stateless
    /// view has no such contract, so a frozen subtree could never be invalidated.
    /// Reach this through [`Entity::cached`] or [`AnyView::cached`], which are
    /// entity-backed by construction.
    pub(crate) fn cached(mut self, style: StyleRefinement) -> Self {
        self.cached_style = Some(style);
        self
    }
}

struct ViewElementState {
    prepaint_range: Range<PrepaintStateIndex>,
    paint_range: Range<PaintIndex>,
    cache_key: ViewElementCacheKey,
    /// The entities the view accessed while it was last drawn, in any phase,
    /// restored when its prepaint is reused so the window stays subscribed.
    accessed_entities: FxHashSet<EntityId>,
}

struct ViewElementCacheKey {
    bounds: Bounds<Pixels>,
    content_mask: ContentMask<Pixels>,
    text_style: TextStyle,
    rem_size: Pixels,
    opacity: f32,
}

#[cfg(not(gpui_hot_reload))]
#[inline]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    view.render(window, cx).into_any_element()
}

/// Every view and component render passes through this hot-patchable boundary, so the
/// patched code for that render and everything it calls runs on the next frame.
#[cfg(gpui_hot_reload)]
fn render_view<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
    #[inline(never)]
    fn render_view_impl<V: View>(view: V, window: &mut Window, cx: &mut App) -> AnyElement {
        view.render(window, cx).into_any_element()
    }

    subsecond::HotFn::current(render_view_impl::<V>).call((view, window, cx))
}

impl<V: View> Element for ViewElement<V> {
    type RequestLayoutState = Option<AnyElement>;
    type PrepaintState = Option<AnyElement>;

    fn id(&self) -> Option<ElementId> {
        self.entity_id.map(ElementId::View)
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        #[cfg(debug_assertions)]
        return Some(self.source);

        #[cfg(not(debug_assertions))]
        return None;
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path: create a reactive boundary.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let view = &mut self.view;
            let layout = request_layout_view(
                entity_id,
                self.cached_style.as_ref(),
                window,
                cx,
                &mut |window, cx| render_view(view.take().unwrap(), window, cx),
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::RequestLayout,
            );
            layout
        } else {
            // Stateless path: isolate subtree via type name (no entity identity).
            request_layout_component(type_name::<V>(), window, cx, &mut |window, cx| {
                render_view(self.view.take().unwrap(), window, cx)
            })
        }
    }

    fn prepaint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        element: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) -> Option<AnyElement> {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            let prepainted = prepaint_view(
                entity_id,
                global_id,
                bounds,
                element,
                window,
                cx,
                &mut |window, cx| render_view(self.view.take().unwrap(), window, cx),
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Prepaint,
            );
            prepainted
        } else {
            // Stateless path: just prepaint the element.
            prepaint_component(type_name::<V>(), element, window, cx)
        }
    }

    fn paint(
        &mut self,
        global_id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        element: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let Some(entity_id) = self.entity_id {
            // Stateful path.
            #[cfg(feature = "profiler")]
            let start = window.window_profiler.begin_view();
            paint_view(
                entity_id,
                self.cached_style.is_some(),
                global_id,
                element,
                window,
                cx,
            );
            #[cfg(feature = "profiler")]
            window.window_profiler.end_view(
                start,
                self.view_type_name,
                crate::profiler::ViewPhase::Paint,
            );
        } else {
            // Stateless path: just paint the element.
            paint_component(std::any::type_name::<V>(), element, window, cx);
        }
    }
}

/// A view that renders nothing
pub struct EmptyView;

impl Render for EmptyView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        Empty
    }
}

#[inline(never)]
fn request_layout_view(
    entity_id: EntityId,
    cached_style: Option<&StyleRefinement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        match cached_style {
            Some(style) if !caching_disabled => {
                let mut root_style = Style::default();
                root_style.refine(style);
                let layout_id = window.request_layout(root_style, None, cx);
                (layout_id, None)
            }
            _ => {
                let mut element = render(window, cx);
                let layout_id = element.request_layout(window, cx);
                (layout_id, Some(element))
            }
        }
    })
}

#[inline(never)]
fn request_layout_component(
    name: &'static str,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> (LayoutId, Option<AnyElement>) {
    window.with_id(ElementId::from(name), |window| {
        let mut element = render(window, cx);
        let layout_id = element.request_layout(window, cx);
        (layout_id, Some(element))
    })
}

#[inline(never)]
fn prepaint_view(
    entity_id: EntityId,
    global_id: Option<&GlobalElementId>,
    bounds: Bounds<Pixels>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
    render: &mut dyn FnMut(&mut Window, &mut App) -> AnyElement,
) -> Option<AnyElement> {
    window.set_view_id(entity_id);
    window.with_rendered_view(entity_id, |window| {
        if let Some(mut element) = element.take() {
            element.prepaint(window, cx);
            return Some(element);
        }

        window.with_element_state::<ViewElementState, _>(
            global_id.unwrap(),
            |element_state, window| {
                let content_mask = window.content_mask();
                let text_style = window.text_style();
                let rem_size = window.rem_size();
                let opacity = window.element_opacity();

                // Opacity is compared by bits so that a NaN opacity still matches itself
                // and the view keeps using its cache.
                if let Some(mut element_state) = element_state
                    && element_state.cache_key.bounds == bounds
                    && element_state.cache_key.content_mask == content_mask
                    && element_state.cache_key.text_style == text_style
                    && element_state.cache_key.rem_size == rem_size
                    && element_state.cache_key.opacity.to_bits() == opacity.to_bits()
                    && !window.dirty_views.contains(&entity_id)
                    && !window.refreshing
                    && !element_state
                        .accessed_entities
                        .iter()
                        .any(|id| window.dirty_entities.contains(id))
                    && !window.has_dirty_deferred_entities(element_state.prepaint_range.clone())
                {
                    let prepaint_start = window.prepaint_index();
                    window.reuse_prepaint(element_state.prepaint_range.clone());
                    cx.entities
                        .extend_accessed(element_state.accessed_entities.iter().copied());
                    let prepaint_end = window.prepaint_index();
                    element_state.prepaint_range = prepaint_start..prepaint_end;

                    return (None, element_state);
                }

                let refreshing = mem::replace(&mut window.refreshing, true);
                let prepaint_start = window.prepaint_index();
                let (element, accessed_entities) = cx.detect_accessed_entities(|cx| {
                    let mut element = render(window, cx);
                    element.layout_as_root(Size::<AvailableSpace>::from(bounds.size), window, cx);
                    element.prepaint_at(bounds.origin, window, cx);
                    element
                });

                let prepaint_end = window.prepaint_index();
                window.refreshing = refreshing;

                (
                    Some(element),
                    ViewElementState {
                        accessed_entities,
                        prepaint_range: prepaint_start..prepaint_end,
                        paint_range: PaintIndex::default()..PaintIndex::default(),
                        cache_key: ViewElementCacheKey {
                            bounds,
                            content_mask,
                            text_style,
                            rem_size,
                            opacity,
                        },
                    },
                )
            },
        )
    })
}

#[inline(never)]
fn prepaint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) -> Option<AnyElement> {
    window.with_id(ElementId::from(name), |window| {
        element.as_mut().unwrap().prepaint(window, cx);
    });
    Some(element.take().unwrap())
}

#[inline(never)]
fn paint_view(
    entity_id: EntityId,
    cached: bool,
    global_id: Option<&GlobalElementId>,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_rendered_view(entity_id, |window| {
        let caching_disabled = window.is_inspector_picking(cx);
        if cached && !caching_disabled {
            window.with_element_state::<ViewElementState, _>(
                global_id.unwrap(),
                |element_state, window| {
                    let mut element_state = element_state.unwrap();

                    let paint_start = window.paint_index();
                    let opacity = window.element_opacity();

                    // Prepaint can only predict the opacity paint applies: an ancestor's
                    // hover or drag-over style depends on this frame's hit test, which
                    // isn't known until prepaint finishes. The key records what was
                    // actually painted, and output replayed under a different opacity is
                    // redrawn on the next frame.
                    if let Some(element) = element {
                        let refreshing = mem::replace(&mut window.refreshing, true);
                        let ((), accessed_entities) =
                            cx.detect_accessed_entities(|cx| element.paint(window, cx));
                        element_state.accessed_entities.extend(accessed_entities);
                        window.refreshing = refreshing;
                        element_state.cache_key.opacity = opacity;
                    } else {
                        window.reuse_paint(element_state.paint_range.clone());
                        if element_state.cache_key.opacity.to_bits() != opacity.to_bits() {
                            window.request_animation_frame();
                        }
                    }

                    let paint_end = window.paint_index();
                    element_state.paint_range = paint_start..paint_end;

                    ((), element_state)
                },
            )
        } else {
            element.as_mut().unwrap().paint(window, cx);
        }
    });
}

#[inline(never)]
fn paint_component(
    name: &'static str,
    element: &mut Option<AnyElement>,
    window: &mut Window,
    cx: &mut App,
) {
    window.with_id(ElementId::Name(name.into()), |window| {
        element.as_mut().unwrap().paint(window, cx);
    });
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, rc::Rc};

    use crate::{
        AnyView, AppContext, Bounds, Context, Entity, FocusHandle, Global, InteractiveElement,
        IntoElement, ParentElement, Pixels, Render, StyleRefinement, Styled, Subscription,
        TestAppContext, Window, WindowAppearance, canvas, div, px, size,
    };

    struct Model {
        value: usize,
    }

    struct ThemeGlobal {
        accent: usize,
    }

    impl Global for ThemeGlobal {}

    struct ObservedGlobal {
        revision: usize,
    }

    impl Global for ObservedGlobal {}

    #[derive(Default)]
    struct ViewCounters {
        renders: Cell<usize>,
        paints: Cell<usize>,
        last_render_value: Cell<usize>,
        last_paint_value: Cell<usize>,
        last_focused: Cell<bool>,
        last_bounds: Cell<Bounds<Pixels>>,
        last_rem_size: Cell<Pixels>,
        last_appearance: Cell<Option<WindowAppearance>>,
        last_accent: Cell<usize>,
        last_observed_revision: Cell<usize>,
    }

    struct ModelReaderView {
        render_model: Option<Entity<Model>>,
        paint_model: Option<Entity<Model>>,
        focus_handle: FocusHandle,
        counters: Rc<ViewCounters>,
        _global_sub: Option<Subscription>,
    }

    impl ModelReaderView {
        fn new(
            render_model: Option<Entity<Model>>,
            paint_model: Option<Entity<Model>>,
            observe_global: bool,
            cx: &mut Context<Self>,
        ) -> Self {
            let global_sub = observe_global.then(|| {
                cx.observe_global::<ObservedGlobal>(|_, cx| {
                    cx.notify();
                })
            });
            Self {
                render_model,
                paint_model,
                focus_handle: cx.focus_handle(),
                counters: Rc::new(ViewCounters::default()),
                _global_sub: global_sub,
            }
        }
    }

    impl Render for ModelReaderView {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            self.counters.renders.set(self.counters.renders.get() + 1);
            if let Some(model) = &self.render_model {
                self.counters.last_render_value.set(model.read(cx).value);
            }
            self.counters
                .last_focused
                .set(self.focus_handle.is_focused(window));
            self.counters.last_rem_size.set(window.rem_size());
            self.counters.last_appearance.set(Some(window.appearance()));
            if let Some(theme) = cx.try_global::<ThemeGlobal>() {
                self.counters.last_accent.set(theme.accent);
            }
            if let Some(observed) = cx.try_global::<ObservedGlobal>() {
                self.counters.last_observed_revision.set(observed.revision);
            }

            let counters = self.counters.clone();
            let paint_model = self.paint_model.clone();
            div().size_full().track_focus(&self.focus_handle).child(
                canvas(
                    move |bounds, _, _| bounds,
                    move |bounds, _, _, cx| {
                        counters.paints.set(counters.paints.get() + 1);
                        counters.last_bounds.set(bounds);
                        if let Some(model) = &paint_model {
                            counters.last_paint_value.set(model.read(cx).value);
                        }
                    },
                )
                .size_full(),
            )
        }
    }

    struct NestedCachedOuter {
        inner: AnyView,
        counters: Rc<ViewCounters>,
    }

    impl Render for NestedCachedOuter {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            self.counters.renders.set(self.counters.renders.get() + 1);
            let mut style = StyleRefinement::default();
            style.size.width = Some(crate::relative(1.0).into());
            style.size.height = Some(crate::relative(1.0).into());
            div().size_full().child(self.inner.clone().cached(style))
        }
    }

    struct SiblingHost {
        left: AnyView,
        right: Entity<ModelReaderView>,
        left_width: Pixels,
        use_any_view: bool,
    }

    impl Render for SiblingHost {
        fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
            let left_style = StyleRefinement::default().w(self.left_width).h_full();
            let right_style = StyleRefinement::default().flex_1().h_full();
            let left_element = if self.use_any_view {
                self.left.clone().cached(left_style).into_any_element()
            } else {
                self.left
                    .clone()
                    .downcast::<ModelReaderView>()
                    .expect("ModelReaderView")
                    .cached(left_style)
                    .into_any_element()
            };
            let right_element = self.right.clone().cached(right_style).into_any_element();

            div()
                .flex()
                .size_full()
                .child(left_element)
                .child(right_element)
        }
    }

    #[crate::test]
    fn cached_view_invalidates_on_accessed_model_and_isolates_siblings(cx: &mut TestAppContext) {
        for use_any_view in [true, false] {
            let render_model = cx.new(|_| Model { value: 10 });
            let paint_model = cx.new(|_| Model { value: 20 });
            let left = cx.new(|cx| {
                ModelReaderView::new(
                    Some(render_model.clone()),
                    Some(paint_model.clone()),
                    false,
                    cx,
                )
            });
            let right = cx.new(|cx| ModelReaderView::new(None, None, false, cx));
            let left_counters = left.read_with(cx, |v, _| v.counters.clone());
            let right_counters = right.read_with(cx, |v, _| v.counters.clone());

            let window = cx.open_window(size(px(400.), px(200.)), |_, _| SiblingHost {
                left: left.clone().into(),
                right: right.clone(),
                left_width: px(150.),
                use_any_view,
            });
            cx.run_until_parked();

            assert_eq!(left_counters.renders.get(), 1);
            assert_eq!(left_counters.paints.get(), 1);
            assert_eq!(left_counters.last_render_value.get(), 10);
            assert_eq!(left_counters.last_paint_value.get(), 20);
            assert_eq!(right_counters.renders.get(), 1);
            assert_eq!(right_counters.paints.get(), 1);

            right.update(cx, |_, cx| cx.notify());
            cx.run_until_parked();
            assert_eq!(left_counters.renders.get(), 1);
            assert_eq!(left_counters.paints.get(), 1);
            assert_eq!(right_counters.renders.get(), 2);
            assert_eq!(right_counters.paints.get(), 2);

            window.update(cx, |_, _, cx| cx.notify()).unwrap();
            cx.run_until_parked();
            assert_eq!(left_counters.renders.get(), 1);
            assert_eq!(left_counters.paints.get(), 1);
            assert_eq!(right_counters.renders.get(), 2);
            assert_eq!(right_counters.paints.get(), 2);

            render_model.update(cx, |model, cx| {
                model.value = 11;
                cx.notify();
            });
            cx.run_until_parked();
            assert_eq!(left_counters.renders.get(), 2);
            assert_eq!(left_counters.paints.get(), 2);
            assert_eq!(left_counters.last_render_value.get(), 11);
            assert_eq!(right_counters.renders.get(), 2);
            assert_eq!(right_counters.paints.get(), 2);

            paint_model.update(cx, |model, cx| {
                model.value = 21;
                cx.notify();
            });
            cx.run_until_parked();
            assert_eq!(left_counters.renders.get(), 3);
            assert_eq!(left_counters.paints.get(), 3);
            assert_eq!(left_counters.last_paint_value.get(), 21);
            assert_eq!(right_counters.renders.get(), 2);
            assert_eq!(right_counters.paints.get(), 2);
        }
    }

    #[crate::test]
    fn nested_cached_view_invalidates_when_inner_model_notifies(cx: &mut TestAppContext) {
        let model = cx.new(|_| Model { value: 1 });
        let inner = cx.new(|cx| ModelReaderView::new(Some(model.clone()), None, false, cx));
        let outer = cx.new(|_| NestedCachedOuter {
            inner: inner.clone().into(),
            counters: Rc::new(ViewCounters::default()),
        });
        let sibling = cx.new(|cx| ModelReaderView::new(None, None, false, cx));

        let inner_counters = inner.read_with(cx, |v, _| v.counters.clone());
        let outer_counters = outer.read_with(cx, |v, _| v.counters.clone());
        let sibling_counters = sibling.read_with(cx, |v, _| v.counters.clone());

        let window = cx.open_window(size(px(400.), px(200.)), |_, _| SiblingHost {
            left: outer.clone().into(),
            right: sibling.clone(),
            left_width: px(150.),
            use_any_view: true,
        });
        cx.run_until_parked();

        assert_eq!(outer_counters.renders.get(), 1);
        assert_eq!(inner_counters.renders.get(), 1);
        assert_eq!(inner_counters.last_render_value.get(), 1);
        assert_eq!(sibling_counters.renders.get(), 1);

        window.update(cx, |_, _, cx| cx.notify()).unwrap();
        cx.run_until_parked();
        assert_eq!(outer_counters.renders.get(), 1);
        assert_eq!(inner_counters.renders.get(), 1);

        model.update(cx, |m, cx| {
            m.value = 99;
            cx.notify();
        });
        cx.run_until_parked();

        assert_eq!(outer_counters.renders.get(), 2);
        assert_eq!(inner_counters.renders.get(), 2);
        assert_eq!(inner_counters.last_render_value.get(), 99);
        assert_eq!(sibling_counters.renders.get(), 1);
        assert_eq!(sibling_counters.paints.get(), 1);
    }

    #[crate::test]
    fn cached_view_invalidates_on_focus_bounds_rem_appearance_and_globals(cx: &mut TestAppContext) {
        cx.update(|cx| {
            cx.set_global(ThemeGlobal { accent: 1 });
            cx.set_global(ObservedGlobal { revision: 1 });
        });

        let left = cx.new(|cx| ModelReaderView::new(None, None, true, cx));
        let right = cx.new(|cx| ModelReaderView::new(None, None, false, cx));
        let left_focus = left.read_with(cx, |v, _| v.focus_handle.clone());
        let right_focus = right.read_with(cx, |v, _| v.focus_handle.clone());
        let left_counters = left.read_with(cx, |v, _| v.counters.clone());
        let right_counters = right.read_with(cx, |v, _| v.counters.clone());

        let window = cx.open_window(size(px(400.), px(200.)), |_, _| SiblingHost {
            left: left.clone().into(),
            right: right.clone(),
            left_width: px(150.),
            use_any_view: true,
        });
        cx.run_until_parked();

        assert!(!left_counters.last_focused.get());
        assert!(!right_counters.last_focused.get());
        assert_eq!(
            left_counters.last_bounds.get().size,
            size(px(150.), px(200.))
        );
        assert_eq!(
            right_counters.last_bounds.get().size,
            size(px(250.), px(200.))
        );
        assert_eq!(left_counters.last_accent.get(), 1);
        assert_eq!(left_counters.last_observed_revision.get(), 1);

        let renders_before = left_counters.renders.get();
        window
            .update(cx, |_, window, cx| window.focus(&left_focus, cx))
            .unwrap();
        cx.run_until_parked();
        assert_eq!(left_counters.renders.get(), renders_before + 1);
        assert!(left_counters.last_focused.get());
        assert!(!right_counters.last_focused.get());

        let renders_focused = left_counters.renders.get();
        window
            .update(cx, |_, window, cx| window.focus(&left_focus, cx))
            .unwrap();
        cx.run_until_parked();
        assert_eq!(left_counters.renders.get(), renders_focused);

        window
            .update(cx, |_, window, cx| window.focus(&right_focus, cx))
            .unwrap();
        cx.run_until_parked();
        assert!(!left_counters.last_focused.get());
        assert!(right_counters.last_focused.get());

        window.update(cx, |_, window, cx| window.blur(cx)).unwrap();
        cx.run_until_parked();
        assert!(!left_counters.last_focused.get());
        assert!(!right_counters.last_focused.get());

        let left_before = left_counters.renders.get();
        let right_before = right_counters.renders.get();
        window
            .update(cx, |host, _, cx| {
                host.left_width = px(180.);
                cx.notify();
            })
            .unwrap();
        cx.run_until_parked();
        assert_eq!(left_counters.renders.get(), left_before + 1);
        assert_eq!(right_counters.renders.get(), right_before + 1);
        assert_eq!(
            left_counters.last_bounds.get().size,
            size(px(180.), px(200.))
        );
        assert_eq!(
            right_counters.last_bounds.get().size,
            size(px(220.), px(200.))
        );

        cx.simulate_window_resize(window.into(), size(px(500.), px(300.)));
        cx.run_until_parked();
        assert_eq!(
            left_counters.last_bounds.get().size,
            size(px(180.), px(300.))
        );
        assert_eq!(
            right_counters.last_bounds.get().size,
            size(px(320.), px(300.))
        );

        let left_before = left_counters.renders.get();
        window
            .update(cx, |_, window, cx| {
                window.set_rem_size(px(20.));
                cx.notify();
            })
            .unwrap();
        cx.run_until_parked();
        assert_eq!(left_counters.renders.get(), left_before + 1);
        assert_eq!(left_counters.last_rem_size.get(), px(20.));

        let left_before = left_counters.renders.get();
        let test_window = cx.test_window(window.into());
        cx.update(|_| test_window.simulate_appearance_change(WindowAppearance::Dark));
        cx.run_until_parked();
        assert_eq!(left_counters.renders.get(), left_before + 1);
        assert_eq!(
            left_counters.last_appearance.get(),
            Some(WindowAppearance::Dark)
        );

        let left_before = left_counters.renders.get();
        let right_before = right_counters.renders.get();
        cx.update(|cx| cx.set_global(ObservedGlobal { revision: 2 }));
        cx.run_until_parked();
        assert_eq!(left_counters.renders.get(), left_before + 1);
        assert_eq!(left_counters.last_observed_revision.get(), 2);
        assert_eq!(right_counters.renders.get(), right_before);

        let left_before = left_counters.renders.get();
        let right_before = right_counters.renders.get();
        cx.update(|cx| {
            cx.set_global(ThemeGlobal { accent: 7 });
            cx.refresh_windows();
        });
        cx.run_until_parked();
        assert_eq!(left_counters.renders.get(), left_before + 1);
        assert_eq!(right_counters.renders.get(), right_before + 1);
        assert_eq!(left_counters.last_accent.get(), 7);
        assert_eq!(right_counters.last_accent.get(), 7);
    }
}
