use cosmic_text::{
    AttrsList, Ellipsize, FontSystem, Hinting, LayoutLine, ShapeBuffer, ShapeLine, Shaping, Wrap,
    fontdb,
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread::JoinHandle,
};

/// Batches with fewer lines than this are shaped on the calling thread: below it, handing work
/// to the workers costs more than it saves.
pub(crate) const PARALLEL_SHAPING_MIN_LINES: usize = 16;

/// Lines shaped between trims of a font system's per-word shape cache; a trim drops words not
/// shaped during the last two intervals.
pub(crate) const SHAPE_RUN_CACHE_TRIM_INTERVAL: u32 = 2048;

const MAX_SHAPING_THREADS: usize = 4;
const NOT_READY: u64 = u64::MAX;

/// A line whose font attributes are resolved, ready to shape on any thread.
pub(crate) struct ShapeJob {
    pub(crate) text: String,
    pub(crate) attrs: AttrsList,
    pub(crate) font_size: f32,
}

/// A cosmic-text font system and its scratch space, trimming its word cache as it shapes.
pub(crate) struct Shaper {
    pub(crate) font_system: FontSystem,
    pub(crate) scratch: ShapeBuffer,
    lines_since_trim: u32,
}

impl Shaper {
    pub(crate) fn new(font_system: FontSystem) -> Self {
        Self {
            font_system,
            scratch: ShapeBuffer::default(),
            lines_since_trim: 0,
        }
    }

    pub(crate) fn shape(&mut self, text: &str, attrs: &AttrsList, font_size: f32) -> Option<LayoutLine> {
        self.lines_since_trim += 1;
        if self.lines_since_trim >= SHAPE_RUN_CACHE_TRIM_INTERVAL {
            self.lines_since_trim = 0;
            self.font_system.shape_run_cache.trim(1);
        }
        let line = ShapeLine::new(&mut self.font_system, text, attrs, Shaping::Advanced, 4);
        let mut layout_lines = Vec::with_capacity(1);
        line.layout_to_buffer(
            &mut self.scratch,
            font_size,
            None, // We do our own wrapping
            Wrap::None,
            Ellipsize::None,
            None,
            &mut layout_lines,
            None,
            Hinting::Disabled,
        );
        layout_lines.into_iter().next()
    }

    pub(crate) fn clear_shape_cache(&mut self) {
        self.font_system.shape_run_cache = Default::default();
    }
}

struct FontSnapshot {
    generation: u64,
    locale: String,
    db: fontdb::Database,
}

enum Message {
    Rebuild(Arc<FontSnapshot>),
    Shape {
        generation: u64,
        chunk: usize,
        jobs: Vec<ShapeJob>,
        reply: Sender<(usize, ShapeReply)>,
    },
}

/// A chunk's layouts, or its jobs back when the worker's fonts are out of date.
type ShapeReply = Result<Vec<Option<LayoutLine>>, Vec<ShapeJob>>;

struct Worker {
    messages: Option<Sender<Message>>,
    ready_generation: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

/// Shapes large batches of lines on worker threads, each with its own font system cloned from
/// the main one. Workers start on the first large batch; until a worker has the current fonts,
/// its share is shaped on the calling thread.
pub(crate) struct ShapingPool {
    worker_count: usize,
    workers: Vec<Worker>,
    generation: u64,
}

impl ShapingPool {
    pub(crate) fn new() -> Self {
        let threads = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_SHAPING_THREADS);
        Self::with_worker_count(threads.saturating_sub(1))
    }

    pub(crate) fn with_worker_count(worker_count: usize) -> Self {
        Self {
            worker_count,
            workers: Vec::new(),
            generation: 0,
        }
    }

    /// Hands the workers the font database as it is now; call after every font change.
    pub(crate) fn fonts_changed(&mut self, font_system: &FontSystem) {
        self.generation += 1;
        if self.workers.is_empty() {
            return;
        }
        let snapshot = self.snapshot(font_system);
        for worker in &self.workers {
            worker.send(Message::Rebuild(snapshot.clone()));
        }
    }

    /// Shapes `jobs` in order, splitting them across `main` and the workers that have the
    /// current fonts.
    pub(crate) fn shape(&mut self, main: &mut Shaper, jobs: Vec<ShapeJob>) -> Vec<Option<LayoutLine>> {
        if jobs.len() < PARALLEL_SHAPING_MIN_LINES || self.worker_count == 0 {
            return shape_all(main, &jobs);
        }
        self.start_workers(&main.font_system);
        let ready: Vec<usize> = self
            .workers
            .iter()
            .enumerate()
            .filter(|(_, worker)| worker.ready_generation.load(Ordering::Acquire) == self.generation)
            .map(|(ix, _)| ix)
            .collect();
        if ready.is_empty() {
            return shape_all(main, &jobs);
        }

        let chunk_len = jobs.len().div_ceil(ready.len() + 1);
        let mut chunks: Vec<Vec<ShapeJob>> = Vec::with_capacity(ready.len() + 1);
        let mut jobs = jobs.into_iter();
        loop {
            let chunk: Vec<ShapeJob> = jobs.by_ref().take(chunk_len).collect();
            if chunk.is_empty() {
                break;
            }
            chunks.push(chunk);
        }

        let chunk_count = chunks.len();
        let (reply, replies) = mpsc::channel();
        let mut chunks = chunks.into_iter().enumerate();
        let (_, local) = chunks.next().expect("a non-empty batch has a first chunk");
        for ((chunk, jobs), &worker) in chunks.zip(&ready) {
            self.workers[worker].send(Message::Shape {
                generation: self.generation,
                chunk,
                jobs,
                reply: reply.clone(),
            });
        }
        drop(reply);

        let mut results: Vec<Vec<Option<LayoutLine>>> = Vec::new();
        results.resize_with(chunk_count, Vec::new);
        results[0] = shape_all(main, &local);
        for (chunk, shaped) in replies.iter() {
            results[chunk] = match shaped {
                Ok(shaped) => shaped,
                Err(jobs) => {
                    log::warn!("a shaping worker had stale fonts; shaping its lines here");
                    shape_all(main, &jobs)
                }
            };
        }
        results.into_iter().flatten().collect()
    }

    fn start_workers(&mut self, font_system: &FontSystem) {
        if !self.workers.is_empty() {
            return;
        }
        let snapshot = self.snapshot(font_system);
        for ix in 0..self.worker_count {
            let (messages, inbox) = mpsc::channel();
            let ready_generation = Arc::new(AtomicU64::new(NOT_READY));
            let thread = std::thread::Builder::new()
                .name(format!("gpui-shaping-{ix}"))
                .spawn({
                    let ready_generation = ready_generation.clone();
                    move || run_worker(inbox, ready_generation)
                });
            let Ok(thread) = thread else {
                log::warn!("failed to start a text shaping thread; shaping on the calling thread");
                break;
            };
            let worker = Worker {
                messages: Some(messages),
                ready_generation,
                thread: Some(thread),
            };
            worker.send(Message::Rebuild(snapshot.clone()));
            self.workers.push(worker);
        }
        if self.workers.is_empty() {
            self.worker_count = 0;
        }
    }

    fn snapshot(&self, font_system: &FontSystem) -> Arc<FontSnapshot> {
        Arc::new(FontSnapshot {
            generation: self.generation,
            locale: font_system.locale().to_owned(),
            db: font_system.db().clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn wait_until_ready(&self) {
        for worker in &self.workers {
            while worker.ready_generation.load(Ordering::Acquire) != self.generation {
                std::thread::yield_now();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn started_workers(&self) -> usize {
        self.workers.len()
    }
}

impl Worker {
    fn send(&self, message: Message) {
        if let Some(messages) = &self.messages {
            let _ = messages.send(message);
        }
    }
}

impl Drop for ShapingPool {
    fn drop(&mut self) {
        for worker in &mut self.workers {
            worker.messages = None;
        }
        for worker in &mut self.workers {
            if let Some(thread) = worker.thread.take() {
                let _ = thread.join();
            }
        }
    }
}

fn shape_all(shaper: &mut Shaper, jobs: &[ShapeJob]) -> Vec<Option<LayoutLine>> {
    jobs.iter()
        .map(|job| shaper.shape(&job.text, &job.attrs, job.font_size))
        .collect()
}

fn run_worker(inbox: Receiver<Message>, ready_generation: Arc<AtomicU64>) {
    let mut shaper: Option<(u64, Shaper)> = None;
    for message in inbox {
        match message {
            Message::Rebuild(snapshot) => {
                let font_system =
                    FontSystem::new_with_locale_and_db(snapshot.locale.clone(), snapshot.db.clone());
                shaper = Some((snapshot.generation, Shaper::new(font_system)));
                ready_generation.store(snapshot.generation, Ordering::Release);
            }
            Message::Shape {
                generation,
                chunk,
                jobs,
                reply,
            } => {
                let shaped = match &mut shaper {
                    Some((current, shaper)) if *current == generation => Ok(shape_all(shaper, &jobs)),
                    _ => Err(jobs),
                };
                let _ = reply.send((chunk, shaped));
            }
        }
    }
}
