use crate::directx_renderer::{dxgi_texel_bytes, video_plane_dxgi_formats};
use anyhow::{Context as _, Result};
use gpui::{VideoFrameData, VideoPixelFormat, VideoPlane, VideoUpload, VideoUploads};
use gpui_util::ResultExt as _;
use parking_lot::Mutex;
use std::ptr::NonNull;
use std::sync::{Arc, OnceLock};
use std::thread::ThreadId;
use windows::Win32::Graphics::{
    Direct3D11::{
        D3D11_CPU_ACCESS_FLAG, D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_MAP,
        D3D11_MAP_FLAG, D3D11_MAP_FLAG_DO_NOT_WAIT, D3D11_MAP_READ, D3D11_MAP_WRITE,
        D3D11_MAPPED_SUBRESOURCE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING, ID3D11Device,
        ID3D11DeviceContext, ID3D11Texture2D,
    },
    Dxgi::{
        Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC},
        DXGI_ERROR_WAS_STILL_DRAWING,
    },
};

/// The next frame, the shown one, and one or two the GPU still copies from.
const MAX_BUFFERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    format: VideoPixelFormat,
    width: u32,
    height: u32,
}

impl Shape {
    fn planes(self) -> [Option<(u32, u32, DXGI_FORMAT)>; 3] {
        let (first, second, third) = video_plane_dxgi_formats(self.format);
        let (chroma_width, chroma_height) = self.format.chroma_size(self.width, self.height);
        let chroma = |format| (chroma_width, chroma_height, format);
        [
            Some((self.width, self.height, first)),
            second.map(chroma),
            third.map(chroma),
        ]
    }
}

struct MappedPlane {
    start: NonNull<u8>,
    bytes: usize,
    stride: u32,
}

// SAFETY: mapped memory may be written from any thread, and only `&mut` gives access to it.
unsafe impl Send for MappedPlane {}
// SAFETY: as above.
unsafe impl Sync for MappedPlane {}

type MappedPlanes = [Option<MappedPlane>; 3];

struct Staging {
    shape: Shape,
    textures: [Option<ID3D11Texture2D>; 3],
}

impl Staging {
    fn new(device: &ID3D11Device, shape: Shape, access: D3D11_CPU_ACCESS_FLAG) -> Result<Self> {
        let mut textures = [None, None, None];
        for (texture, plane) in textures.iter_mut().zip(shape.planes()) {
            let Some((width, height, format)) = plane else {
                continue;
            };
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: access.0 as u32,
                MiscFlags: 0,
            };
            // SAFETY: both pointers are valid for the call.
            unsafe { device.CreateTexture2D(&desc, None, Some(texture)) }?;
        }
        Ok(Self { shape, textures })
    }

    /// `None` while the GPU still uses the textures, if `flags` say not to wait for it.
    fn map(
        &self,
        context: &ID3D11DeviceContext,
        access: D3D11_MAP,
        flags: D3D11_MAP_FLAG,
    ) -> Result<Option<MappedPlanes>> {
        let mut planes = [None, None, None];
        for ((plane, texture), layout) in planes
            .iter_mut()
            .zip(&self.textures)
            .zip(self.shape.planes())
        {
            let (Some(texture), Some((width, height, format))) = (texture, layout) else {
                continue;
            };
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            // SAFETY: a staging texture of our own, on the thread that owns the immediate context.
            let result =
                unsafe { context.Map(texture, 0, access, flags.0 as u32, Some(&mut mapped)) };
            let start = result.and_then(|()| {
                NonNull::new(mapped.pData.cast::<u8>()).ok_or_else(windows::core::Error::empty)
            });
            match start {
                Ok(start) => {
                    let row = width as usize * dxgi_texel_bytes(format) as usize;
                    *plane = Some(MappedPlane {
                        start,
                        bytes: mapped.RowPitch as usize * (height as usize - 1) + row,
                        stride: mapped.RowPitch,
                    });
                }
                Err(error) => {
                    self.unmap(context, &planes);
                    if error.code() == DXGI_ERROR_WAS_STILL_DRAWING {
                        return Ok(None);
                    }
                    return Err(error).context("mapping a video upload texture");
                }
            }
        }
        Ok(Some(planes))
    }

    fn unmap(&self, context: &ID3D11DeviceContext, planes: &MappedPlanes) {
        for (texture, plane) in self.textures.iter().zip(planes) {
            if let (Some(texture), Some(_)) = (texture, plane) {
                // SAFETY: mapped by `map`, on the thread that owns the immediate context.
                unsafe { context.Unmap(texture, 0) };
            }
        }
    }
}

#[derive(Default)]
struct Buffers {
    wanted: Option<Shape>,
    free: Vec<(Staging, MappedPlanes)>,
    /// Drawn from, so the next `map_buffers` maps them again.
    drawn: Vec<Staging>,
    /// Still mapped, but no longer needed.
    retired: Vec<(Staging, MappedPlanes)>,
    /// Free, drawn or handed out.
    live: usize,
    /// Couldn't be made or mapped, so not tried again until another shape is wanted.
    refused: bool,
}

impl Buffers {
    fn want(&mut self, shape: Option<Shape>) {
        if self.wanted != shape {
            self.wanted = shape;
            self.refused = false;
            self.live -= self.free.len();
            self.retired.append(&mut self.free);
        }
    }
}

/// Staging textures of one device that video is decoded into.
///
/// Only the window's thread may map and unmap them, so each drawn frame maps those the next frames need.
#[derive(Clone)]
pub(crate) struct D3D11VideoUploads(Arc<Pool>);

struct Pool {
    device: ID3D11Device,
    /// Used on `window_thread` only.
    context: ID3D11DeviceContext,
    window_thread: OnceLock<ThreadId>,
    buffers: Mutex<Buffers>,
}

impl std::fmt::Debug for D3D11VideoUploads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3D11VideoUploads").finish_non_exhaustive()
    }
}

impl D3D11VideoUploads {
    pub(crate) fn new(device: &ID3D11Device, context: &ID3D11DeviceContext) -> Self {
        Self(Arc::new(Pool {
            device: device.clone(),
            context: context.clone(),
            window_thread: OnceLock::new(),
            buffers: Mutex::default(),
        }))
    }

    pub(crate) fn map_buffers(&self) {
        let Pool {
            device,
            context,
            window_thread,
            ..
        } = &*self.0;
        window_thread.get_or_init(|| std::thread::current().id());
        let map = |staging: &Staging| {
            let mapped = staging.map(context, D3D11_MAP_WRITE, D3D11_MAP_FLAG_DO_NOT_WAIT);
            mapped.log_err()
        };
        let mut buffers = self.0.buffers.lock();
        for (staging, planes) in buffers.retired.drain(..) {
            staging.unmap(context, &planes);
        }
        for staging in std::mem::take(&mut buffers.drawn) {
            let mapped = if buffers.wanted == Some(staging.shape) {
                map(&staging)
            } else {
                None
            };
            match mapped {
                Some(Some(planes)) => buffers.free.push((staging, planes)),
                Some(None) => buffers.drawn.push(staging),
                None => buffers.live -= 1,
            }
        }
        if let Some(shape) = buffers.wanted
            && buffers.free.is_empty()
            && buffers.live < MAX_BUFFERS
            && !buffers.refused
        {
            let staging = Staging::new(device, shape, D3D11_CPU_ACCESS_WRITE).log_err();
            let mapped = staging.and_then(|staging| Some((map(&staging)?, staging)));
            buffers.refused = mapped.is_none();
            if let Some((Some(planes), staging)) = mapped {
                buffers.live += 1;
                buffers.free.push((staging, planes));
            }
        }
    }
}

impl VideoUploads for D3D11VideoUploads {
    fn take(
        &self,
        format: VideoPixelFormat,
        width: u32,
        height: u32,
    ) -> Option<Box<dyn VideoUpload>> {
        if width == 0 || height == 0 {
            return None;
        }
        let mut buffers = self.0.buffers.lock();
        buffers.want(Some(Shape {
            format,
            width,
            height,
        }));
        let (staging, planes) = buffers.free.pop()?;
        Some(Box::new(D3D11VideoUpload {
            uploads: self.clone(),
            staging: Some(staging),
            planes: Mutex::new(Some(planes)),
        }))
    }

    fn clear(&self) {
        self.0.buffers.lock().want(None);
    }
}

pub(crate) struct D3D11VideoUpload {
    uploads: D3D11VideoUploads,
    /// `None` only while dropping.
    staging: Option<Staging>,
    /// `None` once the GPU may read the textures.
    planes: Mutex<Option<MappedPlanes>>,
}

impl std::fmt::Debug for D3D11VideoUpload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D3D11VideoUpload").finish_non_exhaustive()
    }
}

impl D3D11VideoUpload {
    pub(crate) fn fits(&self, uploads: &D3D11VideoUploads, frame: &VideoFrameData) -> bool {
        let shape = Shape {
            format: frame.format,
            width: frame.width,
            height: frame.height,
        };
        Arc::ptr_eq(&self.uploads.0, &uploads.0)
            && self.staging.as_ref().is_some_and(|own| own.shape == shape)
    }

    pub(crate) fn copy_to(&self, targets: [Option<&ID3D11Texture2D>; 3]) {
        let Some(staging) = &self.staging else {
            return;
        };
        let context = &self.uploads.0.context;
        if let Some(planes) = self.planes.lock().take() {
            staging.unmap(context, &planes);
        }
        for (source, target) in staging.textures.iter().zip(targets) {
            if let (Some(source), Some(target)) = (source, target) {
                // SAFETY: both textures are alive, unmapped and of the same size and format.
                unsafe { context.CopyResource(target, source) };
            }
        }
    }
}

impl VideoUpload for D3D11VideoUpload {
    fn planes_mut(&mut self) -> [Option<(&mut [u8], u32)>; 3] {
        let Some(planes) = self.planes.get_mut() else {
            return [None, None, None];
        };
        planes.each_mut().map(|plane| {
            let plane = plane.as_mut()?;
            // SAFETY: mapped, `bytes` long and borrowed through `self` until it is unmapped, which takes it out.
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(plane.start.as_ptr(), plane.bytes) };
            Some((bytes, plane.stride))
        })
    }

    fn read(&self) -> Option<[Option<VideoPlane>; 3]> {
        let Pool {
            device, context, ..
        } = &*self.uploads.0;
        if self.uploads.0.window_thread.get() != Some(&std::thread::current().id()) {
            return None;
        }
        let shape = self.staging.as_ref()?.shape;
        let readable = Staging::new(device, shape, D3D11_CPU_ACCESS_READ).log_err()?;
        self.copy_to(readable.textures.each_ref().map(Option::as_ref));
        let wait = D3D11_MAP_FLAG::default();
        let mapped = readable.map(context, D3D11_MAP_READ, wait).log_err()??;
        let planes = mapped.each_ref().map(|plane| {
            let plane = plane.as_ref()?;
            // SAFETY: mapped for reading, and `bytes` long.
            let bytes = unsafe { std::slice::from_raw_parts(plane.start.as_ptr(), plane.bytes) };
            Some(VideoPlane {
                bytes: bytes.to_vec(),
                stride: plane.stride,
            })
        });
        readable.unmap(context, &mapped);
        Some(planes)
    }
}

impl Drop for D3D11VideoUpload {
    fn drop(&mut self) {
        let Some(staging) = self.staging.take() else {
            return;
        };
        let mut buffers = self.uploads.0.buffers.lock();
        match self.planes.get_mut().take() {
            None => buffers.drawn.push(staging),
            Some(planes) if buffers.wanted == Some(staging.shape) => {
                buffers.free.push((staging, planes));
            }
            Some(planes) => {
                buffers.live -= 1;
                buffers.retired.push((staging, planes));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::{
        Foundation::HMODULE,
        Graphics::{
            Direct3D::D3D_DRIVER_TYPE_WARP,
            Direct3D11::{D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice},
        },
    };

    const FORMAT: VideoPixelFormat = VideoPixelFormat::P010Le;
    const SIZE: (u32, u32) = (130, 72);

    fn warp_device() -> (ID3D11Device, ID3D11DeviceContext) {
        let (mut device, mut context) = (None, None);
        // SAFETY: every pointer is valid for the call.
        unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_WARP,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
        }
        .expect("WARP is part of Windows");
        (device.unwrap(), context.unwrap())
    }

    fn pixels(upload: &dyn VideoUpload) -> Vec<Vec<u8>> {
        let planes = upload.read().expect("the device is there");
        let rows = |plane: VideoPlane| {
            let rows = plane.bytes.chunks(plane.stride as usize);
            rows.flat_map(|row| row[..SIZE.0 as usize * 2].to_vec())
                .collect()
        };
        planes.into_iter().flatten().map(rows).collect()
    }

    fn fill(upload: &mut Box<dyn VideoUpload>, seed: usize) -> Vec<Vec<u8>> {
        let row_bytes = SIZE.0 as usize * 2;
        let planes = upload.planes_mut().into_iter().flatten().enumerate();
        planes
            .map(|(plane, (bytes, stride))| {
                let rows = bytes.chunks_mut(stride as usize).enumerate();
                rows.flat_map(|(y, row)| {
                    for (x, byte) in row[..row_bytes].iter_mut().enumerate() {
                        *byte = (x * 7 + y * 3 + plane * 50 + seed * 40) as u8;
                    }
                    row[..row_bytes].to_vec()
                })
                .collect()
            })
            .collect()
    }

    #[test]
    fn frames_written_on_another_thread_arrive_whole_and_buffers_are_not_shared() {
        let recovered_on_the_vsync_thread = std::thread::spawn(|| {
            let (device, context) = warp_device();
            D3D11VideoUploads::new(&device, &context)
        });
        let uploads = recovered_on_the_vsync_thread.join().unwrap();
        let take = || uploads.take(FORMAT, SIZE.0, SIZE.1);

        assert!(
            take().is_none(),
            "nothing is mapped before a frame is drawn"
        );
        let mut frames = Vec::new();
        for seed in 0..10 {
            uploads.map_buffers();
            let Some(mut upload) = take() else {
                break;
            };
            let filled = std::thread::spawn(move || {
                let written = fill(&mut upload, seed);
                (upload, written)
            });
            frames.push(filled.join().unwrap());
        }
        assert_eq!(frames.len(), MAX_BUFFERS);
        for (upload, written) in &frames {
            assert_eq!(&pixels(&**upload), written);
        }

        frames.remove(0);
        for seed in 20..24 {
            uploads.map_buffers();
            let mut upload = take().expect("the dropped frame's buffer");
            let written = fill(&mut upload, seed);
            assert_eq!(pixels(&*upload), written);
        }
        for (upload, written) in &frames {
            assert_eq!(&pixels(&**upload), written);
        }

        uploads.clear();
        frames.clear();
        uploads.map_buffers();
        let buffers = uploads.0.buffers.lock();
        assert_eq!(buffers.live, 0);
        assert!(buffers.free.is_empty() && buffers.drawn.is_empty() && buffers.retired.is_empty());
    }

    #[test]
    fn a_shape_the_device_refuses_is_tried_once_and_others_still_work() {
        let (device, context) = warp_device();
        let uploads = D3D11VideoUploads::new(&device, &context);
        let too_wide = 1 << 31;
        for _ in 0..3 {
            assert!(uploads.take(FORMAT, too_wide, SIZE.1).is_none());
            uploads.map_buffers();
            assert!(uploads.0.buffers.lock().refused);
        }
        uploads.take(FORMAT, SIZE.0, SIZE.1);
        uploads.map_buffers();
        assert!(uploads.take(FORMAT, SIZE.0, SIZE.1).is_some());
    }

    #[test]
    fn a_decoder_can_finish_writing_after_its_window_is_gone() {
        let (device, context) = warp_device();
        let uploads = D3D11VideoUploads::new(&device, &context);
        uploads.take(FORMAT, SIZE.0, SIZE.1);
        uploads.map_buffers();
        let mut upload = uploads.take(FORMAT, SIZE.0, SIZE.1).expect("a buffer");
        uploads.clear();
        uploads.map_buffers();
        drop((uploads, context, device));
        let decoder = std::thread::spawn(move || fill(&mut upload, 1).len());
        assert_eq!(decoder.join().unwrap(), 2);
    }
}
