use crate::DeviceErrorState;
use anyhow::{Context as _, Result};
use ash::vk;
use gpui::{VideoFrameData, VideoPixelFormat, VideoPlane, VideoUpload, VideoUploads};
use gpui_util::ResultExt as _;
use parking_lot::Mutex;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

/// The next frame, the shown one, and one or two the GPU still copies from.
const MAX_BUFFERS: usize = 4;
const READ_LIMIT: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlaneLayout {
    offset: usize,
    stride: usize,
    size: wgpu::Extent3d,
}

impl PlaneLayout {
    fn bytes(&self) -> usize {
        self.stride * self.size.height as usize
    }
}

type FrameLayout = [Option<PlaneLayout>; 3];

fn frame_layout(format: VideoPixelFormat, width: u32, height: u32) -> (FrameLayout, usize) {
    let (chroma_width, chroma_height) = format.chroma_size(width, height);
    let sample = if format.is_10bit() { 2 } else { 1 };
    let planes = if format.is_rgba() {
        [Some((width, height, 4)), None, None]
    } else if format.is_biplanar() {
        let chroma = Some((chroma_width, chroma_height, 2 * sample));
        [Some((width, height, sample)), chroma, None]
    } else {
        let chroma = Some((chroma_width, chroma_height, sample));
        [Some((width, height, sample)), chroma, chroma]
    };
    let mut end = 0;
    let layout = planes.map(|plane| {
        plane.map(|(width, height, texel_bytes)| {
            let plane = PlaneLayout {
                offset: end,
                stride: (width as usize * texel_bytes)
                    .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            };
            end += plane.bytes();
            plane
        })
    });
    (layout, end)
}

/// A buffer with memory of our own, mapped for as long as it lives.
///
/// wgpu frees its own buffers at once when the device is lost, also while another thread writes into them.
struct HostBuffer {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    start: NonNull<u8>,
    bytes: usize,
}

// SAFETY: Vulkan handles have no thread affinity, and only `&mut` gives access to the mapped memory.
unsafe impl Send for HostBuffer {}
// SAFETY: as above.
unsafe impl Sync for HostBuffer {}

impl HostBuffer {
    fn new(device: &wgpu::Device, bytes: usize) -> Result<Self> {
        // SAFETY: the handles are only used to create objects of our own.
        let hal = unsafe { device.as_hal::<wgpu::hal::api::Vulkan>() }.context("not Vulkan")?;
        let raw = hal.raw_device().clone();
        // SAFETY: the physical device belongs to this instance.
        let memory_types = unsafe {
            let instance = hal.shared_instance().raw_instance();
            instance.get_physical_device_memory_properties(hal.raw_physical_device())
        };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let on_the_card = host | vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let mut error = None;
        for wanted in [on_the_card, host] {
            match Self::in_memory(&raw, bytes, wanted, &memory_types) {
                Ok(Some(buffer)) => return Ok(buffer),
                Ok(None) => {}
                Err(failure) => error = Some(failure),
            }
        }
        match error {
            Some(error) => Err(error).context("allocating a video upload buffer"),
            None => anyhow::bail!("no memory both sides can reach"),
        }
    }

    /// `None` without memory of the `wanted` kind. A buffer can be bound only once, so each try makes its own.
    fn in_memory(
        device: &ash::Device,
        bytes: usize,
        wanted: vk::MemoryPropertyFlags,
        memory_types: &vk::PhysicalDeviceMemoryProperties,
    ) -> Result<Option<Self>, vk::Result> {
        let info = vk::BufferCreateInfo::default()
            .size(bytes as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `info` is complete, and every object made here is destroyed on failure.
        unsafe {
            let buffer = device.create_buffer(&info, None)?;
            let needed = device.get_buffer_memory_requirements(buffer);
            let types = memory_types.memory_types_as_slice().iter().enumerate();
            let kind = types.into_iter().find(|(index, kind)| {
                needed.memory_type_bits & (1 << index) != 0 && kind.property_flags.contains(wanted)
            });
            let Some((index, _)) = kind else {
                device.destroy_buffer(buffer, None);
                return Ok(None);
            };
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needed.size)
                .memory_type_index(index as u32);
            let memory = device
                .allocate_memory(&info, None)
                .inspect_err(|_| device.destroy_buffer(buffer, None))?;
            let start = device
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .and_then(|start| {
                    NonNull::new(start.cast()).ok_or(vk::Result::ERROR_MEMORY_MAP_FAILED)
                })
                .and_then(|start| {
                    device.bind_buffer_memory(buffer, memory, 0)?;
                    Ok(start)
                })
                .inspect_err(|_| {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                })?;
            Ok(Some(Self {
                device: device.clone(),
                buffer,
                memory,
                start,
                bytes,
            }))
        }
    }
}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        // SAFETY: the last user is gone, and the device is alive: whoever holds a buffer outside of wgpu holds the
        // device too, and wgpu lets go of its own before it destroys the device.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

#[derive(Default)]
struct Buffers {
    free: Vec<HostBuffer>,
    /// Free or handed out.
    live: usize,
    /// Buffers of any other size are not taken back.
    wanted_bytes: usize,
    /// The size that couldn't be made, not tried again until the buffers are cleared or another size works.
    refused_bytes: usize,
}

/// A buffer that goes back to the free ones when neither its frame nor the GPU needs it any more.
struct Slot {
    buffer: Option<HostBuffer>,
    buffers: Arc<Mutex<Buffers>>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else {
            return;
        };
        let mut buffers = self.buffers.lock();
        if buffer.bytes == buffers.wanted_bytes {
            buffers.free.push(buffer);
        } else {
            buffers.live -= 1;
        }
    }
}

/// Mapped buffers of one device that video is decoded into.
pub(crate) struct WgpuVideoUploads {
    buffers: Arc<Mutex<Buffers>>,
    queue: Arc<wgpu::Queue>,
    errors: Arc<DeviceErrorState>,
    device: Arc<wgpu::Device>,
}

impl std::fmt::Debug for WgpuVideoUploads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuVideoUploads").finish_non_exhaustive()
    }
}

impl WgpuVideoUploads {
    pub(crate) fn new(
        device: &Arc<wgpu::Device>,
        queue: &Arc<wgpu::Queue>,
        errors: &Arc<DeviceErrorState>,
    ) -> Self {
        Self {
            buffers: Arc::default(),
            queue: Arc::clone(queue),
            errors: Arc::clone(errors),
            device: Arc::clone(device),
        }
    }

    fn free_or_new(&self, bytes: usize) -> Option<Slot> {
        let mut buffers = self.buffers.lock();
        buffers.wanted_bytes = bytes;
        let outdated = buffers.free.extract_if(.., |buffer| buffer.bytes != bytes);
        let outdated = outdated.count();
        buffers.live -= outdated;
        let buffer = match buffers.free.pop() {
            Some(buffer) => buffer,
            None if buffers.live < MAX_BUFFERS && buffers.refused_bytes != bytes => {
                buffers.refused_bytes = bytes;
                let buffer = HostBuffer::new(&self.device, bytes).log_err()?;
                buffers.refused_bytes = 0;
                buffers.live += 1;
                buffer
            }
            None => return None,
        };
        Some(Slot {
            buffer: Some(buffer),
            buffers: Arc::clone(&self.buffers),
        })
    }
}

impl VideoUploads for WgpuVideoUploads {
    fn take(
        &self,
        format: VideoPixelFormat,
        width: u32,
        height: u32,
    ) -> Option<Box<dyn VideoUpload>> {
        let (layout, bytes) = frame_layout(format, width, height);
        if bytes == 0 || bytes as u64 > self.device.limits().max_buffer_size {
            return None;
        }
        if self.errors.device_lost() {
            return None;
        }
        let slot = self.free_or_new(bytes).or_else(|| {
            // wgpu only lets go of a buffer when it is asked whether the GPU is done with it.
            self.device.poll(wgpu::PollType::Poll).ok()?;
            self.free_or_new(bytes)
        })?;
        Some(Box::new(WgpuVideoUpload {
            slot: Arc::new(slot),
            shape: (format, width, height),
            layout,
            queue: Arc::clone(&self.queue),
            device: Arc::clone(&self.device),
        }))
    }

    fn clear(&self) {
        let freed = {
            let mut buffers = self.buffers.lock();
            buffers.wanted_bytes = 0;
            buffers.refused_bytes = 0;
            buffers.live -= buffers.free.len();
            std::mem::take(&mut buffers.free)
        };
        drop(freed);
    }
}

impl Drop for WgpuVideoUploads {
    fn drop(&mut self) {
        self.clear();
    }
}

pub(crate) struct WgpuVideoUpload {
    slot: Arc<Slot>,
    shape: (VideoPixelFormat, u32, u32),
    layout: FrameLayout,
    queue: Arc<wgpu::Queue>,
    /// Dropped after `slot`, whose memory belongs to it.
    device: Arc<wgpu::Device>,
}

impl std::fmt::Debug for WgpuVideoUpload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuVideoUpload")
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl WgpuVideoUpload {
    pub(crate) fn fits(&self, uploads: &WgpuVideoUploads, frame: &VideoFrameData) -> bool {
        Arc::ptr_eq(&self.device, &uploads.device)
            && self.shape == (frame.format, frame.width, frame.height)
    }

    /// The buffer for commands of one submission. wgpu keeps the slot until the GPU has finished them.
    fn for_commands(&self) -> Option<wgpu::Buffer> {
        let buffer = self.slot.buffer.as_ref()?;
        let slot = Arc::clone(&self.slot);
        let in_use = Box::new(move || drop(slot));
        // SAFETY: made on this device with this size and use, written, and kept alive by `in_use`.
        unsafe {
            let hal = wgpu::hal::vulkan::Buffer::from_raw_externally_owned(buffer.buffer, in_use);
            let buffer = self
                .device
                .create_buffer_from_hal::<wgpu::hal::api::Vulkan>(
                    hal,
                    &wgpu::BufferDescriptor {
                        label: Some("video_upload"),
                        size: buffer.bytes as u64,
                        usage: wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    },
                );
            Some(buffer)
        }
    }

    pub(crate) fn copy_to(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        textures: [Option<&wgpu::Texture>; 3],
    ) {
        let Some(buffer) = self.for_commands() else {
            return;
        };
        for (plane, texture) in self.layout.iter().zip(textures) {
            let (Some(plane), Some(texture)) = (plane, texture) else {
                continue;
            };
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: plane.offset as u64,
                        bytes_per_row: Some(plane.stride as u32),
                        rows_per_image: None,
                    },
                },
                texture.as_image_copy(),
                plane.size,
            );
        }
    }
}

impl VideoUpload for WgpuVideoUpload {
    fn planes_mut(&mut self) -> [Option<(&mut [u8], u32)>; 3] {
        // Shared once the GPU may read it.
        let slot = Arc::get_mut(&mut self.slot);
        let Some(buffer) = slot.and_then(|slot| slot.buffer.as_mut()) else {
            return [None, None, None];
        };
        // SAFETY: mapped as long as the buffer lives, `bytes` long and borrowed through `self`.
        let mut rest =
            unsafe { std::slice::from_raw_parts_mut(buffer.start.as_ptr(), buffer.bytes) };
        self.layout.map(|plane| {
            let plane = plane?;
            let (bytes, after) = std::mem::take(&mut rest).split_at_mut(plane.bytes());
            rest = after;
            Some((bytes, plane.stride as u32))
        })
    }

    fn read(&self) -> Option<[Option<VideoPlane>; 3]> {
        let written = self.for_commands()?;
        let readable = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("video_upload_read"),
            size: written.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("video_upload_read"),
            });
        encoder.copy_buffer_to_buffer(&written, 0, &readable, 0, None);
        drop(written);
        let submitted = self.queue.submit([encoder.finish()]);
        let (sender, mapped) = std::sync::mpsc::channel();
        readable.map_async(wgpu::MapMode::Read, .., move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: submitted,
                timeout: Some(READ_LIMIT),
            })
            .ok()?;
        mapped.try_recv().ok()?.ok()?;
        let bytes = readable.get_mapped_range(..).ok()?;
        Some(self.layout.map(|plane| {
            let plane = plane?;
            Some(VideoPlane {
                bytes: bytes[plane.offset..plane.offset + plane.bytes()].to_vec(),
                stride: plane.stride as u32,
            })
        }))
    }
}
