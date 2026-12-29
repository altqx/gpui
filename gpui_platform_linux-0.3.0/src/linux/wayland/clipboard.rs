use std::{
    cell::Cell,
    fs::File,
    io::{ErrorKind, Write},
    os::fd::{AsRawFd, BorrowedFd, OwnedFd},
    time::Duration,
};

use calloop::{LoopHandle, PostAction};
use filedescriptor::Pipe;
use strum::IntoEnumIterator;
use wayland_client::{Connection, protocol::wl_data_offer::WlDataOffer};
use wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1;

use crate::linux::platform::{PIPE_READ_TIMEOUT, read_fd_with_timeout};
use gpui::{ClipboardEntry, ClipboardItem, Image, ImageFormat, hash};

const UNRESPONSIVE_OWNER_TIMEOUT: Duration = Duration::from_millis(100);

/// Text mime types that we'll offer to other programs.
pub(crate) const TEXT_MIME_TYPES: [&str; 3] =
    ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
pub(crate) const FILE_LIST_MIME_TYPE: &str = "text/uri-list";

/// Text mime types that we'll accept from other programs.
pub(crate) const ALLOWED_TEXT_MIME_TYPES: [&str; 2] = ["text/plain;charset=utf-8", "UTF8_STRING"];

/// The mime types that `item` can be pasted as, best first.
pub(crate) fn offered_mime_types(item: &ClipboardItem) -> Vec<&'static str> {
    let mut mime_types = images(item)
        .map(|image| image.format.mime_type())
        .collect::<Vec<_>>();
    if item.text().is_some() || mime_types.is_empty() {
        mime_types.extend(TEXT_MIME_TYPES);
    }
    mime_types
}

fn bytes_as(item: &ClipboardItem, mime_type: &str) -> Option<Vec<u8>> {
    if TEXT_MIME_TYPES.contains(&mime_type) {
        return item.text().map(String::into_bytes);
    }
    images(item)
        .find(|image| image.format.mime_type() == mime_type)
        .map(|image| image.bytes.clone())
}

fn images(item: &ClipboardItem) -> impl Iterator<Item = &Image> {
    item.entries().iter().filter_map(|entry| match entry {
        ClipboardEntry::Image(image) => Some(image),
        _ => None,
    })
}

pub(crate) struct Clipboard {
    connection: Connection,
    loop_handle: LoopHandle<'static, ()>,
    self_mime: String,

    // Internal clipboard
    contents: Option<ClipboardItem>,
    primary_contents: Option<ClipboardItem>,

    // External clipboard
    cached_read: Option<ClipboardItem>,
    current_offer: Option<DataOffer<WlDataOffer>>,
    cached_primary_read: Option<ClipboardItem>,
    current_primary_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>,
}

pub(crate) trait ReceiveData {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>);
}

impl ReceiveData for WlDataOffer {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

impl ReceiveData for ZwpPrimarySelectionOfferV1 {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

#[derive(Clone, Debug)]
/// Wrapper for `WlDataOffer` and `ZwpPrimarySelectionOfferV1`, used to help track mime types.
pub(crate) struct DataOffer<T: ReceiveData> {
    pub inner: T,
    mime_types: Vec<String>,
    last_read_failed: Cell<bool>,
}

impl<T: ReceiveData> DataOffer<T> {
    pub fn new(offer: T) -> Self {
        Self {
            inner: offer,
            mime_types: Vec::new(),
            last_read_failed: Cell::new(false),
        }
    }

    pub fn add_mime_type(&mut self, mime_type: String) {
        self.mime_types.push(mime_type)
    }

    fn has_mime_type(&self, mime_type: &str) -> bool {
        self.mime_types.iter().any(|t| t == mime_type)
    }

    fn read_bytes(&self, connection: &Connection, mime_type: &str) -> Option<Vec<u8>> {
        let pipe = Pipe::new().unwrap();
        self.inner.receive_data(mime_type.to_string(), unsafe {
            BorrowedFd::borrow_raw(pipe.write.as_raw_fd())
        });
        let fd = pipe.read;
        drop(pipe.write);

        connection.flush().unwrap();

        let timeout = if self.last_read_failed.get() {
            UNRESPONSIVE_OWNER_TIMEOUT
        } else {
            PIPE_READ_TIMEOUT
        };
        let result = read_fd_with_timeout(fd, timeout);
        self.last_read_failed.set(result.is_err());
        match result {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                log::error!("error reading clipboard pipe: {err:?}");
                None
            }
        }
    }

    fn read_text(&self, connection: &Connection) -> Option<ClipboardItem> {
        let mime_type = self.mime_types.iter().find(|&mime_type| {
            ALLOWED_TEXT_MIME_TYPES
                .iter()
                .any(|&allowed| allowed == mime_type)
        })?;
        let bytes = self.read_bytes(connection, mime_type)?;
        let text_content = match String::from_utf8(bytes) {
            Ok(content) => content,
            Err(e) => {
                log::error!("Failed to convert clipboard content to UTF-8: {}", e);
                return None;
            }
        };

        // Normalize the text to unix line endings, otherwise
        // copying from eg: firefox inserts a lot of blank
        // lines, and that is super annoying.
        let result = text_content.replace("\r\n", "\n");
        Some(ClipboardItem::new_string(result))
    }

    fn read_image(&self, connection: &Connection) -> Option<ClipboardItem> {
        for format in ImageFormat::iter() {
            let mime_type = format.mime_type();
            if !self.has_mime_type(mime_type) {
                continue;
            }

            if let Some(bytes) = self.read_bytes(connection, mime_type) {
                let id = hash(&bytes);
                return Some(ClipboardItem {
                    entries: vec![ClipboardEntry::Image(Image { format, bytes, id })],
                });
            }
        }
        None
    }
}

impl Clipboard {
    pub fn new(connection: Connection, loop_handle: LoopHandle<'static, ()>) -> Self {
        Self {
            connection,
            loop_handle,
            self_mime: format!("gpui/{}", uuid::Uuid::new_v4()),

            contents: None,
            primary_contents: None,

            cached_read: None,
            current_offer: None,
            cached_primary_read: None,
            current_primary_offer: None,
        }
    }

    pub fn set(&mut self, item: ClipboardItem) {
        self.contents = Some(item);
    }

    pub fn set_primary(&mut self, item: ClipboardItem) {
        self.primary_contents = Some(item);
    }

    pub fn set_offer(&mut self, data_offer: Option<DataOffer<WlDataOffer>>) {
        self.cached_read = None;
        self.current_offer = data_offer;
    }

    pub fn set_primary_offer(&mut self, data_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>) {
        self.cached_primary_read = None;
        self.current_primary_offer = data_offer;
    }

    pub fn self_mime(&self) -> String {
        self.self_mime.clone()
    }

    pub fn send(&self, mime_type: String, fd: OwnedFd) {
        if let Some(bytes) = self
            .contents
            .as_ref()
            .and_then(|contents| bytes_as(contents, &mime_type))
        {
            self.send_bytes(fd, bytes);
        }
    }

    pub fn send_primary(&self, mime_type: String, fd: OwnedFd) {
        if let Some(bytes) = self
            .primary_contents
            .as_ref()
            .and_then(|contents| bytes_as(contents, &mime_type))
        {
            self.send_bytes(fd, bytes);
        }
    }

    pub fn read(&mut self) -> Option<ClipboardItem> {
        let offer = self.current_offer.as_ref()?;
        if let Some(cached) = self.cached_read.clone() {
            return Some(cached);
        }

        if offer.has_mime_type(&self.self_mime) {
            return self.contents.clone();
        }

        let item = offer
            .read_text(&self.connection)
            .or_else(|| offer.read_image(&self.connection))?;

        self.cached_read = Some(item.clone());
        Some(item)
    }

    pub fn read_primary(&mut self) -> Option<ClipboardItem> {
        let offer = self.current_primary_offer.as_ref()?;
        if let Some(cached) = self.cached_primary_read.clone() {
            return Some(cached);
        }

        if offer.has_mime_type(&self.self_mime) {
            return self.primary_contents.clone();
        }

        let item = offer
            .read_text(&self.connection)
            .or_else(|| offer.read_image(&self.connection))?;

        self.cached_primary_read = Some(item.clone());
        Some(item)
    }

    pub fn send_bytes(&self, fd: OwnedFd, bytes: Vec<u8>) {
        // Writing to a full pipe must not stop the event loop until the other program reads.
        // SAFETY: `fd` is open, and these calls only change its status flags.
        unsafe {
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
            if flags == -1
                || libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) == -1
            {
                log::error!(
                    "can't make the clipboard pipe non-blocking: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
        let mut file = File::from(fd);
        let mut written = 0;
        if write_available(&mut file, &bytes, &mut written) == PostAction::Remove {
            return;
        }
        if let Err(err) = self.loop_handle.insert_source(
            calloop::generic::Generic::new(file, calloop::Interest::WRITE, calloop::Mode::Level),
            move |_, file, _| {
                // SAFETY: the file is only written to, never replaced or closed.
                let file = unsafe { file.get_mut() };
                Ok(write_available(file, &bytes, &mut written))
            },
        ) {
            log::error!("can't send the clipboard: {err}");
        }
    }
}

fn write_available(file: &mut File, bytes: &[u8], written: &mut usize) -> PostAction {
    loop {
        match file.write(&bytes[*written..]) {
            Ok(n) if *written + n == bytes.len() => return PostAction::Remove,
            Ok(n) => *written += n,
            Err(err) if err.kind() == ErrorKind::WouldBlock => return PostAction::Continue,
            Err(_) => return PostAction::Remove,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_is_offered_as_itself_and_text_as_before() {
        let png = Image {
            format: ImageFormat::Png,
            bytes: vec![0x89, b'P', b'N', b'G'],
            id: 1,
        };
        let picture = ClipboardItem::new_image(&png);
        assert_eq!(offered_mime_types(&picture), ["image/png"]);
        assert_eq!(bytes_as(&picture, "image/png"), Some(png.bytes.clone()));
        assert_eq!(bytes_as(&picture, "text/plain"), None);

        let text = ClipboardItem::new_string("dòng".into());
        assert_eq!(offered_mime_types(&text), TEXT_MIME_TYPES);
        for mime_type in TEXT_MIME_TYPES {
            assert_eq!(bytes_as(&text, mime_type), Some("dòng".into()));
        }

        let both = ClipboardItem {
            entries: [text.entries, picture.entries].concat(),
        };
        assert_eq!(offered_mime_types(&both).len(), 1 + TEXT_MIME_TYPES.len());
        assert_eq!(bytes_as(&both, "image/png"), Some(png.bytes));
        assert_eq!(bytes_as(&both, "UTF8_STRING"), Some("dòng".into()));
    }

    #[test]
    fn a_receiver_can_ask_for_the_clipboard_in_a_regular_file() {
        let (socket, _compositor) = std::os::unix::net::UnixStream::pair().unwrap();
        let event_loop = calloop::EventLoop::<()>::try_new().unwrap();
        let clipboard = Clipboard::new(
            Connection::from_socket(socket).unwrap(),
            event_loop.handle(),
        );
        let path = std::env::temp_dir().join(format!("gpui-clipboard-{}", uuid::Uuid::new_v4()));
        let file = File::create(&path).unwrap();

        clipboard.send_bytes(file.into(), b"copied".to_vec());

        let received = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(received, b"copied");
    }
}
