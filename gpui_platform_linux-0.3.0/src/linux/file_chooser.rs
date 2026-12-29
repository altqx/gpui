use std::{
    collections::HashMap,
    os::unix::ffi::OsStrExt as _,
    path::Path,
    sync::atomic::{AtomicU32, Ordering},
};

use anyhow::Context as _;
use ashpd::{
    desktop::file_chooser::FileFilter,
    zbus::{
        Connection, Proxy,
        zvariant::{OwnedObjectPath, OwnedValue, Value},
    },
};
use futures::StreamExt as _;
use gpui::{NewPathPromptOptions, NewPathPromptResponse, PathPromptFilter};

const PORTAL: &str = "org.freedesktop.portal.Desktop";
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
const GLOB: u32 = 0;
const SUCCESS: u32 = 0;

/// `(sa(us))`: the label and the kind and text of each pattern.
type PortalFilter = (String, Vec<(u32, String)>);

/// Portal globs are case-sensitive.
fn any_case_glob(pattern: &str) -> String {
    pattern
        .chars()
        .map(|c| {
            if c.is_ascii_alphabetic() {
                format!("[{}{}]", c.to_ascii_lowercase(), c.to_ascii_uppercase())
            } else {
                c.to_string()
            }
        })
        .collect()
}

pub(crate) fn open_filters(filters: &[PathPromptFilter]) -> Vec<FileFilter> {
    filters
        .iter()
        .map(|filter| {
            filter
                .patterns
                .iter()
                .fold(FileFilter::new(&filter.name), |portal, pattern| {
                    portal.glob(&any_case_glob(pattern))
                })
        })
        .collect()
}

fn save_filters(filters: &[PathPromptFilter]) -> Vec<PortalFilter> {
    filters
        .iter()
        .map(|filter| {
            let globs = filter.patterns.iter();
            let globs = globs.map(|pattern| (GLOB, any_case_glob(pattern)));
            (filter.name.to_string(), globs.collect())
        })
        .collect()
}

fn nul_terminated(path: &Path) -> Vec<u8> {
    let mut bytes = path.as_os_str().as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// `ashpd` drops the chosen filter from the portal's answer, so this talks to the portal itself.
pub(crate) async fn save_file(
    connection: &Connection,
    parent_window: &str,
    options: NewPathPromptOptions,
) -> ashpd::zbus::Result<Option<NewPathPromptResponse>> {
    static NEXT_TOKEN: AtomicU32 = AtomicU32::new(0);
    let token = format!("gpui_save_{}", NEXT_TOKEN.fetch_add(1, Ordering::Relaxed));
    let sender = connection
        .unique_name()
        .map(|name| name.trim_start_matches(':').replace('.', "_"))
        .unwrap_or_default();

    let request = Proxy::new(
        connection,
        PORTAL,
        format!("{PORTAL_PATH}/request/{sender}/{token}"),
        "org.freedesktop.portal.Request",
    )
    .await?;
    let mut responses = request.receive_signal("Response").await?;

    let filters = save_filters(&options.filters);
    let mut portal_options = HashMap::from([
        ("handle_token", Value::from(token)),
        ("modal", Value::from(true)),
    ]);
    if !options.directory.as_os_str().is_empty() {
        let folder = nul_terminated(&options.directory);
        portal_options.insert("current_folder", Value::from(folder));
    }
    if let Some(name) = options.suggested_name {
        portal_options.insert("current_name", Value::from(name));
    }
    if let Some(filter) = filters.get(options.default_filter) {
        portal_options.insert("filters", Value::from(filters.clone()));
        portal_options.insert("current_filter", Value::from(filter.clone()));
    }

    let title = options.title.as_deref().unwrap_or("Save File");
    let portal = Proxy::new(
        connection,
        PORTAL,
        PORTAL_PATH,
        "org.freedesktop.portal.FileChooser",
    )
    .await?;
    let _: OwnedObjectPath = portal
        .call("SaveFile", &(parent_window, title, portal_options))
        .await?;

    let Some(response) = responses.next().await else {
        return Ok(None);
    };
    let (code, mut results): (u32, HashMap<String, OwnedValue>) = response.body().deserialize()?;
    if code != SUCCESS {
        return Ok(None);
    }
    let path = results
        .remove("uris")
        .and_then(|uris| Vec::<String>::try_from(uris).ok())
        .and_then(|uris| url::Url::parse(uris.first()?).ok())
        .and_then(|uri| uri.to_file_path().ok());
    let filter = results
        .remove("current_filter")
        .and_then(|filter| PortalFilter::try_from(filter).ok())
        .and_then(|chosen| filters.iter().position(|filter| *filter == chosen));
    Ok(path.map(|path| NewPathPromptResponse { path, filter }))
}

pub(crate) async fn session_save_file(
    parent_window: &str,
    options: NewPathPromptOptions,
) -> anyhow::Result<Option<NewPathPromptResponse>> {
    let connection = Connection::session()
        .await
        .context("no D-Bus session bus")?;
    save_file(&connection, parent_window, options)
        .await
        .map_err(|error| {
            if portal_is_missing(&error) {
                anyhow::anyhow!(super::platform::FILE_PICKER_PORTAL_MISSING)
            } else {
                error.into()
            }
        })
}

fn portal_is_missing(error: &ashpd::zbus::Error) -> bool {
    matches!(
        error,
        ashpd::zbus::Error::MethodError(name, ..) if matches!(
            name.as_str(),
            "org.freedesktop.DBus.Error.ServiceUnknown"
                | "org.freedesktop.DBus.Error.UnknownMethod"
        )
    )
}

pub(crate) fn file_picker_error(error: ashpd::Error) -> anyhow::Error {
    let missing = match &error {
        ashpd::Error::PortalNotFound(_) => true,
        ashpd::Error::Zbus(error) | ashpd::Error::Portal(ashpd::PortalError::ZBus(error)) => {
            portal_is_missing(error)
        }
        _ => false,
    };
    if missing {
        anyhow::anyhow!(super::platform::FILE_PICKER_PORTAL_MISSING)
    } else {
        error.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux::power::tests::TestBus;
    use ashpd::zbus::{
        self, connection::Builder, interface, message::Header, object_server::SignalEmitter,
    };
    use std::{path::PathBuf, sync::Arc, time::Duration};

    type Call = (String, String, HashMap<String, OwnedValue>);

    /// Answers with the filter at `choose`, or cancels when there is none.
    struct FakePortal {
        calls: Arc<parking_lot::Mutex<Vec<Call>>>,
        choose: Option<usize>,
    }

    #[interface(name = "org.freedesktop.portal.FileChooser", crate = "ashpd::zbus")]
    impl FakePortal {
        async fn save_file(
            &self,
            parent_window: String,
            title: String,
            options: HashMap<String, OwnedValue>,
            #[zbus(header)] header: Header<'_>,
            #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
        ) -> OwnedObjectPath {
            let sender = header.sender().unwrap();
            let sender = sender.trim_start_matches(':').replace('.', "_");
            let token = String::try_from(options["handle_token"].try_clone().unwrap()).unwrap();
            let handle = format!("{PORTAL_PATH}/request/{sender}/{token}");
            let filters: Vec<PortalFilter> = options
                .get("filters")
                .map(|filters| filters.try_clone().unwrap().try_into().unwrap())
                .unwrap_or_default();
            let mut results = HashMap::new();
            if let Some(choice) = self.choose {
                results.insert("uris", Value::from(vec!["file:///tmp/a%20b.txt"]));
                if let Some(filter) = filters.get(choice) {
                    results.insert("current_filter", Value::from(filter.clone()));
                }
            }
            self.calls.lock().push((parent_window, title, options));
            let code: u32 = if self.choose.is_some() { 0 } else { 1 };
            emitter
                .connection()
                .emit_signal(
                    None::<&str>,
                    handle.as_str(),
                    "org.freedesktop.portal.Request",
                    "Response",
                    &(code, results),
                )
                .await
                .unwrap();
            OwnedObjectPath::try_from(handle).unwrap()
        }
    }

    struct PortalWithoutSaveFile;

    #[interface(name = "org.freedesktop.portal.FileChooser", crate = "ashpd::zbus")]
    impl PortalWithoutSaveFile {
        async fn open_file(&self) {}
    }

    fn options() -> NewPathPromptOptions {
        let filter = |name: &'static str, patterns: &[&'static str]| PathPromptFilter {
            name: name.into(),
            patterns: patterns.iter().map(|pattern| (*pattern).into()).collect(),
        };
        NewPathPromptOptions {
            title: Some("Save subtitles".into()),
            directory: PathBuf::from("/tmp/subs"),
            suggested_name: Some("a b".to_owned()),
            filters: vec![
                filter("ASS", &["*.ass"]),
                filter("SubRip", &["*.srt", "*.sub"]),
            ],
            default_filter: 1,
        }
    }

    async fn check_save() -> anyhow::Result<()> {
        let (_bus, address) = TestBus::start()?;

        let server = Builder::address(address.as_str())?
            .name(PORTAL)?
            .serve_at(PORTAL_PATH, PortalWithoutSaveFile)?
            .build()
            .await?;
        let client = Builder::address(address.as_str())?.build().await?;
        let error = save_file(&client, "", options()).await.unwrap_err();
        assert!(portal_is_missing(&error), "{error}");
        assert!(server.release_name(PORTAL).await?);

        for (choose, options, expected) in [
            (Some(0), options(), Some(Some(0))),
            (Some(1), options(), Some(Some(1))),
            (Some(0), NewPathPromptOptions::default(), Some(None)),
            (None, options(), None),
        ] {
            let calls = Arc::default();
            let portal = FakePortal {
                calls: Arc::clone(&calls),
                choose,
            };
            let _server = Builder::address(address.as_str())?
                .name(PORTAL)?
                .serve_at(PORTAL_PATH, portal)?
                .build()
                .await?;
            let client = Builder::address(address.as_str())?.build().await?;
            let has_filters = !options.filters.is_empty();

            let response = save_file(&client, "wayland:handle", options).await?;
            assert_eq!(response.as_ref().map(|response| response.filter), expected);
            if let Some(response) = response {
                assert_eq!(response.path, PathBuf::from("/tmp/a b.txt"));
            }

            let (parent, title, sent) = calls.lock().pop().context("the portal wasn't called")?;
            assert_eq!(parent, "wayland:handle");
            assert_eq!(sent.contains_key("filters"), has_filters);
            if has_filters {
                assert_eq!(title, "Save subtitles");
                let folder = Vec::<u8>::try_from(sent["current_folder"].try_clone()?)?;
                assert_eq!(folder, b"/tmp/subs\0");
                let current = PortalFilter::try_from(sent["current_filter"].try_clone()?)?;
                let globs = ["*.[sS][rR][tT]", "*.[sS][uU][bB]"].map(|glob| (GLOB, glob.into()));
                assert_eq!(current, ("SubRip".to_owned(), globs.to_vec()));
            }
        }
        Ok(())
    }

    #[test]
    #[expect(
        clippy::disallowed_methods,
        reason = "real D-Bus I/O requires a wall-clock timeout, not a GPUI scheduler timer"
    )]
    fn saving_sends_the_filters_and_reports_the_chosen_one() -> anyhow::Result<()> {
        smol::block_on(futures::future::select(
            Box::pin(check_save()),
            Box::pin(async {
                smol::Timer::after(Duration::from_secs(15)).await;
                anyhow::bail!("timed out waiting for the fake portal")
            }),
        ))
        .factor_first()
        .0
    }
}
