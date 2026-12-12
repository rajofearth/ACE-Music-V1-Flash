//! The client updates itself from the release's `latest.json` (Tauri's updater, which checks
//! each installer's signature against the public key in tauri.conf.json). It checks at start,
//! unless the music page's settings turned that off, and when asked from its menus or the
//! page's "Check now"; it installs only what the user accepts in a native dialog.
use crate::{launch::Launcher, menu_text::Current};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;
use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::{
    DialogExt, MessageDialogButtons, MessageDialogKind, MessageDialogResult,
};
use tauri_plugin_updater::{Update, UpdaterExt};

/// The path the music page opens for "Check now". The client intercepts it in
/// `on_navigation`; the page has no native bridge of its own.
pub const PAGE_REQUEST: &str = "/__desktop/update";

/// One check or installation at a time: a second request while one runs is dropped.
static BUSY: AtomicBool = AtomicBool::new(false);

/// What started a check. At start, finding nothing and failing are not reported, and a
/// version the user skipped is not offered again.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Trigger {
    Start,
    Asked,
}

/// Check for a newer release on a thread of its own, and offer it.
pub fn check(app: &AppHandle, trigger: Trigger) {
    if trigger == Trigger::Start && !acemusic::update::automatic(&acemusic::settings::read()) {
        return;
    }
    if BUSY.swap(true, Ordering::AcqRel) {
        return;
    }
    let app = app.clone();
    std::thread::spawn(move || {
        if trigger == Trigger::Start {
            // Let the window open first: the offer is a dialog over it.
            std::thread::sleep(Duration::from_secs(3));
        }
        run(&app, trigger);
        BUSY.store(false, Ordering::Release);
    });
}

/// Ask the release manifest; `ACEMUSIC_UPDATE_URL` replaces it, as for the command line.
fn find(app: &AppHandle) -> Result<Option<Update>, String> {
    let endpoint = acemusic::update::manifest_url()
        .parse()
        .map_err(|error| format!("{error}"))?;
    let updater = app
        .updater_builder()
        .endpoints(vec![endpoint])
        .and_then(|builder| builder.timeout(Duration::from_secs(30)).build())
        .map_err(|error| error.to_string())?;
    tauri::async_runtime::block_on(updater.check()).map_err(|error| error.to_string())
}

fn message(app: &AppHandle, text: String, kind: MessageDialogKind) {
    app.dialog()
        .message(text)
        .title("ACE Music")
        .kind(kind)
        .blocking_show();
}

fn run(app: &AppHandle, trigger: Trigger) {
    let current = app.package_info().version.to_string();
    let labels = app.state::<Current>();
    let update = match find(app) {
        Ok(Some(update)) => update,
        Ok(None) => {
            if trigger == Trigger::Asked {
                let text = labels.fill("update_latest", &[("current", &current)]);
                message(app, text, MessageDialogKind::Info);
            }
            return;
        }
        Err(error) => {
            eprintln!("Update check failed: {error}");
            if trigger == Trigger::Asked {
                let text = labels.fill("update_failed", &[("error", &error)]);
                message(app, text, MessageDialogKind::Error);
            }
            return;
        }
    };
    let skipped = acemusic::settings::read()[acemusic::update::SKIPPED]
        .as_str()
        .map(|version| version.trim_start_matches('v') == update.version)
        .unwrap_or(false);
    if trigger == Trigger::Start && skipped {
        return;
    }
    let install = labels.fill("update_install", &[]);
    let skip = labels.fill("update_skip", &[]);
    let later = labels.fill("update_later", &[]);
    let text = labels.fill(
        "update_available",
        &[("version", &update.version), ("current", &current)],
    );
    let answer = app
        .dialog()
        .message(text)
        .title("ACE Music")
        .buttons(MessageDialogButtons::YesNoCancelCustom(
            install.clone(),
            skip.clone(),
            later,
        ))
        .blocking_show_with_result();
    match answer {
        MessageDialogResult::Custom(choice) if choice == install => {
            if let Err(error) = install_and_restart(app, &update) {
                let text = labels.fill("update_failed", &[("error", &error)]);
                message(app, text, MessageDialogKind::Error);
            }
        }
        MessageDialogResult::Custom(choice) if choice == skip => {
            let _ = acemusic::update::save_choices(&serde_json::json!({"skip": update.version}));
        }
        _ => {}
    }
}

/// Download and verify the new release, stop the service this client started (the installer
/// replaces its program and the new client starts the new one), install and restart. A
/// service someone else started keeps running.
fn install_and_restart(app: &AppHandle, update: &Update) -> Result<(), String> {
    let window = app.get_webview_window("main");
    let labels = app.state::<Current>();
    let mut received = 0usize;
    let mut shown = None;
    let downloaded = tauri::async_runtime::block_on(update.download(
        |chunk, total| {
            received += chunk;
            let percent = total
                .filter(|total| *total > 0)
                .map(|total| (received as u64 * 100 / total).min(100));
            if percent != shown {
                shown = percent;
                if let (Some(window), Some(percent)) = (&window, percent) {
                    let title =
                        labels.fill("update_downloading", &[("percent", &percent.to_string())]);
                    let _ = window.set_title(&title);
                }
            }
        },
        || {},
    ));
    if let Some(window) = &window {
        let _ = window.set_title("ACE Music");
    }
    let bytes = downloaded.map_err(|error| error.to_string())?;
    let launcher = Arc::clone(app.state::<Arc<Launcher>>().inner());
    if launcher.owns_service() {
        launcher.stop().map_err(|error| format!("{error:#}"))?;
    }
    // On Windows the installer takes over here and the client exits.
    update.install(bytes).map_err(|error| error.to_string())?;
    app.restart();
}

#[cfg(test)]
mod tests {
    /// The updater compares the published version with tauri.conf.json's, the service and
    /// the command line with their crate's: a release bumps all three together.
    #[test]
    fn the_client_and_its_service_share_one_version() {
        let config: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        assert_eq!(config["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(env!("CARGO_PKG_VERSION"), acemusic::update::CURRENT);
        assert!(
            !config["plugins"]["updater"]["pubkey"]
                .as_str()
                .unwrap()
                .is_empty()
        );
    }
}
