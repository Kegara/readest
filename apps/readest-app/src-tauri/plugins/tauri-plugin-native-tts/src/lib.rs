use tauri::{
    plugin::{Builder, TauriPlugin},
    Manager, Runtime,
};

pub use models::*;
#[cfg(target_os = "windows")]
pub use windows::models::*;

#[cfg(desktop)]
mod desktop;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(mobile)]
mod mobile;
#[cfg(desktop)]
mod now_playing;
#[cfg(target_os = "linux")]
mod speech_dispatcher;
#[cfg(target_os = "windows")]
pub mod windows;

mod commands;
mod error;
mod models;

pub use error::{Error, Result};

#[cfg(desktop)]
use desktop::NativeTts;
#[cfg(mobile)]
use mobile::NativeTts;

/// Extensions to [`tauri::App`], [`tauri::AppHandle`] and [`tauri::Window`] to access the native-tts APIs.
pub trait NativeTtsExt<R: Runtime> {
    fn native_tts(&self) -> &NativeTts<R>;
}

impl<R: Runtime, T: Manager<R>> crate::NativeTtsExt<R> for T {
    fn native_tts(&self) -> &NativeTts<R> {
        self.state::<NativeTts<R>>().inner()
    }
}

/// Initializes the plugin.
pub fn init<R: Runtime>() -> TauriPlugin<R> {
    // register_listener/remove_listener are Rust commands only on desktop; on
    // mobile they must fall through to the native plugin.
    #[cfg(not(target_os = "windows"))]
    macro_rules! handler {
        ($($extra:path),*) => {
            tauri::generate_handler![
            commands::init,
            commands::speak,
            commands::stop,
            commands::pause,
            commands::resume,
            commands::set_rate,
            commands::set_pitch,
            commands::set_voice,
            commands::get_all_voices,
            commands::set_media_session_active,
            commands::update_media_session_state,
            commands::update_media_session_metadata,
            commands::update_media_library,
            commands::update_carplay_state,
            commands::take_cold_playback,
            commands::playout_enqueue,
            commands::playout_position $(, $extra)*]
        };
    }
    let builder = Builder::new("native-tts");
    // One invoke_handler per plugin: later calls REPLACE earlier ones, so on
    // Windows every existing command rides in the same generate_handler! as
    // the Marmalade commands instead of a second registration.
    #[cfg(target_os = "windows")]
    let builder = builder.invoke_handler(tauri::generate_handler![
        commands::init,
        commands::speak,
        commands::stop,
        commands::pause,
        commands::resume,
        commands::set_rate,
        commands::set_pitch,
        commands::set_voice,
        commands::get_all_voices,
        commands::set_media_session_active,
        commands::update_media_session_state,
        commands::update_media_session_metadata,
        commands::update_media_library,
        commands::update_carplay_state,
        commands::take_cold_playback,
        commands::playout_enqueue,
        commands::playout_position,
        commands::playout_control,
        commands::register_listener,
        commands::remove_listener,
        windows::commands::marmalade_list_engines,
        windows::commands::marmalade_list_voices,
        windows::commands::marmalade_speak,
        windows::commands::marmalade_speak_stream,
        windows::commands::marmalade_cancel_stream,
        windows::commands::marmalade_cancel
    ]);
    #[cfg(all(desktop, not(any(target_os = "windows", target_os = "linux"))))]
    let builder = builder.invoke_handler(handler!(
        commands::playout_control,
        commands::register_listener,
        commands::remove_listener
    ));
    #[cfg(target_os = "linux")]
    let builder = builder.invoke_handler({
        let fallback: fn(tauri::ipc::Invoke<R>) -> bool =
            handler!(commands::register_listener, commands::remove_listener);
        move |invoke: tauri::ipc::Invoke<R>| {
            if invoke.message.command() == "playout_control" {
                commands::playout_control(invoke);
                true
            } else {
                fallback(invoke)
            }
        }
    });
    #[cfg(mobile)]
    let builder = builder.invoke_handler(handler!(commands::playout_control));
    builder
        .setup(|app, api| {
            #[cfg(mobile)]
            let native_tts = mobile::init(app, api)?;
            #[cfg(desktop)]
            let native_tts = desktop::init(app, api)?;
            app.manage(native_tts);
            Ok(())
        })
        .on_event(|app, event| {
            #[cfg(target_os = "linux")]
            if let tauri::RunEvent::WindowEvent {
                label,
                event: tauri::WindowEvent::Destroyed,
                ..
            } = event
            {
                app.native_tts().remove_speech_session(label);
            }
            #[cfg(not(target_os = "linux"))]
            let _ = (app, event);
        })
        .build()
}