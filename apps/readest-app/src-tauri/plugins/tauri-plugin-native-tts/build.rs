const COMMANDS: &[&str] = &[
    "init",
    "speak",
    "stop",
    "pause",
    "resume",
    "set_rate",
    "set_pitch",
    "set_voice",
    "get_all_voices",
    "set_media_session_active",
    "update_media_session_state",
    "update_media_session_metadata",
    "update_media_library",
    "update_carplay_state",
    "take_cold_playback",
    "playout_enqueue",
    "playout_control",
    "playout_position",
    "register_listener",
    "remove_listener",
    "check_permissions",
    "request_permissions",
    "checkPermissions",
    "requestPermissions",
    "marmalade_list_engines",
    "marmalade_list_voices",
    "marmalade_speak",
    "marmalade_speak_stream",
    "marmalade_cancel",
];

fn main() {
    tauri_plugin::Builder::new(COMMANDS)
        .android_path("android")
        .ios_path("ios")
        .build();
}
