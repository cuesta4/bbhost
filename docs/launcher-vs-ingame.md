# Launcher vs in-game menu

bbhost is one executable (`bbhost` on Linux, `bbhost.exe` on Windows): the
host and the setup window ("launcher", `src/host/launcher.cpp`,
`launcher_run`) are the same program. A plain start runs the game directly.
The setup window opens only when asked for, with `-launcher` (or `--launcher`,
or `--setup`, its earlier spelling); `--no-setup` never opens it. Play in the
window saves the settings and starts the game.

The "in-game menu" here means bbhost's own F9/F10 menu over the running game
(`src/host/ingame_menu.cpp`, pages from `src/host/options.cpp`), not the
game's menus. Two of the game's own System sections also edit bbhost settings
(`src/engine/option_menu.cpp`: PC Graphics/PC Enhancements and friends, by
`host_opt_*` name); they are noted where one of them is the only place a
setting can be changed.

The setup window's pages are Game, Graphics, Controls, PC Enhancements,
Patches, Shaders, Plugins and Settings (`kPages` in
`src/host/launcher.cpp`). Most of what it shows is shared with the in-game
menu - the same drawing code and the same settings file. This page lists
what is **only** in the launcher, what is **only** in-game, and what is in
neither (bbhost.toml or the environment only). Reasons marked "inferred" are
the probable explanation from the code's constraints, not a stated one.

## Only in the launcher

| Option (bbhost.toml key / launcher label) | Defined | Default | Effect | Why it is not in-game |
|---|---|---|---|---|
| `paths.app0` / "Game folder" (Game page, GAME FILES) | `src/host/launcher.cpp`: `path_row(kApp0)`, `save`; `src/core/config.cpp`: `apply_values` | unset (the template's placeholder counts as unset) | Folder containing `dvdroot_ps4`; an update folder beside it (`CUSA00900-UPDATE`) is read in its place | Folder picker with live checks (`dvdroot_ps4`, version in `sce_sys/param.sfo`) before the game starts; the running game already reads from it |
| `paths.eboot` / "Eboot" (Game page, GAME FILES) | `src/host/launcher.cpp`: `path_row(kEboot)`, `check_eboot` (SHA-256 of the 1.09 build); `src/core/config.cpp`: `apply_values` | unset; a direct start looks for `eboot.bin` beside the executable (below) | The decrypted 1.09 eboot ELF, loaded before the guest starts | File picker and version check before loading; the eboot is already loaded in-game |
| `paths.data` / "Data folder" (Settings page, FOLDERS) | `src/host/launcher.cpp`: `path_row(kData)`, saved only when non-empty in `save`; `src/core/config.cpp`: `paths.data`, `config_default_data_dir` | empty: the per-user data folder | Saves, caches and `/data` | Folder picker; the file-system roots are fixed at start, before any save is mounted |
| `online.host`, `online.scheme`, `online.verify_tls`, `online.require_account`, `online.auth_server` / "Server" (Game page, ONLINE) | `src/host/launcher.cpp`: `kServers`, the Server combo and Custom fields, `apply_server`, `save` | `thehuntersdream.com`, `https`, certificate checked, account required, `https://thehuntersdream.com` (the Live preset; `bbhost.example.toml` `[online]`) | Which server the game's online traffic and the account calls go to. A preset also writes its `auth_server`; a Custom server keeps the file's | F10's Account card manages the sign-in to the already-configured server (inferred: switching server mid-run would orphan the token and session); the custom host and scheme are typed text fields |
| `online.p2p_port` / "P2P port" (Game page, CONNECTION) | `src/host/launcher.cpp`: port field, `take_p2p_port`, `save`; `src/core/config.h`: `HostConfig::p2p_port` | 9307 | The UDP port other players reach this PC on; the game opens it as it starts | The running game holds the port; the value and the router advice belong to pre-launch setup |
| `startup.setup_window` / "Show this window at every start" (Settings page, START-UP) | `src/host/launcher.cpp`: toggle, `save`; `src/core/config.cpp`: `startup.setup_window` | true in a release build, false in a build from source | Legacy: it used to open the window at every start; a plain start no longer does. The toggle still reads and writes it | A setting about the launcher itself; there is no window to show in-game |
| `startup.setup_animations` / "Menu animations" (Settings page, START-UP) | `src/host/launcher.cpp`: toggle, `save`; `src/host/launcher_ui.h`: `set_animations` | true | The setup window's drifting background, motes, moon, Play pulse and page fades | It animates the launcher's own painting; the in-game backdrop is the game (`launcher_run` turns the switch back on at exit) |
| `startup.setup_keep_open` / "Keep this window open" (Settings page, START-UP) | `src/host/launcher.cpp`: toggle, `save`; Play starts the game with `--no-setup` | false | The window waits minimized while the game it started runs, and comes back when it ends | Behaviour of the launcher window and its child process; neither exists in-game |
| `update.check` / "Check for updates" (Settings page) | `src/host/launcher.cpp`: toggle, `save`; `src/core/config.h`: `update_check` (-1: only a release build) | on in a release build, off in a build from source | Whether a start looks for a newer release. F10's Settings page has the manual check as a button, but not this preference | The preference is read before the game (and the update thread) starts |
| `update.token_file` / "GitHub token" (Settings page) | `src/host/launcher.cpp`: `path_row(kToken)`, saved when non-empty; `src/core/config.h`: `update_token_file` | empty | A file holding a GitHub token, for update checks while the releases are private | File picker, set up before the first update check |
| `debug.tooling` / "Tooling and logging" (Settings page, DIAGNOSTICS) | `src/host/launcher.cpp`: toggle, `save`; `src/core/config.cpp`: `debug.tooling`; `src/main.cpp`: `decide_log` | true | The log window, periodic reports and instrumentation | Decided right after the configuration is read, before the game's threads exist; a startup diagnostics gate |

Launcher-only actions (not settings, but shown or editable only there):

| Action | Defined | Why only before the game |
|---|---|---|
| Connection test ("Test connection", Details) and the account Relay switch (Game page, CONNECTION) | `src/host/launcher.cpp`: `start_nat_test`, the CONNECTION card | It sends UDP packets from the P2P port and needs that port free - the game must be closed (the tooltip says so). F10's Account card only shows the remembered result. The Relay switch is the account's server-side setting, shown next to the test that advises on it |
| "Compile shaders now", shader-cache state and the last compile (Shaders page; "Compile now" advice on the Game page) | `src/host/launcher.cpp`: Shaders page, `start_compile`; `src/host/shader_compile.h` | It starts this executable again as a `--compile-shaders` child and builds every cache up front. In-game the same work runs in the background on its own |
| Patches "Defaults" and "All off" (Patches page toolbar) | `src/host/launcher.cpp`: `set_all` | Bulk switches. F9's Patches page has the same per-patch switches, search and counts, but no bulk buttons |
| Settings file path and "Open its folder" (Settings page, FOLDERS) | `src/host/launcher.cpp`: `config_user_file` row | File management before launch; in-game, settings save to the same file silently |

## Shared by both

Everything else the launcher shows is also in the in-game menu, through the
same code: the Display rows on the Game page (window mode and Stay
borderless, V-Sync, Frame rate with Custom limit, Native frame clock, Effect
timing, Resolution, Frame generation, Skip company logos, Performance mode),
the whole Graphics page, the Controls page (the Input rows plus the bindings
table), the six PC Enhancements, the Patches list, the Plugins page, the
Account actions (link, create, recover, website code, sign out), and Menu
text size, Menu hue and Menu vibrance. The launcher calls
`host_options_draw_setup_page` (`src/host/options.cpp`), `controls_page_draw`
(`src/host/controls_page.cpp`) and `plugin_ui_draw`; the in-game menu calls
the same functions (`src/host/ingame_menu.cpp`: `menu_pages`, `draw_menu`).
Both write the same per-user `bbhost-options.toml` through `host_opt_*`.

Two placement details: the Shaders setting (HLSL/Lifted) is on the launcher's
Shaders page and in F10's Graphics page - the setup-page drawing skips it in
Graphics (`host_options_draw_page`). The Resolution row is drawn twice in the
launcher (Game page Display card, and again on the Graphics page through the
setup page) and once in F10. One behaviour differs: F9 patch switches apply
at once where a patch allows it (`set_patch` in `src/host/ingame_menu.cpp`),
while the launcher's switches save to `bbhost.toml` for the next start.

## Only in-game

| Option | Defined | Default | Effect | Why it is not in the launcher |
|---|---|---|---|---|
| `fps_counter`, `memory_counter`, `perf_overlay` (F10 Game page) | `src/host/options.cpp`: settings table and `g_rows`; `src/host/settings.h` | Off, Off, Off | FPS counter, video-memory counter and the performance meter drawn over the game | Overlays on the game window (`src/host/window.cpp`); the launcher has no game frame to draw them over (inferred) |
| `fov`, `camera_distance`, `camera_height` (F10 Game page) | `src/host/options.cpp`: settings table and `g_rows`; `src/engine/camera.cpp` | the game's own (+0%, 50, 50) | Follow-camera field of view, distance and height, changed live | Camera tuning is judged while playing (inferred); the launcher's Display card has no camera rows |
| `camera_tuning` (FPS++ / Original) | `src/engine/option_menu.cpp`: `seed_camera_tuning`, the PC Camera poll; `src/host/options.cpp`: settings table | Original; requires a restart | The follow camera's tuning above 30 fps | Only the game's System > PC Camera section shows it - no row in F10, and none drawn in the launcher (it reads and saves a variable in `src/host/launcher.cpp` but never draws one) |
| Steam Deck profile (30 fps / 60 fps pair, model detail) | `src/engine/option_menu.cpp`: `pc_deck_handler`; `src/host/options.h`: `host_deck_profile` | read from the frame cap | The Deck section of the game's System menu sets frame cap, resolution and model detail together (Deck only) | The launcher leaves the Deck to the Steam Deck kit's `bbhost.toml` defaults (`bbhost.example.toml`, `[video]` defaults) |
| "Check for updates" / "Open the release page" buttons (F10 Settings page) | `src/host/options.cpp`: `updates_page` | - | Asks GitHub for the newest release now, or opens its page | The launcher's Settings page shows the update status and the auto-check toggle, but no buttons |

## In neither UI (bbhost.toml or the environment only)

These are read from `bbhost.toml` (`src/core/config.cpp`: `apply_values`,
plus `config_value` reads) or the environment; no launcher page and no
in-game page edits them. See `bbhost.example.toml` for the annotated list.

- Paths: `paths.tmp`, `paths.mods` (the asset overlay; a package's
  `<exe dir>/data/mods` is also found by itself).
- Online: `online.online_id`, `online.np_server`, `online.p2p_addr`,
  `online.stun_server`, `online.nat_test_ports`,
  `online.playlog_upload_seconds`, `online.playlog_sample_ms`,
  `online.sign_timeout_seconds`.
- Player: `player.name`, `player.ime` (`BBHOST_IME` overrides the latter).
- Video: `video.width`, `video.height` (the Windowed size),
  `video.fps_cap` (the frame rate setting's default; the menus edit the
  setting, not this key), `video.vblank_hz`, `video.effect_emission`,
  `video.shader_overrides`, `video.obs_capture` (Windows),
  `video.headless` (or `--headless`).
- GPU: `gpu.import_windows`, `gpu.staging_return`, `gpu.cache_budget_mb`,
  `gpu.heap_lean` (read in `src/host/gpu.cpp`).
- Update: `update.source` (where releases are).
- Startup: `startup.setup_text_size` (Menu text size's default).
- `[keys]` in `bbhost.toml` holds binding defaults only; both Controls
  pages edit the bindings themselves (in `bbhost-options.toml`, which wins).
- Two settings defined in the options table have no row in either menu:
  `motion_vectors` (only `BBHOST_MOTION_VECTORS` chooses it now) and
  `debug_menu` (replaced by the Debug Menu plugin).

## Starting the single executable

- No argument: the game starts directly. The setup window does not open -
  not for missing paths, not in a release build, not for unseen plugins.
  `-launcher`, `--launcher` or `--setup`: the setup window first; Play
  saves and starts the game. `--no-setup`: never the window (the game a
  kept-open setup window starts uses it).
- Configuration loads without the window, in the usual layers, later ones
  winning: the per-user `bbhost.toml`, a `bbhost.toml` beside the executable
  or in the working directory, then `--config` (`config_load` in
  `src/core/config.cpp`). Command-line flags (`--app0`, `--data`, `--eboot`,
  a positional eboot, `--headless`, `--log`, the self-test flags) still
  apply as before.
- The eboot on a direct start: an explicit `paths.eboot` (any layer),
  `--eboot` or a positional argument is used as given. Otherwise the eboot
  must be beside the executable - `<exe dir>/eboot.bin` first (the folder
  comes from the module path, `GetModuleFileNameA` on Windows,
  `/proc/self/exe` on Linux, in `exe_dir`), then the legacy beside-exe names
  `eboot-109-decrypted.bin` and `eboot.elf`. An eboot found in the working
  directory or in the game folder is not used on a direct start; when none
  is beside the executable, bbhost ends (exit 2) naming the path it looked
  for: `<exe dir>/eboot.bin`. If the game folder is not set either and
  `<exe dir>/dvdroot_ps4` exists, the folder beside the executable is the
  game folder - so bbhost, `eboot.bin` and the dump can live in one folder.
