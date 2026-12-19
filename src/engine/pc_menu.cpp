#include "engine/pc_menu.h"

#include "engine/debug_menu.h"
#include "host/bindings.h"
#include "host/options.h"
#include "host/plugin_menu.h"
#include "host/plugin_panel.h"
#include "host/updater.h"
#include "host/upscaler.h"
#include "host/window.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <utility>
#include <mutex>
#include <string_view>

namespace pc_menu {
namespace {
using namespace plugin_dialog;
using namespace std::string_view_literals;

constexpr int kRows = 5;  // plus the page selector and Defaults
enum Kind { Options, Bindings, Account, Updates, Mods };
struct Tab {
    Category category;
    const char* name;
    const char* keys[kRows];
    Kind kind = Options;
};
constexpr Tab tabs[] = {
    {Display, "Display", {"resolution", "window_mode",
#if defined(_WIN32)
        "stay_borderless",
#endif
        "vsync", "frame_cap"}},
    {Display, "Performance", {"frame_cap_custom", "frame_cap_custom_fps", "frame_clock", "effect_timing", "performance_mode"}},
    {Display, "Upscaling", {"upscaler", "upscale_quality", "dlss_preset", "sharpness", "taa_strength"}},
    {Display, "Frame generation", {
#if defined(_WIN32)
        "frame_generation",
#endif
        "char_motion"}},
    {Display, "Monitoring", {"fps_counter", "memory_counter", "perf_overlay"}},
    {Graphics, "Quality", {"texture_quality", "sfx_texture_quality", "model_detail", "anisotropic_filtering", "shaders"}},
    {Graphics, "Lighting", {"ssao", "ao_strength", "ssr", "ssr_quality", "fog"}},
    {Graphics, "Shadows", {"dynamic_shadows", "shadow_resolution", "shadow_distance"}},
    {Graphics, "Effects", {"anti_alias", "motion_blur", "hd_motion_blur", "hd_motion_blur_res", "depth_of_field"}},
    {Graphics, "Color", {"chromatic_aberration", "vignette", "bloom", "saturation"}},
    {Controls, "Mouse", {"mouse_camera", "mouse_sens", "mouse_invert_x", "mouse_invert_y", "mouse_auto_rotation"}},
    {Controls, "Interface", {"mouse_menu", "draw_cursor", "button_prompts"}},
    {Controls, "Controller", {"left_stick_inner", "left_stick_outer", "right_stick_inner", "right_stick_outer"}},
    {Controls, "Camera", {"fov", "camera_distance", "camera_height"}},
    {Controls, "Bindings", {}, Bindings},
    {Enhancements, "Gameplay", {"change_appearance", "rebirth", "auto_replenish", "skill_issue"}},
    {Enhancements, "Multiplayer", {"five_players", "full_phantom_hp"}},
    {Settings, "General", {"skip_logos", "discord_presence", "text_scale"}},
    {Settings, "Overlay", {"menu_text_size", "menu_hue", "menu_vibrance"}},
    {Settings, "Account", {}, Account},
    {Settings, "Updates", {}, Updates},
    {Patches, "Patches", {}, Mods},
};
constexpr const char* titles[] = {"PC Display", "PC Graphics", "PC Controls", "PC Enhancements", "PC Settings", "PC Patches"};

enum View { Main, Sizes, Keys, Pad, Action };
enum Entry { None, Create, Recover, Code, Filter, Fps };
std::atomic<bool> opened{false};
// Menu input and the frame hook that rebuilds the visible rows can run on different threads.
std::mutex menu_mutex;
struct Menu {
    int first = 0, count = 0, tab = 0, group = 0, action = 0, cursor = 0;
    View view = Main;
    Entry entry = None;
    bool pad = false;
    std::string name, filter;
    std::vector<int> patches;
    std::vector<int> sizes;  // first index of each resolution page, then the end
    const Tab& current() const { return tabs[first + tab]; }
} m;

int actions() { return debug_menu_active() ? kBindCount : kBindDebugMenu; }
int items() {
    if (m.view == Sizes) return m.sizes.back();
    if (m.view == Keys || m.view == Pad) return actions();
    return static_cast<int>(m.patches.size());
}
bool grouped() { return m.view != Main || m.current().kind == Mods; }
int groups() {
    if (m.view == Sizes) return static_cast<int>(m.sizes.size()) - 1;
    return std::max(1, (items() + kRows - 1) / kRows);
}
int item(int row) { return (m.view == Sizes ? m.sizes[m.group] : m.group * kRows) + row - 1; }

void open_sizes(int selected) {
    int n = 0;
    const auto labels = host_opt_resolution_labels(&n);
    m.sizes.clear();
    std::string_view last;
    for (int i = 0; i < n; ++i) {
        const std::string_view label = labels[i];
        const auto aspect = label.substr(0, label.find(')') + 1);
        if (!i || aspect != last || i - m.sizes.back() == kRows) m.sizes.push_back(i);
        last = aspect;
        if (i == selected) {
            m.group = static_cast<int>(m.sizes.size()) - 1;
            m.cursor = 1 + i - m.sizes.back();
        }
    }
    m.sizes.push_back(n);
    m.view = Sizes;
}

void filter_patches() {
    m.patches.clear();
    for (int i = 0; i < patch_count(); ++i) {
        const auto r = patch_row(i);
        const std::string text = r.label + " " + r.help;
        if (m.filter.empty() || std::search(text.begin(), text.end(), m.filter.begin(), m.filter.end(),
                [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); }) != text.end())
            m.patches.push_back(i);
    }
    m.group = 0;
}

Row& button(Page& p, std::string label, std::string value = {}, std::string help = {}) {
    Row& r = p.rows.emplace_back();
    r.label = std::move(label);
    r.value = std::move(value);
    r.help = std::move(help);
    r.presses = true;
    return r;
}

std::string binding(int a, bool pad) {
    if (pad) {
        if (host_pad_capturing() == a) return "Press a button";
        if (const int i = host_pad_input_of(a); i >= 0) return host_pad_input_name(i);
        if (const int i = host_pad_menu_input(a); i >= 0) return host_pad_input_name(i);
        if (a >= kBindMoveF && a <= kBindMoveR) return "Left stick";
        if (a >= kBindLookU && a <= kBindLookR) return "Right stick";
        return "-";
    }
    if (host_bind_capturing() == a) return "Press a key";
    char text[128]{};
    host_binding_describe(a, text, sizeof(text));
    return text;
}

void option(Page& p, const char* key) {
    const auto s = host_option_row(key);
    if (!s.count) return;
    const auto k = std::string_view(key);
    Row& r = button(p, s.label, s.values[s.index], s.note ? s.note : "");
    r.grey = s.disabled;
    r.on = s.index;
    if (s.restart) r.help = "Next start: " + r.help;
    if (k == "resolution"sv) return;  // choose once, then ask whether to keep it
    if (k == "effect_timing"sv) {
        const auto t = host_effect_timing_row();
        r.value = t.index < s.count ? s.values[t.index] : t.custom;
        if (!t.tip.empty()) r.help = t.tip;
    }
    if (k == "upscale_quality"sv && s.index == 3 && host_option_row("upscaler").index == 4) r.value = "DLAA";
    if (r.grey) return;
    r.steps = true;
    r.presses = false;
    if (s.count == 2 && !std::strcmp(s.values[0], "Off") && !std::strcmp(s.values[1], "On"))
        r.widget = Widget::Toggle;
    else if (s.count == 2) {
        r.widget = Widget::Pair;
        r.pair[0] = s.values[0];
        r.pair[1] = s.values[1];
    } else if (s.count > 32 && k != "frame_cap_custom_fps"sv) {
        r.widget = Widget::Slider;
        r.positions = s.count - 1;
    } else if (k == "frame_cap_custom_fps"sv) {
        r.presses = true;
        r.help = "Left/right to adjust or confirm to type a frame rate.";
    }
}

void edit(Entry type, const char* label, const std::string& value = {}) {
    if (host_text_entry_open()) return;
    m.entry = type;
    host_text_entry_begin(value.c_str(), type == Fps ? 3 : 63, type == Code, label, TextCharset::BasicLatin, true);
}

void choose(const char* key, int index) {
    host_options_post([key, index] {
        if (key == "frame_cap_custom_fps"sv) {
            const int limit = host_option_rate_limit();
            const int fps = std::atoi(host_option_row(key).values[index]);
            host_opt_set_frame_cap_custom(true, limit > 0 ? std::min(limit, fps) : fps);
        } else if (key == "effect_timing"sv) host_opt_choose_effect_timing(index);
        else if (key == "resolution"sv) host_opt_set_resolution_index(index);
        else host_opt_set_index(key, index);
    });
}
}  // namespace

void start(Category category) {
    std::lock_guard lock(menu_mutex);
    m = {};
    while (tabs[m.first].category != category) ++m.first;
    for (const Tab& t : tabs) if (t.category == category) ++m.count;
    if (category == Patches) {
        read_patches();
        filter_patches();
    }
    opened.store(true);
}

bool active() { return opened.load(); }
bool subpage() {
    std::lock_guard lock(menu_mutex);
    return m.view != Main;
}
bool capturing() { return host_pad_capturing() >= 0 || host_bind_capture_blocking() || host_text_entry_open(); }

void finish() {
    std::lock_guard lock(menu_mutex);
    if (!opened.exchange(false)) return;
    if (m.entry != None) host_text_entry_end();
    if (m.view == Action) {
        if (m.pad) host_pad_capture_cancel();
        else host_bind_capture_cancel();
    }
    m = {};
}

bool page(Page& p) {
    std::lock_guard lock(menu_mutex);
    if (!active()) return false;
    p.rows.reserve(kRows + 2);
    const Tab& t = m.current();
    p.title = titles[t.category];
    p.cursor = m.cursor;
    if (m.view == Action) {
        const int a = m.action;
        p.title = host_binding_info(a).label;
        button(p, m.pad ? "Controller" : "Keyboard and mouse", binding(a, m.pad), "Confirm to rebind. Escape cancels.").grey =
            m.pad && host_pad_input_of(a) < 0;
        if (!m.pad) {
            button(p, "Clear key").grey = !host_binding_key(a);
            button(p, "Clear mouse button").grey = !host_binding_mouse(a);
        }
        button(p, "Restore this action", {}, "Restore the key, mouse and controller defaults.").grey = host_binding_at_default(a);
        return true;
    }
    const int number = grouped() ? m.group : m.tab;
    const int count = grouped() ? groups() : m.count;
    const char* name = m.view == Keys ? "Keyboard & mouse" : m.view == Pad ? "Controller" : m.view == Sizes ? "Resolution" : t.name;
    Row& selector = button(p, "Page", std::string(name) + " " + std::to_string(number + 1) + "/" + std::to_string(count),
                           "Left/right or L1/R1 to turn the page.");
    selector.steps = count > 1;
    selector.presses = count > 1;
    if (grouped()) {
        int n = 0;
        const char* const* sizes = m.view == Sizes ? host_opt_resolution_labels(&n) : nullptr;
        const int end = sizes ? m.sizes[number + 1] : std::min(items(), (number + 1) * kRows);
        const int selected = sizes ? host_option_row("resolution").index : -1;
        for (int i = item(1); i < end; ++i) {
            if (sizes) button(p, sizes[i], selected == i ? "Selected" : "", host_opt_resolution_note());
            else if (m.view == Keys || m.view == Pad)
                button(p, host_binding_info(i).label, binding(i, m.pad), host_binding_info(i).help);
            else p.rows.push_back(patch_row(m.patches[i]));
        }
        if (t.kind == Mods) {
            if (m.patches.empty()) selector.help = m.filter.empty() ? "No patches found." : "No patches match the search.";
            button(p, "Search", m.filter, "Clear the search to show every patch.");
        }
    } else if (t.kind == Options) {
        for (const char* key : t.keys) if (key) option(p, key);
        button(p, "Restore Defaults", {}, "Restore only the settings on this page.");
    } else if (t.kind == Bindings) {
        button(p, "Keyboard and mouse");
        button(p, "Controller");
        button(p, "Reset all bindings");
    } else if (t.kind == Account) {
        const std::string status = host_account_signed_in() + " " + host_account_outcome();
        selector.help = status;
        constexpr const char* labels[] = {"Link with Discord", "Create account", "Recover account", "Website sign-in code", "Sign out"};
        const std::string detail = host_account_detail();
        for (int i = 0; i < 5; ++i)
            button(p, labels[i], {}, detail.empty() ? status : detail).grey = !host_option_action_enabled(i);
    } else if (t.kind == Updates) {
        button(p, "Check for updates", {}, updater::status()).grey = !host_option_action_enabled(10);
        button(p, "Open release page", {}, updater::detail()).grey = !host_option_action_enabled(11);
    }
    for (auto& r : p.rows) {
        if (r.help.size() > kPanelHelpLine) r.help = plugin_menu::one_line(r.help, kPanelHelpLine);
        if (r.label.size() > 36) r.label = plugin_menu::one_line(r.label, 36);
        if (r.value.size() > 27) r.value = plugin_menu::one_line(r.value, 27);
    }
    p.cursor = std::clamp(p.cursor, 0, static_cast<int>(p.rows.size()) - 1);
    return true;
}

static bool turn_page(int dir) {
    if (m.view == Action || capturing()) return false;
    int& pos = grouped() ? m.group : m.tab;
    const int n = grouped() ? groups() : m.count;
    if (n <= 1) return false;
    pos = (pos + dir + n) % n;
    m.cursor = 0;
    return true;
}

bool turn(int dir) {
    std::lock_guard lock(menu_mutex);
    return turn_page(dir);
}

static bool set_value(int row, int index) {
    if (row < 1 || row > kRows || m.view != Main) return false;
    const Tab& t = m.current();
    if (t.kind == Mods) {
        if (item(row) >= items()) return false;
        set_patch_value(m.patches[item(row)], index != 0);
    } else {
        const char* key = t.keys[row - 1];
        if (!key || host_option_row(key).disabled) return false;
        choose(key, index);
    }
    return true;
}

bool set(int row, int index) {
    std::lock_guard lock(menu_mutex);
    return set_value(row, index);
}

bool step(int row, int dir) {
    std::lock_guard lock(menu_mutex);
    if (row < 1 || row > kRows || m.view != Main) return false;
    const char* key = m.current().keys[row - 1];
    if (!key) return false;
    const auto s = host_option_row(key);
    if (s.disabled || !s.count) return false;
    int value = key == "effect_timing"sv ? host_effect_timing_row().index : s.index;
    value = s.count > 32 ? std::clamp(value + dir, 0, s.count - 1) :
            value >= s.count ? (dir > 0 ? 0 : s.count - 1) : (value + dir + s.count) % s.count;
    if (key == "frame_cap"sv) {
        const int limit = host_option_rate_limit();
        while (value != s.index && limit > 0 && std::atoi(s.values[value]) > limit)
            value = (value + dir + s.count) % s.count;
    }
    if (key == "upscaler"sv) {
        while (value != s.index && !upscaler_offered(value)) value = (value + dir + s.count) % s.count;
    }
    return set_value(row, value);
}

static bool go_back() {
    if (m.view == Main) return false;
    if (m.view == Action) {
        m.view = m.pad ? Pad : Keys;
        m.cursor = 1 + m.action % kRows;
    } else {
        m.cursor = m.view == Pad ? 2 : 1;
        m.view = Main;
        m.group = 0;
    }
    return true;
}

bool back() {
    std::lock_guard lock(menu_mutex);
    return go_back();
}

int press(int row, std::string* question) {
    std::lock_guard lock(menu_mutex);
    if (capturing()) return 0;
    const Tab& t = m.current();
    if (m.view == Action) {
        const int a = m.action;
        if (!row) {
            if (m.pad) host_pad_capture_begin(a);
            else host_bind_capture_begin(a);
        } else {
            host_options_post([a, row, pad = m.pad] {
                if (pad || row == 3) host_binding_reset(a);
                else if (row == 1) host_binding_clear_key(a);
                else host_binding_clear_mouse(a);
                host_options_save_now();
            });
        }
        return 1;
    }
    if (!row) return turn_page(1) ? 2 : 0;
    if (m.view == Sizes) {
        choose("resolution", item(row));
        go_back();
        return 2;
    }
    if (m.view == Keys || m.view == Pad) {
        m.action = item(row);
        m.view = Action;
        m.cursor = 0;
        return 2;
    }
    if (t.kind == Mods) {
        edit(Filter, "Search patches", m.filter);
    } else if (t.kind == Bindings) {
        if (row == 3) {
            *question = "Restore all keyboard, mouse and controller bindings?";
            return 3;
        }
        m.pad = row == 2;
        m.view = m.pad ? Pad : Keys;
        m.cursor = m.group = 0;
        return 2;
    } else if (t.kind == Account) {
        if (row == 2 || row == 3) edit(row == 2 ? Create : Recover, "Account name");
        else if (row == 5) {
            *question = "Sign out of this PC?";
            return 3;
        } else host_option_action(row - 1);
    } else if (t.kind == Updates) {
        host_option_action(9 + row);
    } else {
        const char* key = row <= kRows ? t.keys[row - 1] : nullptr;
        if (!key) {
            *question = std::string("Restore defaults for ") + t.name + "?";
            return 3;
        }
        if (key == "resolution"sv) {
            open_sizes(host_option_row(key).index);
            return 2;
        }
        if (key == "frame_cap_custom_fps"sv) {
            const auto s = host_option_row(key);
            edit(Fps, "Custom frame rate (10-960)", s.values[s.index]);
        }
    }
    return 1;
}

bool confirm(int) {
    std::lock_guard lock(menu_mutex);
    const Tab& t = m.current();
    if (t.kind == Account) host_option_action(4);
    else if (t.kind == Bindings) host_options_post([] {
        host_bindings_reset_all();
        host_options_save_now();
    });
    else if (t.kind == Options) {
        host_option_restore(t.keys, kRows);
    }
    return false;
}

void frame() {
    std::lock_guard lock(menu_mutex);
    if (m.entry == None) return;
    std::string text;
    const int result = host_text_entry_poll(text);
    if (!result) return;
    host_text_entry_end();
    const Entry entry = std::exchange(m.entry, None);
    if (result != 1) return;
    if (entry == Recover) {
        m.name = text;
        edit(Code, "Recovery code");
    } else if (entry == Create) host_option_action(1, text);
    else if (entry == Code) host_option_action(2, m.name, text);
    else if (entry == Filter) {
        m.filter = text;
        filter_patches();
        m.cursor = 0;
        plugin_dialog::changed(true);
    } else if (entry == Fps) {
        const auto s = host_option_row("frame_cap_custom_fps");
        for (int i = 0; i < s.count; ++i)
            if (text == s.values[i]) choose("frame_cap_custom_fps", i);
    }
}
}  // namespace pc_menu
