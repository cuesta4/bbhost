#pragma once

#include "engine/plugin_dialog.h"

namespace pc_menu {
enum Category { Display, Graphics, Controls, Enhancements, Settings, Patches };
void start(Category category);
bool active();
void finish();
bool page(plugin_dialog::Page& out);
bool turn(int dir);
bool step(int row, int dir);
bool set(int row, int index);
int press(int row, std::string* question);
bool confirm(int row);
bool subpage();
bool back();
void frame();
bool capturing();

// The same switches and live patch groups as F9.
void read_patches();
int patch_count();
plugin_dialog::Row patch_row(int index);
void set_patch_value(int index, bool on);
}  // namespace pc_menu
