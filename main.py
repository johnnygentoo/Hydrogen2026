import gi
gi.require_version('Gtk', '4.0')
from gi.repository import Gtk, GLib, Gio, Gdk
import sys
import os
import threading
import traceback

import numpy as np
from PIL import Image

# Import backend modules
import map_generator
import poi_packer
import boilerplate
import poi_parser

# Resolve everything against the script's own directory. The Makefile wrapper
# cd's here before running, but the module also has to work when launched from
# anywhere else -- poi_db.json was read and written as a bare relative path.
APP_DIR = os.path.dirname(os.path.abspath(__file__))
POI_DB_PATH = os.path.join(APP_DIR, "poi_db.json")

class HydrogenApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id='com.kami.hydrogen2026',
                         flags=Gio.ApplicationFlags.FLAGS_NONE)

    def do_startup(self):
        Gtk.Application.do_startup(self)
        css_path = os.path.join(APP_DIR, "style.css")
        if os.path.exists(css_path):
            css_provider = Gtk.CssProvider()
            css_provider.load_from_path(css_path)
            display = Gdk.Display.get_default()
            if display is not None:
                # Deprecated since GTK 4.10 but still the only binding PyGObject
                # exposes: Gtk.style_context_add_provider_for_display is absent
                # on GTK 4.20.4 / PyGObject here, so the class method stays.
                Gtk.StyleContext.add_provider_for_display(
                    display, css_provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
                )

    def do_activate(self):
        win = self.props.active_window
        if not win:
            win = HydrogenWindow(application=self)
        win.present()

class HydrogenWindow(Gtk.ApplicationWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_default_size(1200, 800)
        self.set_title("Hydrogen 2026 - Advanced Map Generator")
        
        header = Gtk.HeaderBar()
        self.set_titlebar(header)
        
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        self.set_child(paned)
        
        # --- LEFT PANEL (Settings) ---
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_size_request(400, -1)
        
        left_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        left_box.set_margin_top(16)
        left_box.set_margin_bottom(16)
        left_box.set_margin_start(16)
        left_box.set_margin_end(16)
        
        title = Gtk.Label(label="Map Settings")
        title.add_css_class("title-2")
        title.set_halign(Gtk.Align.START)
        left_box.append(title)
        
        name_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        name_label = Gtk.Label(label="World Name", halign=Gtk.Align.START)
        self.world_name_entry = Gtk.Entry()
        self.world_name_entry.set_text("Hydrogen_World_01")
        name_box.append(name_label)
        name_box.append(self.world_name_entry)
        left_box.append(name_box)
        
        # The Flavorful Presets (Cascades generation style without touching sliders)
        preset_opts = ["Standard Generation", "Morioh (Suburban Paradise)", "Mega-City One (Judge Dredd)", "Chicago (Grid Block)", "Wasteland Nightmare"]
        self.preset_combo = self.add_dropdown(left_box, "Architectural Style (Preset)", preset_opts, 0)
        
        self.size_combo = self.add_dropdown(left_box, "World Size", ["4096", "8192", "10240", "16384"], 1)
        self.elev_combo = self.add_dropdown(left_box, "Landscape / Elevation", ["Flat", "Smooth Hills", "Default", "Mountainous", "Extreme"], 2)
        self.water_combo = self.add_dropdown(left_box, "Water Bodies", ["None", "Ponds Only", "Lakes", "Rivers & Lakes"], 3)
        self.cities_combo = self.add_dropdown(left_box, "Cities", ["None", "Few", "Default", "Many", "Mega Cities"], 2)
        self.towns_combo = self.add_dropdown(left_box, "Towns", ["None", "Few", "Default", "Many"], 2)
        
        biome_title = Gtk.Label(label="Biome Distribution")
        biome_title.add_css_class("title-2")
        biome_title.set_halign(Gtk.Align.START)
        biome_title.set_margin_top(12)
        left_box.append(biome_title)
        
        biome_opts = ["None", "Sparse", "Normal", "Heavy", "All"]
        self.forest_combo = self.add_dropdown(left_box, "Forest", biome_opts, 2)
        self.wasteland_combo = self.add_dropdown(left_box, "Wasteland", biome_opts, 2)
        self.desert_combo = self.add_dropdown(left_box, "Desert", biome_opts, 2)
        self.snow_combo = self.add_dropdown(left_box, "Snow", biome_opts, 2)

        # Mod POI Loader Section
        mod_title_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        mod_title = Gtk.Label(label="Mod POI Loader")
        mod_title.add_css_class("title-2")
        mod_title.set_halign(Gtk.Align.START)
        mod_title_box.append(mod_title)
        
        add_mod_btn = Gtk.Button(label="+ Browse...")
        add_mod_btn.set_halign(Gtk.Align.END)
        add_mod_btn.set_hexpand(True)
        add_mod_btn.connect("clicked", self.on_add_mod_folder_clicked)
        mod_title_box.append(add_mod_btn)
        
        left_box.append(mod_title_box)
        
        self.mod_list_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        left_box.append(self.mod_list_box)
        
        self.mod_checkboxes = {}
        mods = poi_parser.scan_for_mod_folders()
        if not mods:
            no_mods = Gtk.Label(label="No Mod POIs found.", halign=Gtk.Align.START)
            no_mods.add_css_class("dim-label")
            self.mod_list_box.append(no_mods)
        else:
            for mod in mods:
                check = Gtk.CheckButton(label=mod["name"])
                check.set_active(True) # Default load all mods
                self.mod_checkboxes[mod["path"]] = check
                self.mod_list_box.append(check)

        spacer = Gtk.Box()
        spacer.set_vexpand(True)
        left_box.append(spacer)
        
        self.gen_btn = Gtk.Button(label="Generate Map")
        self.gen_btn.add_css_class("suggested-action")
        self.gen_btn.connect("clicked", self.on_generate_clicked)
        left_box.append(self.gen_btn)
        
        scroll.set_child(left_box)
        paned.set_start_child(scroll)
        
        # --- RIGHT PANEL (Dynamic Tabbed Previews) ---
        right_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        right_box.set_hexpand(True)
        right_box.set_vexpand(True)
        right_box.set_margin_top(16)
        right_box.set_margin_bottom(16)
        right_box.set_margin_start(16)
        right_box.set_margin_end(16)
        
        # Stack Switcher (Tabs)
        self.stack = Gtk.Stack()
        self.stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        self.stack.set_hexpand(True)
        self.stack.set_vexpand(True)
        
        stack_switcher = Gtk.StackSwitcher()
        stack_switcher.set_stack(self.stack)
        stack_switcher.set_halign(Gtk.Align.CENTER)
        right_box.append(stack_switcher)
        
        # Setup the 3 view canvases
        self.biome_pic = self.create_tab_canvas("Biomes Map")
        self.dtm_pic = self.create_tab_canvas("Heightmap (DTM)")
        self.splat_pic = self.create_tab_canvas("Splat Textures")
        
        right_box.append(self.stack)
        
        self.status_label = Gtk.Label(label="Ready to generate.")
        self.status_label.add_css_class("dim-label")
        right_box.append(self.status_label)
        
        paned.set_end_child(right_box)

    def add_dropdown(self, parent, label_text, options, default_idx=1):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        label = Gtk.Label(label=label_text, halign=Gtk.Align.START)
        dropdown = Gtk.DropDown.new_from_strings(options)
        dropdown.set_selected(default_idx)
        box.append(label)
        box.append(dropdown)
        parent.append(box)
        return dropdown

    def on_add_mod_folder_clicked(self, button):
        # Using the modern GTK 4.10+ FileDialog which handles Hyprland portals better
        try:
            dialog = Gtk.FileDialog.new()
            dialog.set_title("Select Mod Folder")
            
            def on_folder_selected(dialog_obj, result):
                try:
                    file_obj = dialog_obj.select_folder_finish(result)
                    if file_obj:
                        folder_path = file_obj.get_path()
                        mod_name = os.path.basename(folder_path)
                        check = Gtk.CheckButton(label=f"[Custom] {mod_name}")
                        check.set_active(True)
                        self.mod_checkboxes[folder_path] = check
                        self.mod_list_box.append(check)
                except GLib.Error as e:
                    print("Selection cancelled or portal error:", e)
                    
            dialog.select_folder(self, None, on_folder_selected)
        except AttributeError:
            # Fallback for older GTK4 versions if FileDialog is missing
            print("Gtk.FileDialog not found, portal might be broken.")

    def create_tab_canvas(self, name):
        overlay = Gtk.Overlay()
        placeholder = Gtk.Label(label=f"[ {name} - Waiting for Bake ]")
        placeholder.add_css_class("dim-label")
        overlay.set_child(placeholder)
        
        pic = Gtk.Picture()
        pic.set_hexpand(True)
        pic.set_vexpand(True)
        pic.set_can_shrink(True)
        
        overlay.add_overlay(pic)
        self.stack.add_titled(overlay, name.lower().replace(" ", ""), name)
        
        # Store a reference to the placeholder so we can hide it later
        pic._placeholder = placeholder 
        return pic

    def on_generate_clicked(self, button):
        world_name = self.world_name_entry.get_text().strip()
        if not world_name:
            self.status_label.set_label("Enter a world name first.")
            return

        target_dir = os.path.expanduser(
            f"~/.local/share/7DaysToDie/GeneratedWorlds/{world_name}")
        self.status_label.set_label(f"Generating {world_name}...")
        button.set_sensitive(False)

        sizes = [4096, 8192, 10240, 16384]
        world_size = sizes[self.size_combo.get_selected()]
        water_mode = self.water_combo.get_selected()
        style_idx = self.preset_combo.get_selected()
        elev_mode = self.elev_combo.get_selected()
        city_mode = self.cities_combo.get_selected()
        town_mode = self.towns_combo.get_selected()

        weights = {
            "forest": self.forest_combo.get_selected(),
            "wasteland": self.wasteland_combo.get_selected(),
            "desert": self.desert_combo.get_selected(),
            "snow": self.snow_combo.get_selected()
        }

        active_mod_paths = [path for path, check in self.mod_checkboxes.items()
                            if check.get_active()]

        def progress(msg):
            GLib.idle_add(self.status_label.set_label, msg)

        def bake():
            # Every step below used to run with no exception handling at all, in
            # a daemon thread. Any failure killed the thread silently: the button
            # stayed greyed out and the status label sat on "Generating..."
            # forever with no error anywhere in the UI.
            try:
                os.makedirs(target_dir, exist_ok=True)

                progress("Scanning POIs...")
                poi_parser.build_poi_database(active_mod_paths, POI_DB_PATH)

                progress("Baking heightmap...")
                raw_path, dtm_png_path, height_array = map_generator.generate_heightmap(
                    target_dir, size=world_size, water_mode=water_mode,
                    elev_mode=elev_mode)

                progress("Baking biomes...")
                biome_path = map_generator.generate_biomes(
                    target_dir, size=world_size, weights=weights,
                    height_array=height_array, water_mode=water_mode)

                progress("Baking splat maps...")
                splat_path = map_generator.generate_splatmaps(
                    target_dir, size=world_size, height_array=height_array)

                # Keep POIs out of the water the biome pass just flooded.
                biome_rgb = np.array(Image.open(biome_path).convert("RGB"))
                water = np.array(map_generator.BIOME_COLORS["water"], dtype=np.uint8)
                water_mask = np.all(biome_rgb == water, axis=-1)

                progress("Packing cities...")
                poi_packer.pack_cities(
                    target_dir, map_size=world_size, poi_db_path=POI_DB_PATH,
                    style_preset=style_idx, water_mask=water_mask,
                    city_density=city_mode, town_density=town_mode)

                progress("Writing world files...")
                boilerplate.bake_boilerplate(
                    target_dir, world_name, size=world_size,
                    height_array=height_array, biome_array=biome_rgb)

                GLib.idle_add(self.on_generation_complete, biome_path,
                              dtm_png_path, splat_path, button, target_dir)
            except Exception as exc:
                traceback.print_exc()
                GLib.idle_add(self.on_generation_failed, exc, button)

        threading.Thread(target=bake, daemon=True).start()

    def on_generation_complete(self, biome_path, dtm_path, splat_path, button, target_dir):
        for pic, path in ((self.biome_pic, biome_path),
                          (self.dtm_pic, dtm_path),
                          (self.splat_pic, splat_path)):
            if path and os.path.exists(path):
                pic.set_filename(path)
                pic._placeholder.set_visible(False)

        self.status_label.set_label(f"Done. World written to {target_dir}")
        button.set_sensitive(True)
        return False

    def on_generation_failed(self, exc, button):
        self.status_label.set_label(f"Failed: {type(exc).__name__}: {exc}")
        button.set_sensitive(True)

        dialog = Gtk.AlertDialog()
        dialog.set_message("Map generation failed")
        dialog.set_detail(f"{type(exc).__name__}: {exc}\n\n"
                          f"Full traceback was printed to the terminal.")
        dialog.show(self)
        return False

if __name__ == '__main__':
    app = HydrogenApp()
    app.run(sys.argv)
