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
import core
import diagnostics
import map_generator
import poi_packer
import boilerplate
import paths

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

        seed_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        seed_box.append(Gtk.Label(label="Seed", halign=Gtk.Align.START))
        self.seed_entry = Gtk.Entry()
        self.seed_entry.set_placeholder_text("Empty: a new map every time")
        self.seed_entry.set_tooltip_text("The same seed with the same settings and POI folders "
                                         "makes the same map. Numbers or words.")
        seed_box.append(self.seed_entry)
        left_box.append(seed_box)
        
        # The Flavorful Presets (Cascades generation style without touching sliders)
        preset_opts = ["Standard Generation", "Morioh (Suburban Paradise)", "Mega-City One (Judge Dredd)", "Chicago (Grid Block)", "Wasteland Nightmare"]
        self.preset_combo = self.add_dropdown(left_box, "Architectural Style (Preset)", preset_opts, 0)
        
        self.size_combo = self.add_dropdown(
            left_box, "World Size", [str(s) for s in core.WORLD_SIZES],
            core.WORLD_SIZES.index(8192))
        land_title = Gtk.Label(label="Landscape")
        land_title.add_css_class("title-2")
        land_title.set_halign(Gtk.Align.START)
        land_title.set_margin_top(12)
        left_box.append(land_title)
        self.elev_combo = self.add_dropdown(left_box, "Elevation", core.ELEVATION_LABELS, 2)
        # Each feature on its own, like vanilla's sliders; all None is the
        # plain rolling hills.
        self.landform_combos = {}
        for key in core.LANDFORM_FEATURES:
            self.landform_combos[key] = self.add_dropdown(
                left_box, core.LANDFORM_FEATURE_LABELS[key], core.LANDFORM_AMOUNT_LABELS, 0)

        water_title = Gtk.Label(label="Water")
        water_title.add_css_class("title-2")
        water_title.set_halign(Gtk.Align.START)
        water_title.set_margin_top(12)
        left_box.append(water_title)
        self.lakes_combo = self.add_dropdown(left_box, "Lakes", core.LAKE_LABELS, 2)
        self.lake_size_combo = self.add_dropdown(left_box, "Lake Size", core.LAKE_SIZE_LABELS, 1)
        self.rivers_combo = self.add_dropdown(left_box, "Rivers", core.RIVER_LABELS, 2)
        self.river_width_combo = self.add_dropdown(left_box, "River Width", core.RIVER_WIDTH_LABELS, 1)
        self.river_course_combo = self.add_dropdown(left_box, "River Course", core.RIVER_COURSE_LABELS, 1)
        self.lakes_combo.connect("notify::selected", self._water_sensitivity)
        self.rivers_combo.connect("notify::selected", self._water_sensitivity)

        towns_title = Gtk.Label(label="Towns & Roads")
        towns_title.add_css_class("title-2")
        towns_title.set_halign(Gtk.Align.START)
        towns_title.set_margin_top(12)
        left_box.append(towns_title)
        self.cities_combo = self.add_dropdown(left_box, "Cities", ["None", "Few", "Default", "Many", "Mega Cities"], 2)
        self.towns_combo = self.add_dropdown(left_box, "Towns", ["None", "Few", "Default", "Many"], 2)
        self.shape_combo = self.add_dropdown(left_box, "Town Shapes", core.TOWN_SHAPE_LABELS, 0)
        self.streets_combo = self.add_dropdown(left_box, "Street Layout", core.STREET_LABELS, 0)
        self.highways_combo = self.add_dropdown(left_box, "Highway Network", core.HIGHWAY_LABELS, 1)
        self.routes_combo = self.add_dropdown(left_box, "Highway Routes", core.ROUTE_LABELS, 1)
        self.poi_biomes_check = Gtk.CheckButton(label="Match buildings to biomes")
        self.poi_biomes_check.set_tooltip_text(
            "Burnt rubble stays in the burnt forest, craters in the wasteland, as in the game.\n"
            "Off: any building in any biome.")
        self.poi_biomes_check.set_active(True)
        left_box.append(self.poi_biomes_check)

        start_title = Gtk.Label(label="Start Position & Traders")
        start_title.add_css_class("title-2")
        start_title.set_halign(Gtk.Align.START)
        start_title.set_margin_top(12)
        left_box.append(start_title)

        self.start_combo = self.add_dropdown(left_box, "Start Biome", core.START_BIOME_LABELS, 0)
        self.near_trader_check = Gtk.CheckButton(label="Start within reach of a trader")
        self.near_trader_check.set_active(True)
        left_box.append(self.near_trader_check)
        self.traders_combo = self.add_dropdown(left_box, "Traders in Towns", core.TRADER_COUNT_LABELS, 2)
        self.trader_place_combo = self.add_dropdown(left_box, "Trader Placement", core.TRADER_PLACE_LABELS, 0)
        self.trader_spacing_combo = self.add_dropdown(left_box, "Trader Spacing", core.TRADER_SPACING_LABELS, 0)
        self.roadside_combo = self.add_dropdown(left_box, "Roadside Traders", core.ROADSIDE_LABELS, 0)
        self.trader_biomes_check = Gtk.CheckButton(label="Match traders to biomes (quest order)")
        self.trader_biomes_check.set_tooltip_text(
            "Rekt forest, Jen burnt forest, Bob desert, Hugh snow, Joel wasteland.\n"
            "Off: any trader anywhere, which breaks the trader quest order.")
        self.trader_biomes_check.set_active(True)
        left_box.append(self.trader_biomes_check)
        which = Gtk.Label(label="Which Traders", halign=Gtk.Align.START)
        left_box.append(which)
        # Filled from the checked POI folders, and refilled when they change.
        self.trader_list_box = Gtk.FlowBox()
        self.trader_list_box.set_selection_mode(Gtk.SelectionMode.NONE)
        self.trader_list_box.set_max_children_per_line(3)
        left_box.append(self.trader_list_box)
        self.trader_checks = {}
        self.trader_ticks = {}      # remembered while a trader's folder is off
        self.traders_combo.connect("notify::selected", self._trader_sensitivity)
        
        biome_title = Gtk.Label(label="Biome Distribution")
        biome_title.add_css_class("title-2")
        biome_title.set_halign(Gtk.Align.START)
        biome_title.set_margin_top(12)
        left_box.append(biome_title)
        
        # Driven by core.BIOME_KEYS so both front ends stay in step; burnt forest
        # was missing entirely despite covering 13-20% of every shipped map.
        biome_opts = list(core.BIOME_LABELS)
        self.biome_combos = {}
        for key in core.BIOME_KEYS:
            self.biome_combos[key] = self.add_dropdown(
                left_box, core.BIOME_DISPLAY[key], biome_opts, 2)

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
        # Same discovery as the Qt wizard: Steam libraries from the registry
        # and libraryfolders.vdf, plus both Mods folders. The old scan only
        # looked under one hardcoded /steam path, so on any other machine the
        # vanilla POIs were never offered.
        mods = paths.mod_prefab_dirs()
        if not mods:
            no_mods = Gtk.Label(label="No Mod POIs found.", halign=Gtk.Align.START)
            no_mods.add_css_class("dim-label")
            self.mod_list_box.append(no_mods)
        else:
            for mod in mods:
                check = Gtk.CheckButton(label=mod["name"])
                check.set_active(True) # Default load all mods
                check.connect("toggled", lambda *_: self.refresh_traders())
                self.mod_checkboxes[mod["path"]] = check
                self.mod_list_box.append(check)
        self.refresh_traders()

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
        
        # Overview first: it is the only one of these that reads as a map.
        self.overview_pic = self.create_tab_canvas("Overview")
        self.biome_pic = self.create_tab_canvas("Biomes Map")
        self.dtm_pic = self.create_tab_canvas("Heightmap (DTM)")
        self.splat_pic = self.create_tab_canvas("Splat Textures")

        right_box.append(self.stack)

        self.progress = Gtk.ProgressBar()
        self.progress.set_show_text(True)
        self.progress.set_text("Ready to generate.")
        # Visible from the start: a bar that only appears once work begins is a
        # bar nobody knows exists.
        self.progress.set_visible(True)
        right_box.append(self.progress)

        self.status_label = Gtk.Label(label="Ready to generate.")
        self.status_label.add_css_class("dim-label")
        self.status_label.set_wrap(True)
        self.status_label.set_selectable(True)      # so the seed can be copied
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

    def refresh_traders(self):
        """One checkbox per trader building in the checked POI folders,
        keeping whatever was unticked before."""
        self.trader_ticks.update({n: c.get_active() for n, c in self.trader_checks.items()})
        child = self.trader_list_box.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.trader_list_box.remove(child)
            child = nxt
        self.trader_checks = {}
        paths_on = [p for p, c in self.mod_checkboxes.items() if c.get_active()]
        names = core.find_traders(paths_on)
        if not names:
            none = Gtk.Label(label="No traders in the checked folders.", halign=Gtk.Align.START)
            none.add_css_class("dim-label")
            self.trader_list_box.append(none)
        for name in names:
            label = name[7:].capitalize() if name.lower().startswith("trader_") else name
            check = Gtk.CheckButton(label=label)
            check.set_tooltip_text(name)
            check.set_active(self.trader_ticks.get(name, True))
            self.trader_checks[name] = check
            self.trader_list_box.append(check)
        self._trader_sensitivity()

    def _water_sensitivity(self, *_):
        self.lake_size_combo.set_sensitive(self.lakes_combo.get_selected() > 0)
        rivers = self.rivers_combo.get_selected() > 0
        self.river_width_combo.set_sensitive(rivers)
        self.river_course_combo.set_sensitive(rivers)

    def _trader_sensitivity(self, *_):
        on = self.traders_combo.get_selected() > 0
        for w in (self.trader_place_combo, self.trader_spacing_combo,
                  self.roadside_combo, self.trader_biomes_check, self.trader_list_box):
            w.set_sensitive(on)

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
                        check.connect("toggled", lambda *_: self.refresh_traders())
                        self.mod_checkboxes[folder_path] = check
                        self.mod_list_box.append(check)
                        self.refresh_traders()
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

        self.status_label.set_label(f"Generating {world_name}...")
        button.set_sensitive(False)

        world_size = core.WORLD_SIZES[self.size_combo.get_selected()]
        lakes = self.lakes_combo.get_selected()
        rivers = self.rivers_combo.get_selected()
        # The old single Water setting, kept in step for the log and anything
        # still reading it.
        water_mode = 3 if rivers else (2 if lakes else 0)
        style_idx = self.preset_combo.get_selected()
        elev_mode = self.elev_combo.get_selected()
        city_mode = self.cities_combo.get_selected()
        town_mode = self.towns_combo.get_selected()

        weights = {k: c.get_selected() for k, c in self.biome_combos.items()}

        active_mod_paths = [path for path, check in self.mod_checkboxes.items()
                            if check.get_active()]

        ticked = [n for n, c in self.trader_checks.items() if c.get_active()]
        if self.traders_combo.get_selected() > 0 and self.trader_checks and not ticked:
            self.status_label.set_label("Tick at least one trader, or set Traders in Towns to None.")
            button.set_sensitive(True)
            return

        settings = core.BakeSettings(
            world_name=world_name, seed=core.parse_seed(self.seed_entry.get_text()), size=world_size, elevation=elev_mode,
            water=water_mode, preset=style_idx, cities=city_mode,
            towns=town_mode, biomes=weights, mod_paths=active_mod_paths,
            landforms={k: c.get_selected() for k, c in self.landform_combos.items()},
            lakes=lakes, lake_size=self.lake_size_combo.get_selected(),
            rivers=rivers, river_width=self.river_width_combo.get_selected(),
            river_course=self.river_course_combo.get_selected(),
            highways=self.highways_combo.get_selected(),
            routes=self.routes_combo.get_selected(),
            town_shape=self.shape_combo.get_selected(),
            streets=self.streets_combo.get_selected(),
            pois_by_biome=self.poi_biomes_check.get_active(),
            start_biome=self.start_combo.get_selected(),
            trader_near_spawn=self.near_trader_check.get_active(),
            trader_by_biome=self.trader_biomes_check.get_active(),
            traders=self.traders_combo.get_selected(),
            trader_place=self.trader_place_combo.get_selected(),
            trader_spacing=self.trader_spacing_combo.get_selected(),
            roadside_traders=self.roadside_combo.get_selected(),
            # All ticked means all, including any a later scan turns up.
            trader_names=None if len(ticked) == len(self.trader_checks) else ticked)
        target_dir = settings.resolved_output_dir()

        problems = core.validate(settings)
        if problems:
            self.status_label.set_label(problems[0])
            button.set_sensitive(True)
            return

        if os.path.isdir(target_dir) and os.listdir(target_dir):
            self.confirm_replace(settings, button)
            return
        self.start_bake(settings, button)

    def confirm_replace(self, settings, button):
        """Asks before baking over a world that is already there. Closing the
        dialog or pressing Escape keeps the world."""
        dialog = Gtk.AlertDialog()
        dialog.set_message("Replace world?")
        dialog.set_detail(f"A world called {settings.world_name} already exists. Replace it?")
        dialog.set_buttons(["Cancel", "Replace"])
        dialog.set_cancel_button(0)
        dialog.set_default_button(0)

        def answered(dlg, result):
            try:
                choice = dlg.choose_finish(result)
            except GLib.Error:
                choice = 0
            if choice == 1:
                self.start_bake(settings, button)
            else:
                self.status_label.set_label(f"Kept {settings.world_name}. Nothing was generated.")
                button.set_sensitive(True)

        self.status_label.set_label(f"{settings.world_name} already exists.")
        dialog.choose(self, None, answered)

    def start_bake(self, settings, button):
        target_dir = settings.resolved_output_dir()
        self.status_label.set_label(f"Generating {settings.world_name}...")
        self.progress.set_visible(True)
        self.progress.set_fraction(0.0)
        self.progress.set_text("Starting...")

        def progress(i, total, msg):
            GLib.idle_add(self._set_progress, i, total, msg)

        def bake():
            # The pipeline lives in core.bake(), shared with the Qt wizard, so
            # both front ends get the same stage instrumentation, world
            # validation and crash reporting rather than drifting apart.
            #
            # This thread previously had no exception handling at all: a failure
            # killed it silently, leaving the button greyed out and the status
            # label on "Generating..." forever.
            try:
                result = core.bake(settings, on_progress=progress)
                GLib.idle_add(self.on_generation_complete, result, button)
            except Exception as exc:
                traceback.print_exc()
                report = diagnostics.write_report(
                    exc=exc, settings=settings, world_dir=target_dir)
                GLib.idle_add(self.on_generation_failed, exc, button, report)

        threading.Thread(target=bake, daemon=True).start()

    def _set_progress(self, i, total, msg):
        """
        Advances the bar to the START of step i and shows what is running. The
        heightmap stage alone takes 31 seconds on a 16384 map, so a static
        label with no bar looked indistinguishable from a hang.
        """
        self.progress.set_fraction(i / float(total))
        self.progress.set_text(f"Step {i + 1} of {total}: {msg}")
        self.status_label.set_label(msg)
        return False

    def on_generation_complete(self, result, button):
        self.progress.set_fraction(1.0)
        self.progress.set_text(f"Done - {result.poi_count:,} POIs")

        for pic, path in ((self.overview_pic, result.overview_png),
                          (self.biome_pic, result.biome_png),
                          (self.dtm_pic, result.dtm_png),
                          (self.splat_pic, result.splat_png)):
            if path and os.path.exists(path):
                pic.set_filename(path)
                pic._placeholder.set_visible(False)

        self.stack.set_visible_child_name("overview")
        self.status_label.set_label(core.done_message(result))
        button.set_sensitive(True)
        return False

    def on_generation_failed(self, exc, button, report=None):
        stage = getattr(exc, "hydrogen_stage", None)
        self.progress.set_fraction(0.0)
        self.progress.set_text(f"Failed during '{stage}'" if stage else "Failed")
        where = f" during '{stage}'" if stage else ""
        self.status_label.set_label(f"Failed{where}: {type(exc).__name__}: {exc}")
        button.set_sensitive(True)

        detail = f"{type(exc).__name__}: {exc}"
        if stage:
            detail = f"Failed during '{stage}'.\n\n{detail}"
        if isinstance(exc, core.WorldInvalid) and exc.problems:
            detail += "\n\n" + "\n".join(f"- {p}" for p in exc.problems[:8])
        if report:
            detail += f"\n\nDiagnostic report:\n{report}"
        else:
            detail += "\n\nFull traceback was printed to the terminal."

        dialog = Gtk.AlertDialog()
        dialog.set_message("Map generation failed")
        dialog.set_detail(detail)
        dialog.show(self)
        return False

if __name__ == '__main__':
    diagnostics.setup_logging()
    diagnostics.install_excepthooks()
    app = HydrogenApp()
    app.run(sys.argv)
