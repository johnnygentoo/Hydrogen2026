import gi
gi.require_version('Gtk', '4.0')
from gi.repository import Gtk, GLib, Gio
import sys

class HydrogenApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id='com.kami.hydrogen2026',
                         flags=Gio.ApplicationFlags.FLAGS_NONE)

    def do_activate(self):
        win = self.props.active_window
        if not win:
            win = HydrogenWindow(application=self)
        win.present()

class HydrogenWindow(Gtk.ApplicationWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_default_size(1024, 768)
        self.set_title("Hydrogen 2026 - 7DTD Map Generator")
        
        # HeaderBar
        header = Gtk.HeaderBar()
        self.set_titlebar(header)
        
        # Main Layout (Paned splits screen left/right)
        paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
        self.set_child(paned)
        
        # --- LEFT PANEL (Controls) ---
        left_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        left_box.set_margin_top(16)
        left_box.set_margin_bottom(16)
        left_box.set_margin_start(16)
        left_box.set_margin_end(16)
        left_box.set_size_request(320, -1)
        
        title = Gtk.Label(label="Map Settings")
        title.add_css_class("title-2")
        title.set_halign(Gtk.Align.START)
        left_box.append(title)
        
        # Map Size Dropdown
        left_box.append(Gtk.Label(label="World Size", halign=Gtk.Align.START))
        self.size_combo = Gtk.DropDown.new_from_strings(["4096 (Tiny)", "8192 (Standard)", "10240 (Large)"])
        self.size_combo.set_selected(1) # Default to 8192
        left_box.append(self.size_combo)
        
        # Biome Sliders (Placeholders for now)
        left_box.append(Gtk.Label(label="Wasteland Density", halign=Gtk.Align.START))
        wasteland_slider = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 100, 1)
        wasteland_slider.set_value(25)
        left_box.append(wasteland_slider)
        
        left_box.append(Gtk.Label(label="City Density", halign=Gtk.Align.START))
        city_slider = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 100, 1)
        city_slider.set_value(50)
        left_box.append(city_slider)
        
        # Spacer to push button to bottom
        spacer = Gtk.Box()
        spacer.set_vexpand(True)
        left_box.append(spacer)
        
        # Generate Button
        self.gen_btn = Gtk.Button(label="Generate Map")
        self.gen_btn.add_css_class("suggested-action")
        self.gen_btn.connect("clicked", self.on_generate_clicked)
        left_box.append(self.gen_btn)
        
        paned.set_start_child(left_box)
        
        # --- RIGHT PANEL (Preview Canvas) ---
        right_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        right_box.set_hexpand(True)
        right_box.set_vexpand(True)
        
        # This will eventually hold a Gtk.Picture or Cairo canvas showing the biomes.png
        self.preview_label = Gtk.Label(label="[ Map Preview Canvas ]\nWill display biomes.png / dtm.raw")
        self.preview_label.set_hexpand(True)
        self.preview_label.set_vexpand(True)
        self.preview_label.add_css_class("dim-label")
        right_box.append(self.preview_label)
        
        paned.set_end_child(right_box)

    def on_generate_clicked(self, button):
        self.preview_label.set_label("Baking map arrays... (Simulated)")
        button.set_label("Generating...")
        button.set_sensitive(False)
        # We will add the background generation thread here later!

if __name__ == '__main__':
    app = HydrogenApp()
    app.run(sys.argv)
