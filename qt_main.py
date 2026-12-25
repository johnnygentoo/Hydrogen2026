#!/usr/bin/env python3
"""
Hydrogen 2026 -- the single-window generator, in Qt, for Linux and Windows.

The same window as the GTK app (main.py): every setting down the left, the
map previews in tabs on the right, one Generate button. Qt rather than GTK
because Qt ships cleanly in a Windows .exe. All of the work is core.bake().
"""
import os
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSplitter, QTabWidget, QVBoxLayout,
    QWidget,
)

import core
import diagnostics
import paths
from wizard import BakeWorker, _NullStream, _reveal

STYLE = """
QWidget { font-size: 14px; }
QLabel#title { font-size: 20px; font-weight: bold; margin-top: 12px; margin-bottom: 6px; }
QLabel#dim { color: palette(mid); }
QPushButton {
    border-radius: 4px; border: 1px solid #555; background-color: #333;
    font-weight: bold; min-height: 40px; padding: 0 14px;
}
QPushButton:hover { background-color: #444; }
QPushButton:disabled { color: #777; }
QPushButton#generate { background-color: #3584e4; border-color: #3584e4; color: white; }
QPushButton#generate:hover { background-color: #4a90e2; }
QPushButton#generate:disabled { background-color: #2a4a70; color: #aaa; }
QComboBox, QLineEdit { min-height: 32px; padding: 0 8px; }
QComboBox QAbstractItemView::item { min-height: 34px; padding: 0 8px; }
QProgressBar { min-height: 22px; text-align: center; }
"""


def _dark_palette():
    """Dark like the GTK app on a dark desktop, the same on Windows."""
    p = QPalette()
    for role, colour in (
            (QPalette.ColorRole.Window, "#242424"),
            (QPalette.ColorRole.WindowText, "#ffffff"),
            (QPalette.ColorRole.Base, "#1e1e1e"),
            (QPalette.ColorRole.AlternateBase, "#2a2a2a"),
            (QPalette.ColorRole.Text, "#ffffff"),
            (QPalette.ColorRole.Button, "#333333"),
            (QPalette.ColorRole.ButtonText, "#ffffff"),
            (QPalette.ColorRole.Highlight, "#3584e4"),
            (QPalette.ColorRole.HighlightedText, "#ffffff"),
            (QPalette.ColorRole.ToolTipBase, "#333333"),
            (QPalette.ColorRole.ToolTipText, "#ffffff"),
            (QPalette.ColorRole.PlaceholderText, "#888888"),
            (QPalette.ColorRole.Mid, "#9a9a9a")):
        p.setColor(role, QColor(colour))
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                 QPalette.ColorRole.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor("#6f6f6f"))
    return p


class Picture(QLabel):
    """An image scaled to fit, keeping its shape; a placeholder until set."""

    def __init__(self, name):
        super().__init__(f"[ {name} - Waiting for Bake ]")
        self.setObjectName("dim")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._pix = None

    def set_file(self, path):
        pix = QPixmap(path)
        if pix.isNull():
            return
        self._pix = pix
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(
                self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))


class HydrogenWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Hydrogen 2026 - Advanced Map Generator")
        self.resize(1200, 800)
        self.worker = None
        self.result = None

        split = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(split)

        # --- LEFT PANEL (Settings) ---
        left = QWidget()
        left_outer = QVBoxLayout(left)
        left_outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        self.col = QVBoxLayout(body)
        self.col.setContentsMargins(16, 16, 16, 16)
        self.col.setSpacing(10)
        scroll.setWidget(body)
        left_outer.addWidget(scroll, 1)
        left.setMinimumWidth(400)

        self.title("Map Settings", first=True)
        self.col.addWidget(QLabel("World Name"))
        self.world_name = QLineEdit("Hydrogen_World_01")
        self.col.addWidget(self.world_name)
        self.col.addWidget(QLabel("Seed"))
        self.seed = QLineEdit()
        self.seed.setPlaceholderText("Empty: a new map every time")
        self.seed.setToolTip("The same seed with the same settings and POI folders makes "
                             "the same map. Numbers or words.")
        self.col.addWidget(self.seed)

        # The game folder, found from Steam's own records; on a machine where
        # it is not, Browse points the POI list at it.
        self.col.addWidget(QLabel("7 Days to Die Folder"))
        row = QHBoxLayout()
        self.game_label = QLabel()
        self.game_label.setObjectName("dim")
        self.game_label.setWordWrap(True)
        row.addWidget(self.game_label, 1)
        game_btn = QPushButton("Browse...")
        game_btn.clicked.connect(self.on_game_browse)
        row.addWidget(game_btn)
        self.col.addLayout(row)

        self.preset = self.dropdown("Architectural Style (Preset)", core.PRESET_LABELS, 0)
        self.size = self.dropdown("World Size", [str(s) for s in core.WORLD_SIZES],
                                  core.WORLD_SIZES.index(8192))

        self.title("Landscape")
        self.elevation = self.dropdown("Elevation", core.ELEVATION_LABELS, 2)
        # Each feature on its own, like vanilla's sliders; all None is the
        # plain rolling hills.
        self.landforms = {k: self.dropdown(core.LANDFORM_FEATURE_LABELS[k],
                                           core.LANDFORM_AMOUNT_LABELS, 0)
                          for k in core.LANDFORM_FEATURES}

        self.title("Water")
        self.lakes = self.dropdown("Lakes", core.LAKE_LABELS, 2)
        self.lake_size = self.dropdown("Lake Size", core.LAKE_SIZE_LABELS, 1)
        self.rivers = self.dropdown("Rivers", core.RIVER_LABELS, 2)
        self.river_width = self.dropdown("River Width", core.RIVER_WIDTH_LABELS, 1)
        self.river_course = self.dropdown("River Course", core.RIVER_COURSE_LABELS, 1)
        self.lakes.currentIndexChanged.connect(self._water_sensitivity)
        self.rivers.currentIndexChanged.connect(self._water_sensitivity)

        self.title("Towns & Roads")
        self.cities = self.dropdown("Cities", core.CITY_LABELS, 2)
        self.towns = self.dropdown("Towns", core.TOWN_LABELS, 2)
        self.shape = self.dropdown("Town Shapes", core.TOWN_SHAPE_LABELS, 0)
        self.streets = self.dropdown("Street Layout", core.STREET_LABELS, 0)
        self.highways = self.dropdown("Highway Network", core.HIGHWAY_LABELS, 1)
        self.routes = self.dropdown("Highway Routes", core.ROUTE_LABELS, 1)
        self.poi_biomes = QCheckBox("Match buildings to biomes")
        self.poi_biomes.setToolTip(
            "Burnt rubble stays in the burnt forest, craters in the wasteland, as in the game.\n"
            "Off: any building in any biome.")
        self.poi_biomes.setChecked(True)
        self.col.addWidget(self.poi_biomes)

        self.title("Start Position & Traders")
        self.start = self.dropdown("Start Biome", core.START_BIOME_LABELS, 0)
        self.near_trader = QCheckBox("Start within reach of a trader")
        self.near_trader.setChecked(True)
        self.col.addWidget(self.near_trader)
        self.traders = self.dropdown("Traders in Towns", core.TRADER_COUNT_LABELS, 2)
        self.trader_place = self.dropdown("Trader Placement", core.TRADER_PLACE_LABELS, 0)
        self.trader_spacing = self.dropdown("Trader Spacing", core.TRADER_SPACING_LABELS, 0)
        self.roadside = self.dropdown("Roadside Traders", core.ROADSIDE_LABELS, 0)
        self.trader_biomes = QCheckBox("Match traders to biomes (quest order)")
        self.trader_biomes.setToolTip(
            "Rekt forest, Jen burnt forest, Bob desert, Hugh snow, Joel wasteland.\n"
            "Off: any trader anywhere, which breaks the trader quest order.")
        self.trader_biomes.setChecked(True)
        self.col.addWidget(self.trader_biomes)
        self.col.addWidget(QLabel("Which Traders"))
        self.trader_box = QWidget()
        self.trader_grid = QGridLayout(self.trader_box)
        self.trader_grid.setContentsMargins(0, 0, 0, 0)
        self.col.addWidget(self.trader_box)
        self.trader_checks = {}
        self.trader_ticks = {}      # remembered while a trader's folder is off
        self.traders.currentIndexChanged.connect(self._trader_sensitivity)

        self.title("Biome Distribution")
        self.biomes = {k: self.dropdown(core.BIOME_DISPLAY[k], core.BIOME_LABELS, 2)
                       for k in core.BIOME_KEYS}

        head = QHBoxLayout()
        mod_title = QLabel("Mod POI Loader")
        mod_title.setObjectName("title")
        head.addWidget(mod_title)
        head.addStretch(1)
        add_mod = QPushButton("+ Browse...")
        add_mod.clicked.connect(self.on_add_mod_folder)
        head.addWidget(add_mod)
        self.col.addLayout(head)
        self.mod_box = QVBoxLayout()
        self.col.addLayout(self.mod_box)
        self.mod_checks = {}
        self.col.addStretch(1)

        self.gen_btn = QPushButton("Generate Map")
        self.gen_btn.setObjectName("generate")
        self.gen_btn.clicked.connect(self.on_generate)
        gen_wrap = QVBoxLayout()
        gen_wrap.setContentsMargins(16, 8, 16, 16)
        gen_wrap.addWidget(self.gen_btn)
        left_outer.addLayout(gen_wrap)
        split.addWidget(left)

        # --- RIGHT PANEL (Tabbed Previews) ---
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(16, 16, 16, 16)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        # Overview first: it is the only one of these that reads as a map.
        self.pics = {}
        for key, name in (("overview", "Overview"), ("biome", "Biomes Map"),
                          ("dtm", "Heightmap (DTM)"), ("splat", "Splat Textures")):
            self.pics[key] = Picture(name)
            self.tabs.addTab(self.pics[key], name)
        rl.addWidget(self.tabs, 1)
        self.progress = QProgressBar()
        self.progress.setFormat("Ready to generate.")
        self.progress.setValue(0)
        rl.addWidget(self.progress)
        bottom = QHBoxLayout()
        self.status = QLabel("Ready to generate.")
        self.status.setObjectName("dim")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        # So the seed can be copied.
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bottom.addWidget(self.status, 1)
        self.open_btn = QPushButton("Open World Folder")
        self.open_btn.setVisible(False)
        self.open_btn.clicked.connect(lambda: self.result and _reveal(self.result.world_dir))
        bottom.addWidget(self.open_btn)
        rl.addLayout(bottom)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([430, 770])

        self.game_dir = paths.find_game_dir()
        self.refresh_mods()
        self._water_sensitivity()

    # -- building blocks ---------------------------------------------------

    def title(self, text, first=False):
        label = QLabel(text)
        label.setObjectName("title")
        if first:
            label.setStyleSheet("margin-top: 0;")
        self.col.addWidget(label)

    def dropdown(self, label_text, options, default_idx=1):
        self.col.addWidget(QLabel(label_text))
        box = QComboBox()
        box.addItems(list(options))
        box.setCurrentIndex(default_idx)
        self.col.addWidget(box)
        return box

    # -- POI sources and traders -------------------------------------------

    def refresh_mods(self, extra=None):
        """The POI folders: the game's and every mod's, plus any added by
        hand, all ticked; ticks already changed are kept."""
        was = {p: c.isChecked() for p, c in self.mod_checks.items()}
        added = [p for p in self.mod_checks if p not in
                 {m["path"] for m in paths.mod_prefab_dirs(self.game_dir)}]
        while self.mod_box.count():
            w = self.mod_box.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.mod_checks = {}
        self.game_label.setText(self.game_dir or "Not found - Browse to it.")
        mods = paths.mod_prefab_dirs(self.game_dir)
        mods += [{"name": os.path.basename(os.path.dirname(p)) or p, "path": p}
                 for p in added + ([extra] if extra else [])
                 if p not in {m["path"] for m in mods}]
        if not mods:
            none = QLabel("No Mod POIs found.")
            none.setObjectName("dim")
            self.mod_box.addWidget(none)
        for mod in mods:
            check = QCheckBox(mod["name"])
            check.setToolTip(mod["path"])
            check.setChecked(was.get(mod["path"], True))
            check.toggled.connect(lambda *_: self.refresh_traders())
            self.mod_checks[mod["path"]] = check
            self.mod_box.addWidget(check)
        self.refresh_traders()

    def refresh_traders(self):
        """One checkbox per trader building in the checked POI folders,
        keeping whatever was unticked before."""
        self.trader_ticks.update({n: c.isChecked() for n, c in self.trader_checks.items()})
        while self.trader_grid.count():
            w = self.trader_grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.trader_checks = {}
        on = [p for p, c in self.mod_checks.items() if c.isChecked()]
        names = core.find_traders(on)
        if not names:
            none = QLabel("No traders in the checked folders.")
            none.setObjectName("dim")
            self.trader_grid.addWidget(none, 0, 0)
        for i, name in enumerate(names):
            label = name[7:].capitalize() if name.lower().startswith("trader_") else name
            check = QCheckBox(label)
            check.setToolTip(name)
            check.setChecked(self.trader_ticks.get(name, True))
            self.trader_checks[name] = check
            self.trader_grid.addWidget(check, i // 3, i % 3)
        self._trader_sensitivity()

    def _water_sensitivity(self, *_):
        self.lake_size.setEnabled(self.lakes.currentIndex() > 0)
        rivers = self.rivers.currentIndex() > 0
        self.river_width.setEnabled(rivers)
        self.river_course.setEnabled(rivers)

    def _trader_sensitivity(self, *_):
        on = self.traders.currentIndex() > 0
        for w in (self.trader_place, self.trader_spacing, self.roadside,
                  self.trader_biomes, self.trader_box):
            w.setEnabled(on)

    def on_game_browse(self):
        d = QFileDialog.getExistingDirectory(self, "Select the 7 Days to Die folder")
        if not d:
            return
        if not os.path.isdir(os.path.join(d, "Data", "Prefabs")):
            QMessageBox.warning(
                self, "Not the game folder",
                "That folder has no Data/Prefabs in it. Pick the 7 Days to Die "
                "folder itself, usually inside steamapps/common.")
            return
        self.game_dir = d
        self.refresh_mods()

    def on_add_mod_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Select Mod Folder")
        if not d:
            return
        prefabs = os.path.join(d, "Prefabs")
        self.refresh_mods(extra=prefabs if os.path.isdir(prefabs) else d)

    # -- generating --------------------------------------------------------

    def settings(self):
        lakes, rivers = self.lakes.currentIndex(), self.rivers.currentIndex()
        ticked = [n for n, c in self.trader_checks.items() if c.isChecked()]
        return core.BakeSettings(
            world_name=self.world_name.text().strip(),
            seed=core.parse_seed(self.seed.text()),
            size=core.WORLD_SIZES[self.size.currentIndex()],
            elevation=self.elevation.currentIndex(),
            # The old single Water setting, kept in step for the log.
            water=3 if rivers else (2 if lakes else 0),
            preset=self.preset.currentIndex(),
            cities=self.cities.currentIndex(), towns=self.towns.currentIndex(),
            biomes={k: c.currentIndex() for k, c in self.biomes.items()},
            mod_paths=[p for p, c in self.mod_checks.items() if c.isChecked()],
            landforms={k: c.currentIndex() for k, c in self.landforms.items()},
            lakes=lakes, lake_size=self.lake_size.currentIndex(),
            rivers=rivers, river_width=self.river_width.currentIndex(),
            river_course=self.river_course.currentIndex(),
            highways=self.highways.currentIndex(), routes=self.routes.currentIndex(),
            town_shape=self.shape.currentIndex(), streets=self.streets.currentIndex(),
            pois_by_biome=self.poi_biomes.isChecked(),
            start_biome=self.start.currentIndex(),
            trader_near_spawn=self.near_trader.isChecked(),
            trader_by_biome=self.trader_biomes.isChecked(),
            traders=self.traders.currentIndex(),
            trader_place=self.trader_place.currentIndex(),
            trader_spacing=self.trader_spacing.currentIndex(),
            roadside_traders=self.roadside.currentIndex(),
            # All ticked means all, including any a later scan turns up.
            trader_names=None if len(ticked) == len(self.trader_checks) else ticked)

    def on_generate(self):
        st = self.settings()
        if self.traders.currentIndex() > 0 and self.trader_checks and not st.trader_names \
                and st.trader_names is not None:
            self.status.setText("Tick at least one trader, or set Traders in Towns to None.")
            return
        problems = core.validate(st)
        if problems:
            self.status.setText(problems[0])
            return
        if os.path.isdir(st.resolved_output_dir()) and os.listdir(st.resolved_output_dir()):
            answer = QMessageBox.question(
                self, "Replace world?",
                f"A world called {st.world_name} already exists. Replace it?")
            if answer != QMessageBox.StandardButton.Yes:
                return

        self.gen_btn.setEnabled(False)
        self.open_btn.setVisible(False)
        self.status.setText(f"Generating {st.world_name}...")
        self.progress.setMaximum(100)
        self.progress.setValue(0)
        self.progress.setFormat("Starting...")
        self.worker = BakeWorker(st)
        self.worker.progress.connect(self._progress)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _progress(self, i, n, msg):
        self.progress.setMaximum(n)
        self.progress.setValue(i)
        self.progress.setFormat(f"Step {i + 1} of {n}: {msg}")
        self.status.setText(msg)

    def _done(self, result):
        self.result = result
        self.progress.setValue(self.progress.maximum())
        self.progress.setFormat(f"Done - {result.poi_count:,} POIs")
        for key, path in (("overview", result.overview_png), ("biome", result.biome_png),
                          ("dtm", result.dtm_png), ("splat", result.splat_png)):
            if path and os.path.exists(path):
                self.pics[key].set_file(path)
        self.tabs.setCurrentIndex(0)
        self.status.setText(core.done_message(result))
        self.open_btn.setVisible(True)
        self.gen_btn.setEnabled(True)

    def _failed(self, short, detail, report):
        self.progress.setValue(0)
        self.progress.setFormat("Failed")
        self.status.setText(short.replace("\n\n", " "))
        self.gen_btn.setEnabled(True)
        if short == "Cancelled":
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Map generation failed")
        box.setText(short)
        show = None
        if report:
            box.setInformativeText("A diagnostic report was saved. Send it along "
                                   "if you are reporting this.")
            box.setDetailedText(open(report, encoding="utf-8", errors="replace").read())
            show = box.addButton("Show report", QMessageBox.ButtonRole.ActionRole)
        else:
            box.setDetailedText(detail)
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if show is not None and box.clickedButton() is show:
            _reveal(os.path.dirname(report))

    def closeEvent(self, event):
        # Closing while the bake thread runs would destroy a running QThread
        # and abort the process mid-write: stop after the current step.
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.status.setText("Cancelling after the current step...")
            self.worker.finished.connect(self.close)
            event.ignore()
            return
        super().closeEvent(event)


def main():
    if sys.stdout is None:
        sys.stdout = _NullStream()
    if sys.stderr is None:
        sys.stderr = _NullStream()
    diagnostics.setup_logging()
    diagnostics.install_excepthooks()

    app = QApplication(sys.argv)
    app.setApplicationName("Hydrogen 2026")
    # Konso is the project typeface; bundled, so Windows has it too.
    for f in paths.font_files():
        QFontDatabase.addApplicationFont(f)
    if "Konso" in QFontDatabase.families():
        app.setFont(QFont("Konso", 10))
    app.setStyle("Fusion")
    app.setPalette(_dark_palette())
    app.setStyleSheet(STYLE)
    w = HydrogenWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
