#!/usr/bin/env python3
"""
Hydrogen 2026 -- step-by-step world generator (Qt front end).

Built for people who have never opened a terminal: it finds the game itself,
explains every choice in plain language, and never shows a traceback. All of the
actual work lives in core.py, which the GTK front end uses too.
"""
import os
import subprocess
import random
import sys
import traceback

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSizePolicy, QVBoxLayout, QWizard, QWizardPage,
)

import core
import diagnostics
import paths

PREVIEW_PX = 320


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

class PreviewWorker(QThread):
    ready = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings

    def run(self):
        try:
            h, biome = core.preview_biomes(self.settings, size=PREVIEW_PX)
            self.ready.emit(_relief(h, biome))
        except Exception as exc:
            self.failed.emit(str(exc))


class BakeWorker(QThread):
    progress = pyqtSignal(int, int, str)
    log = pyqtSignal(str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str, str, str)   # summary, detail, report path

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        class Tee:
            def __init__(self, emit):
                self.emit = emit
                self.buf = ""

            def write(self, text):
                self.buf += text
                while "\n" in self.buf:
                    line, self.buf = self.buf.split("\n", 1)
                    if line.strip():
                        self.emit(line.rstrip())

            def flush(self):
                pass

        old_stdout = sys.stdout if sys.stdout is not None else _NullStream()
        sys.stdout = Tee(self.log.emit)
        try:
            result = core.bake(
                self.settings,
                on_progress=lambda i, n, m: self.progress.emit(i, n, m),
                should_cancel=lambda: self._cancel)
            self.done.emit(result)
        except core.BakeCancelled:
            self.failed.emit("Cancelled", "Generation was cancelled.", "")
        except Exception as exc:
            stage = getattr(exc, "hydrogen_stage", None)
            summary = f"{type(exc).__name__}: {exc}"
            if stage:
                summary = f"Failed during '{stage}'.\n\n{summary}"
            report = diagnostics.write_report(
                exc=exc, settings=self.settings,
                world_dir=self.settings.resolved_output_dir()) or ""
            self.failed.emit(summary, traceback.format_exc(), report)
        finally:
            sys.stdout = old_stdout


# ---------------------------------------------------------------------------
# Shared widgets
# ---------------------------------------------------------------------------

def _relief(height, biome):
    """Biome colours shaded by the terrain, lit from the north-west, so the
    landform choice shows in the preview and not only the biome layout.
    biome is north-up (as biomes.png); height is [z, x] south-up."""
    import numpy as np
    h = np.asarray(height, dtype=np.float32)[::-1] / 256.0
    if h.shape[:2] != biome.shape[:2]:
        from PIL import Image
        h = np.array(Image.fromarray(h, mode="F").resize(
            (biome.shape[1], biome.shape[0]), Image.Resampling.BILINEAR))
    gz, gx = np.gradient(h)
    shade = np.clip(0.82 + 0.22 * (gz - gx), 0.45, 1.25)[..., None]
    return np.clip(biome.astype(np.float32) * shade, 0, 255).astype(np.uint8).copy()


def _reveal(path):
    """Opens a folder in the system file manager."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def hint(text):
    label = QLabel(text)
    # Force rich text: Qt's auto-detection treats a string with no tags as plain,
    # so "&amp;" rendered literally as "&amp;" on the Landscape page.
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setWordWrap(True)
    label.setStyleSheet("color: palette(mid);")
    f = label.font()
    f.setPointSizeF(max(7.5, f.pointSizeF() - 0.8))
    label.setFont(f)
    return label


class PreviewPane(QFrame):
    """Live biome thumbnail. Regenerates on a debounce so dragging a combo box
    does not spawn a worker per keystroke."""

    def __init__(self):
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumSize(PREVIEW_PX + 16, PREVIEW_PX + 16)
        lay = QVBoxLayout(self)
        self.image = QLabel("Preview")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumSize(PREVIEW_PX, PREVIEW_PX)
        self.image.setStyleSheet("color: palette(mid);")
        lay.addWidget(self.image)
        self.caption = hint("A quick low-resolution sample. "
                            "The real map is generated at full size.")
        lay.addWidget(self.caption)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._start)
        self._worker = None
        self._settings = None

    def request(self, settings):
        self._settings = settings
        self._timer.start()

    def _start(self):
        if self._worker and self._worker.isRunning():
            self._timer.start()
            return
        self.image.setText("Rendering...")
        self._worker = PreviewWorker(self._settings)
        self._worker.ready.connect(self._show)
        self._worker.failed.connect(lambda m: self.image.setText("Preview failed"))
        self._worker.start()

    def _show(self, arr):
        h, w, _ = arr.shape
        img = QImage(arr.tobytes(), w, h, w * 3, QImage.Format.Format_RGB888)
        self.image.setPixmap(QPixmap.fromImage(img))


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

class WelcomePage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Welcome")
        self.setSubTitle("This creates a custom world for 7 Days to Die.")

        lay = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.status)

        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Path to the 7 Days to Die folder")
        self.path_edit.textChanged.connect(self.completeChanged)
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)
        lay.addLayout(row)

        lay.addWidget(hint(
            "The game folder is the one containing <b>Data\\Prefabs</b>. "
            "It is usually inside steamapps\\common."))
        lay.addStretch(1)
        self.worlds = QLabel()
        self.worlds.setWordWrap(True)
        lay.addWidget(self.worlds)

    def initializePage(self):
        env = paths.describe_environment()
        if env["game_dir"]:
            self.path_edit.setText(env["game_dir"])
            self.status.setText(
                f"<b>Found 7 Days to Die.</b><br>{env['game_dir']}")
        else:
            self.status.setText(
                "<b>Could not find 7 Days to Die automatically.</b><br>"
                "Point me at the game folder below.")
        self.worlds.setText(
            f"Worlds will be written to:<br><code>{env['worlds_dir']}</code>")

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Select the 7 Days to Die folder")
        if d:
            self.path_edit.setText(d)

    def isComplete(self):
        p = self.path_edit.text().strip()
        return bool(p) and os.path.isdir(os.path.join(p, "Data", "Prefabs"))

    def validatePage(self):
        self.wizard().game_dir = self.path_edit.text().strip()
        return True


class WorldPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Your world")
        self.setSubTitle("Give it a name and pick how big it should be.")

        form = QFormLayout(self)
        self.name = QLineEdit("Hydrogen_World_01")
        self.name.textChanged.connect(self._changed)
        form.addRow("World name", self.name)

        self.size = QComboBox()
        form.addRow("World size", self.size)

        self.detail = QLabel()
        self.detail.setWordWrap(True)
        form.addRow("", self.detail)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #c0392b;")
        form.addRow("", self.warning)
        form.addRow("", hint(
            "Bigger maps take longer and use more disk, but hold more towns. "
            "8192 is the usual choice."))

        for s in core.WORLD_SIZES:
            self.size.addItem(f"{s} x {s}", s)
        self.size.setCurrentIndex(1)
        self.size.currentIndexChanged.connect(self._changed)

    def _changed(self):
        st = self.wizard().settings
        st.size = self.size.currentData()
        st.world_name = self.name.text().strip()
        self.detail.setText(
            f"About {st.estimated_seconds():.0f} seconds, "
            f"roughly {st.estimated_disk_mb():.0f} MB on disk.")

        problems = []
        if not st.world_name:
            problems.append("Enter a world name.")
        elif any(c in st.world_name for c in '\\/:*?"<>|'):
            problems.append('A world name cannot contain \\ / : * ? " < > |')
        elif st.world_name in paths.existing_world_names():
            problems.append(f'A world called "{st.world_name}" already exists '
                            f'and will be overwritten.')
        self.warning.setText(problems[0] if problems else "")
        self.completeChanged.emit()

    def initializePage(self):
        self._changed()

    def isComplete(self):
        name = self.name.text().strip()
        return bool(name) and not any(c in name for c in '\\/:*?"<>|')

    def validatePage(self):
        st = self.wizard().settings
        st.world_name = self.name.text().strip()
        st.size = self.size.currentData()
        return True


class TerrainPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Landscape")
        self.setSubTitle("How hilly should it be, and how much water?")

        lay = QHBoxLayout(self)
        left = QFormLayout()
        self.elev = QComboBox()
        self.elev.addItems(core.ELEVATION_LABELS)
        self.elev.setCurrentIndex(2)
        self.water = QComboBox()
        self.water.addItems(core.WATER_LABELS)
        self.water.setCurrentIndex(3)
        self.landform = QComboBox()
        self.landform.addItems(core.LANDFORM_LABELS)
        left.addRow("Landform", self.landform)
        left.addRow("", hint(
            "<b>Mesas</b> are flat-topped tiers with cliffs between, "
            "<b>Canyons</b> a high plateau cut by winding gorges, "
            "<b>Craters</b> rolling ground pitted with bowls. "
            "<b>Mixed</b> gives each region of the map its own."))
        left.addRow("Elevation", self.elev)
        left.addRow("Water bodies", self.water)
        left.addRow("", hint(
            "Rivers &amp; Lakes runs rivers down the valleys, joining the "
            "lakes; highways cross them on causeways. More water means less "
            "buildable land, so fewer towns will fit."))
        lay.addLayout(left, 1)

        self.preview = PreviewPane()
        lay.addWidget(self.preview)

        self.elev.currentIndexChanged.connect(self._changed)
        self.water.currentIndexChanged.connect(self._changed)
        self.landform.currentIndexChanged.connect(self._changed)

    def _changed(self):
        st = self.wizard().settings
        st.elevation = self.elev.currentIndex()
        st.water = self.water.currentIndex()
        st.landform = self.landform.currentIndex()
        self.preview.request(st)

    def initializePage(self):
        self._changed()

    def validatePage(self):
        st = self.wizard().settings
        st.elevation = self.elev.currentIndex()
        st.water = self.water.currentIndex()
        st.landform = self.landform.currentIndex()
        return True


class BiomePage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Biomes")
        self.setSubTitle("How much of each terrain type do you want?")

        lay = QHBoxLayout(self)
        left = QFormLayout()
        self.combos = {}
        for key in core.BIOME_KEYS:
            c = QComboBox()
            c.addItems(core.BIOME_LABELS)
            c.setCurrentIndex(2)
            c.currentIndexChanged.connect(self._changed)
            left.addRow(core.BIOME_DISPLAY[key], c)
            self.combos[key] = c
        self.warning = QLabel()
        self.warning.setStyleSheet("color: #c0392b;")
        self.warning.setWordWrap(True)
        left.addRow("", self.warning)
        left.addRow("", hint("These are relative weights, not percentages. "
                             "Setting everything to Heavy is the same as "
                             "setting everything to Normal."))
        lay.addLayout(left, 1)

        self.preview = PreviewPane()
        lay.addWidget(self.preview)

    def _changed(self):
        st = self.wizard().settings
        st.biomes = {k: c.currentIndex() for k, c in self.combos.items()}
        empty = sum(st.biomes.values()) == 0
        self.warning.setText("At least one biome must be above None." if empty else "")
        self.completeChanged.emit()
        if not empty:
            self.preview.request(st)

    def initializePage(self):
        self._changed()

    def isComplete(self):
        return any(c.currentIndex() > 0 for c in self.combos.values())

    def validatePage(self):
        self.wizard().settings.biomes = {
            k: c.currentIndex() for k, c in self.combos.items()}
        return True


class CityPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Towns and cities")
        self.setSubTitle("Pick an architectural style and how built-up the map is.")

        form = QFormLayout(self)
        self.preset = QComboBox()
        self.preset.addItems(core.PRESET_LABELS)
        self.cities = QComboBox()
        self.cities.addItems(core.CITY_LABELS)
        self.cities.setCurrentIndex(2)
        self.towns = QComboBox()
        self.towns.addItems(core.TOWN_LABELS)
        self.towns.setCurrentIndex(2)
        self.shape = QComboBox()
        self.shape.addItems(core.TOWN_SHAPE_LABELS)
        self.streets = QComboBox()
        self.streets.addItems(core.STREET_LABELS)
        form.addRow("Architectural style", self.preset)
        form.addRow("Cities", self.cities)
        form.addRow("Towns", self.towns)
        form.addRow("Town shapes", self.shape)
        form.addRow("Street layout", self.streets)
        form.addRow("", hint(
            "Mixed picks for each town separately. Long towns stretch along "
            "the highway to their neighbour; old towns have tight blocks at "
            "the centre that open out towards the edge. Chicago always keeps "
            "its strict grid."))

        self.capacity = QLabel()
        self.capacity.setWordWrap(True)
        f = self.capacity.font()
        f.setBold(True)
        self.capacity.setFont(f)
        form.addRow("", self.capacity)
        form.addRow("", hint(
            "Buildings are placed along roads, so the amount of road decides how "
            "many will fit. Raise Cities and Towns for a denser map."))

        for c in (self.preset, self.cities, self.towns, self.shape, self.streets):
            c.currentIndexChanged.connect(self._changed)

    def _store(self):
        st = self.wizard().settings
        st.preset = self.preset.currentIndex()
        st.cities = self.cities.currentIndex()
        st.towns = self.towns.currentIndex()
        st.town_shape = self.shape.currentIndex()
        st.streets = self.streets.currentIndex()
        return st

    def _changed(self):
        st = self._store()
        try:
            cap = core.estimate_poi_capacity(st)
        except Exception:
            cap = 0
        self.capacity.setText(
            f"This road network has room for roughly {cap:,} buildings."
            if cap else "This layout has almost no roads; raise Cities or Towns.")

    def initializePage(self):
        self._changed()

    def validatePage(self):
        self._store()
        return True


class ModPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Buildings")
        self.setSubTitle("Choose which sets of buildings to place.")

        lay = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.itemChanged.connect(lambda *_: self.completeChanged.emit())
        lay.addWidget(self.list, 1)

        row = QHBoxLayout()
        add = QPushButton("Add folder...")
        add.clicked.connect(self._add)
        row.addStretch(1)
        row.addWidget(add)
        lay.addLayout(row)
        lay.addWidget(hint(
            "Mods are detected automatically if they contain a Prefabs folder. "
            "Use Add folder for anything installed somewhere unusual."))

    def initializePage(self):
        if self.list.count():
            return
        for mod in paths.mod_prefab_dirs(self.wizard().game_dir):
            self._add_item(mod["name"], mod["path"], True)
        if not self.list.count():
            self._add_item("No building sets found - use Add folder", "", False)

    def _add_item(self, name, path, checked):
        item = QListWidgetItem(name)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        item.setData(Qt.ItemDataRole.UserRole, path)
        item.setToolTip(path)
        self.list.addItem(item)

    def _add(self):
        d = QFileDialog.getExistingDirectory(self, "Select a folder containing Prefabs")
        if d:
            self._add_item(f"[Custom] {os.path.basename(d)}", d, True)

    def _selected(self):
        out = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.checkState() == Qt.CheckState.Checked and it.data(Qt.ItemDataRole.UserRole):
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out

    def isComplete(self):
        return bool(self._selected())

    def validatePage(self):
        self.wizard().settings.mod_paths = self._selected()
        return True


class TraderPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Traders")
        self.setSubTitle("How many traders, where they stand, and who they are.")

        lay = QHBoxLayout(self)
        form = QFormLayout()
        self.count = QComboBox()
        self.count.addItems(core.TRADER_COUNT_LABELS)
        self.count.setCurrentIndex(2)
        self.place = QComboBox()
        self.place.addItems(core.TRADER_PLACE_LABELS)
        self.spacing = QComboBox()
        self.spacing.addItems(core.TRADER_SPACING_LABELS)
        self.roadside = QComboBox()
        self.roadside.addItems(core.ROADSIDE_LABELS)
        self.near_spawn = QCheckBox("Always a trader within reach of where players start")
        self.near_spawn.setChecked(True)
        form.addRow("Traders in towns", self.count)
        form.addRow("Where they stand", self.place)
        form.addRow("Keep them apart by", self.spacing)
        form.addRow("Roadside traders", self.roadside)
        form.addRow("", self.near_spawn)
        form.addRow("", hint(
            "Vanilla gives every town and village a trader, at the gateway "
            "where the highway comes in, and a big city one more per 50 tiles. "
            "Roadside traders stand alone on the highways between towns. "
            "Players always start in the forest; the last box adds a trader "
            "there if no town is within about 900 blocks."))
        lay.addLayout(form, 1)

        right = QVBoxLayout()
        right.addWidget(QLabel("Which traders"))
        self.names = QListWidget()
        self.names.itemChanged.connect(lambda *_: self.completeChanged.emit())
        right.addWidget(self.names, 1)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #c0392b;")
        right.addWidget(self.warning)
        lay.addLayout(right, 1)

        self.count.currentIndexChanged.connect(self._toggle)

    def initializePage(self):
        found = core.find_traders(self.wizard().settings.mod_paths)
        have = {self.names.item(i).text(): self.names.item(i).checkState()
                for i in range(self.names.count())}
        self.names.clear()
        for name in found:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(have.get(name, Qt.CheckState.Checked))
            self.names.addItem(item)
        if not found:
            self.warning.setText("No trader buildings were found in the chosen "
                                 "building sets; the world will have none.")
        self._toggle()

    def _toggle(self):
        on = self.count.currentIndex() > 0
        for w in (self.place, self.spacing, self.roadside, self.names):
            w.setEnabled(on)
        self.completeChanged.emit()

    def _checked(self):
        return [self.names.item(i).text() for i in range(self.names.count())
                if self.names.item(i).checkState() == Qt.CheckState.Checked]

    def isComplete(self):
        ok = self.count.currentIndex() == 0 or not self.names.count() or bool(self._checked())
        if self.names.count():
            self.warning.setText("" if ok else "Tick at least one trader, or set "
                                 "Traders in towns to None.")
        return ok

    def validatePage(self):
        st = self.wizard().settings
        st.traders = self.count.currentIndex()
        st.trader_place = self.place.currentIndex()
        st.trader_spacing = self.spacing.currentIndex()
        st.roadside_traders = self.roadside.currentIndex()
        st.trader_near_spawn = self.near_spawn.isChecked()
        names = self._checked()
        # All ticked means all, including any a later scan turns up.
        st.trader_names = None if len(names) == self.names.count() else names
        return True


class GeneratePage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Generating")
        self.setSubTitle("This can take a while on large maps.")

        lay = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.bar = QProgressBar()
        lay.addWidget(self.bar)
        self.stage = QLabel()
        lay.addWidget(self.stage)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        f = QFont("monospace")
        f.setStyleHint(QFont.StyleHint.Monospace)
        f.setPointSizeF(8.5)
        self.log.setFont(f)
        lay.addWidget(self.log, 1)

        self.worker = None
        self._finished = False

    def initializePage(self):
        st = self.wizard().settings
        self._finished = False
        self.log.clear()
        self.bar.setValue(0)
        self.summary.setText(
            f"<b>{st.world_name}</b> &mdash; {st.size} x {st.size}, "
            f"{core.PRESET_LABELS[st.preset]}, "
            f"{core.WATER_LABELS[st.water].lower()}.")
        self.wizard().button(QWizard.WizardButton.BackButton).setEnabled(False)

        self.worker = BakeWorker(st)
        self.worker.progress.connect(self._progress)
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _progress(self, i, n, msg):
        self.bar.setMaximum(n)
        self.bar.setValue(i)
        self.stage.setText(f"Step {i + 1} of {n}: {msg}")

    def _done(self, result):
        self.bar.setValue(self.bar.maximum())
        self.stage.setText(
            f"Finished in {result.elapsed:.0f} seconds - "
            f"{result.poi_count:,} buildings placed.")
        self.wizard().result_obj = result
        self._finished = True
        self.wizard().button(QWizard.WizardButton.BackButton).setEnabled(True)
        self.completeChanged.emit()

    def _failed(self, short, detail, report):
        self.stage.setText("Generation failed.")
        self.wizard().button(QWizard.WizardButton.BackButton).setEnabled(True)
        self.log.appendPlainText("\n" + detail)

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Generation failed")
        box.setText(short)
        if report:
            box.setInformativeText(
                "A diagnostic report explaining exactly what happened was saved. "
                "Send it along if you are reporting this.")
            box.setDetailedText(open(report, encoding="utf-8", errors="replace").read())
            show = box.addButton("Show report", QMessageBox.ButtonRole.ActionRole)
        else:
            show = None
        box.addButton(QMessageBox.StandardButton.Close)
        box.exec()
        if show is not None and box.clickedButton() is show:
            _reveal(os.path.dirname(report))

    def isComplete(self):
        return self._finished

    def busy(self):
        return bool(self.worker and self.worker.isRunning())

    def cleanupPage(self):
        # Back is disabled while a bake runs, so this is a last resort. Cancel
        # is only polled between stages, and one stage of a 16384 map runs
        # far past the old 3-second wait -- leaving the bake writing into the
        # folder while a second one could be started over it. Wait it out.
        if self.busy():
            self.worker.cancel()
            self.stage.setText("Cancelling after the current step...")
            self.worker.wait()


class FinishPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Done")

        lay = QVBoxLayout(self)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        lay.addWidget(self.text)
        self.warnings = QLabel()
        self.warnings.setWordWrap(True)
        self.warnings.setStyleSheet("color: #b9770e;")
        lay.addWidget(self.warnings)
        lay.addStretch(1)

        row = QHBoxLayout()
        self.open_btn = QPushButton("Open world folder")
        self.open_btn.clicked.connect(self._open)
        row.addWidget(self.open_btn)
        self.log_btn = QPushButton("Open logs")
        self.log_btn.setToolTip("Diagnostic logs and problem reports")
        self.log_btn.clicked.connect(lambda: _reveal(paths.log_dir()))
        row.addWidget(self.log_btn)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(hint(
            "In the game, choose <b>New Game</b> and pick this world from the "
            "world list."))

    def initializePage(self):
        r = getattr(self.wizard(), "result_obj", None)
        if not r:
            self.text.setText("No world was generated.")
            return
        self.setSubTitle(f"{self.wizard().settings.world_name} is ready.")
        self.text.setText(
            f"Placed <b>{r.poi_count:,}</b> buildings in "
            f"<b>{r.elapsed:.0f}</b> seconds.<br><br>"
            f"Written to:<br><code>{r.world_dir}</code>")
        self.warnings.setText("\n".join(f"⚠  {w}" for w in r.warnings))

    def _open(self):
        r = getattr(self.wizard(), "result_obj", None)
        if not r:
            return
        _reveal(r.world_dir)


# ---------------------------------------------------------------------------

class HydrogenWizard(QWizard):
    def __init__(self):
        super().__init__()
        # A seed per session, so the live preview draws the same landforms and
        # biome layout the bake will produce.
        self.settings = core.BakeSettings(seed=random.randrange(1 << 31))
        self.game_dir = None
        self.result_obj = None

        self.setWindowTitle("Hydrogen 2026 - World Generator")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)
        self.setMinimumSize(760, 540)

        self._generate_page = GeneratePage()
        for page in (WelcomePage(), WorldPage(), TerrainPage(), BiomePage(),
                     CityPage(), ModPage(), TraderPage(), self._generate_page,
                     FinishPage()):
            self.addPage(page)

    def reject(self):
        """
        Cancel, Escape and the window's close button all land here. Closing
        while the bake thread runs destroyed a running QThread, which aborts
        the whole process mid-write. Ask the bake to stop and close once it
        has.
        """
        page = self._generate_page
        if page.busy():
            if not page.worker.property("closing"):
                page.worker.setProperty("closing", True)
                page.worker.cancel()
                page.stage.setText("Cancelling after the current step...")
                page.worker.finished.connect(lambda: QWizard.reject(self))
            return
        super().reject()


class _NullStream:
    """
    PyInstaller --windowed builds run with no console, so sys.stdout and
    sys.stderr are None.

    A bare print() against None is silently ignored by CPython, so this is not
    the instant crash it looks like -- but any direct sys.stdout.write() or
    .flush() does raise AttributeError, and BakeWorker saves and restores
    sys.stdout around its log capture. Substituting a sink keeps every one of
    those paths valid rather than relying on print()'s tolerance.
    """

    def write(self, _):
        pass

    def flush(self):
        pass


def main():
    if sys.stdout is None:
        sys.stdout = _NullStream()
    if sys.stderr is None:
        sys.stderr = _NullStream()

    log_file = diagnostics.setup_logging()
    diagnostics.install_excepthooks()

    app = QApplication(sys.argv)
    app.setApplicationName("Hydrogen 2026")
    w = HydrogenWizard()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
