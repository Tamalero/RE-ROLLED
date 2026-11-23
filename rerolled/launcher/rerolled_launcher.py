#!/usr/bin/env python3
"""RE-ROLLED: the Star Fox (Switch2RECOMP) launcher: pick the mode, the window, the upscaler and the graphics options, then Play.

Lives beside the game (StarFox, StarFox.ini). It writes the ini keys it manages into StarFox.ini (the game rewrites the
file on start and keeps their values), sets the runtime's environment switches (SWR_EVK_UPSCALER, SWR_DLSS_*,
SWR_EVK_FSR_SHARP, SWR_WINDOW_POS) and starts the game the way run.fish does: in its own systemd scope with a memory
cap, nice 5. Its own choices are remembered in launcher.json. Local tool, no game data in it.
RE-ROLLED is the project's name (an in-joke on the barrel roll); the art is ours (Switch2/branding/rerolled, our own geometry)
and goes in <game>/branding/. The runtime's credit "SwitchRecomp by MZ Labs" and its startup screen stay (NOTICE.txt).
"""
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QIcon, QMovie, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QRadioButton, QSlider, QVBoxLayout, QWidget,
)

GAME_DIR = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
INI = GAME_DIR / "StarFox.ini"
STATE = GAME_DIR / "launcher.json"
LOG = GAME_DIR / "StarFox.log"
BRAND = "RE-ROLLED"
ART = GAME_DIR / "branding"   # rerolled-banner.{webp,png}, rerolled-icon.png, rerolled-splash.ppm

LANGUAGES = [("English (US)", "1"), ("English (UK)", "12"), ("Japanese", "0"), ("French", "2"), ("French (Canada)", "13"),
             ("German", "3"), ("Italian", "4"), ("Spanish", "5"), ("Spanish (Latin America)", "14"), ("Dutch", "8"),
             ("Portuguese", "9"), ("Russian", "10"), ("Chinese", "6"), ("Taiwanese", "11"), ("Korean", "7")]
UPSCALERS = [("Auto (DLSS on NVIDIA when the game gives motion data, else FSR)", "auto"), ("NVIDIA DLSS", "dlss"),
             ("AMD FSR 1", "fsr"), ("Bilinear", "bilinear"), ("The game's own pass", "native")]
DLSS_PRESETS = [("K (newest transformer, default)", "K"), ("M", "M"), ("L", "L"), ("NVIDIA's default", "0")]
DLSS_MODES = [("Automatic (the game's ratio: Performance)", ""), ("DLAA", "dlaa"), ("Quality", "quality"),
              ("Balanced", "balanced"), ("Performance", "performance"), ("Ultra Performance", "ultra")]
RESOLUTIONS = [("0.5x (fastest)", "0.5"), ("0.75x", "0.75"), ("1x (native)", "1"), ("2x (sharper, slower)", "2")]
FPS_LIMITS = [("60 FPS", "1"), ("30 FPS", "30"), ("Unlimited", "0")]

# the ini keys the launcher manages, and the section a missing one goes into
INI_KEYS = {"docked": "Display", "fullscreen": "Display", "window_size": "Display", "language": "Display",
            "brand": "Display", "splash_image": "Display",
            "resolution": "Graphics", "shadows": "Graphics", "fps_limit": "Performance"}


def read_ini(path):
    vals = {}
    if path.exists():
        for line in path.read_text(errors="replace").splitlines():
            s = line.strip()
            if s and not s.startswith((";", "#", "[")) and "=" in s:
                k, v = s.split("=", 1)
                vals[k.strip()] = v.strip()
    return vals


def write_ini(path, updates):
    """Replaces the managed keys' lines in place; a missing key goes at the end of its section."""
    lines = path.read_text(errors="replace").splitlines() if path.exists() else []
    done = set()
    for i, line in enumerate(lines):
        s = line.strip()
        if "=" in s and not s.startswith((";", "#", "[")):
            k = s.split("=", 1)[0].strip()
            if k in updates:
                lines[i] = f"{k}={updates[k]}"
                done.add(k)
    for k, v in updates.items():
        if k in done:
            continue
        section = f"[{INI_KEYS.get(k, 'Other')}]"
        at = None
        for i, line in enumerate(lines):
            if line.strip() == section:
                at = i + 1
                while at < len(lines) and not lines[at].strip().startswith("["):
                    at += 1
                while at > i + 1 and not lines[at - 1].strip():   # (before the blank line that ends the section)
                    at -= 1
                break
        if at is None:
            lines += ["", section]
            at = len(lines)
        lines.insert(at, f"{k}={v}")
    tmp = path.with_suffix(".ini.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)


def combo(items, current):
    c = QComboBox()
    for label, value in items:
        c.addItem(label, value)
    i = c.findData(current)
    c.setCurrentIndex(i if i >= 0 else 0)
    return c


class Launcher(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{BRAND} - Star Fox launcher")
        if (ART / "rerolled-icon.png").exists():
            self.setWindowIcon(QIcon(str(ART / "rerolled-icon.png")))
        self.proc = None
        self.unit = None
        ini = read_ini(INI)
        st = json.loads(STATE.read_text()) if STATE.exists() else {}

        # --- game
        game = QGroupBox("Game")
        gl = QFormLayout(game)
        mode_row = QHBoxLayout()
        self.handheld = QRadioButton("Handheld")
        self.docked = QRadioButton("Docked (TV)")
        self.mode_group = QButtonGroup(self)
        self.mode_group.addButton(self.handheld)
        self.mode_group.addButton(self.docked)
        (self.docked if ini.get("docked", "0") == "1" else self.handheld).setChecked(True)
        self.handheld.setToolTip("Handheld: the game renders 1600x900 and upscales to 1920x1080")
        self.docked.setToolTip("Docked: 1920x1080 upscaled to 3840x2160; DLSS gets the game's motion data in cutscenes")
        mode_row.addWidget(self.handheld)
        mode_row.addWidget(self.docked)
        mode_row.addStretch()
        gl.addRow("Mode", mode_row)
        self.language = combo(LANGUAGES, ini.get("language", "1"))
        gl.addRow("Language", self.language)

        # --- display
        disp = QGroupBox("Display")
        dl = QFormLayout(disp)
        ws = ini.get("window_size", "1280x720")
        self.win_size = QComboBox()
        for label, value in [("1280 x 720", "1280x720"), ("Native 1:1 (1920x1080 handheld, 3840x2160 docked)", "native"),
                             ("1920 x 1080", "1920x1080"), ("2560 x 1440", "2560x1440"), ("3840 x 2160", "3840x2160"),
                             ("Custom...", "custom")]:
            self.win_size.addItem(label, value)
        self.win_custom = QLineEdit()
        self.win_custom.setPlaceholderText("WIDTHxHEIGHT")
        i = self.win_size.findData(ws)
        if i >= 0:
            self.win_size.setCurrentIndex(i)
        else:
            self.win_size.setCurrentIndex(self.win_size.findData("custom"))
            self.win_custom.setText(ws)
        self.win_size.currentIndexChanged.connect(self.refresh)
        row = QHBoxLayout()
        row.addWidget(self.win_size, 1)
        row.addWidget(self.win_custom)
        dl.addRow("Window size", row)
        self.win_note = QLabel("A window can't be a full 3840x2160 on a 4K screen (title bar, panel): the picture gets "
                               "scaled and text goes soft. Fullscreen is 1:1.")
        self.win_note.setWordWrap(True)
        self.win_note.setStyleSheet("color: #c80;")
        dl.addRow("", self.win_note)
        self.fullscreen = QCheckBox("Start fullscreen (F11 / Alt+Enter toggles in game)")
        self.fullscreen.setChecked(ini.get("fullscreen", "0") == "1")
        self.fullscreen.toggled.connect(self.refresh)
        dl.addRow("", self.fullscreen)
        self.win_pos = QLineEdit(st.get("window_pos", ""))
        self.win_pos.setPlaceholderText("x,y  (empty: the window manager places it)")
        self.win_pos.setToolTip("SWR_WINDOW_POS: X11 desktop coordinates of the window's top-left corner (e.g. 1920,0 = a second monitor)")
        dl.addRow("Window position", self.win_pos)

        # --- upscaling
        up = QGroupBox("Upscaling")
        ul = QFormLayout(up)
        self.upscaler = combo(UPSCALERS, st.get("upscaler", "auto"))
        self.upscaler.setToolTip("The game's own pass shows dashes on NVIDIA; DLSS needs the game's motion data (docked "
                                 "cutscenes) and falls back to FSR elsewhere. The window title shows which one ran")
        self.upscaler.currentIndexChanged.connect(self.refresh)
        ul.addRow("Upscaler", self.upscaler)
        self.dlss_preset = combo(DLSS_PRESETS, st.get("dlss_preset", "K"))
        ul.addRow("DLSS model", self.dlss_preset)
        self.dlss_mode = combo(DLSS_MODES, st.get("dlss_mode", ""))
        ul.addRow("DLSS quality", self.dlss_mode)
        self.sharp_auto = QCheckBox("Automatic (100 handheld, 200 docked)")
        self.sharp_auto.setChecked(st.get("fsr_sharp", "auto") == "auto")
        self.sharp_auto.toggled.connect(self.refresh)
        self.sharp = QSlider(Qt.Horizontal)
        self.sharp.setRange(0, 200)
        self.sharp.setValue(int(st["fsr_sharp"]) if str(st.get("fsr_sharp", "auto")).isdigit() else 100)
        self.sharp_label = QLabel()
        self.sharp.valueChanged.connect(self.refresh)
        srow = QHBoxLayout()
        srow.addWidget(self.sharp, 1)
        srow.addWidget(self.sharp_label)
        ul.addRow("FSR sharpening", self.sharp_auto)
        ul.addRow("", srow)

        # --- graphics
        gfx = QGroupBox("Graphics")
        fl = QFormLayout(gfx)
        self.resolution = combo(RESOLUTIONS, ini.get("resolution", "1"))
        self.resolution.setToolTip("Internal 3D resolution (Eden's rescaler), applies live")
        fl.addRow("Internal resolution", self.resolution)
        self.fps = combo(FPS_LIMITS, ini.get("fps_limit", "1"))
        fl.addRow("FPS limit", self.fps)
        self.shadows = QCheckBox("Shadow maps")
        self.shadows.setChecked(ini.get("shadows", "1") != "0")
        fl.addRow("", self.shadows)

        # --- advanced
        adv = QGroupBox("Advanced")
        al = QFormLayout(adv)
        self.extra_env = QLineEdit(st.get("extra_env", ""))
        self.extra_env.setPlaceholderText("NAME=value NAME2=value  (debug switches, e.g. SWR_DLSS_LOG=1)")
        al.addRow("Extra environment", self.extra_env)

        # --- bottom
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.play = QPushButton("Play")
        self.play.setDefault(True)
        self.play.setMinimumHeight(36)
        self.play.clicked.connect(self.launch)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self.stop_game)
        log = QPushButton("Open log")
        log.clicked.connect(lambda: subprocess.Popen(["xdg-open", str(LOG)]))
        buttons = QHBoxLayout()
        buttons.addWidget(log)
        buttons.addStretch()
        buttons.addWidget(self.stop)
        buttons.addWidget(self.play)

        grid = QGridLayout()
        grid.addWidget(game, 0, 0)
        grid.addWidget(disp, 1, 0)
        grid.addWidget(up, 0, 1)
        grid.addWidget(gfx, 1, 1)
        grid.addWidget(adv, 2, 0, 1, 2)
        lay = QVBoxLayout(self)
        self.banner = self.make_banner()
        if self.banner:
            lay.addWidget(self.banner, 0, Qt.AlignHCenter)
        lay.addLayout(grid)
        credit = QLabel("RE-ROLLED, built on SwitchRecomp by MZ Labs")
        credit.setStyleSheet("color: gray;")
        lay.addWidget(credit)
        lay.addWidget(self.status)
        lay.addLayout(buttons)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(500)
        self.refresh()

    def make_banner(self):
        """The RE-ROLLED banner (1280x320) at 2/3 size: the animated WebP when Qt can play it, else the PNG"""
        w, h = 853, 213
        lab = QLabel()
        lab.setFixedSize(w, h)
        webp, png = ART / "rerolled-banner.webp", ART / "rerolled-banner.png"
        if webp.exists():
            mv = QMovie(str(webp))
            if mv.isValid() and mv.frameCount() != 1:
                mv.setScaledSize(QSize(w, h))
                mv.setCacheMode(QMovie.CacheAll)
                lab.setMovie(mv)
                mv.start()
                self.banner_movie = mv
                return lab
        if png.exists():
            lab.setPixmap(QPixmap(str(png)).scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            return lab
        return None

    # --- the choices
    def window_size(self):
        v = self.win_size.currentData()
        return self.win_custom.text().strip() if v == "custom" else v

    def refresh(self):
        self.win_custom.setVisible(self.win_size.currentData() == "custom")
        self.win_note.setVisible(self.win_size.currentData() in ("native", "3840x2160") and not self.fullscreen.isChecked())
        u = self.upscaler.currentData()
        dlss = u in ("auto", "dlss")
        self.dlss_preset.setEnabled(dlss)
        self.dlss_mode.setEnabled(dlss)
        fsr = u in ("auto", "fsr")
        self.sharp_auto.setEnabled(fsr)
        self.sharp.setEnabled(fsr and not self.sharp_auto.isChecked())
        self.sharp_label.setText(f"{self.sharp.value()}  (0 = sharpest)")
        if not self.proc:
            self.status.setText(f"Game folder: {GAME_DIR}")

    def env(self):
        env = os.environ.copy()
        for k in [k for k in env if k.startswith("SWR_")]:   # (a clean start: no switches left over from a terminal)
            del env[k]
        env["SWR_EVK_UPSCALER"] = self.upscaler.currentData()
        env["SWR_DLSS_PRESET"] = self.dlss_preset.currentData()
        if self.dlss_mode.currentData():
            env["SWR_DLSS_MODE"] = self.dlss_mode.currentData()
        if not self.sharp_auto.isChecked():
            env["SWR_EVK_FSR_SHARP"] = str(self.sharp.value())
        if self.win_pos.text().strip():
            env["SWR_WINDOW_POS"] = self.win_pos.text().strip()
        for kv in shlex.split(self.extra_env.text()):
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k] = v
        return env

    def save(self):
        STATE.write_text(json.dumps({
            "upscaler": self.upscaler.currentData(), "dlss_preset": self.dlss_preset.currentData(),
            "dlss_mode": self.dlss_mode.currentData(),
            "fsr_sharp": "auto" if self.sharp_auto.isChecked() else str(self.sharp.value()),
            "window_pos": self.win_pos.text().strip(), "extra_env": self.extra_env.text(),
        }, indent=1))

    # --- running
    def launch(self):
        if self.proc:
            return
        ws = self.window_size()
        if ws != "native" and "x" not in ws:
            QMessageBox.warning(self, "Window size", "Window size: WIDTHxHEIGHT, e.g. 2560x1440")
            return
        nxt = GAME_DIR / "StarFox.next"   # (a build staged while the game ran: Linux can't replace a running binary)
        if nxt.exists():
            cur = GAME_DIR / "StarFox"
            if cur.exists():
                os.replace(cur, GAME_DIR / time.strftime("StarFox.prev-%Y%m%d-%H%M%S"))
            os.replace(nxt, cur)
        if not (GAME_DIR / "StarFox").exists():
            QMessageBox.critical(self, "Not found", f"No StarFox in {GAME_DIR}")
            return
        write_ini(INI, {
            "docked": "1" if self.docked.isChecked() else "0", "fullscreen": "1" if self.fullscreen.isChecked() else "0",
            "window_size": ws, "language": self.language.currentData(), "resolution": self.resolution.currentData(),
            "shadows": "1" if self.shadows.isChecked() else "0", "fps_limit": self.fps.currentData(),
            "brand": BRAND, "splash_image": str(ART / "rerolled-splash.ppm") if (ART / "rerolled-splash.ppm").exists() else "",
        })
        self.save()
        self.unit = f"starfox-play-{int(time.time())}"
        cmd = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={self.unit}",
               "-p", "MemoryHigh=14G", "-p", "MemoryMax=18G", "-p", "MemorySwapMax=2G", "-p", "CPUWeight=50",
               "nice", "-n", "5", "./StarFox"]
        self.proc = subprocess.Popen(cmd, cwd=GAME_DIR, env=self.env())
        self.run_tag = time.strftime("%Y%m%d-%H%M%S") + ("-docked" if self.docked.isChecked() else "-handheld") + \
            "-" + self.upscaler.currentData()
        mode = "docked" if self.docked.isChecked() else "handheld"
        self.status.setText(f"Running ({mode}, upscaler {self.upscaler.currentData()}, window {ws}) ...")
        self.play.setEnabled(False)

    def keep_log(self):
        """The game rewrites StarFox.log every run: keep each run's copy in logs/ (the last 20), so an intermittent glitch's
        run can still be read after the next one"""
        logs = GAME_DIR / "logs"
        logs.mkdir(exist_ok=True)
        dst = logs / f"StarFox-{getattr(self, 'run_tag', 'run')}.log"
        try:
            dst.write_bytes(LOG.read_bytes())
        except OSError:
            return "(none)"
        for old in sorted(logs.glob("StarFox-*.log"))[:-20]:   # (to the Trash, never deleted outright)
            subprocess.run(["gio", "trash", str(old)], check=False)
        return str(dst)

    def stop_game(self):
        if self.unit:
            subprocess.run(["systemctl", "--user", "stop", f"{self.unit}.scope"], check=False)

    def poll(self):
        if self.proc and self.proc.poll() is not None:
            kept = self.keep_log()
            self.status.setText(f"The game exited (code {self.proc.returncode}). Log kept: {kept}")
            self.proc = None
            self.unit = None
            self.play.setEnabled(True)
        self.stop.setEnabled(self.proc is not None)

    def closeEvent(self, e):
        self.save()
        super().closeEvent(e)


if __name__ == "__main__":
    app = QApplication(sys.argv[:1])
    app.setApplicationDisplayName(BRAND)
    app.setDesktopFileName("rerolled")
    w = Launcher()
    w.show()
    sys.exit(app.exec())
