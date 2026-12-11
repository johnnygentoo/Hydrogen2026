"""
Cross-platform discovery of the 7 Days to Die install, its mods, and the folder
generated worlds belong in.

Nothing here is allowed to raise on a machine where the game is missing: the
wizard has to be able to say "I couldn't find it, please browse" rather than
show a traceback to somebody who just wanted a map.
"""
import os
import re
import sys

APP_ID = "251570"          # 7 Days to Die, from appmanifest_251570.acf
INSTALL_DIR_NAME = "7 Days To Die"

IS_WINDOWS = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"


# --------------------------------------------------------------------------
# Steam
# --------------------------------------------------------------------------

def _steam_roots():
    """Candidate Steam installation roots, most likely first."""
    roots = []

    if IS_WINDOWS:
        # The registry is authoritative; Steam may well be on D: or a second SSD.
        try:
            import winreg
            for hive, key in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"),
                              (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam")):
                try:
                    with winreg.OpenKey(hive, key) as k:
                        for value in ("SteamPath", "InstallPath"):
                            try:
                                roots.append(winreg.QueryValueEx(k, value)[0])
                            except FileNotFoundError:
                                pass
                except OSError:
                    pass
        except ImportError:
            pass
        roots += [r"C:\Program Files (x86)\Steam", r"C:\Program Files\Steam"]
    elif IS_MAC:
        roots.append(os.path.expanduser("~/Library/Application Support/Steam"))
    else:
        roots += [
            os.path.expanduser("~/.steam/steam"),
            os.path.expanduser("~/.local/share/Steam"),
            os.path.expanduser("~/.var/app/com.valvesoftware.Steam/data/Steam"),
        ]

    seen, out = set(), []
    for r in roots:
        r = os.path.normpath(os.path.expanduser(r))
        if r not in seen and os.path.isdir(r):
            seen.add(r)
            out.append(r)
    return out


def _parse_library_paths(vdf_text):
    """
    Pulls library paths out of libraryfolders.vdf, preferring libraries whose
    "apps" block actually lists the game.

    The file is Valve's KeyValues format:
        "libraryfolders"
        {
            "0"
            {
                "path"  "/home/<user>/.local/share/Steam"
                "apps"  {  "440"  "32683898869"  ...  }
            }
        }
    A full KeyValues parser is overkill; blocks are split on the "path" keys and
    each block is checked for the appid.
    """
    entries = []
    for m in re.finditer(r'"path"\s*"([^"]+)"', vdf_text):
        start = m.end()
        nxt = vdf_text.find('"path"', start)
        block = vdf_text[start:nxt if nxt != -1 else len(vdf_text)]
        path = m.group(1).replace("\\\\", "\\")
        has_app = re.search(r'"%s"\s*"' % APP_ID, block) is not None
        entries.append((path, has_app))

    # Libraries that declare the app come first.
    entries.sort(key=lambda e: not e[1])
    return [p for p, _ in entries]


def steam_library_paths():
    libs = []
    for root in _steam_roots():
        libs.append(root)
        vdf = os.path.join(root, "steamapps", "libraryfolders.vdf")
        if os.path.isfile(vdf):
            try:
                with open(vdf, encoding="utf-8", errors="replace") as f:
                    libs.extend(_parse_library_paths(f.read()))
            except OSError:
                pass

    seen, out = set(), []
    for p in libs:
        p = os.path.normpath(p)
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def find_game_dir(extra_hints=()):
    """
    Returns the 7 Days to Die install directory, or None.

    A directory only counts if it holds Data/Prefabs -- an empty or half-removed
    install would otherwise be reported as found and fail later with something
    much less obvious.
    """
    candidates = list(extra_hints)
    for lib in steam_library_paths():
        candidates.append(os.path.join(lib, "steamapps", "common", INSTALL_DIR_NAME))
    # Bare non-Steam or relocated installs people mention in support threads.
    if not IS_WINDOWS:
        candidates.append("/steam/Games/steamapps/common/" + INSTALL_DIR_NAME)

    for c in candidates:
        if not c:
            continue
        c = os.path.normpath(os.path.expanduser(c))
        if os.path.isdir(os.path.join(c, "Data", "Prefabs")):
            return c
    return None


# --------------------------------------------------------------------------
# User data
# --------------------------------------------------------------------------

def user_data_dir():
    """Where 7DTD keeps saves, generated worlds and local prefabs."""
    if IS_WINDOWS:
        base = os.environ.get("APPDATA") or os.path.expanduser(r"~\AppData\Roaming")
        return os.path.join(base, "7DaysToDie")
    if IS_MAC:
        return os.path.expanduser("~/Library/Application Support/7DaysToDie")
    return os.path.expanduser("~/.local/share/7DaysToDie")


def log_dir():
    """Platform-appropriate location for diagnostic logs and crash reports."""
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
        return os.path.join(base, "Hydrogen2026", "logs")
    if IS_MAC:
        return os.path.expanduser("~/Library/Logs/Hydrogen2026")
    base = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return os.path.join(base, "Hydrogen2026", "logs")


def cache_dir():
    """Scratch space for things that must NOT live in a world folder."""
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
        return os.path.join(base, "Hydrogen2026", "cache")
    if IS_MAC:
        return os.path.expanduser("~/Library/Caches/Hydrogen2026")
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "Hydrogen2026")


def generated_worlds_dir():
    return os.path.join(user_data_dir(), "GeneratedWorlds")


def world_dir(world_name):
    return os.path.join(generated_worlds_dir(), world_name)


def existing_world_names():
    d = generated_worlds_dir()
    if not os.path.isdir(d):
        return []
    return sorted(n for n in os.listdir(d) if os.path.isdir(os.path.join(d, n)))


# --------------------------------------------------------------------------
# Mods
# --------------------------------------------------------------------------

def mod_prefab_dirs(game_dir=None):
    """
    Returns [{"name", "path"}] for every prefab source found: the base game plus
    any mod shipping a Prefabs folder, from both the install's Mods/ directory
    and the user data Mods/ directory (which is where most people drop them).
    """
    game_dir = game_dir or find_game_dir()
    found = []

    if game_dir:
        base = os.path.join(game_dir, "Data", "Prefabs")
        if os.path.isdir(base):
            found.append({"name": "Vanilla 7DTD POIs", "path": base})

    mod_roots = []
    if game_dir:
        mod_roots.append(os.path.join(game_dir, "Mods"))
    mod_roots.append(os.path.join(user_data_dir(), "Mods"))
    if not IS_WINDOWS:
        mod_roots.append(os.path.expanduser("~/7daystojojo/staging/mods"))

    seen = set()
    for root in mod_roots:
        if not os.path.isdir(root):
            continue
        for mod in sorted(os.listdir(root)):
            prefabs = os.path.join(root, mod, "Prefabs")
            if os.path.isdir(prefabs) and prefabs not in seen:
                seen.add(prefabs)
                found.append({"name": f"[Mod] {mod}", "path": prefabs})
    return found


def font_files():
    """The bundled Konso .ttf files: beside the source, or inside a
    PyInstaller build (sys._MEIPASS)."""
    here = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(here, "fonts")
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".ttf"))


def describe_environment():
    """One-shot summary for the wizard's welcome page and for bug reports."""
    game = find_game_dir()
    return {
        "platform": sys.platform,
        "game_dir": game,
        "worlds_dir": generated_worlds_dir(),
        "log_dir": log_dir(),
        "worlds_dir_exists": os.path.isdir(generated_worlds_dir()),
        "mods": mod_prefab_dirs(game),
        "existing_worlds": existing_world_names(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(describe_environment(), indent=2))
