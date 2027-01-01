import sys

def _claritate_windows():

    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


if __name__ == "__main__":
    _claritate_windows()
    from seismoswarm.gui import porneste
    porneste()
