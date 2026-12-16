import os
import sys
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mantarust_py as mp
import gui as gui_mod
import water_gui as water_mod


def main():
    root = tk.Tk()
    root.withdraw()
    canvas = tk.Canvas(root, width=gui_mod.RENDER_W + 16, height=gui_mod.RENDER_H + 16)
    log = tk.Text(root, width=64, height=12)
    out_smoke = gui_mod.run_smoke_plume(root, canvas, log)
    text_smoke = log.get("1.0", "end")
    assert "frame 64:" in text_smoke and "particles:" in text_smoke, text_smoke[-500:]
    assert os.path.isfile(os.path.join(out_smoke, "density.uni"))
    assert os.path.isfile(os.path.join(out_smoke, "particles.uni"))
    print("gui.py FULL 64-frame run ok")
    wcanvas = tk.Canvas(root, width=water_mod.RENDER_W + 16, height=water_mod.RENDER_H + 16)
    wlog = tk.Text(root, width=64, height=12)
    out_water = water_mod.run_water_drop(root, wcanvas, wlog)
    text_water = wlog.get("1.0", "end")
    assert "frame 96:" in text_water, text_water[-500:]
    assert os.path.isfile(os.path.join(out_water, "phi.uni"))
    print("water_gui.py FULL 96-frame run ok")
    root.destroy()
    print("GUI FULL-RUN TEST PASS")


if __name__ == "__main__":
    main()
