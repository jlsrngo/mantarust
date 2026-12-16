import os
import sys
import tempfile
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp

SIZE = (32, 44, 22)
DT = 0.1
FRAMES = 96
RENDER_W = 352
RENDER_H = 484


def draw_water(canvas, water, size, particles=None):
    ppm = mp.render_water_ppm(water, RENDER_W, RENDER_H)
    img = tk.PhotoImage(data=ppm, format="PPM")
    canvas.image = img
    canvas.delete("all")
    canvas.create_image(0, 0, anchor="nw", image=img)
    if particles:
        cw = RENDER_W / size[0]
        ch = RENDER_H / size[1]
        kz_f = size[2] / 2.0
        for px, py, pz in particles:
            if abs(pz - kz_f) > 3.0:
                continue
            x = px * cw
            y = (size[1] - py) * ch
            r = 3
            canvas.create_oval(x - r, y - r, x + r, y + r, fill="#dff2ff", outline="")


def run_water_drop(root, canvas, log, frames=FRAMES):
    water = mp.Water(SIZE)
    log.insert("end", "start: fluid cells=%d\n" % water.fluid_cells())
    draw_water(canvas, water, SIZE, water.particle_positions())
    for frame in range(frames):
        water.step(DT)
        if frame % 8 == 7 or frame == frames - 1:
            log.insert("end", "frame %d: fluid cells=%d\n" % (frame + 1, water.fluid_cells()))
            log.see("end")
        draw_water(canvas, water, SIZE, water.particle_positions())
        root.update()
    out = tempfile.mkdtemp(prefix="mantarust_py_water_")
    uni = os.path.join(out, "phi.uni")
    mp.write_grid_uni(uni, water.phi())
    x, y, z, t, info = mp.get_uni_file_size(uni)
    log.insert("end", "phi file: %dx%dx%d (%s)\n" % (x, y, z, info))
    log.insert("end", "written to %s\n" % out)
    log.see("end")
    return out


def main():
    root = tk.Tk()
    root.title("mantarust water")
    log = tk.Text(root, width=64, height=12)
    log.pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, width=RENDER_W + 16, height=RENDER_H + 16, bg="#080a12")
    canvas.pack(fill="both", expand=True)
    btn = tk.Button(root, text="Drop the water", command=lambda: run_water_drop(root, canvas, log))
    btn.pack(side="top", fill="x")
    root.mainloop()


if __name__ == "__main__":
    main()
