import os
import sys
import tempfile
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp

SIZE = (32, 44, 22)
DT = 0.1
FRAMES = 96


def water_color(v):
    if v >= 0.0:
        return "#080a12"
    d = min(1.0, -v / 6.0)
    r = int(16 + (90 - 16) * d)
    g = int(60 + (200 - 60) * d)
    b = int(140 + (255 - 140) * d)
    if v > -0.75:
        r = int(r + (255 - r) * 0.55)
        g = int(g + (255 - g) * 0.55)
        b = int(b + (255 - b) * 0.55)
    return "#%02x%02x%02x" % (r, g, b)


def draw_water(canvas, phi, size, particles=None):
    canvas.delete("all")
    kz = size[2] // 2
    cw = max(1, canvas.winfo_width() // size[0])
    ch = max(1, canvas.winfo_height() // size[1])
    for j in range(size[1]):
        for i in range(size[0]):
            y0 = (size[1] - 1 - j) * ch
            canvas.create_rectangle(i * cw, y0, (i + 1) * cw, y0 + ch, fill=water_color(phi.get(i, j, kz)), outline="")
    if particles:
        for px, py, _pz in particles:
            x = px * cw
            y = (size[1] - py) * ch
            r = 3
            canvas.create_oval(x - r, y - r, x + r, y + r, fill="#ffffff", outline="#0a2a4a")


def main():
    root = tk.Tk()
    root.title("mantarust water")
    log = tk.Text(root, width=64, height=12)
    log.pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, width=640, height=440, bg="#080a12")
    canvas.pack(fill="both", expand=True)

    def run():
        water = mp.Water(SIZE)
        log.insert("end", "start: fluid cells=%d\n" % water.fluid_cells())
        draw_water(canvas, water.phi(), SIZE, water.particle_positions())
        for frame in range(FRAMES):
            water.step(DT)
            if frame % 4 == 3 or frame == FRAMES - 1:
                log.insert("end", "frame %d: fluid cells=%d\n" % (frame + 1, water.fluid_cells()))
                log.see("end")
            draw_water(canvas, water.phi(), SIZE, water.particle_positions())
            root.update()
        out = tempfile.mkdtemp(prefix="mantarust_py_water_")
        uni = os.path.join(out, "phi.uni")
        mp.write_grid_uni(uni, water.phi())
        x, y, z, t, info = mp.get_uni_file_size(uni)
        log.insert("end", "phi file: %dx%dx%d (%s)\n" % (x, y, z, info))
        log.insert("end", "written to %s\n" % out)
        log.see("end")

    btn = tk.Button(root, text="Drop the water", command=run)
    btn.pack(side="top", fill="x")
    root.mainloop()


if __name__ == "__main__":
    main()
