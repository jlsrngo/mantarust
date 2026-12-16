import os
import sys
import tempfile
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp


def build_scene():
    size = (24, 16, 12)
    flags = mp.FlagGrid(size, True)
    flags.set_const_fluid()
    vel = mp.VecGrid(size, True)
    vel.set_const((2.0, 0.5, 0.0))
    grid = mp.RealGrid(size, True)
    for k in range(size[2]):
        for j in range(size[1]):
            for i in range(size[0]):
                d = ((i - 8.0) ** 2 + (j - 8.0) ** 2 + (k - 6.0) ** 2) ** 0.5
                grid.set(i, j, k, max(0.0, 1.0 - (d / 3.0) ** 2))
    parts = mp.ParticleSystem()
    parts.add_particle((8.0, 8.0, 6.0))
    parts.add_particle((11.0, 8.0, 6.0))
    parts.add_particle((8.0, 11.0, 6.0))
    return size, flags, vel, grid, parts


def slice_color(v):
    t = min(1.0, max(0.0, v)) ** 0.55
    stops = [(0.0, (8, 10, 18)), (0.35, (20, 80, 120)), (0.7, (60, 180, 200)), (1.0, (255, 240, 200))]
    for s in range(len(stops) - 1):
        t0, c0 = stops[s]
        t1, c1 = stops[s + 1]
        if t <= t1:
            f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            r = int(c0[0] + (c1[0] - c0[0]) * f)
            g = int(c0[1] + (c1[1] - c0[1]) * f)
            b = int(c0[2] + (c1[2] - c0[2]) * f)
            return "#%02x%02x%02x" % (r, g, b)
    return "#fff0c8"


def draw_slice(canvas, grid, size, particles=None):
    canvas.delete("all")
    kz = size[2] // 2
    cw = max(1, canvas.winfo_width() // size[0])
    ch = max(1, canvas.winfo_height() // size[1])
    for j in range(size[1]):
        for i in range(size[0]):
            canvas.create_rectangle(i * cw, j * ch, (i + 1) * cw, (j + 1) * ch, fill=slice_color(grid.get(i, j, kz)), outline="")
    if particles:
        for px, py, _pz in particles:
            x = px * cw
            y = py * ch
            r = 6
            canvas.create_oval(x - r, y - r, x + r, y + r, fill="#ff4040", outline="#ffffff")


def main():
    root = tk.Tk()
    root.title("mantarust smoke scene")
    log = tk.Text(root, width=64, height=14)
    log.pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, width=640, height=420, bg="#080a12")
    canvas.pack(fill="both", expand=True)
    state = {}

    def run():
        size, flags, vel, grid, parts = build_scene()
        state["size"] = size
        state["grid"] = grid
        dt = 0.25
        m0, cx, cy, cz = mp.grid_centroid(grid)
        log.insert("end", "start: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (m0, cx, cy, cz))
        draw_slice(canvas, grid, size, parts.positions())
        for step in range(8):
            mp.advect_semi_lagrange(flags, vel, grid, dt)
            parts.advect_in_grid(flags, vel, dt)
            m, cx, cy, cz = mp.grid_centroid(grid)
            log.insert("end", "step %d: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (step + 1, m, cx, cy, cz))
            log.see("end")
            draw_slice(canvas, grid, size, parts.positions())
            root.update()
        out = tempfile.mkdtemp(prefix="mantarust_py_gui_")
        uni = os.path.join(out, "density.uni")
        mp.write_grid_uni(uni, grid)
        mp.write_particles_uni(os.path.join(out, "particles.uni"), parts, size)
        x, y, z, t, info = mp.get_uni_file_size(uni)
        log.insert("end", "density file: %dx%dx%d (%s)\n" % (x, y, z, info))
        for idx, p in enumerate(parts.positions()):
            log.insert("end", "particle %d: position=(%.2f, %.2f, %.2f)\n" % (idx, p[0], p[1], p[2]))
        log.insert("end", "written to %s\n" % out)
        log.see("end")

    btn = tk.Button(root, text="Run smoke scene", command=run)
    btn.pack(side="top", fill="x")
    root.mainloop()


if __name__ == "__main__":
    main()
