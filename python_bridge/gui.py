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


def draw_slice(canvas, grid, size):
    canvas.delete("all")
    kz = size[2] // 2
    cw = max(1, canvas.winfo_width() // size[0])
    ch = max(1, canvas.winfo_height() // size[1])
    for j in range(size[1]):
        for i in range(size[0]):
            v = min(1.0, max(0.0, grid.get(i, j, kz)))
            g = int(v * 255)
            canvas.create_rectangle(i * cw, j * ch, (i + 1) * cw, (j + 1) * ch, fill="#%02x%02x%02x" % (g, g, g), outline="")


def main():
    root = tk.Tk()
    root.title("mantarust smoke scene")
    log = tk.Text(root, width=64, height=14)
    log.pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, width=480, height=320, bg="#202020")
    canvas.pack(fill="both", expand=True)
    state = {}

    def run():
        size, flags, vel, grid, parts = build_scene()
        state["size"] = size
        state["grid"] = grid
        dt = 0.25
        m0, cx, cy, cz = mp.grid_centroid(grid)
        log.insert("end", "start: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (m0, cx, cy, cz))
        draw_slice(canvas, grid, size)
        for step in range(8):
            mp.advect_semi_lagrange(flags, vel, grid, dt)
            parts.advect_in_grid(flags, vel, dt)
            m, cx, cy, cz = mp.grid_centroid(grid)
            log.insert("end", "step %d: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (step + 1, m, cx, cy, cz))
            log.see("end")
            draw_slice(canvas, grid, size)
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
