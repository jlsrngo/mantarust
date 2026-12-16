import os
import sys
import tempfile
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp

SIZE = (32, 44, 22)
DT = 0.2
FRAMES = 32
EMITTER = (16.0, 5.0, 11.0)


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
            canvas.create_rectangle(i * cw, (size[1] - 1 - j) * ch, (i + 1) * cw, (size[1] - j) * ch, fill=slice_color(grid.get(i, j, kz)), outline="")
    if particles:
        for px, py, _pz in particles:
            x = px * cw
            y = (size[1] - py) * ch
            r = 6
            canvas.create_oval(x - r, y - r, x + r, y + r, fill="#ff4040", outline="#ffffff")


def main():
    root = tk.Tk()
    root.title("mantarust smoke plume")
    log = tk.Text(root, width=64, height=12)
    log.pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, width=640, height=440, bg="#080a12")
    canvas.pack(fill="both", expand=True)

    def run():
        smoke = mp.Smoke(SIZE)
        parts = mp.ParticleSystem()
        parts.add_particle(EMITTER)
        parts.add_particle((19.0, 5.0, 11.0))
        parts.add_particle((16.0, 8.0, 11.0))
        m0, cx0, cy0, cz0 = mp.grid_centroid(smoke.density())
        log.insert("end", "start: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (m0, cx0, cy0, cz0))
        draw_slice(canvas, smoke.density(), SIZE, parts.positions())
        for frame in range(FRAMES):
            smoke.emit(EMITTER, 3.5, 0.30, 0.45)
            smoke.step(DT)
            parts.advect_in_grid(smoke.flags(), smoke.vel(), DT)
            if frame % 4 == 3 or frame == FRAMES - 1:
                m, cx, cy, cz = mp.grid_centroid(smoke.density())
                log.insert("end", "frame %d: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (frame + 1, m, cx, cy, cz))
                log.see("end")
            draw_slice(canvas, smoke.density(), SIZE, parts.positions())
            root.update()
        out = tempfile.mkdtemp(prefix="mantarust_py_gui_")
        uni = os.path.join(out, "density.uni")
        mp.write_grid_uni(uni, smoke.density())
        mp.write_particles_uni(os.path.join(out, "particles.uni"), parts, SIZE)
        x, y, z, t, info = mp.get_uni_file_size(uni)
        log.insert("end", "density file: %dx%dx%d (%s)\n" % (x, y, z, info))
        for idx, p in enumerate(parts.positions()):
            log.insert("end", "particle %d: position=(%.2f, %.2f, %.2f)\n" % (idx, p[0], p[1], p[2]))
        log.insert("end", "written to %s\n" % out)
        log.see("end")

    btn = tk.Button(root, text="Run smoke plume", command=run)
    btn.pack(side="top", fill="x")
    root.mainloop()


if __name__ == "__main__":
    main()
