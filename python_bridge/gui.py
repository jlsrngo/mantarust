import os
import sys
import tempfile
import math
import random
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp

SIZE = (32, 44, 22)
DT = 0.2
FRAMES = 64
EMITTER = (16.0, 5.0, 11.0)
RENDER_W = 320
RENDER_H = 440


def draw_render(canvas, smoke, size, particles=None):
    ppm = mp.render_smoke_ppm(smoke, RENDER_W, RENDER_H)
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
            canvas.create_oval(x - r, y - r, x + r, y + r, fill="#ff5533", outline="")


def main():
    root = tk.Tk()
    root.title("mantarust smoke plume")
    log = tk.Text(root, width=64, height=12)
    log.pack(side="bottom", fill="x")
    canvas = tk.Canvas(root, width=RENDER_W + 16, height=RENDER_H + 16, bg="#080a12")
    canvas.pack(fill="both", expand=True)

    def run():
        smoke = mp.Smoke(SIZE)
        rng = random.Random(777)
        parts = mp.ParticleSystem()
        for ox in (-2.0, 0.0, 2.0):
            for oy in (-1.0, 1.0):
                for oz in (-2.0, 0.0, 2.0):
                    if ox * ox + oy * oy + oz * oz <= 6.0:
                        parts.add_particle((EMITTER[0] + ox + rng.uniform(-0.7, 0.7), EMITTER[1] + oy + rng.uniform(-0.5, 0.5), EMITTER[2] + oz + rng.uniform(-0.7, 0.7)))
        for _pre in range(16):
            smoke.emit(EMITTER, 2.8, 0.10, 0.30)
            smoke.step(DT)
            parts.advect_in_grid(smoke.flags(), smoke.vel(), DT)
        m0, cx0, cy0, cz0 = mp.grid_centroid(smoke.density())
        log.insert("end", "start: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (m0, cx0, cy0, cz0))
        draw_render(canvas, smoke, SIZE, parts.positions())
        for frame in range(FRAMES):
            pulse = 0.55 + 0.45 * math.sin((frame + 1) * DT * 1.9)
            ec = (EMITTER[0] + 1.8 * math.sin((frame + 1) * DT * 0.5), EMITTER[1], EMITTER[2] + 1.8 * math.cos((frame + 1) * DT * 0.4))
            smoke.emit(ec, 2.8 * (0.85 + 0.3 * pulse), 0.025 + 0.14 * pulse, 0.12 + 0.38 * pulse)
            smoke.step(DT)
            parts.add_particle((ec[0] + rng.uniform(-1.5, 1.5), ec[1] + rng.uniform(-0.5, 0.5), ec[2] + rng.uniform(-1.5, 1.5)))
            parts.advect_in_grid(smoke.flags(), smoke.vel(), DT)
            if frame % 8 == 7 or frame == FRAMES - 1:
                m, cx, cy, cz = mp.grid_centroid(smoke.density())
                log.insert("end", "frame %d: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (frame + 1, m, cx, cy, cz))
                log.see("end")
            draw_render(canvas, smoke, SIZE, parts.positions())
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
