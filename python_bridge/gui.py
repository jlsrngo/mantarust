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
RENDER_W = 288
RENDER_H = 396


def show_frame(canvas, img, particles, size):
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
    state = {"playing": False}

    def run():
        if state["playing"]:
            return
        state["playing"] = True
        smoke = mp.Smoke(SIZE)
        parts = mp.ParticleSystem()
        rng = random.Random(777)
        for ox in (-2.0, 0.0, 2.0):
            for oy in (-1.0, 1.0):
                for oz in (-2.0, 0.0, 2.0):
                    if ox * ox + oy * oy + oz * oz <= 6.0:
                        parts.add_particle((EMITTER[0] + ox + rng.uniform(-0.7, 0.7), EMITTER[1] + oy + rng.uniform(-0.5, 0.5), EMITTER[2] + oz + rng.uniform(-0.7, 0.7)))
        frames_img = []
        frames_pos = []
        log.insert("end", "precomputing %d frames...\n" % FRAMES)
        log.see("end")
        for frame in range(FRAMES):
            t = (frame + 1) * DT
            pulse = 0.55 + 0.45 * math.sin(t * 1.9)
            ec = (EMITTER[0] + 1.8 * math.sin(t * 0.5), EMITTER[1], EMITTER[2] + 1.8 * math.cos(t * 0.4))
            smoke.emit(ec, 2.8 * (0.85 + 0.3 * pulse), 0.025 + 0.14 * pulse, 0.12 + 0.38 * pulse)
            smoke.step(DT)
            parts.add_particle((ec[0] + rng.uniform(-1.5, 1.5), ec[1] + rng.uniform(-0.5, 0.5), ec[2] + rng.uniform(-1.5, 1.5)))
            parts.advect_in_grid(smoke.flags(), smoke.vel(), DT)
            ppm = mp.render_smoke_ppm(smoke, RENDER_W, RENDER_H)
            img = tk.PhotoImage(data=ppm, format="PPM")
            frames_img.append(img)
            frames_pos.append(parts.positions())
            show_frame(canvas, img, frames_pos[-1], SIZE)
            if frame % 8 == 7 or frame == FRAMES - 1:
                m, cx, cy, cz = mp.grid_centroid(smoke.density())
                log.insert("end", "frame %d: mass=%.3f center=(%.2f, %.2f, %.2f)\n" % (frame + 1, m, cx, cy, cz))
                log.see("end")
            root.update()
        out = tempfile.mkdtemp(prefix="mantarust_py_gui_")
        uni = os.path.join(out, "density.uni")
        mp.write_grid_uni(uni, smoke.density())
        mp.write_particles_uni(os.path.join(out, "particles.uni"), parts, SIZE)
        x, y, z, t2, info = mp.get_uni_file_size(uni)
        log.insert("end", "density file: %dx%dx%d (%s)\n" % (x, y, z, info))
        log.insert("end", "written to %s\n" % out)
        log.insert("end", "playing back at 60 fps...\n")
        log.see("end")

        def play(i=0):
            if i >= len(frames_img):
                log.insert("end", "playback done\n")
                log.see("end")
                state["playing"] = False
                return
            show_frame(canvas, frames_img[i], frames_pos[i], SIZE)
            root.after(16, play, i + 1)

        play()

    btn = tk.Button(root, text="Run smoke plume", command=run)
    btn.pack(side="top", fill="x")
    root.mainloop()


if __name__ == "__main__":
    main()
