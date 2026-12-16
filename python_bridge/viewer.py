import argparse
import math
import os
import sys
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp

W, H = 640, 480


def project_point(p, yaw, pitch, scale, center):
    x, y, z = p
    cx, cy, cz = center
    x -= cx
    y -= cy
    z -= cz
    x1 = x * math.cos(yaw) - z * math.sin(yaw)
    z1 = x * math.sin(yaw) + z * math.cos(yaw)
    y2 = y * math.cos(pitch) - z1 * math.sin(pitch)
    return (x1 * scale, -y2 * scale)


def rotate_yaw_pitch(yaw, pitch, dx, dy):
    return yaw + dx * 0.01, max(-1.4, min(1.4, pitch + dy * 0.01))


class Viewer(tk.Tk):
    def __init__(self, source, kind):
        super().__init__()
        self.title("mantarust viewer - " + kind)
        self.kind = kind
        self.source = source
        self.playing = False
        self.frame = 0
        self.dt = 0.2 if kind == "smoke" else 0.1
        self.yaw = 0.6
        self.pitch = 0.35
        self.last_x = 0
        self.last_y = 0
        self.canvas = tk.Canvas(self, width=W, height=H, bg="#20242a")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        bar = tk.Frame(self)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Button(bar, text="Play/Pause", command=self.toggle).pack(side=tk.LEFT)
        tk.Button(bar, text="Step", command=self.step_once).pack(side=tk.LEFT)
        tk.Button(bar, text="Snapshot", command=self.snapshot).pack(side=tk.LEFT)
        self.speed = tk.Scale(bar, from_=20, to=300, orient=tk.HORIZONTAL, label="ms/frame")
        self.speed.set(120)
        self.speed.pack(side=tk.LEFT)
        self.info = tk.Label(bar, text="")
        self.info.pack(side=tk.LEFT)
        self.photo = None
        self.redraw()

    def dims(self):
        d = self.source.dims
        return d() if callable(d) else d

    def on_press(self, event):
        self.last_x = event.x
        self.last_y = event.y

    def on_drag(self, event):
        dx = event.x - self.last_x
        dy = event.y - self.last_y
        self.last_x = event.x
        self.last_y = event.y
        self.yaw, self.pitch = rotate_yaw_pitch(self.yaw, self.pitch, dx, dy)
        self.redraw()

    def toggle(self):
        self.playing = not self.playing
        if self.playing:
            self.schedule()

    def schedule(self):
        if self.playing:
            self.step_once()
            self.after(int(self.speed.get()), self.schedule)

    def step_once(self):
        if self.kind == "smoke":
            self.source.emit((16.0, 5.0, 11.0), 2.0, 0.25, 0.4)
        self.source.step(self.dt)
        self.frame += 1
        self.redraw()

    def current_ppm(self):
        if self.kind == "water":
            return mp.render_water_ppm(self.source, W, H)
        return mp.render_smoke_ppm(self.source, W, H)

    def redraw(self):
        ppm = self.current_ppm()
        self.photo = tk.PhotoImage(data=ppm, format="PPM")
        self.canvas.delete("all")
        self.canvas.create_image(W // 2, H // 2, image=self.photo)
        dims = self.dims()
        center = (dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0)
        scale = min(W, H) / float(max(dims))
        corners = [(0, 0, 0), (dims[0], 0, 0), (0, dims[1], 0), (0, 0, dims[2]),
                   (dims[0], dims[1], 0), (dims[0], 0, dims[2]), (0, dims[1], dims[2]), dims]
        for c in corners:
            px, py = project_point(c, self.yaw, self.pitch, scale, center)
            sx = px + W / 2.0
            sy = py + H / 2.0
            self.canvas.create_oval(sx - 2, sy - 2, sx + 2, sy + 2, fill="#ffb454", outline="")
        self.info.config(text="frame %d yaw=%.2f pitch=%.2f" % (self.frame, self.yaw, self.pitch))

    def snapshot(self):
        path = os.path.join(os.getcwd(), "viewer_snapshot.ppm")
        with open(path, "wb") as f:
            f.write(self.current_ppm())
        self.info.config(text="saved " + path)


def main():
    parser = argparse.ArgumentParser(description="mantarust general viewer")
    parser.add_argument("--scene", choices=["smoke", "water"], default="smoke")
    args = parser.parse_args()
    dims = (32, 44, 22)
    source = mp.Smoke(dims) if args.scene == "smoke" else mp.Water(dims)
    Viewer(source, args.scene).mainloop()


if __name__ == "__main__":
    main()
