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


def clamp_zoom(z):
    return max(0.2, min(8.0, z))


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
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.last_x = 0
        self.last_y = 0
        self.canvas = tk.Canvas(self, width=W, height=H, bg="#20242a")
        self.canvas.pack()
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonPress-3>", self.on_press)
        self.canvas.bind("<B3-Motion>", self.on_pan)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-4>", self.on_wheel)
        self.canvas.bind("<Button-5>", self.on_wheel)
        self.bind_all("<space>", lambda e: self.toggle())
        self.bind_all("n", lambda e: self.step_once())
        self.bind_all("s", lambda e: self.snapshot())
        self.bind_all("r", lambda e: self.reset_view())
        bar = tk.Frame(self)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        tk.Button(bar, text="Play/Pause", command=self.toggle).pack(side=tk.LEFT)
        tk.Button(bar, text="Step", command=self.step_once).pack(side=tk.LEFT)
        tk.Button(bar, text="Snapshot", command=self.snapshot).pack(side=tk.LEFT)
        tk.Button(bar, text="Reset view", command=self.reset_view).pack(side=tk.LEFT)
        self.speed = tk.Scale(bar, from_=20, to=300, orient=tk.HORIZONTAL, label="ms/frame")
        self.speed.set(120)
        self.speed.pack(side=tk.LEFT)
        self.zoom_scale = tk.Scale(bar, from_=20, to=400, orient=tk.HORIZONTAL, label="zoom %")
        self.zoom_scale.set(100)
        self.zoom_scale.bind("<ButtonRelease-1>", lambda e: self.set_zoom(self.zoom_scale.get() / 100.0))
        self.zoom_scale.pack(side=tk.LEFT)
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

    def on_pan(self, event):
        dx = event.x - self.last_x
        dy = event.y - self.last_y
        self.last_x = event.x
        self.last_y = event.y
        self.pan_x -= dx * 2.0 / W
        self.pan_y += dy * 2.0 / H
        self.redraw()

    def on_wheel(self, event):
        delta = getattr(event, "delta", 0)
        if event.num == 4:
            delta = 120
        elif event.num == 5:
            delta = -120
        factor = 1.1 if delta > 0 else 1.0 / 1.1
        self.set_zoom(self.zoom * factor)

    def set_zoom(self, z):
        self.zoom = clamp_zoom(z)
        self.zoom_scale.set(int(self.zoom * 100))
        self.redraw()

    def reset_view(self):
        self.yaw = 0.6
        self.pitch = 0.35
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.set_zoom(1.0)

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
        cam = getattr(mp, "render_water_ppm_cam" if self.kind == "water" else "render_smoke_ppm_cam", None)
        if cam is not None:
            return cam(self.source, W, H, self.yaw, self.pitch, self.zoom, self.pan_x, self.pan_y)
        if self.kind == "water":
            return mp.render_water_ppm(self.source, W, H)
        return mp.render_smoke_ppm(self.source, W, H)

    def redraw(self):
        ppm = self.current_ppm()
        self.photo = tk.PhotoImage(data=ppm, format="PPM")
        self.canvas.delete("all")
        self.canvas.create_image(W // 2, H // 2, image=self.photo)
        self.info.config(text="frame %d yaw=%.2f pitch=%.2f zoom=%.2f" % (self.frame, self.yaw, self.pitch, self.zoom))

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
