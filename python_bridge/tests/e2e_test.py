import os
import sys
import tempfile
import tkinter as tk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mantarust_py as mp

SIZE = (32, 44, 22)


def main():
    import manta_scene
    mass, center = manta_scene.run_smoke_scene(SIZE, 8)
    print("facade smoke: mass=%.3f center y=%.2f" % (mass, center[1]))
    assert mass > 0.0 and center[1] > 5.0

    import scene_runner
    out = tempfile.mkdtemp(prefix="mantarust_e2e_")
    scene_runner.run_smoke(8, out)
    for name in ("density.uni", "density.npy", "particles.uni"):
        p = os.path.join(out, name)
        assert os.path.isfile(p) and os.path.getsize(p) > 0, p
    print("scene_runner smoke files ok:", mp.get_uni_file_size(os.path.join(out, "density.uni")))
    scene_runner.run_water(24, out)
    assert os.path.isfile(os.path.join(out, "phi.uni"))
    print("scene_runner water ok")

    vdbp = os.path.join(out, "density.vdb")
    g = mp.RealGrid((5, 5, 5), True)
    g.set(2, 2, 2, 2.5)
    try:
        mp.write_density_vdb(vdbp, g, "density", 0.5)
        back = mp.read_density_vdb(vdbp, (5, 5, 5))
        assert abs(back.get(2, 2, 2) - 2.5) < 1e-5
        print("vdb roundtrip ok")
    except RuntimeError as ex:
        print("vdb skipped:", ex)

    smoke = mp.Smoke(SIZE)
    smoke.emit((16.0, 5.0, 11.0), 3.0, 2.0, 1.0)
    for _ in range(4):
        smoke.step(0.2)
    a = mp.render_smoke_ppm_cam(smoke, 96, 72, 0.0, 0.0, 1.0, 0.0, 0.0)
    b = mp.render_smoke_ppm_cam(smoke, 96, 72, 1.2, 0.3, 1.0, 0.0, 0.0)
    c = mp.render_smoke_ppm_cam(smoke, 96, 72, 0.0, 0.0, 2.0, 0.0, 0.0)
    assert a == mp.render_smoke_ppm_cam(smoke, 96, 72, 0.0, 0.0, 1.0, 0.0, 0.0)
    assert a != b and a != c
    assert sum(1 for x in a if x > 30) > 20
    print("camera renders ok")

    os.chdir(tempfile.mkdtemp(prefix="mantarust_viewer_e2e_"))
    import viewer as viewer_mod
    vw = viewer_mod.Viewer(mp.Smoke(SIZE), "smoke")
    vw.step_once()
    ppm0 = vw.current_ppm()
    vw.yaw += 0.9
    vw.redraw()
    assert vw.current_ppm() != ppm0
    vw.set_zoom(2.0)
    vw.snapshot()
    snap = os.path.join(os.getcwd(), "viewer_snapshot.ppm")
    assert os.path.isfile(snap) and os.path.getsize(snap) > 1000
    vw.destroy()
    print("viewer orbit/zoom/snapshot ok")
    print("E2E TEST PASS")


if __name__ == "__main__":
    main()
