import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mantarust_py as mp


def main():
    size = (24, 16, 12)
    dt = 0.25
    steps = 8
    flags = mp.FlagGrid(size, True)
    flags.set_const_fluid()
    vel = mp.VecGrid(size, True)
    vel.set_const((2.0, 0.5, 0.0))
    grid = mp.RealGrid(size, True)
    center = (8.0, 8.0, 6.0)
    radius = 3.0
    for k in range(size[2]):
        for j in range(size[1]):
            for i in range(size[0]):
                d = ((i - center[0]) ** 2 + (j - center[1]) ** 2 + (k - center[2]) ** 2) ** 0.5
                v = max(0.0, 1.0 - (d / radius) ** 2)
                grid.set(i, j, k, v)
    parts = mp.ParticleSystem()
    parts.add_particle((8.0, 8.0, 6.0))
    parts.add_particle((11.0, 8.0, 6.0))
    parts.add_particle((8.0, 11.0, 6.0))
    m0, cx0, cy0, cz0 = mp.grid_centroid(grid)
    print("start: mass=%.3f center=(%.2f, %.2f, %.2f)" % (m0, cx0, cy0, cz0))
    for step in range(steps):
        mp.advect_semi_lagrange(flags, vel, grid, dt)
        parts.advect_in_grid(flags, vel, dt)
        m, cx, cy, cz = mp.grid_centroid(grid)
        print("step %d: mass=%.3f center=(%.2f, %.2f, %.2f)" % (step + 1, m, cx, cy, cz))
    out = tempfile.mkdtemp(prefix="mantarust_py_smoke_")
    uni = os.path.join(out, "density.uni")
    npy = os.path.join(out, "density.npy")
    puni = os.path.join(out, "particles.uni")
    mp.write_grid_uni(uni, grid)
    mp.write_grid_numpy(npy, grid)
    mp.write_particles_uni(puni, parts, size)
    x, y, z, t, info = mp.get_uni_file_size(uni)
    print("density file:", x, y, z, t, info)
    assert (x, y, z) == size
    m, cx, cy, cz = mp.grid_centroid(grid)
    assert abs(cx - 12.0) < 0.75, cx
    assert abs(cy - 9.0) < 0.75, cy
    assert abs(cz - 6.0) < 0.5, cz
    assert m > 0.9 * m0, (m, m0)
    pos = parts.positions()
    assert abs(pos[0][0] - 12.0) < 1e-3 and abs(pos[0][1] - 9.0) < 1e-3, pos[0]
    assert abs(pos[1][0] - 15.0) < 1e-3, pos[1]
    assert abs(pos[2][1] - 12.0) < 1e-3, pos[2]
    print("written to", out)
    print("SMOKE PYTHON PASS")


if __name__ == "__main__":
    main()
