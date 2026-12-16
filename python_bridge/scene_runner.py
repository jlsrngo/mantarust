import argparse
import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp

SIZE = (32, 44, 22)
EMITTER = (16.0, 5.0, 11.0)


def run_smoke(frames, outdir):
    smoke = mp.Smoke(SIZE)
    parts = mp.ParticleSystem()
    rng = random.Random(777)
    for ox in (-2.0, 0.0, 2.0):
        for oy in (-1.0, 1.0):
            for oz in (-2.0, 0.0, 2.0):
                if ox * ox + oy * oy + oz * oz <= 6.0:
                    parts.add_particle((EMITTER[0] + ox + rng.uniform(-0.7, 0.7), EMITTER[1] + oy + rng.uniform(-0.5, 0.5), EMITTER[2] + oz + rng.uniform(-0.7, 0.7)))
    dt = 0.2
    for frame in range(frames):
        t = (frame + 1) * dt
        pulse = 0.55 + 0.45 * math.sin(t * 1.9)
        ec = (EMITTER[0] + 1.8 * math.sin(t * 0.5), EMITTER[1], EMITTER[2] + 1.8 * math.cos(t * 0.4))
        smoke.emit(ec, 2.8 * (0.85 + 0.3 * pulse), 0.025 + 0.14 * pulse, 0.12 + 0.38 * pulse)
        smoke.step(dt)
        parts.add_particle((ec[0] + rng.uniform(-1.5, 1.5), ec[1] + rng.uniform(-0.5, 0.5), ec[2] + rng.uniform(-1.5, 1.5)))
        parts.advect_in_grid(smoke.flags(), smoke.vel(), dt)
        if frame % 8 == 7 or frame == frames - 1:
            m, cx, cy, cz = mp.grid_centroid(smoke.density())
            print("frame %d: mass=%.3f center=(%.2f, %.2f, %.2f)" % (frame + 1, m, cx, cy, cz))
    os.makedirs(outdir, exist_ok=True)
    uni = os.path.join(outdir, "density.uni")
    mp.write_grid_uni(uni, smoke.density())
    mp.write_grid_numpy(os.path.join(outdir, "density.npy"), smoke.density())
    mp.write_particles_uni(os.path.join(outdir, "particles.uni"), parts, SIZE)
    print("smoke scene done:", mp.get_uni_file_size(uni), "particles:", len(parts.positions()))
    print("written to", outdir)


def run_water(frames, outdir):
    water = mp.Water(SIZE)
    dt = 0.1
    start = water.particle_positions()
    print("start: fluid cells=%d avg particle y=%.2f" % (water.fluid_cells(), sum(p[1] for p in start) / len(start)))
    for frame in range(frames):
        water.step(dt)
        if frame % 12 == 11 or frame == frames - 1:
            pos = water.particle_positions()
            print("frame %d: fluid cells=%d avg particle y=%.2f" % (frame + 1, water.fluid_cells(), sum(p[1] for p in pos) / len(pos)))
    os.makedirs(outdir, exist_ok=True)
    uni = os.path.join(outdir, "phi.uni")
    mp.write_grid_uni(uni, water.phi())
    print("water scene done:", mp.get_uni_file_size(uni), "fluid cells:", water.fluid_cells())
    print("written to", outdir)


def main():
    parser = argparse.ArgumentParser(description="mantarust scene runner")
    parser.add_argument("--scene", choices=["smoke", "water"], default="smoke")
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = args.out or tempfile.mkdtemp(prefix="mantarust_scene_")
    if args.scene == "smoke":
        run_smoke(args.frames or 64, out)
    else:
        run_water(args.frames or 96, out)


if __name__ == "__main__":
    main()
