import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mantarust_py as mp


class SceneSolver:
    def __init__(self, dims):
        self.solver = mp.FluidSolver(dims)
        self.flags = self.solver.create_flag_grid()
        self.flags.set_const_fluid()
        dims = self.solver.dims
        for k in range(dims[2]):
            for j in range(dims[1]):
                for i in range(dims[0]):
                    if i == 0 or j == 0 or k == 0 or i == dims[0] - 1 or j == dims[1] - 1 or k == dims[2] - 1:
                        self.flags.set(i, j, k, 2)
        self.vel = self.solver.create_vec_grid()
        self.prev_vel = self.solver.create_vec_grid()
        self.density = self.solver.create_real_grid()
        self.heat = self.solver.create_real_grid()
        self.pressure = self.solver.create_real_grid()
        self.parts = self.solver.create_particles()
        self.noise = mp.NoiseField(dims, True, 42)
        self.time = 0.0

    def fill_sphere_flags(self, center, radius):
        dims = self.solver.dims
        cx, cy, cz = center
        for k in range(dims[2]):
            for j in range(dims[1]):
                for i in range(dims[0]):
                    d2 = (i - cx) ** 2 + (j - cy) ** 2 + (k - cz) ** 2
                    if d2 <= radius * radius:
                        self.flags.set(i, j, k, 1)

    def emit(self, center, radius, density, heat):
        dims = self.solver.dims
        cx, cy, cz = center
        for k in range(dims[2]):
            for j in range(dims[1]):
                for i in range(dims[0]):
                    d2 = (i - cx) ** 2 + (j - cy) ** 2 + (k - cz) ** 2
                    if d2 <= radius * radius:
                        self.density.set(i, j, k, self.density.get(i, j, k) + density)
                        self.heat.set(i, j, k, self.heat.get(i, j, k) + heat)

    def step(self, dt):
        self.time += dt
        tmp_vel = self.vel.clone_grid()
        mp.advect_semi_lagrange_mac(self.flags, self.vel, tmp_vel, dt)
        self.vel = tmp_vel
        mp.advect_semi_lagrange(self.flags, self.vel, self.density, dt)
        mp.advect_semi_lagrange(self.flags, self.vel, self.heat, dt)
        mp.add_buoyancy(self.flags, self.heat, self.vel, (0.0, -1.0, 0.0), 1.2, dt)
        mp.apply_noise_vec3(self.flags, self.vel, self.noise, 0.15 * dt, 1.0, None, self.time, float(self.solver.dx))
        mp.vorticity_confinement(self.flags, self.vel, 3.0 * dt, None)
        self.prev_vel = self.vel.clone_grid()
        mp.solve_pressure(self.vel, self.pressure, self.flags)
        mp.correct_velocity(self.vel, self.pressure, self.flags)
        mp.set_wall_bcs(self.flags, self.vel, 1)
        self.solver.step()
        return self.time


def run_smoke_scene(dims, frames, dt=0.2):
    scene = SceneSolver(dims)
    scene.emit((16.0, 5.0, 11.0), 2.8, 1.0, 1.5)
    for frame in range(frames):
        t = (frame + 1) * dt
        pulse = 0.55 + 0.45 * math.sin(t * 1.9)
        ec = (16.0 + 1.8 * math.sin(t * 0.5), 5.0, 11.0 + 1.8 * math.cos(t * 0.4))
        scene.emit(ec, 2.8 * (0.85 + 0.3 * pulse), 0.025 + 0.14 * pulse, 0.12 + 0.38 * pulse)
        scene.step(dt)
    mass, cx, cy, cz = mp.grid_centroid(scene.density)
    return mass, (cx, cy, cz)
