use mantarust::grid::cell_type::{TYPE_EMPTY, TYPE_FLUID, TYPE_OBSTACLE};
use mantarust::grid::{FlagGrid, IntGrid, RealGrid, VecGrid};
use mantarust::grid4d::Grid4d;
use mantarust::vector4d::{Vec4, Vec4i};
use mantarust::fluidsolver::FluidSolver;
use mantarust::mesh::{Mesh, Node, Triangle};
use mantarust::particle::{BasicParticleData, ParticleDataImpl, ParticleSystem};
use mantarust::conjugategrad::MgPrecondition;
use mantarust::noisefield::WaveletNoiseField;
use mantarust::vectorbase::{Real, Vec3, Vec3i};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn conv(r: Result<(), mantarust::general::Error>) -> PyResult<()> {
    r.map_err(|e| PyErr::new::<PyRuntimeError, _>(e.to_string()))
}

fn to_vec3i(dims: (i32, i32, i32)) -> Vec3i {
    Vec3i::new(dims.0, dims.1, dims.2)
}

fn in_bounds(size: Vec3i, i: i32, j: i32, k: i32) -> bool {
    i >= 0 && j >= 0 && k >= 0 && i < size.x && j < size.y && k < size.z
}

#[pyclass(name = "RealGrid")]
struct RealGridPy {
    inner: RealGrid,
}

#[pymethods]
impl RealGridPy {
    #[new]
    #[pyo3(signature = (dims, is_3d = true))]
    fn new(dims: (i32, i32, i32), is_3d: bool) -> Self {
        RealGridPy { inner: RealGrid::new(to_vec3i(dims), is_3d) }
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32) {
        let s = self.inner.get_size();
        (s.x, s.y, s.z)
    }

    fn set_const(&mut self, v: f32) {
        self.inner.set_const(v);
    }

    fn get(&self, i: i32, j: i32, k: i32) -> PyResult<f32> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        Ok(*self.inner.get(i, j, k))
    }

    fn set(&mut self, i: i32, j: i32, k: i32, v: f32) -> PyResult<()> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, v);
        Ok(())
    }

    fn reinit_marching(&mut self, flags: &FlagGridPy, max_time: f32, ignore_walls: bool, correct_outer: bool) {
        self.inner.reinit_marching(&flags.inner, max_time, None, ignore_walls, correct_outer, mantarust::grid::cell_type::TYPE_OBSTACLE);
    }

    fn init_from_flags(&mut self, flags: &FlagGridPy, ignore_walls: bool) {
        self.inner.init_from_flags(&flags.inner, ignore_walls);
    }

    fn __len__(&self) -> usize {
        self.inner.data().len()
    }

    fn write_uni(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid_uni(&path, &self.inner))
    }

    fn read_uni(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid_uni(&path, &mut self.inner))
    }

    fn write_numpy(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid_numpy(&path, &self.inner))
    }

    fn read_numpy(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid_numpy(&path, &mut self.inner))
    }
}

#[pyclass(name = "IntGrid")]
struct IntGridPy {
    inner: IntGrid,
}

#[pymethods]
impl IntGridPy {
    #[new]
    #[pyo3(signature = (dims, is_3d = true))]
    fn new(dims: (i32, i32, i32), is_3d: bool) -> Self {
        IntGridPy { inner: IntGrid::new(to_vec3i(dims), is_3d) }
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32) {
        let s = self.inner.get_size();
        (s.x, s.y, s.z)
    }

    fn set_const(&mut self, v: i32) {
        self.inner.set_const(v);
    }

    fn get(&self, i: i32, j: i32, k: i32) -> PyResult<i32> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        Ok(*self.inner.get(i, j, k))
    }

    fn set(&mut self, i: i32, j: i32, k: i32, v: i32) -> PyResult<()> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, v);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.data().len()
    }
}

#[pyclass(name = "FlagGrid")]
struct FlagGridPy {
    inner: FlagGrid,
}

#[pymethods]
impl FlagGridPy {
    #[new]
    #[pyo3(signature = (dims, is_3d = true))]
    fn new(dims: (i32, i32, i32), is_3d: bool) -> Self {
        FlagGridPy { inner: FlagGrid::flag_new(to_vec3i(dims), is_3d) }
    }

    fn set_const_fluid(&mut self) {
        self.inner.set_const(TYPE_FLUID);
    }

    fn get(&self, i: i32, j: i32, k: i32) -> PyResult<i32> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        Ok(*self.inner.get(i, j, k))
    }

    fn set(&mut self, i: i32, j: i32, k: i32, v: i32) -> PyResult<()> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, v);
        Ok(())
    }
}

#[pyclass(name = "VecGrid")]
struct VecGridPy {
    inner: VecGrid,
}

#[pymethods]
impl VecGridPy {
    #[new]
    #[pyo3(signature = (dims, is_3d = true))]
    fn new(dims: (i32, i32, i32), is_3d: bool) -> Self {
        VecGridPy { inner: VecGrid::mac_new(to_vec3i(dims), is_3d) }
    }

    fn set_const(&mut self, v: (f32, f32, f32)) {
        self.inner.set_const(Vec3::new(v.0, v.1, v.2));
    }

    #[staticmethod]
    #[pyo3(signature = (dims, is_3d = true))]
    fn collocated(dims: (i32, i32, i32), is_3d: bool) -> Self {
        VecGridPy { inner: VecGrid::new(to_vec3i(dims), is_3d) }
    }

    fn get(&self, i: i32, j: i32, k: i32) -> PyResult<(f32, f32, f32)> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        let v = self.inner.get(i, j, k);
        Ok((v.x, v.y, v.z))
    }

    fn set(&mut self, i: i32, j: i32, k: i32, v: (f32, f32, f32)) -> PyResult<()> {
        if !in_bounds(self.inner.get_size(), i, j, k) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, Vec3::new(v.0, v.1, v.2));
        Ok(())
    }

    fn get_centered(&self, i: i32, j: i32, k: i32) -> (f32, f32, f32) {
        let v = self.inner.get_centered(i, j, k);
        (v.x, v.y, v.z)
    }

    fn clone_grid(&self) -> VecGridPy {
        VecGridPy { inner: self.inner.clone() }
    }
}

#[pyclass(unsendable, name = "ParticleSystem")]
struct ParticleSystemPy {
    inner: ParticleSystem<BasicParticleData>,
}

#[pymethods]
impl ParticleSystemPy {
    #[new]
    fn new() -> Self {
        ParticleSystemPy { inner: ParticleSystem::<BasicParticleData>::basic_new() }
    }

    fn add_particle(&mut self, pos: (f32, f32, f32)) {
        self.inner.add_particle(Vec3::new(pos.0, pos.1, pos.2));
    }

    fn positions(&self) -> Vec<(f32, f32, f32)> {
        self.inner.data.iter().map(|p| (p.pos.x, p.pos.y, p.pos.z)).collect()
    }

    fn advect_in_grid(&mut self, flags: &FlagGridPy, vel: &VecGridPy, dt: f32) -> PyResult<()> {
        conv(self.inner.advect_in_grid(&flags.inner, &vel.inner, 0, false, true, false, None, 0, dt))
    }

    fn register_pdata_real(&mut self, values: Vec<f32>) {
        self.inner.register_pdata_real(values);
    }

    fn register_pdata_vec3(&mut self, values: Vec<(f32, f32, f32)>) {
        self.inner.register_pdata_vec3(values.into_iter().map(|v| Vec3::new(v.0, v.1, v.2)).collect());
    }

    fn register_pdata_int(&mut self, values: Vec<i32>) {
        self.inner.register_pdata_int(values);
    }

    fn num_pdata(&self) -> usize {
        self.inner.num_pdata()
    }
}

#[pyfunction(name = "advect_semi_lagrange")]
fn advect_density(flags: &FlagGridPy, vel: &VecGridPy, grid: &mut RealGridPy, dt: f32) -> PyResult<()> {
    conv(mantarust::advection::advect_semi_lagrange(&flags.inner, &vel.inner, &mut grid.inner, 1, 1.0, 1, 2, 1, dt))
}

#[pyfunction(name = "write_grid_uni")]
fn write_uni(path: String, grid: &RealGridPy) -> PyResult<()> {
    conv(mantarust::iogrids::write_grid_uni(&path, &grid.inner))
}

#[pyfunction(name = "write_grid_numpy")]
fn write_numpy(path: String, grid: &RealGridPy) -> PyResult<()> {
    conv(mantarust::iogrids::write_grid_numpy(&path, &grid.inner))
}

#[pyfunction(name = "write_particles_uni")]
fn write_parts(path: String, parts: &ParticleSystemPy, dims: (i32, i32, i32)) -> PyResult<()> {
    conv(mantarust::ioparticles::write_particles_uni(&path, &parts.inner, to_vec3i(dims)))
}

#[pyfunction(name = "get_uni_file_size")]
fn uni_file_size(path: String) -> PyResult<(i32, i32, i32, i32, String)> {
    let mut x = -1;
    let mut y = -1;
    let mut z = -1;
    let mut t: Option<i32> = Some(-1);
    let mut info: Option<String> = Some("<file not found>".to_string());
    mantarust::fileio::get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t, &mut info)
        .map_err(|e| PyErr::new::<PyRuntimeError, _>(e.to_string()))?;
    Ok((x, y, z, t.unwrap_or(-1), info.unwrap_or_default()))
}

#[pyfunction(name = "grid_centroid")]
fn centroid(grid: &RealGridPy) -> (f64, f64, f64, f64) {
    let size = grid.inner.get_size();
    let mut mass = 0.0f64;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut cz = 0.0f64;
    for k in 0..size.z {
        for j in 0..size.y {
            for i in 0..size.x {
                let v = *grid.inner.get(i, j, k) as f64;
                mass += v;
                cx += v * i as f64;
                cy += v * j as f64;
                cz += v * k as f64;
            }
        }
    }
    if mass > 0.0 {
        (mass, cx / mass, cy / mass, cz / mass)
    } else {
        (mass, 0.0, 0.0, 0.0)
    }
}

#[pyclass(unsendable, name = "Smoke")]
struct SmokePy {
    flags: FlagGrid,
    vel: VecGrid,
    density: RealGrid,
    temp: RealGrid,
    pressure: RealGrid,
    noise: WaveletNoiseField,
    mg: Option<Box<dyn MgPrecondition>>,
    time: f32,
    dims: Vec3i,
    wind: VecGrid,
    step_count: u64,
}

#[pymethods]
impl SmokePy {
    #[new]
    fn new(dims: (i32, i32, i32)) -> Self {
        let size = to_vec3i(dims);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        for k in 0..size.z {
            for j in 0..size.y {
                for i in 0..size.x {
                    if i == 0 || j == 0 || k == 0 || i == size.x - 1 || j == size.y - 1 || k == size.z - 1 {
                        flags.set(i, j, k, mantarust::grid::cell_type::TYPE_OBSTACLE);
                    }
                }
            }
        }
        let mut smoke = SmokePy {
            flags,
            vel: VecGrid::mac_new(size, true),
            density: RealGrid::new(size, true),
            temp: RealGrid::new(size, true),
            pressure: RealGrid::new(size, true),
            noise: WaveletNoiseField::new(size, true, 42, false),
            mg: None,
            time: 0.0,
            dims: size,
            wind: VecGrid::mac_new(size, true),
            step_count: 0,
        };
        let dx0 = 1.0 / size.max() as f32;
        mantarust::waveletturbulence::apply_simple_noise_vec3(&smoke.flags, &mut smoke.vel, &smoke.noise, 0.4, None, 0.0, dx0);
        smoke
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32) {
        (self.dims.x, self.dims.y, self.dims.z)
    }

    fn emit(&mut self, center: (f32, f32, f32), radius: f32, density: f32, temp: f32) {
        let c = Vec3::new(center.0, center.1, center.2);
        let lo = Vec3::new((c.x - radius).floor(), (c.y - radius).floor(), (c.z - radius).floor());
        let hi = Vec3::new((c.x + radius).ceil(), (c.y + radius).ceil(), (c.z + radius).ceil());
        let i0 = (lo.x as i32).max(0);
        let j0 = (lo.y as i32).max(0);
        let k0 = (lo.z as i32).max(0);
        let i1 = (hi.x as i32).min(self.dims.x - 1);
        let j1 = (hi.y as i32).min(self.dims.y - 1);
        let k1 = (hi.z as i32).min(self.dims.z - 1);
        for k in k0..=k1 {
            for j in j0..=j1 {
                for i in i0..=i1 {
                    let p = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5);
                    let d = mantarust::vectorbase::norm(p - c);
                    let fall = (1.0 - (d / radius) * (d / radius)).max(0.0);
                    if fall <= 0.0 {
                        continue;
                    }
                    let h = (i as u32).wrapping_mul(73856093)
                        ^ (j as u32).wrapping_mul(19349663)
                        ^ (k as u32).wrapping_mul(83492791)
                        ^ ((self.time * 10.0) as u32).wrapping_mul(2654435761);
                    let clump = 0.45 + 0.55 * (((h >> 8) & 0xff) as f32 / 255.0);
                    let amt = fall * clump;
                    let dc = self.density.get_mut(i, j, k);
                    *dc = (*dc + density * amt).min(1.0);
                    let tc = self.temp.get_mut(i, j, k);
                    *tc = (*tc + temp * amt).min(1.5);
                }
            }
        }
    }

    fn step(&mut self, dt: f32) -> PyResult<()> {
        self.time += dt;
        self.step_count += 1;
        if self.step_count % 16 == 0 {
            self.mg = None;
        }
        let dx = 1.0 / self.dims.max() as f32;
        mantarust::extforces::add_buoyancy(&self.flags, &self.temp, &mut self.vel, Vec3::new(0.0, -1.0, 0.0), 1.2, false, dt);
        mantarust::waveletturbulence::apply_simple_noise_vec3(&self.flags, &mut self.vel, &self.noise, 5.0 * dt, Some(&self.temp), self.time, dx);
        for k in 0..self.dims.z {
            for j in 0..self.dims.y {
                for i in 0..self.dims.x {
                    let y = j as f32;
                    let fx = dt * (1.6 * (0.6 * self.time + y * 0.16).sin() + 0.8 * (1.7 * self.time + k as f32 * 0.21).sin());
                    let fz = dt * 1.2 * (0.5 * self.time + y * 0.13 + 1.7).cos();
                    self.wind.set(i, j, k, Vec3::new(fx, 0.0, fz));
                }
            }
        }
        mantarust::extforces::add_force_field(&self.flags, &mut self.vel, &self.wind, None, true);
        let old_vel = self.vel.clone();
        conv(mantarust::advection::advect_semi_lagrange_mac(&self.flags, &old_vel, &mut self.vel, 1, 1.0, 1, 2, 1, dt))?;
        for v in self.vel.data_mut().iter_mut() {
            v.x = v.x.clamp(-8.0, 8.0);
            v.y = v.y.clamp(-8.0, 8.0);
            v.z = v.z.clamp(-8.0, 8.0);
        }
        let mut opts = mantarust::pressure::PressureOpts::default();
        opts.cg_accuracy = 3e-3;
        conv(mantarust::pressure::solve_pressure(&mut self.vel, &mut self.pressure, &self.flags, &opts, None, None, None, None, None, None, &mut self.mg))?;
        for v in self.vel.data_mut().iter_mut() {
            v.x = v.x.clamp(-8.0, 8.0);
            v.y = v.y.clamp(-8.0, 8.0);
            v.z = v.z.clamp(-8.0, 8.0);
        }
        conv(mantarust::advection::advect_semi_lagrange(&self.flags, &self.vel, &mut self.density, 1, 1.0, 1, 2, 1, dt))?;
        conv(mantarust::advection::advect_semi_lagrange(&self.flags, &self.vel, &mut self.temp, 1, 1.0, 1, 2, 1, dt))?;
        for v in self.density.data_mut().iter_mut() {
            *v *= 0.995;
        }
        for v in self.temp.data_mut().iter_mut() {
            *v *= 0.99;
        }
        Ok(())
    }

    fn density(&self) -> RealGridPy {
        RealGridPy { inner: self.density.clone() }
    }

    fn flags(&self) -> FlagGridPy {
        FlagGridPy { inner: self.flags.clone() }
    }

    fn vel(&self) -> VecGridPy {
        VecGridPy { inner: self.vel.clone() }
    }
}

#[pyclass(unsendable, name = "Water")]
struct WaterPy {
    flags: FlagGrid,
    vel: VecGrid,
    phi: RealGrid,
    pressure: RealGrid,
    parts: ParticleSystem<BasicParticleData>,
    part_vel: ParticleDataImpl<Vec3>,
    curv: RealGrid,
    mg: Option<Box<dyn MgPrecondition>>,
    dims: Vec3i,
    step_count: u64,
    wind: VecGrid,
}

#[pymethods]
impl WaterPy {
    #[new]
    fn new(dims: (i32, i32, i32)) -> Self {
        let size = to_vec3i(dims);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        for k in 0..size.z {
            for j in 0..size.y {
                for i in 0..size.x {
                    if i == 0 || j == 0 || k == 0 || i == size.x - 1 || j == size.y - 1 || k == size.z - 1 {
                        flags.set(i, j, k, TYPE_OBSTACLE);
                    }
                }
            }
        }
        let mut phi = RealGrid::new(size, true);
        let center = Vec3::new(size.x as f32 * 0.5, size.y as f32 * 0.68, size.z as f32 * 0.5);
        let half = Vec3::new(size.x as f32 * 0.31, size.y as f32 * 0.20, size.z as f32 * 0.27);
        for k in 0..size.z {
            for j in 0..size.y {
                for i in 0..size.x {
                    let p = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5);
                    let q = Vec3::new((p.x - center.x).abs() - half.x, (p.y - center.y).abs() - half.y, (p.z - center.z).abs() - half.z);
                    let outside = mantarust::vectorbase::norm(Vec3::new(q.x.max(0.0), q.y.max(0.0), q.z.max(0.0)));
                    let inside = q.x.max(q.y.max(q.z)).min(0.0);
                    phi.set(i, j, k, outside + inside);
                }
            }
        }
        for k in 0..size.z {
            for j in 0..size.y {
                for i in 0..size.x {
                    if i == 0 || j == 0 || k == 0 || i == size.x - 1 || j == size.y - 1 || k == size.z - 1 {
                        continue;
                    }
                    if *phi.get(i, j, k) < 0.0 {
                        flags.set(i, j, k, TYPE_FLUID);
                    }
                }
            }
        }
        let mut parts = ParticleSystem::<BasicParticleData>::basic_new();
        for k in (0..size.z).step_by(2) {
            for j in (0..size.y).step_by(2) {
                for i in (0..size.x).step_by(2) {
                    if *phi.get(i, j, k) < 0.0 {
                        parts.add_particle(Vec3::new(i as f32 + 0.5, j as f32 + 0.5, k as f32 + 0.5));
                    }
                }
            }
        }
        let mut part_vel = ParticleDataImpl::<Vec3>::new();
        part_vel.data.resize(parts.data.len(), Vec3::ZERO);
        WaterPy {
            flags,
            vel: VecGrid::mac_new(size, true),
            phi,
            pressure: RealGrid::new(size, true),
            parts,
            part_vel,
            curv: RealGrid::new(size, true),
            mg: None,
            dims: size,
            step_count: 0,
            wind: VecGrid::mac_new(size, true),
        }
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32) {
        (self.dims.x, self.dims.y, self.dims.z)
    }

    fn sync_flags(&mut self) {
        for k in 0..self.dims.z {
            for j in 0..self.dims.y {
                for i in 0..self.dims.x {
                    if i == 0 || j == 0 || k == 0 || i == self.dims.x - 1 || j == self.dims.y - 1 || k == self.dims.z - 1 {
                        continue;
                    }
                    let t = if *self.phi.get(i, j, k) < 0.0 { TYPE_FLUID } else { TYPE_EMPTY };
                    self.flags.set(i, j, k, t);
                }
            }
        }
    }

    fn step(&mut self, dt: f32) -> PyResult<()> {
        self.sync_flags();
        let vel_old = self.vel.clone();
        mantarust::flip::map_mac_to_parts(&self.flags, &self.vel, &self.parts, &mut self.part_vel, None, 0);
        mantarust::extforces::add_gravity_no_scale(&self.flags, &mut self.vel, Vec3::new(0.0, -9.0, 0.0), None, dt);
        let old_vel = self.vel.clone();
        conv(mantarust::advection::advect_semi_lagrange_mac(&self.flags, &old_vel, &mut self.vel, 1, 1.0, 1, 2, 1, dt))?;
        conv(mantarust::advection::advect_semi_lagrange(&self.flags, &self.vel, &mut self.phi, 2, 1.0, 1, 2, 1, dt))?;
        mantarust::flip::get_curvature(&mut self.curv, &self.phi, 1.0);
        let mut opts = mantarust::pressure::PressureOpts::default();
        opts.surf_tens = 0.2;
        conv(mantarust::pressure::solve_pressure(&mut self.vel, &mut self.pressure, &self.flags, &opts, Some(&self.phi), None, None, None, Some(&self.curv), None, &mut self.mg))?;
        mantarust::flip::flip_velocity_update(&self.flags, &self.vel, &vel_old, &self.parts, &mut self.part_vel, 0.9, None, 0);
        for (p, pv) in self.parts.data.iter_mut().zip(self.part_vel.data.iter()) {
            let np = p.pos + *pv * dt;
            let (ii, jj, kk) = (np.x as i32, np.y as i32, np.z as i32);
            if ii >= 0 && jj >= 0 && kk >= 0 && ii < self.dims.x && jj < self.dims.y && kk < self.dims.z && !self.flags.is_obstacle(ii, jj, kk) {
                p.pos = np;
            }
        }
        let mut vel_old2 = vel_old;
        mantarust::flip::map_parts_to_mac(&self.flags, &mut self.vel, &mut vel_old2, &self.parts, &self.part_vel, None, None, 0);
        self.step_count += 1;
        if self.step_count % 4 == 0 {
            self.sync_flags();
            self.phi.reinit_marching(&self.flags, 4.0, None, false, true, TYPE_OBSTACLE);
        }
        Ok(())
    }

    fn phi(&self) -> RealGridPy {
        RealGridPy { inner: self.phi.clone() }
    }

    fn vel(&self) -> VecGridPy {
        VecGridPy { inner: self.vel.clone() }
    }

    fn fluid_cells(&self) -> usize {
        self.phi.data().iter().filter(|v| **v < 0.0).count()
    }

    fn particle_positions(&self) -> Vec<(f32, f32, f32)> {
        self.parts.data.iter().map(|p| (p.pos.x, p.pos.y, p.pos.z)).collect()
    }
}

fn sample_density(g: &RealGrid, x: f32, y: f32, z: f32) -> f32 {
    let (sx, sy, sz) = (g.get_size_x(), g.get_size_y(), g.get_size_z());
    let fx = (x - 0.5).clamp(0.0, (sx - 1) as f32);
    let fy = (y - 0.5).clamp(0.0, (sy - 1) as f32);
    let fz = (z - 0.5).clamp(0.0, (sz - 1) as f32);
    let i0 = fx.floor() as i32;
    let j0 = fy.floor() as i32;
    let k0 = fz.floor() as i32;
    let i1 = (i0 + 1).min(sx - 1);
    let j1 = (j0 + 1).min(sy - 1);
    let k1 = (k0 + 1).min(sz - 1);
    let tx = fx - i0 as f32;
    let ty = fy - j0 as f32;
    let tz = fz - k0 as f32;
    let c000 = *g.get(i0, j0, k0);
    let c100 = *g.get(i1, j0, k0);
    let c010 = *g.get(i0, j1, k0);
    let c110 = *g.get(i1, j1, k0);
    let c001 = *g.get(i0, j0, k1);
    let c101 = *g.get(i1, j0, k1);
    let c011 = *g.get(i0, j1, k1);
    let c111 = *g.get(i1, j1, k1);
    let x00 = c000 + (c100 - c000) * tx;
    let x10 = c010 + (c110 - c010) * tx;
    let x01 = c001 + (c101 - c001) * tx;
    let x11 = c011 + (c111 - c011) * tx;
    let y0 = x00 + (x10 - x00) * ty;
    let y1 = x01 + (x11 - x01) * ty;
    y0 + (y1 - y0) * tz
}

fn raymarch_density(grid: &RealGrid, dims: Vec3i, width: u32, height: u32) -> Vec<u8> {
    let steps = 40u32;
    let step_len = dims.z as f32 / steps as f32;
    let mut out: Vec<u8> = Vec::with_capacity(16 + (width * height * 3) as usize);
    out.extend_from_slice(format!("P6\n{} {}\n255\n", width, height).as_bytes());
    let bg = [26.0f32, 15.0f32, 13.0f32];
    for py in 0..height {
        for px in 0..width {
            let gu = (px as f32 + 0.5) / width as f32 * dims.x as f32;
            let gv = dims.y as f32 - (py as f32 + 0.5) / height as f32 * dims.y as f32;
            let mut trans = 1.0f32;
            let mut acc_rgb = [0.0f32; 3];
            for s in 0..steps {
                let gz = (s as f32 + 0.5) / steps as f32 * dims.z as f32;
                let d = sample_density(grid, gu, gv, gz).max(0.0);
                if d <= 0.001 {
                    continue;
                }
                let dl = sample_density(grid, gu + 0.9, gv + 2.4, gz + 0.6).max(0.0);
                let shade = 0.30 + 0.70 * (-dl * 1.1).exp();
                let a = 1.0 - (-d * step_len * 0.85).exp();
                let emit = [225.0 * shade, 208.0 * shade, 188.0 * shade];
                for c in 0..3 {
                    acc_rgb[c] += trans * a * emit[c];
                }
                trans *= 1.0 - a;
                if trans < 0.02 {
                    break;
                }
            }
            for c in 0..3 {
                let v = bg[c] * trans + acc_rgb[c];
                out.push(v.clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

#[pyfunction(name = "render_smoke_ppm")]
fn render_smoke(smoke: &SmokePy, width: u32, height: u32) -> Vec<u8> {
    raymarch_density(&smoke.density, smoke.dims, width, height)
}

#[pyfunction(name = "render_density_ppm")]
fn render_density(grid: &RealGridPy, width: u32, height: u32) -> Vec<u8> {
    raymarch_density(&grid.inner, grid.inner.get_size(), width, height)
}

#[pyfunction(name = "blend_density")]
fn blend_density(a: &RealGridPy, b: &RealGridPy, alpha: f32) -> RealGridPy {
    let mut out = RealGrid::new(a.inner.get_size(), a.inner.is_3d());
    let t = alpha.clamp(0.0, 1.0);
    for i in 0..a.inner.data().len() {
        out.data_mut()[i] = a.inner.data()[i] * (1.0 - t) + b.inner.data()[i] * t;
    }
    RealGridPy { inner: out }
}

#[pyfunction(name = "render_water_ppm")]
fn render_water(water: &WaterPy, width: u32, height: u32) -> Vec<u8> {
    let grid = &water.phi;
    let dims = water.dims;
    let mut out: Vec<u8> = Vec::with_capacity(16 + (width * height * 3) as usize);
    out.extend_from_slice(format!("P6\n{} {}\n255\n", width, height).as_bytes());
    let gz = dims.z as f32 * 0.5;
    for py in 0..height {
        for px in 0..width {
            let gu = (px as f32 + 0.5) / width as f32 * dims.x as f32;
            let gv = dims.y as f32 - (py as f32 + 0.5) / height as f32 * dims.y as f32;
            let v = sample_density(grid, gu, gv, gz);
            let rgb = if v >= 0.0 {
                [10.0f32, 13.0, 20.0]
            } else {
                let d = (-v / 7.0).clamp(0.0, 1.0);
                let mut c = [
                    110.0 + (8.0 - 110.0) * d,
                    200.0 + (52.0 - 200.0) * d,
                    255.0 + (110.0 - 255.0) * d,
                ];
                if v > -0.8 {
                    let f = (1.0 + v / 0.8) * 0.55;
                    for cc in c.iter_mut() {
                        *cc += (255.0 - *cc) * f;
                    }
                }
                c
            };
            for col in rgb {
                out.push(col.clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

fn rot_yaw_pitch(v: Vec3, yaw: f32, pitch: f32) -> Vec3 {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let x1 = v.x * cy + v.z * sy;
    let z1 = -v.x * sy + v.z * cy;
    let y2 = v.y * cp - z1 * sp;
    let z2 = v.y * sp + z1 * cp;
    Vec3::new(x1, y2, z2)
}

fn raymarch_cam<F: Fn(Vec3) -> f32>(dims: Vec3i, width: u32, height: u32, yaw: f32, pitch: f32, zoom: f32, pan_x: f32, pan_y: f32, bg: [f32; 3], tint: [f32; 3], sample: F) -> Vec<u8> {
    let center = Vec3::new(dims.x as f32 * 0.5, dims.y as f32 * 0.5, dims.z as f32 * 0.5);
    let maxdim = (dims.x.max(dims.y).max(dims.z)) as f32;
    let fwd = rot_yaw_pitch(Vec3::new(0.0, 0.0, 1.0), yaw, pitch);
    let dist = 1.7 * maxdim;
    let eye = center - fwd * dist;
    let focal = 1.15 / zoom.max(0.05);
    let aspect = width as f32 / height.max(1) as f32;
    let steps = 72u32;
    let t0 = (dist - 1.05 * maxdim).max(0.0);
    let t1 = dist + 1.05 * maxdim;
    let step_len = (t1 - t0) / steps as f32;
    let mut out: Vec<u8> = Vec::with_capacity(16 + (width * height * 3) as usize);
    out.extend_from_slice(format!("P6\n{} {}\n255\n", width, height).as_bytes());
    for py in 0..height {
        for px in 0..width {
            let u = ((px as f32 + 0.5) / width as f32 * 2.0 - 1.0 + pan_x) * aspect * focal;
            let v = (1.0 - (py as f32 + 0.5) / height as f32 * 2.0 + pan_y) * focal;
            let dir = rot_yaw_pitch(Vec3::new(u, v, 1.0), yaw, pitch);
            let dir = dir / dir_norm(dir);
            let mut trans = 1.0f32;
            let mut acc_rgb = [0.0f32; 3];
            for s in 0..steps {
                let p = eye + dir * (t0 + (s as f32 + 0.5) * step_len);
                let d = sample(p).max(0.0);
                if d <= 0.001 {
                    continue;
                }
                let dl = sample(p - fwd * 1.8).max(0.0);
                let shade = 0.32 + 0.68 * (-dl * 1.1).exp();
                let a = 1.0 - (-d * step_len * 0.85).exp();
                for c in 0..3 {
                    acc_rgb[c] += trans * a * tint[c] * shade;
                }
                trans *= 1.0 - a;
                if trans < 0.02 {
                    break;
                }
            }
            for c in 0..3 {
                let v = bg[c] * trans + acc_rgb[c];
                out.push(v.clamp(0.0, 255.0) as u8);
            }
        }
    }
    out
}

fn dir_norm(v: Vec3) -> f32 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
}

fn inside_dims(p: Vec3, dims: Vec3i) -> bool {
    p.x >= 0.0 && p.y >= 0.0 && p.z >= 0.0 && p.x <= dims.x as f32 && p.y <= dims.y as f32 && p.z <= dims.z as f32
}

#[pyfunction(name = "render_smoke_ppm_cam")]
fn render_smoke_cam(smoke: &SmokePy, width: u32, height: u32, yaw: f32, pitch: f32, zoom: f32, pan_x: f32, pan_y: f32) -> Vec<u8> {
    let dims = smoke.dims;
    let grid = &smoke.density;
    raymarch_cam(dims, width, height, yaw, pitch, zoom, pan_x, pan_y, [26.0, 15.0, 13.0], [225.0, 208.0, 188.0], |p| {
        if inside_dims(p, dims) { sample_density(grid, p.x, p.y, p.z).max(0.0) } else { 0.0 }
    })
}

#[pyfunction(name = "render_density_ppm_cam")]
fn render_density_cam(grid: &RealGridPy, width: u32, height: u32, yaw: f32, pitch: f32, zoom: f32, pan_x: f32, pan_y: f32) -> Vec<u8> {
    let dims = grid.inner.get_size();
    raymarch_cam(dims, width, height, yaw, pitch, zoom, pan_x, pan_y, [26.0, 15.0, 13.0], [225.0, 208.0, 188.0], |p| {
        if inside_dims(p, dims) { sample_density(&grid.inner, p.x, p.y, p.z).max(0.0) } else { 0.0 }
    })
}

#[pyfunction(name = "render_water_ppm_cam")]
fn render_water_cam(water: &WaterPy, width: u32, height: u32, yaw: f32, pitch: f32, zoom: f32, pan_x: f32, pan_y: f32) -> Vec<u8> {
    let dims = water.dims;
    let grid = &water.phi;
    raymarch_cam(dims, width, height, yaw, pitch, zoom, pan_x, pan_y, [10.0, 13.0, 20.0], [90.0, 170.0, 235.0], |p| {
        if inside_dims(p, dims) { (-sample_density(grid, p.x, p.y, p.z)).clamp(0.0, 1.0) * 1.4 } else { 0.0 }
    })
}

#[pyclass(unsendable, name = "Mesh")]
struct MeshPy {
    inner: Mesh,
}

#[pymethods]
impl MeshPy {
    #[new]
    fn new() -> Self {
        MeshPy { inner: Mesh::new() }
    }

    fn add_node(&mut self, pos: (f32, f32, f32)) {
        self.inner.add_node(Node::new(Vec3::new(pos.0, pos.1, pos.2)));
    }

    fn add_tri(&mut self, a: i32, b: i32, c: i32) {
        self.inner.add_tri(Triangle::new(a, b, c));
    }

    fn num_nodes(&self) -> i32 {
        self.inner.num_nodes()
    }

    fn num_tris(&self) -> i32 {
        self.inner.num_tris()
    }

    fn node_position(&self, i: usize) -> PyResult<(f32, f32, f32)> {
        self.inner
            .nodes
            .get(i)
            .map(|n| (n.pos.x, n.pos.y, n.pos.z))
            .ok_or_else(|| PyErr::new::<PyValueError, _>("node index out of bounds"))
    }

    fn tri_indices(&self, i: usize) -> PyResult<(i32, i32, i32)> {
        self.inner
            .tris
            .get(i)
            .map(|t| (t.c[0], t.c[1], t.c[2]))
            .ok_or_else(|| PyErr::new::<PyValueError, _>("triangle index out of bounds"))
    }

    fn smooth_mesh(&mut self, strength: f32, steps: i32, min_length: f32, dt: f32) {
        mantarust::meshplugins::smooth_mesh(&mut self.inner, strength, steps, min_length, dt);
    }

    fn subdivide_mesh(&mut self, min_angle: f32, min_length: f32, max_length: f32, cut_tubes: bool) {
        mantarust::meshplugins::subdivide_mesh(&mut self.inner, min_angle, min_length, max_length, cut_tubes);
    }

    fn kill_small_components(&mut self, elements: i32) {
        mantarust::meshplugins::kill_small_components(&mut self.inner, elements);
    }

    fn write_obj(&self, path: String, dx: f32, gs: (i32, i32, i32)) -> PyResult<()> {
        conv(mantarust::iomeshes::write_obj_file(&path, &self.inner, dx, to_vec3i(gs)))
    }

    fn write_bobj(&mut self, path: String, dx: f32, gs: (i32, i32, i32)) -> PyResult<()> {
        conv(mantarust::iomeshes::write_bobj_file(&path, &mut self.inner, dx, to_vec3i(gs)))
    }

    fn read_obj(&mut self, path: String, append: bool) -> PyResult<()> {
        conv(mantarust::iomeshes::read_obj_file(&path, &mut self.inner, append))
    }

    fn read_bobj(&mut self, path: String, append: bool, dx: f32, gs: (i32, i32, i32)) -> PyResult<()> {
        conv(mantarust::iomeshes::read_bobj_file(&path, &mut self.inner, append, dx, to_vec3i(gs)))
    }
}

#[pyclass(unsendable, name = "FluidSolver")]
struct FluidSolverPy {
    inner: FluidSolver,
}

#[pymethods]
impl FluidSolverPy {
    #[new]
    #[pyo3(signature = (dims, dim = 3, fourth_dim = -1))]
    fn new(dims: (i32, i32, i32), dim: i32, fourth_dim: i32) -> PyResult<Self> {
        FluidSolver::new(to_vec3i(dims), dim, fourth_dim)
            .map(|inner| FluidSolverPy { inner })
            .map_err(|e| PyErr::new::<PyRuntimeError, _>(e.to_string()))
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32) {
        let s = self.inner.get_grid_size();
        (s.x, s.y, s.z)
    }

    #[getter]
    fn dx(&self) -> f32 {
        self.inner.get_dx()
    }

    #[getter]
    fn time_total(&self) -> f32 {
        self.inner.get_time()
    }

    fn step(&mut self) {
        self.inner.step();
    }

    fn create_real_grid(&self) -> RealGridPy {
        RealGridPy { inner: RealGrid::new(self.inner.get_grid_size(), self.inner.is_3d()) }
    }

    fn create_int_grid(&self) -> IntGridPy {
        IntGridPy { inner: IntGrid::new(self.inner.get_grid_size(), self.inner.is_3d()) }
    }

    fn create_vec_grid(&self) -> VecGridPy {
        VecGridPy { inner: VecGrid::mac_new(self.inner.get_grid_size(), self.inner.is_3d()) }
    }

    fn create_flag_grid(&self) -> FlagGridPy {
        FlagGridPy { inner: FlagGrid::flag_new(self.inner.get_grid_size(), self.inner.is_3d()) }
    }

    fn create_phi_grid(&self) -> RealGridPy {
        RealGridPy { inner: mantarust::levelset::levelset_new(self.inner.get_grid_size(), self.inner.is_3d()) }
    }

    fn create_particles(&self) -> ParticleSystemPy {
        ParticleSystemPy { inner: ParticleSystem::<BasicParticleData>::basic_new() }
    }

    fn create_mesh(&self) -> MeshPy {
        MeshPy { inner: Mesh::new() }
    }
}

#[pyclass(name = "NoiseField")]
struct NoiseFieldPy {
    inner: WaveletNoiseField,
}

#[pymethods]
impl NoiseFieldPy {
    #[new]
    #[pyo3(signature = (dims, is_3d = true, seed = 42))]
    fn new(dims: (i32, i32, i32), is_3d: bool, seed: i32) -> Self {
        NoiseFieldPy { inner: WaveletNoiseField::new(to_vec3i(dims), is_3d, seed, false) }
    }

    fn evaluate_curl(&self, pos: (f32, f32, f32), time: f32, dx: f32) -> (f32, f32, f32) {
        let v = self.inner.evaluate_curl(Vec3::new(pos.0, pos.1, pos.2), time, dx);
        (v.x, v.y, v.z)
    }

    fn evaluate(&self, pos: (f32, f32, f32), band: usize, time: f32, dx: f32) -> f32 {
        self.inner.evaluate(Vec3::new(pos.0, pos.1, pos.2), band, time, dx)
    }
}

#[pyfunction(name = "add_gravity")]
fn add_gravity_fn(flags: &FlagGridPy, vel: &mut VecGridPy, gravity: (f32, f32, f32), dt: f32) {
    mantarust::extforces::add_gravity_no_scale(&flags.inner, &mut vel.inner, Vec3::new(gravity.0, gravity.1, gravity.2), None, dt);
}

#[pyfunction(name = "add_buoyancy")]
fn add_buoyancy_fn(flags: &FlagGridPy, density: &RealGridPy, vel: &mut VecGridPy, gravity: (f32, f32, f32), coefficient: f32, dt: f32) {
    mantarust::extforces::add_buoyancy(&flags.inner, &density.inner, &mut vel.inner, Vec3::new(gravity.0, gravity.1, gravity.2), coefficient, false, dt);
}

#[pyfunction(name = "solve_pressure")]
fn solve_pressure_fn(vel: &mut VecGridPy, pressure: &mut RealGridPy, flags: &FlagGridPy) -> PyResult<()> {
    let opts = mantarust::pressure::PressureOpts::default();
    let mut mg = None;
    conv(mantarust::pressure::solve_pressure(&mut vel.inner, &mut pressure.inner, &flags.inner, &opts, None, None, None, None, None, None, &mut mg))
}

fn in_bounds4(size: Vec4i, i: i32, j: i32, k: i32, t: i32) -> bool {
    i >= 0 && j >= 0 && k >= 0 && t >= 0 && i < size.x && j < size.y && k < size.z && t < size.t
}

#[pyclass(name = "Grid4Real")]
struct Grid4RealPy {
    inner: Grid4d<Real>,
}

#[pymethods]
impl Grid4RealPy {
    #[new]
    fn new(dims: (i32, i32, i32, i32)) -> Self {
        Grid4RealPy { inner: Grid4d::new(Vec4i::new(dims.0, dims.1, dims.2, dims.3)) }
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32, i32) {
        let s = self.inner.get_size();
        (s.x, s.y, s.z, s.t)
    }

    fn set_const(&mut self, v: f32) {
        self.inner.set_const(v);
    }

    fn get(&self, i: i32, j: i32, k: i32, t: i32) -> PyResult<f32> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        Ok(*self.inner.get(i, j, k, t))
    }

    fn set(&mut self, i: i32, j: i32, k: i32, t: i32, v: f32) -> PyResult<()> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, t, v);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.data().len()
    }

    fn write_uni(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_uni(&path, &self.inner))
    }

    fn write_raw(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_raw(&path, &self.inner))
    }

    fn read_uni(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_uni(&path, &mut self.inner))
    }

    fn read_raw(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_raw(&path, &mut self.inner))
    }
}

#[pyclass(name = "Grid4Int")]
struct Grid4IntPy {
    inner: Grid4d<i32>,
}

#[pymethods]
impl Grid4IntPy {
    #[new]
    fn new(dims: (i32, i32, i32, i32)) -> Self {
        Grid4IntPy { inner: Grid4d::new(Vec4i::new(dims.0, dims.1, dims.2, dims.3)) }
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32, i32) {
        let s = self.inner.get_size();
        (s.x, s.y, s.z, s.t)
    }

    fn set_const(&mut self, v: i32) {
        self.inner.set_const(v);
    }

    fn get(&self, i: i32, j: i32, k: i32, t: i32) -> PyResult<i32> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        Ok(*self.inner.get(i, j, k, t))
    }

    fn set(&mut self, i: i32, j: i32, k: i32, t: i32, v: i32) -> PyResult<()> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, t, v);
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.data().len()
    }

    fn write_uni(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_uni(&path, &self.inner))
    }

    fn write_raw(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_raw(&path, &self.inner))
    }

    fn read_uni(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_uni(&path, &mut self.inner))
    }

    fn read_raw(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_raw(&path, &mut self.inner))
    }
}

#[pyclass(name = "Grid4Vec3")]
struct Grid4Vec3Py {
    inner: Grid4d<Vec3>,
}

#[pymethods]
impl Grid4Vec3Py {
    #[new]
    fn new(dims: (i32, i32, i32, i32)) -> Self {
        Grid4Vec3Py { inner: Grid4d::new(Vec4i::new(dims.0, dims.1, dims.2, dims.3)) }
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32, i32) {
        let s = self.inner.get_size();
        (s.x, s.y, s.z, s.t)
    }

    fn set_const(&mut self, v: (f32, f32, f32)) {
        self.inner.set_const(Vec3::new(v.0, v.1, v.2));
    }

    fn get(&self, i: i32, j: i32, k: i32, t: i32) -> PyResult<(f32, f32, f32)> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        Ok({ let v = self.inner.get(i, j, k, t); (v.x, v.y, v.z) })
    }

    fn set(&mut self, i: i32, j: i32, k: i32, t: i32, v: (f32, f32, f32)) -> PyResult<()> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, t, Vec3::new(v.0, v.1, v.2));
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.data().len()
    }

    fn write_uni(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_uni(&path, &self.inner))
    }

    fn write_raw(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_raw(&path, &self.inner))
    }

    fn read_uni(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_uni(&path, &mut self.inner))
    }

    fn read_raw(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_raw(&path, &mut self.inner))
    }
}

#[pyclass(name = "Grid4Vec4")]
struct Grid4Vec4Py {
    inner: Grid4d<Vec4>,
}

#[pymethods]
impl Grid4Vec4Py {
    #[new]
    fn new(dims: (i32, i32, i32, i32)) -> Self {
        Grid4Vec4Py { inner: Grid4d::new(Vec4i::new(dims.0, dims.1, dims.2, dims.3)) }
    }

    #[getter]
    fn dims(&self) -> (i32, i32, i32, i32) {
        let s = self.inner.get_size();
        (s.x, s.y, s.z, s.t)
    }

    fn set_const(&mut self, v: (f32, f32, f32, f32)) {
        self.inner.set_const(Vec4::new(v.0, v.1, v.2, v.3));
    }

    fn get(&self, i: i32, j: i32, k: i32, t: i32) -> PyResult<(f32, f32, f32, f32)> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        Ok({ let v = self.inner.get(i, j, k, t); (v.x, v.y, v.z, v.t) })
    }

    fn set(&mut self, i: i32, j: i32, k: i32, t: i32, v: (f32, f32, f32, f32)) -> PyResult<()> {
        if !in_bounds4(self.inner.get_size(), i, j, k, t) {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, j, k, t, Vec4::new(v.0, v.1, v.2, v.3));
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.inner.data().len()
    }

    fn write_uni(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_uni(&path, &self.inner))
    }

    fn write_raw(&self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::write_grid4d_raw(&path, &self.inner))
    }

    fn read_uni(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_uni(&path, &mut self.inner))
    }

    fn read_raw(&mut self, path: String) -> PyResult<()> {
        conv(mantarust::iogrids::read_grid4d_raw(&path, &mut self.inner))
    }
}

#[pyfunction(name = "read_grid4d_slice")]
fn read_grid4d_slice(path: String, t: i32, slice: &mut RealGridPy) -> PyResult<()> {
    conv(mantarust::iogrids::read_grid4d_uni_slice(&path, t, &mut slice.inner))
}

#[pyclass(name = "PDataReal")]
struct PDataRealPy {
    inner: ParticleDataImpl<Real>,
}

#[pymethods]
impl PDataRealPy {
    #[new]
    fn new(n: usize) -> Self {
        PDataRealPy { inner: ParticleDataImpl::from_data(vec![0.0; n]) }
    }

    #[staticmethod]
    fn from_list(values: Vec<f32>) -> Self {
        PDataRealPy { inner: ParticleDataImpl::from_data(values) }
    }

    fn __len__(&self) -> usize {
        self.inner.data.len()
    }

    fn get(&self, i: usize) -> PyResult<f32> {
        self.inner.data.get(i).copied().ok_or_else(|| PyErr::new::<PyValueError, _>("index out of bounds"))
    }

    fn set(&mut self, i: usize, v: f32) -> PyResult<()> {
        if i >= self.inner.data.len() {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, v);
        Ok(())
    }

    fn to_list(&self) -> Vec<f32> {
        self.inner.data.clone()
    }
}

#[pyclass(name = "PDataInt")]
struct PDataIntPy {
    inner: ParticleDataImpl<i32>,
}

#[pymethods]
impl PDataIntPy {
    #[new]
    fn new(n: usize) -> Self {
        PDataIntPy { inner: ParticleDataImpl::from_data(vec![0; n]) }
    }

    #[staticmethod]
    fn from_list(values: Vec<i32>) -> Self {
        PDataIntPy { inner: ParticleDataImpl::from_data(values) }
    }

    fn __len__(&self) -> usize {
        self.inner.data.len()
    }

    fn get(&self, i: usize) -> PyResult<i32> {
        self.inner.data.get(i).copied().ok_or_else(|| PyErr::new::<PyValueError, _>("index out of bounds"))
    }

    fn set(&mut self, i: usize, v: i32) -> PyResult<()> {
        if i >= self.inner.data.len() {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, v);
        Ok(())
    }

    fn to_list(&self) -> Vec<i32> {
        self.inner.data.clone()
    }
}

#[pyclass(name = "PDataVec3")]
struct PDataVec3Py {
    inner: ParticleDataImpl<Vec3>,
}

#[pymethods]
impl PDataVec3Py {
    #[new]
    fn new(n: usize) -> Self {
        PDataVec3Py { inner: ParticleDataImpl::from_data(vec![Vec3::ZERO; n]) }
    }

    #[staticmethod]
    fn from_list(values: Vec<(f32, f32, f32)>) -> Self {
        PDataVec3Py { inner: ParticleDataImpl::from_data(values.into_iter().map(|v| Vec3::new(v.0, v.1, v.2)).collect()) }
    }

    fn __len__(&self) -> usize {
        self.inner.data.len()
    }

    fn get(&self, i: usize) -> PyResult<(f32, f32, f32)> {
        self.inner
            .data
            .get(i)
            .map(|v| (v.x, v.y, v.z))
            .ok_or_else(|| PyErr::new::<PyValueError, _>("index out of bounds"))
    }

    fn set(&mut self, i: usize, v: (f32, f32, f32)) -> PyResult<()> {
        if i >= self.inner.data.len() {
            return Err(PyErr::new::<PyValueError, _>("index out of bounds"));
        }
        self.inner.set(i, Vec3::new(v.0, v.1, v.2));
        Ok(())
    }

    fn to_list(&self) -> Vec<(f32, f32, f32)> {
        self.inner.data.iter().map(|v| (v.x, v.y, v.z)).collect()
    }
}

#[pyfunction(name = "map_mac_to_parts")]
fn map_mac_fn(flags: &FlagGridPy, vel: &VecGridPy, parts: &ParticleSystemPy, part_vel: &mut PDataVec3Py) {
    mantarust::flip::map_mac_to_parts(&flags.inner, &vel.inner, &parts.inner, &mut part_vel.inner, None, 0);
}

#[pyfunction(name = "flip_velocity_update")]
fn flip_update_fn(flags: &FlagGridPy, vel: &VecGridPy, vel_old: &VecGridPy, parts: &ParticleSystemPy, part_vel: &mut PDataVec3Py, flip_ratio: f32) {
    mantarust::flip::flip_velocity_update(&flags.inner, &vel.inner, &vel_old.inner, &parts.inner, &mut part_vel.inner, flip_ratio, None, 0);
}

#[pyfunction(name = "map_parts_to_mac")]
fn map_parts_fn(flags: &FlagGridPy, vel: &mut VecGridPy, vel_old: &mut VecGridPy, parts: &ParticleSystemPy, part_vel: &PDataVec3Py) {
    mantarust::flip::map_parts_to_mac(&flags.inner, &mut vel.inner, &mut vel_old.inner, &parts.inner, &part_vel.inner, None, None, 0);
}

#[pyfunction(name = "create_mesh_from_levelset")]
fn create_mesh_fn(phi: &RealGridPy, mesh: &mut MeshPy) -> PyResult<()> {
    conv(mantarust::levelset::create_mesh(&phi.inner, &mut mesh.inner))
}

#[pyfunction(name = "advect_semi_lagrange_mac")]
fn advect_mac_fn(flags: &FlagGridPy, vel: &VecGridPy, grid: &mut VecGridPy, dt: f32) -> PyResult<()> {
    conv(mantarust::advection::advect_semi_lagrange_mac(&flags.inner, &vel.inner, &mut grid.inner, 1, 1.0, 1, 2, 1, dt))
}

#[pyfunction(name = "vorticity_confinement")]
fn confinement_fn(flags: &FlagGridPy, vel: &mut VecGridPy, strength: f32, weight: Option<&RealGridPy>) {
    mantarust::extforces::vorticity_confinement(&mut vel.inner, &flags.inner, strength, weight.map(|w| &w.inner));
}

#[pyfunction(name = "correct_velocity")]
fn correct_velocity_fn(vel: &mut VecGridPy, pressure: &RealGridPy, flags: &FlagGridPy) {
    let opts = mantarust::pressure::PressureOpts::default();
    mantarust::pressure::correct_velocity(&mut vel.inner, &pressure.inner, &flags.inner, None, opts.gf_clamp, None, opts.surf_tens);
}

#[pyfunction(name = "apply_noise_vec3")]
fn apply_noise_fn(flags: &FlagGridPy, vel: &mut VecGridPy, noise: &NoiseFieldPy, scale: f32, scale_spatial: f32, weight: Option<&RealGridPy>, time: f32, dx: f32) {
    mantarust::waveletturbulence::apply_noise_vec3(&flags.inner, &mut vel.inner, &noise.inner, scale, scale_spatial, weight.map(|w| &w.inner), None, time, dx);
}

#[pyfunction(name = "extrapolate_vel_convective_bc")]
fn extrapolate_fn(flags: &FlagGridPy, vel: &VecGridPy, vel_dst: &mut VecGridPy, vel_prev: &VecGridPy, dt: f32) {
    mantarust::advection::extrapolate_vel_convective_bc(&flags.inner, &vel.inner, &mut vel_dst.inner, &vel_prev.inner, dt);
}

#[pyfunction(name = "set_wall_bcs")]
fn set_wall_fn(flags: &FlagGridPy, vel: &mut VecGridPy, boundary_width: i32) {
    mantarust::extforces::set_wall_bcs(&flags.inner, &mut vel.inner, None, None, None, boundary_width);
}

#[pyfunction(name = "set_open_bound")]
fn set_open_fn(flags: &mut FlagGridPy, b_width: i32, open_bound: String, ty: i32) -> PyResult<()> {
    conv(mantarust::extforces::set_open_bound(&mut flags.inner, b_width, &open_bound, ty))
}

#[pyfunction(name = "set_inflow_bcs")]
fn set_inflow_fn(vel: &mut VecGridPy, dir: String, value: (f32, f32, f32)) -> PyResult<()> {
    conv(mantarust::extforces::set_inflow_bcs(&mut vel.inner, &dir, Vec3::new(value.0, value.1, value.2)))
}

#[pyfunction(name = "add_force_field")]
fn add_force_fn(flags: &FlagGridPy, vel: &mut VecGridPy, force: &VecGridPy, is_mac: bool) {
    mantarust::extforces::add_force_field(&flags.inner, &mut vel.inner, &force.inner, None, is_mac);
}

#[pyfunction(name = "dissolve_smoke")]
fn dissolve_fn(flags: &FlagGridPy, density: &mut RealGridPy, speed: i32, log_falloff: bool) {
    mantarust::extforces::dissolve_smoke(&flags.inner, &mut density.inner, None, None, None, None, speed, log_falloff);
}

#[pyfunction(name = "process_burn")]
fn process_burn_fn(fuel: &mut RealGridPy, density: &mut RealGridPy, react: &mut RealGridPy, burning_rate: f32, flame_smoke: f32, ignition_temp: f32, max_temp: f32, dt: f32) {
    mantarust::fire::process_burn(&mut fuel.inner, &mut density.inner, &mut react.inner, None, None, None, None, burning_rate, flame_smoke, ignition_temp, max_temp, dt, Vec3::splat(1.0));
}

#[pyfunction(name = "update_flame")]
fn update_flame_fn(react: &RealGridPy, flame: &mut RealGridPy) {
    mantarust::fire::update_flame(&react.inner, &mut flame.inner);
}

#[pyfunction(name = "apply_outflow_bc")]
fn outflow_fn(flags: &FlagGridPy, vel: &mut VecGridPy, vel_prev: &VecGridPy, dt: f32) {
    mantarust::advection::apply_outflow_bc(&flags.inner, &mut vel.inner, &vel_prev.inner, dt);
}

#[pyfunction(name = "write_density_vdb")]
fn write_vdb_fn(path: String, grid: &RealGridPy, name: String, voxel_size: f32) -> PyResult<()> {
    conv(mantarust::fileio_vdb::write_density_vdb(&path, &grid.inner, &name, voxel_size))
}

#[pyfunction(name = "read_density_vdb")]
fn read_vdb_fn(path: String, dims: (i32, i32, i32)) -> PyResult<RealGridPy> {
    let mut out = RealGridPy { inner: RealGrid::new(to_vec3i(dims), true) };
    conv(mantarust::fileio_vdb::read_density_vdb(&path, &mut out.inner))?;
    Ok(out)
}

#[pyfunction(name = "sphere_levelset")]
fn sphere_ls_fn(dims: (i32, i32, i32), center: (f32, f32, f32), radius: f32) -> RealGridPy {
    let shape = mantarust::shapes::SphereShape::new_unit(Vec3::new(center.0, center.1, center.2), radius);
    RealGridPy { inner: mantarust::shapes::compute_levelset(&shape, to_vec3i(dims), true) }
}

#[pyfunction(name = "box_levelset")]
fn box_ls_fn(dims: (i32, i32, i32), p0: (f32, f32, f32), p1: (f32, f32, f32)) -> RealGridPy {
    let shape = mantarust::shapes::BoxShape::from_p0_p1(Vec3::new(p0.0, p0.1, p0.2), Vec3::new(p1.0, p1.1, p1.2));
    RealGridPy { inner: mantarust::shapes::compute_levelset(&shape, to_vec3i(dims), true) }
}

#[pyfunction(name = "apic_map_mac_to_parts")]
fn apic_mac_fn(flags: &FlagGridPy, vel: &VecGridPy, parts: &ParticleSystemPy, part_vel: &mut PDataVec3Py) -> (PDataVec3Py, PDataVec3Py, PDataVec3Py) {
    let n = parts.inner.data.len();
    let mut cpx = PDataVec3Py { inner: ParticleDataImpl::from_data(vec![Vec3::ZERO; n]) };
    let mut cpy = PDataVec3Py { inner: ParticleDataImpl::from_data(vec![Vec3::ZERO; n]) };
    let mut cpz = PDataVec3Py { inner: ParticleDataImpl::from_data(vec![Vec3::ZERO; n]) };
    mantarust::apic::apic_map_mac_grid_to_parts(&mut part_vel.inner, &mut cpx.inner, &mut cpy.inner, &mut cpz.inner, &parts.inner, &vel.inner, &flags.inner, None, 0);
    (cpx, cpy, cpz)
}

#[pyfunction(name = "apic_map_parts_to_mac")]
fn apic_parts_fn(flags: &FlagGridPy, vel: &mut VecGridPy, parts: &ParticleSystemPy, part_vel: &PDataVec3Py, cpx: &PDataVec3Py, cpy: &PDataVec3Py, cpz: &PDataVec3Py) {
    mantarust::apic::apic_map_parts_to_mac(&flags.inner, &mut vel.inner, &parts.inner, &part_vel.inner, &cpx.inner, &cpy.inner, &cpz.inner, None, None, 0);
}

#[pyfunction(name = "euler_step_particles")]
fn euler_fn(parts: &mut ParticleSystemPy, vel: &PDataVec3Py, dt: f32) {
    mantarust::ptsplugins::euler_step(&mut parts.inner, &vel.inner, dt, None, 0);
}

#[pyfunction(name = "add_force_pvel")]
fn force_pvel_fn(pvel: &mut PDataVec3Py, accel: (f32, f32, f32), dt: f32) {
    mantarust::ptsplugins::add_force_pvel(&mut pvel.inner, Vec3::new(accel.0, accel.1, accel.2), dt, None, 0);
}

#[pyfunction(name = "kepsilon_update")]
fn kepsilon_fn(flags: &FlagGridPy, vel: &VecGridPy, k: &mut RealGridPy, eps: &mut RealGridPy, dt: f32, nu: f32, intensity: f32, fill_area: bool) {
    let size = k.inner.get_size();
    let is3 = k.inner.is_3d();
    let mut prod = RealGrid::new(size, is3);
    let mut nu_t = RealGrid::new(size, is3);
    let mut strain = RealGrid::new(size, is3);
    mantarust::kepsilon::kepsilon_compute_production(&vel.inner, &mut k.inner, &mut eps.inner, &mut prod, &mut nu_t, Some(&mut strain), 1.0);
    mantarust::kepsilon::kepsilon_sources(&mut k.inner, &mut eps.inner, &prod, dt);
    mantarust::kepsilon::kepsilon_bcs(&flags.inner, &mut k.inner, &mut eps.inner, intensity, nu, fill_area);
}

#[pyfunction(name = "map_particle_mass")]
fn map_mass_fn(flags: &mut FlagGridPy, density: &mut RealGridPy, parts: &ParticleSystemPy, source: &PDataRealPy, dt: f32, particle_mass: f32) {
    let size = density.inner.get_size();
    let is3 = density.inner.is_3d();
    let mut delta_x = VecGrid::new(size, is3);
    let phi_obs = RealGrid::new(size, is3);
    mantarust::implicitdensityprojection::map_mass_to_grid(&mut flags.inner, &mut density.inner, &parts.inner, &source.inner, &mut delta_x, &phi_obs, dt, particle_mass, false);
}

#[pyclass(name = "RandomStream")]
struct RandomStreamPy {
    inner: mantarust::randomstream::MtRand,
}

#[pymethods]
impl RandomStreamPy {
    #[new]
    fn new(seed: u32) -> Self {
        RandomStreamPy { inner: mantarust::randomstream::MtRand::new_seeded(seed) }
    }

    fn seed(&mut self, s: u32) {
        self.inner.seed(s);
    }

    fn rand(&mut self) -> f64 {
        self.inner.rand()
    }

    fn rand_int(&mut self) -> u32 {
        self.inner.rand_int()
    }

    fn rand_n(&mut self, n: f64) -> f64 {
        self.inner.rand_n(n)
    }

    fn rand_exc(&mut self) -> f64 {
        self.inner.rand_exc()
    }
}

#[pyfunction(name = "fluid_guiding_precompute")]
fn guiding_pre_fn(blur_radius: i32) {
    mantarust::fluidguiding::admm_precompute_separable(blur_radius);
}

#[pyfunction(name = "fluid_guiding_release")]
fn guiding_rel_fn() {
    mantarust::fluidguiding::release_blur_precomp();
}

#[pyfunction(name = "gaussian_blur3d")]
fn gaussian_blur_fn(grid: &mut VecGridPy, flags: &FlagGridPy, blur_radius: i32) {
    mantarust::fluidguiding::admm_precompute_separable(blur_radius);
    let kernel_size = 2 * blur_radius + 1;
    let kernel = mantarust::fluidguiding::get_1d_gaussian_blur_kernel(kernel_size as i64, kernel_size);
    mantarust::fluidguiding::apply_separable_gaussian_blur(&mut grid.inner, &flags.inner, &kernel);
}

#[pyfunction(name = "get_spiral_velocity")]
fn spiral_fn(flags: &FlagGridPy, vel: &mut VecGridPy, strength: f32, with_3d: bool) {
    mantarust::fluidguiding::get_spiral_velocity(&flags.inner, &mut vel.inner, strength, with_3d);
}

#[pyfunction(name = "fluid_guiding")]
fn fluid_guiding_fn(vel: &mut VecGridPy, vel_t: &VecGridPy, pressure: &mut RealGridPy, flags: &FlagGridPy, weight: &RealGridPy, blur_radius: i32, theta: f32, tau: f32, sigma: f32, eps_rel: f32, eps_abs: f32, max_iters: i32) -> PyResult<()> {
    mantarust::fluidguiding::admm_precompute_separable(blur_radius);
    let opts = mantarust::pressure::PressureOpts::default();
    conv(mantarust::fluidguiding::pd_fluid_guiding(&mut vel.inner, &vel_t.inner, &mut pressure.inner, &flags.inner, &weight.inner, blur_radius, theta, tau, sigma, eps_rel, eps_abs, max_iters, None, None, None, None, opts.gf_clamp, opts.cg_max_iter_fac, opts.cg_accuracy, opts.preconditioner, false, None, 0.0))
}

#[pyclass(unsendable, name = "SurfaceTurbulence")]
struct SurfTurbPy {
    state: mantarust::surfaceturbulence::SurfaceTurbulenceState,
    normals: ParticleDataImpl<Vec3>,
    wave_h: ParticleDataImpl<Real>,
    wave_dt_h: ParticleDataImpl<Real>,
    wave_source: ParticleDataImpl<Real>,
    wave_seed: ParticleDataImpl<Real>,
    wave_seed_amp: ParticleDataImpl<Real>,
}

fn ensure_len_real(p: &mut ParticleDataImpl<Real>, n: usize) {
    if p.data.len() < n {
        p.data.resize(n, 0.0);
    }
}

fn ensure_len_vec3(p: &mut ParticleDataImpl<Vec3>, n: usize) {
    if p.data.len() < n {
        p.data.resize(n, Vec3::ZERO);
    }
}

#[pymethods]
impl SurfTurbPy {
    #[new]
    #[pyo3(signature = (res = 64))]
    fn new(res: i32) -> Self {
        let mut state = mantarust::surfaceturbulence::SurfaceTurbulenceState::new();
        mantarust::surfaceturbulence::set_params(&mut state, res, 1.0, 20, 4, 0.005, 16.0, 0.0, 4.0, 0.25, 800.0, 0.5, 0.025, 0.01, 0.05);
        state.accel_coarse.init(2 * res);
        state.accel_surface.init(2 * res + 1);
        SurfTurbPy {
            state,
            normals: ParticleDataImpl::from_data(Vec::new()),
            wave_h: ParticleDataImpl::from_data(Vec::new()),
            wave_dt_h: ParticleDataImpl::from_data(Vec::new()),
            wave_source: ParticleDataImpl::from_data(Vec::new()),
            wave_seed: ParticleDataImpl::from_data(Vec::new()),
            wave_seed_amp: ParticleDataImpl::from_data(Vec::new()),
        }
    }

    #[pyo3(signature = (res, outer_radius, surface_density, nb_iterations, dt, wave_speed, wave_damping, wave_seed_frequency, wave_max_amplitude, wave_max_frequency, wave_max_seeding_amplitude, thresh_center, thresh_radius, step_ratio))]
    fn set_params(&mut self, res: i32, outer_radius: f32, surface_density: i32, nb_iterations: i32, dt: f32, wave_speed: f32, wave_damping: f32, wave_seed_frequency: f32, wave_max_amplitude: f32, wave_max_frequency: f32, wave_max_seeding_amplitude: f32, thresh_center: f32, thresh_radius: f32, step_ratio: f32) {
        mantarust::surfaceturbulence::set_params(&mut self.state, res, outer_radius, surface_density, nb_iterations, dt, wave_speed, wave_damping, wave_seed_frequency, wave_max_amplitude, wave_max_frequency, wave_max_seeding_amplitude, thresh_center, thresh_radius, step_ratio);
    }

    fn set_dt(&mut self, dt: f32) {
        self.state.params.dt = dt;
    }

    fn step(&mut self, surf: &ParticleSystemPy, coarse: &ParticleSystemPy) {
        self.state.update_accel_coarse(&coarse.inner);
        self.state.update_accel_surface(&surf.inner);
        let n = surf.inner.data.len();
        ensure_len_vec3(&mut self.normals, n);
        ensure_len_real(&mut self.wave_h, n);
        ensure_len_real(&mut self.wave_dt_h, n);
        ensure_len_real(&mut self.wave_source, n);
        ensure_len_real(&mut self.wave_seed, n);
        ensure_len_real(&mut self.wave_seed_amp, n);
        mantarust::surfaceturbulence::compute_surface_normals(&self.state, &surf.inner, &coarse.inner, &mut self.normals);
        self.state.frame_count += 1;
        mantarust::surfaceturbulence::surface_waves(&mut self.state, &surf.inner, &self.normals, &mut self.wave_h, &mut self.wave_dt_h, &mut self.wave_source, &mut self.wave_seed, &mut self.wave_seed_amp);
    }

    fn wave_heights(&self) -> Vec<f32> {
        self.wave_h.data.iter().map(|v| *v as f32).collect()
    }

    fn init_fines(&mut self, coarse: &ParticleSystemPy, surf: &mut ParticleSystemPy, flags: &FlagGridPy) {
        mantarust::surfaceturbulence::init_fines(&self.state, &coarse.inner, &mut surf.inner, &flags.inner);
    }

    fn advect_points(&mut self, surf: &mut ParticleSystemPy, coarse: &ParticleSystemPy, prev: &PDataVec3Py) {
        mantarust::surfaceturbulence::advect_surface_points(&self.state, &mut surf.inner, &coarse.inner, &prev.inner);
    }
}

#[pyclass(unsendable, name = "VortexParticles")]
struct VortexPy {
    inner: mantarust::vortexpart::VortexParticleSystem,
}

#[pymethods]
impl VortexPy {
    #[new]
    fn new() -> Self {
        VortexPy { inner: mantarust::vortexpart::VortexParticleSystem::new() }
    }

    fn add_particle(&mut self, pos: (f32, f32, f32), vorticity: (f32, f32, f32), sigma: f32) {
        self.inner.base.add(mantarust::vortexpart::VortexParticleData::new(Vec3::new(pos.0, pos.1, pos.2), Vec3::new(vorticity.0, vorticity.1, vorticity.2), sigma));
    }

    fn count(&self) -> usize {
        self.inner.base.data.len()
    }

    fn positions(&self) -> Vec<(f32, f32, f32)> {
        self.inner.base.data.iter().map(|p| (p.pos.x, p.pos.y, p.pos.z)).collect()
    }

    fn velocity_at(&self, pos: (f32, f32, f32), scale: f32) -> (f32, f32, f32) {
        let v = mantarust::vortexpart::vortex_kernel(Vec3::new(pos.0, pos.1, pos.2), &self.inner.base.data, scale);
        (v.x, v.y, v.z)
    }

    fn advect_self(&mut self, scale: f32, mode: i32, dt: f32) -> PyResult<()> {
        conv(self.inner.advect_self(scale, mode, dt))
    }

    fn apply_to_mesh(&mut self, mesh: &mut MeshPy, scale: f32, mode: i32, dt: f32) -> PyResult<()> {
        conv(self.inner.apply_to_mesh(&mut mesh.inner, scale, mode, dt))
    }
}

#[pymodule]
fn mantarust_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RealGridPy>()?;
    m.add_class::<IntGridPy>()?;
    m.add_class::<FlagGridPy>()?;
    m.add_class::<VecGridPy>()?;
    m.add_class::<ParticleSystemPy>()?;
    m.add_class::<PDataRealPy>()?;
    m.add_class::<PDataIntPy>()?;
    m.add_class::<PDataVec3Py>()?;
    m.add_function(wrap_pyfunction!(map_mac_fn, m)?)?;
    m.add_function(wrap_pyfunction!(flip_update_fn, m)?)?;
    m.add_function(wrap_pyfunction!(map_parts_fn, m)?)?;
    m.add_class::<SmokePy>()?;
    m.add_class::<WaterPy>()?;
    m.add_class::<Grid4RealPy>()?;
    m.add_class::<Grid4IntPy>()?;
    m.add_class::<Grid4Vec3Py>()?;
    m.add_class::<Grid4Vec4Py>()?;
    m.add_function(wrap_pyfunction!(read_grid4d_slice, m)?)?;
    m.add_class::<MeshPy>()?;
    m.add_class::<FluidSolverPy>()?;
    m.add_class::<NoiseFieldPy>()?;
    m.add_function(wrap_pyfunction!(add_gravity_fn, m)?)?;
    m.add_function(wrap_pyfunction!(add_buoyancy_fn, m)?)?;
    m.add_function(wrap_pyfunction!(solve_pressure_fn, m)?)?;
    m.add_function(wrap_pyfunction!(advect_mac_fn, m)?)?;
    m.add_function(wrap_pyfunction!(confinement_fn, m)?)?;
    m.add_function(wrap_pyfunction!(correct_velocity_fn, m)?)?;
    m.add_function(wrap_pyfunction!(apply_noise_fn, m)?)?;
    m.add_function(wrap_pyfunction!(extrapolate_fn, m)?)?;
    m.add_function(wrap_pyfunction!(set_wall_fn, m)?)?;
    m.add_function(wrap_pyfunction!(set_open_fn, m)?)?;
    m.add_function(wrap_pyfunction!(set_inflow_fn, m)?)?;
    m.add_function(wrap_pyfunction!(add_force_fn, m)?)?;
    m.add_function(wrap_pyfunction!(dissolve_fn, m)?)?;
    m.add_function(wrap_pyfunction!(process_burn_fn, m)?)?;
    m.add_function(wrap_pyfunction!(update_flame_fn, m)?)?;
    m.add_function(wrap_pyfunction!(outflow_fn, m)?)?;
    m.add_function(wrap_pyfunction!(write_vdb_fn, m)?)?;
    m.add_function(wrap_pyfunction!(read_vdb_fn, m)?)?;
    m.add_function(wrap_pyfunction!(sphere_ls_fn, m)?)?;
    m.add_function(wrap_pyfunction!(box_ls_fn, m)?)?;
    m.add_function(wrap_pyfunction!(apic_mac_fn, m)?)?;
    m.add_function(wrap_pyfunction!(apic_parts_fn, m)?)?;
    m.add_function(wrap_pyfunction!(euler_fn, m)?)?;
    m.add_function(wrap_pyfunction!(force_pvel_fn, m)?)?;
    m.add_function(wrap_pyfunction!(kepsilon_fn, m)?)?;
    m.add_function(wrap_pyfunction!(map_mass_fn, m)?)?;
    m.add_class::<RandomStreamPy>()?;
    m.add_class::<SurfTurbPy>()?;
    m.add_class::<VortexPy>()?;
    m.add_function(wrap_pyfunction!(guiding_pre_fn, m)?)?;
    m.add_function(wrap_pyfunction!(guiding_rel_fn, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_blur_fn, m)?)?;
    m.add_function(wrap_pyfunction!(spiral_fn, m)?)?;
    m.add_function(wrap_pyfunction!(fluid_guiding_fn, m)?)?;
    m.add("TypeFluid", 1)?;
    m.add("TypeObstacle", 2)?;
    m.add("TypeEmpty", 4)?;
    m.add("TypeInflow", 8)?;
    m.add("TypeOutflow", 16)?;
    m.add("TypeStick", 64)?;
    m.add("TypeReserved", 256)?;
    m.add("FlagFluid", 1)?;
    m.add("FlagObstacle", 2)?;
    m.add("FlagEmpty", 4)?;
    m.add("FlagInflow", 8)?;
    m.add("FlagOutflow", 16)?;
    m.add("FlagStick", 64)?;
    m.add("FlagReserved", 256)?;
    m.add("IntEuler", 0)?;
    m.add("IntRK2", 1)?;
    m.add("IntRK4", 2)?;
    m.add("PcNone", 0)?;
    m.add("PcMIC", 1)?;
    m.add("PcMGDynamic", 2)?;
    m.add("PcMGStatic", 3)?;
    m.add("PtypeSpray", 2)?;
    m.add("PtypeBubble", 4)?;
    m.add("PtypeFoam", 8)?;
    m.add("PtypeTracer", 16)?;
    m.add_function(wrap_pyfunction!(create_mesh_fn, m)?)?;
    m.add_function(wrap_pyfunction!(render_water, m)?)?;
    m.add_function(wrap_pyfunction!(render_smoke_cam, m)?)?;
    m.add_function(wrap_pyfunction!(render_density_cam, m)?)?;
    m.add_function(wrap_pyfunction!(render_water_cam, m)?)?;
    m.add_function(wrap_pyfunction!(advect_density, m)?)?;
    m.add_function(wrap_pyfunction!(write_uni, m)?)?;
    m.add_function(wrap_pyfunction!(write_numpy, m)?)?;
    m.add_function(wrap_pyfunction!(write_parts, m)?)?;
    m.add_function(wrap_pyfunction!(uni_file_size, m)?)?;
    m.add_function(wrap_pyfunction!(centroid, m)?)?;
    m.add_function(wrap_pyfunction!(render_smoke, m)?)?;
    m.add_function(wrap_pyfunction!(render_density, m)?)?;
    m.add_function(wrap_pyfunction!(blend_density, m)?)?;
    Ok(())
}
