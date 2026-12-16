use mantarust::advection::{advect_semi_lagrange, advect_semi_lagrange_mac};
use mantarust::conjugategrad::MgPrecondition;
use mantarust::extforces::{add_buoyancy, add_force_field};
use mantarust::fileio::get_uni_file_size;
use mantarust::grid::cell_type::{TYPE_FLUID, TYPE_OBSTACLE};
use mantarust::grid::{FlagGrid, RealGrid, VecGrid};
use mantarust::iogrids::{write_grid_numpy, write_grid_uni};
use mantarust::ioparticles::write_particles_uni;
use mantarust::noisefield::WaveletNoiseField;
use mantarust::particle::{BasicParticleData, ParticleSystem};
use mantarust::pressure::{solve_pressure, PressureOpts};
use mantarust::vectorbase::{Real, Vec3, Vec3i};
use mantarust::waveletturbulence::apply_simple_noise_vec3;

fn centroid(grid: &RealGrid) -> (f64, f64, f64, f64) {
    let size = grid.get_size();
    let mut mass = 0.0f64;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut cz = 0.0f64;
    for k in 0..size.z {
        for j in 0..size.y {
            for i in 0..size.x {
                let v = *grid.get(i, j, k) as f64;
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

fn emit(density: &mut RealGrid, temp: &mut RealGrid, center: Vec3, radius: Real, amount_density: Real, amount_temp: Real) {
    let size = density.get_size();
    let i0 = ((center.x - radius).floor() as i32).max(0);
    let j0 = ((center.y - radius).floor() as i32).max(0);
    let k0 = ((center.z - radius).floor() as i32).max(0);
    let i1 = ((center.x + radius).ceil() as i32).min(size.x - 1);
    let j1 = ((center.y + radius).ceil() as i32).min(size.y - 1);
    let k1 = ((center.z + radius).ceil() as i32).min(size.z - 1);
    for k in k0..=k1 {
        for j in j0..=j1 {
            for i in i0..=i1 {
                let p = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
                let d = mantarust::vectorbase::norm(p - center);
                let fall = (1.0 - (d / radius) * (d / radius)).max(0.0);
                if fall <= 0.0 {
                    continue;
                }
                let h = (i as u32).wrapping_mul(73856093) ^ (j as u32).wrapping_mul(19349663) ^ (k as u32).wrapping_mul(83492791);
                let clump = 0.45 + 0.55 * (((h >> 8) & 0xff) as Real / 255.0);
                let amt = fall * clump;
                let dc = density.get_mut(i, j, k);
                *dc = (*dc + amount_density * amt).min(1.0);
                let tc = temp.get_mut(i, j, k);
                *tc = (*tc + amount_temp * amt).min(1.5);
            }
        }
    }
}

fn main() {
    let size = Vec3i::new(32, 44, 22);
    let dt = 0.2;
    let frames = 36;
    let dx = 1.0 / size.max() as Real;
    let emitter = Vec3::new(16.0, 5.0, 11.0);

    let mut flags = FlagGrid::flag_new(size, true);
    flags.set_const(TYPE_FLUID);
    for k in 0..size.z {
        for j in 0..size.y {
            for i in 0..size.x {
                if i == 0 || j == 0 || k == 0 || i == size.x - 1 || j == size.y - 1 || k == size.z - 1 {
                    flags.set(i, j, k, TYPE_OBSTACLE);
                }
            }
        }
    }
    let mut vel = VecGrid::mac_new(size, true);
    let mut density = RealGrid::new(size, true);
    let mut temp = RealGrid::new(size, true);
    let mut pressure = RealGrid::new(size, true);
    let noise = WaveletNoiseField::new(size, true, 42, false);
    apply_simple_noise_vec3(&flags, &mut vel, &noise, 0.4, None, 0.0, dx);
    let opts = PressureOpts::default();
    let mut mg: Option<Box<dyn MgPrecondition>> = None;

    let mut parts = ParticleSystem::<BasicParticleData>::basic_new();
    for ox in [-2.0, 0.0, 2.0] {
        for oy in [-1.0, 1.0] {
            for oz in [-2.0, 0.0, 2.0] {
                if ox * ox + oy * oy + oz * oz <= 6.0 {
let h = ((ox * 4.0) as i32 as u32).wrapping_mul(73856093) ^ ((oy * 4.0) as i32 as u32).wrapping_mul(19349663) ^ ((oz * 4.0) as i32 as u32).wrapping_mul(83492791);
                    let jx = (((h >> 8) & 0xff) as Real / 255.0 - 0.5) * 1.4;
                    let jy = (((h >> 16) & 0xff) as Real / 255.0 - 0.5) * 1.0;
                    let jz = (((h >> 24) & 0xff) as Real / 255.0 - 0.5) * 1.4;
                    parts.add_particle(emitter + Vec3::new(ox + jx, oy + jy, oz + jz));
                }
            }
        }
    }

    let mut time: Real = 0.0;
    for frame in 0..frames {
        time += dt;
        let pulse = 0.55 + 0.45 * (time * 1.9).sin();
        emit(&mut density, &mut temp, emitter + Vec3::new(1.8 * (time * 0.5).sin(), 0.0, 1.8 * (time * 0.4).cos()), 2.8 * (0.85 + 0.3 * pulse), 0.025 + 0.14 * pulse, 0.12 + 0.38 * pulse);
        add_buoyancy(&flags, &temp, &mut vel, Vec3::new(0.0, -1.0, 0.0), 1.2, false, dt);
        apply_simple_noise_vec3(&flags, &mut vel, &noise, 5.0 * dt, Some(&temp), time, dx);
        let mut wind = VecGrid::mac_new(size, true);
        for k in 0..size.z {
            for j in 0..size.y {
                for i in 0..size.x {
                    let fx = dt * (1.6 * (0.6 * time + j as Real * 0.16).sin() + 0.8 * (1.7 * time + k as Real * 0.21).sin());
                    let fz = dt * 1.2 * (0.5 * time + j as Real * 0.13 + 1.7).cos();
                    wind.set(i, j, k, Vec3::new(fx, 0.0, fz));
                }
            }
        }
        add_force_field(&flags, &mut vel, &wind, None, true);
        let old_vel = vel.clone();
        advect_semi_lagrange_mac(&flags, &old_vel, &mut vel, 1, 1.0, 1, 2, 1, dt).unwrap();
        for v in vel.data_mut().iter_mut() {
            v.x = v.x.clamp(-8.0, 8.0);
            v.y = v.y.clamp(-8.0, 8.0);
            v.z = v.z.clamp(-8.0, 8.0);
        }
        if (frame + 1) % 16 == 0 {
            mg = None;
        }
        solve_pressure(&mut vel, &mut pressure, &flags, &opts, None, None, None, None, None, None, &mut mg).unwrap();
        for v in vel.data_mut().iter_mut() {
            v.x = v.x.clamp(-8.0, 8.0);
            v.y = v.y.clamp(-8.0, 8.0);
            v.z = v.z.clamp(-8.0, 8.0);
        }
        advect_semi_lagrange(&flags, &vel, &mut density, 1, 1.0, 1, 2, 1, dt).unwrap();
        advect_semi_lagrange(&flags, &vel, &mut temp, 1, 1.0, 1, 2, 1, dt).unwrap();
        parts.advect_in_grid(&flags, &vel, 0, false, true, false, None, 0, dt).unwrap();
        let hh = (frame as u32 + 1).wrapping_mul(2654435761);
        let jx = (((hh >> 8) & 0xff) as Real / 255.0 - 0.5) * 3.0;
        let jy = (((hh >> 16) & 0xff) as Real / 255.0 - 0.5) * 1.0;
        let jz = (((hh >> 24) & 0xff) as Real / 255.0 - 0.5) * 3.0;
        parts.add_particle(emitter + Vec3::new(1.8 * (time * 0.5).sin() + jx, jy, 1.8 * (time * 0.4).cos() + jz));
        for v in density.data_mut().iter_mut() {
            *v *= 0.995;
        }
        for v in temp.data_mut().iter_mut() {
            *v *= 0.99;
        }
        if frame % 8 == 7 || frame == frames - 1 {
            let (m, cx, cy, cz) = centroid(&density);
            println!("frame {}: mass={:.3} center=({:.2}, {:.2}, {:.2})", frame + 1, m, cx, cy, cz);
        }
    }

    let out = std::env::temp_dir().join("mantarust_example");
    std::fs::create_dir_all(&out).unwrap();
    let uni = out.join("density.uni");
    let npy = out.join("density.npy");
    let puni = out.join("particles.uni");
    write_grid_uni(uni.to_str().unwrap(), &density).unwrap();
    write_grid_numpy(npy.to_str().unwrap(), &density).unwrap();
    write_particles_uni(puni.to_str().unwrap(), &parts, size).unwrap();

    let mut x = 0;
    let mut y = 0;
    let mut z = 0;
    let mut t: Option<i32> = None;
    let mut info: Option<String> = None;
    get_uni_file_size(uni.to_str().unwrap(), &mut x, &mut y, &mut z, &mut t, &mut info).unwrap();
    println!("density file: {}x{}x{} ({})", x, y, z, info.as_deref().unwrap_or(""));
    println!("particles: {}", parts.data.len());
    for (i, p) in parts.data.iter().take(5).enumerate() {
        println!("particle {}: position=({:.2}, {:.2}, {:.2}) flag={}", i, p.pos.x, p.pos.y, p.pos.z, p.flag);
    }
    println!("written to {}", out.display());
}
