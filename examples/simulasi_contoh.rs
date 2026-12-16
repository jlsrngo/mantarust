use mantarust::advection::advect_semi_lagrange;
use mantarust::fileio::get_uni_file_size;
use mantarust::grid::cell_type::TYPE_FLUID;
use mantarust::grid::{FlagGrid, RealGrid, VecGrid};
use mantarust::iogrids::{write_grid_numpy, write_grid_uni};
use mantarust::ioparticles::write_particles_uni;
use mantarust::particle::{BasicParticleData, ParticleSystem};
use mantarust::vectorbase::{norm, Real, Vec3, Vec3i};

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

fn main() {
    let size = Vec3i::new(24, 16, 12);
    let dt = 0.25f32;
    let steps = 8;

    let mut flags = FlagGrid::flag_new(size, true);
    flags.set_const(TYPE_FLUID);

    let mut vel = VecGrid::mac_new(size, true);
    vel.set_const(Vec3::new(2.0, 0.5, 0.0));

    let mut density = RealGrid::new(size, true);
    let center = Vec3::new(8.0, 8.0, 6.0);
    let radius = 3.0f32;
    for k in 0..size.z {
        for j in 0..size.y {
            for i in 0..size.x {
                let p = Vec3::new(i as f32, j as f32, k as f32);
                let d = norm(p - center);
                let v = (1.0 - (d / radius) * (d / radius)).max(0.0);
                density.set(i, j, k, v);
            }
        }
    }

    let mut parts = ParticleSystem::<BasicParticleData>::basic_new();
    parts.add_particle(Vec3::new(8.0, 8.0, 6.0));
    parts.add_particle(Vec3::new(11.0, 8.0, 6.0));
    parts.add_particle(Vec3::new(8.0, 11.0, 6.0));

    let (m0, cx0, cy0, cz0) = centroid(&density);
    println!("awal: massa={:.3} pusat=({:.2}, {:.2}, {:.2})", m0, cx0, cy0, cz0);

    for step in 0..steps {
        advect_semi_lagrange(&flags, &vel, &mut density, 1, 1.0, 1, 2, 1, dt).unwrap();
        parts.advect_in_grid(&flags, &vel, 0, false, true, false, None, 0, dt).unwrap();
        let (m, cx, cy, cz) = centroid(&density);
        println!("langkah {}: massa={:.3} pusat=({:.2}, {:.2}, {:.2})", step + 1, m, cx, cy, cz);
    }

    let out = std::env::temp_dir().join("mantarust_contoh");
    std::fs::create_dir_all(&out).unwrap();
    let uni = out.join("densitas.uni");
    let npy = out.join("densitas.npy");
    let puni = out.join("partikel.uni");
    write_grid_uni(uni.to_str().unwrap(), &density).unwrap();
    write_grid_numpy(npy.to_str().unwrap(), &density).unwrap();
    write_particles_uni(puni.to_str().unwrap(), &parts, size).unwrap();

    let mut x = 0;
    let mut y = 0;
    let mut z = 0;
    let mut t: Option<i32> = None;
    let mut info: Option<String> = None;
    get_uni_file_size(uni.to_str().unwrap(), &mut x, &mut y, &mut z, &mut t, &mut info).unwrap();
    println!("file densitas: {}x{}x{} ({})", x, y, z, info.as_deref().unwrap_or(""));
    for (i, p) in parts.data.iter().enumerate() {
        println!("partikel {}: posisi=({:.2}, {:.2}, {:.2}) flag={}", i, p.pos.x, p.pos.y, p.pos.z, p.flag);
    }
    println!("hasil ditulis ke {}", out.display());
}
