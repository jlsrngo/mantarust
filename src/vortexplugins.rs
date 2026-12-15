//! Port of upstream source/plugin/vortexplugins.cpp.
//! Deviations/documented upstream quirks:
//! - texcoordInflow's static t0 and VPseedK41's static RandomStream are
//!   process-wide thread_locals (upstream function-statics).
//! - smoothVorticity keeps the upstream bug: the neighbor weight is read
//!   as weights[index[idx]] (neighbor tri id as flat index), not weights[idx].
//! - vorticitySource drops the upstream cout stats print (debMsg instead).
//! - VICintegration: dt/dx-free; vel MAC-ness is an explicit bool (upstream
//!   grid type check); IC preconditioner only for precondition 1/2.

use crate::conjugategrad::{make_laplace_matrix, ApplyMat, GridCg, PreconditionType};
use crate::grid::{cell_type::TYPE_FLUID, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::mesh::{Mesh, NF_FIXED, Node};
use crate::randomstream::RandomStream;
use crate::shapes::Shape;
use crate::vectorbase::{cross, norm, norm_square, normalize, Real, Vec3, Vec3i};
use crate::vortexpart::{VortexParticleData, VortexParticleSystem};
use crate::vortexsheet::VortexSheetMesh;
use std::cell::RefCell;

thread_local! {
    static TEX_OFFSET: RefCell<Vec3> = RefCell::new(Vec3::ZERO);
    static VP_RAND: RefCell<RandomStream> = RefCell::new(RandomStream::new(3489572));
}

/// Upstream markAsFixed.
pub fn mark_as_fixed(mesh: &mut Mesh, shape: &dyn Shape, exclusive: bool) {
    for n in mesh.nodes.iter_mut() {
        if shape.is_inside(n.pos) {
            n.flags |= NF_FIXED;
        } else if exclusive {
            n.flags &= !NF_FIXED;
        }
    }
}

/// Upstream texcoordInflow (dt explicit; static t0 thread_local).
pub fn texcoord_inflow(mesh: &mut VortexSheetMesh, shape: &dyn Shape, vel: &VecGrid, dt: Real) {
    let mut cnt = 0i32;
    let mut mean_v = Vec3::ZERO;
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if shape.is_inside_grid(i, j, k) {
            cnt += 1;
            mean_v += vel.get_centered(i, j, k);
        }
    }
    mean_v /= cnt as Real;
    TEX_OFFSET.with(|t0| {
        let mut t0 = t0.borrow_mut();
        *t0 -= mean_v * dt;
        mesh.set_reference_tex_offset(*t0);
        let off = *t0;
        let positions: Vec<Vec3> = mesh.mesh.nodes.iter().map(|n| n.pos).collect();
        for (i, p) in positions.iter().enumerate() {
            if shape.is_inside(*p) {
                let tc = *p + off;
                mesh.tex1[i] = tc;
                mesh.tex2[i] = tc;
            }
        }
    });
}

/// Upstream meshSmokeInflow.
pub fn mesh_smoke_inflow(mesh: &mut VortexSheetMesh, shape: &dyn Shape, amount: Real) {
    let centers: Vec<Vec3> = (0..mesh.num_tris()).map(|t| mesh.mesh.get_face_center(t)).collect();
    for (t, c) in centers.iter().enumerate() {
        if shape.is_inside(*c) {
            mesh.sheet(t as i32).smoke_amount = amount;
        }
    }
}

/// Upstream KnAcceleration kernel.
pub fn kn_acceleration(a: &mut VecGrid, v1: &VecGrid, v0: &VecGrid, idt: Real) {
    for idx in 0..a.len() {
        a.data_mut()[idx] = (v1.data()[idx] - v0.data()[idx]) * idt;
    }
}

/// Upstream vorticitySource (dt/dx explicit; stats via debMsg).
pub fn vorticity_source(mesh: &mut VortexSheetMesh, gravity: Vec3, vel: Option<&VecGrid>, vel_old: Option<&VecGrid>, scale: Real, max_amount: Real, mult: Real, dt: Real, dx: Real) {
    let mut acceleration = VecGrid::mac_new(mesh.mesh.nodes.first().map(|_| vel_or_size(vel)).unwrap_or(Vec3i::new(1, 1, 1)), true);
    let has_vel = vel.is_some() && vel_old.is_some();
    if has_vel {
        let v = vel.unwrap();
        acceleration = VecGrid::mac_new(v.get_size(), v.is_3d());
        kn_acceleration(&mut acceleration, v, vel_old.unwrap(), 1.0 / dt);
    }
    let acoef = -1.0f32;
    let n = mesh.num_tris();
    let normals: Vec<Vec3> = (0..n).map(|t| mesh.mesh.get_face_normal(t)).collect();
    let centers: Vec<Vec3> = (0..n).map(|t| mesh.mesh.get_face_center(t)).collect();
    let fixed: Vec<bool> = (0..n).map(|t| mesh.mesh.is_triangle_fixed(t)).collect();
    let mut max_v = 0.0f32;
    let mut mean_v = 0.0f32;
    for t in 0..n {
        let fnorm = normals[t as usize];
        let mut source = if has_vel {
            let a = acceleration.mac_get_interpolated(centers[t as usize]);
            acoef * cross(fnorm, a - gravity) * scale
        } else {
            acoef * cross(fnorm, -gravity) * scale
        };
        if fixed[t as usize] { source = Vec3::ZERO; }
        let sh = mesh.sheet(t);
        sh.vorticity *= mult;
        sh.vorticity += dt * source / dx;
        let v = norm(sh.vorticity);
        if max_amount > 0.0 && v > max_amount {
            sh.vorticity *= max_amount / v;
        }
        if v > max_v { max_v = v; }
        mean_v += v;
    }
    crate::deb_msg!(1, "vorticity: max {} / mean {}", max_v, mean_v / n as Real);
}

fn vel_or_size(vel: Option<&VecGrid>) -> Vec3i {
    vel.map(|v| v.get_size()).unwrap_or(Vec3i::new(1, 1, 1))
}

/// Upstream smoothVorticity (upstream weights[index[idx]] bug kept).
pub fn smooth_vorticity(mesh: &mut VortexSheetMesh, iter: i32, sigma: Real, alpha: Real) {
    let mult = -0.5 / sigma / sigma;
    let n = mesh.num_tris() as usize;
    let mut vort = vec![Vec3::ZERO; n];
    let pos: Vec<Vec3> = (0..mesh.num_tris()).map(|t| mesh.mesh.get_face_center(t)).collect();
    for i in 0..n {
        mesh.sheet(i as i32).vorticity_smoothed = mesh.sheet(i as i32).vorticity;
    }
    let mut weights = vec![0.0f32; 3 * n];
    let mut index = vec![0i32; 3 * n];
    for i in 0..mesh.num_tris() {
        for c in 0..3 {
            let oc = mesh.mesh.corner(i, c).opposite;
            if oc >= 0 {
                let t = mesh.mesh.corner_flat(oc).tri;
                weights[(3 * i + c) as usize] = (norm_square(pos[t as usize] - pos[i as usize]) * mult).exp();
                index[(3 * i + c) as usize] = t;
            } else {
                weights[(3 * i + c) as usize] = 0.0;
                index[(3 * i + c) as usize] = 0;
            }
        }
    }
    for _it in 0..iter {
        for i in 0..mesh.num_tris() {
            vort[i as usize] = mesh.sheet(i).vorticity_smoothed;
        }
        let mut idx = 0usize;
        for i in 0..mesh.num_tris() {
            let mut sum = 1.0f32;
            let mut v = vort[i as usize];
            for _c in 0..3 {
                let w = weights[index[idx] as usize];
                v += vort[index[idx] as usize] * w;
                sum += w;
                idx += 1;
            }
            mesh.sheet(i).vorticity_smoothed = v / sum;
        }
    }
    for i in 0..mesh.num_tris() {
        mesh.sheet(i).vorticity_smoothed *= alpha;
    }
}

/// Upstream VPseedK41 (dt/size explicit; static rand thread_local).
pub fn vp_seed_k41(system: &mut VortexParticleSystem, shape: &dyn Shape, size: Vec3i, is_3d: bool, strength: Real, sigma0: Real, sigma1: Real, probability: Real, n_exp: Real, dt: Real) {
    let s0 = sigma0.powf(-n_exp + 1.0);
    let s1 = sigma1.powf(-n_exp + 1.0);
    let (sx, sy, sz) = (size.x, size.y, size.z);
    VP_RAND.with(|rand| {
        let mut rand = rand.borrow_mut();
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is_3d) {
            if shape.is_inside_grid(i, j, k) && rand.get_real() < probability * dt {
                let p = rand.get_real();
                let sigma = ((1.0 - p) * s0 + p * s1).powf(1.0 / (-n_exp + 1.0));
                let mut rand_dir = Vec3::new(rand.get_real(), rand.get_real(), rand.get_real());
                let pos_upd = Vec3::new(i as Real + rand.get_real(), j as Real + rand.get_real(), k as Real + rand.get_real());
                normalize(&mut rand_dir);
                let vorticity = rand_dir * strength * sigma.powf(-10.0 / 6.0 + n_exp / 2.0);
                system.base.add(VortexParticleData::new(pos_upd, vorticity, sigma));
            }
        }
    });
}

/// Upstream VICintegration (vel_is_mac explicit; see module docs).
pub fn vic_integration(mesh: &VortexSheetMesh, sigma: Real, vel: &mut VecGrid, flags: &FlagGrid, vorticity: Option<&mut VecGrid>, cg_max_iter_fac: Real, cg_accuracy: Real, scale: Real, precondition: i32, vel_is_mac: bool) {
    let fac = 16.0f32;
    let mut owned_vort = VecGrid::new(vel.get_size(), vel.is_3d());
    let vort: &mut VecGrid = match vorticity {
        Some(v) => v,
        None => &mut owned_vort,
    };
    vort.clear();
    let sgi = sigma.ceil() as i32;
    let pkfac = core::f32::consts::PI / sigma;
    let (vsx, vsy, vsz) = (vort.get_size_x(), vort.get_size_y(), vort.get_size_z());
    let num_tris = mesh.num_tris();
    for t in 0..num_tris {
        let pos = mesh.mesh.get_face_center(t);
        let v = mesh.vorticity[t as usize].vorticity * mesh.mesh.get_face_area(t) * fac;
        let cell_of = |i: i32, j: i32, k: i32| Vec3i::new((pos.x + i as Real) as i32, (pos.y + j as Real) as i32, (pos.z + k as Real) as i32);
        let mut sum = 0.0f32;
        for i in -sgi..sgi {
            if (pos.x + i as Real) < 0.0 || (pos.x as i32) + i >= vsx { continue; }
            for j in -sgi..sgi {
                if (pos.y + j as Real) < 0.0 || (pos.y as i32) + j >= vsy { continue; }
                for k in -sgi..sgi {
                    if (pos.z + k as Real) < 0.0 || (pos.z as i32) + k >= vsz { continue; }
                    let cell = cell_of(i, j, k);
                    if !flags.is_fluid(cell.x, cell.y, cell.z) { continue; }
                    let d = pos - Vec3::new(i as Real + 0.5 + pos.x.floor(), j as Real + 0.5 + pos.y.floor(), k as Real + 0.5 + pos.z.floor());
                    let dl = norm(d);
                    if dl > sigma { continue; }
                    sum += 1.0 + (dl * pkfac).cos();
                }
            }
        }
        let wnorm = 1.0 / sum;
        for i in -sgi..sgi {
            if (pos.x + i as Real) < 0.0 || (pos.x as i32) + i >= vsx { continue; }
            for j in -sgi..sgi {
                if (pos.y + j as Real) < 0.0 || (pos.y as i32) + j >= vsy { continue; }
                for k in -sgi..sgi {
                    if (pos.z + k as Real) < 0.0 || (pos.z as i32) + k >= vsz { continue; }
                    let cell = cell_of(i, j, k);
                    if !flags.is_fluid(cell.x, cell.y, cell.z) { continue; }
                    let d = pos - Vec3::new(i as Real + 0.5 + pos.x.floor(), j as Real + 0.5 + pos.y.floor(), k as Real + 0.5 + pos.z.floor());
                    let dl = norm(d);
                    if dl > sigma { continue; }
                    let w = (1.0 + (dl * pkfac).cos()) * wnorm;
                    let c = vort.get_mut(cell.x, cell.y, cell.z);
                    *c += v * w;
                }
            }
        }
    }
    let size = vel.get_size();
    let is3 = vel.is_3d();
    let mut vortex_curl = VecGrid::new(size, is3);
    crate::commonkernels::curl_op(vort, &mut vortex_curl);
    let (mut a0, mut ai, mut aj, mut ak) = (RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3));
    make_laplace_matrix(flags, &mut a0, &mut ai, &mut aj, &mut ak, None);
    let mut solution = RealGrid::new(size, is3);
    let apply_mat = if is3 { ApplyMat::Matrix3D } else { ApplyMat::Matrix2D };
    for c in 0..3 {
        let mut rhs = RealGrid::new(size, is3);
        if vel_is_mac {
            crate::commonkernels::get_shifted_component(&vortex_curl, &mut rhs, c);
        } else {
            crate::commonkernels::get_component(&vortex_curl, &mut rhs, c);
        }
        let max_iter = (cg_max_iter_fac * vel.get_size().max() as Real) as i32;
        let mut gcg = GridCg::new(
            solution,
            rhs,
            RealGrid::new(size, is3),
            RealGrid::new(size, is3),
            flags.clone(),
            RealGrid::new(size, is3),
            a0.clone(), ai.clone(), aj.clone(), ak.clone(),
            apply_mat,
        );
        gcg.set_accuracy(cg_accuracy);
        gcg.set_use_l2_norm(true);
        match precondition {
            1 => { let _ = gcg.set_ic_preconditioner(PreconditionType::PCICP, RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3)); }
            2 => { let _ = gcg.set_ic_preconditioner(PreconditionType::PCMICP, RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3), RealGrid::new(size, is3)); }
            _ => {}
        }
        for _iter in 0..max_iter {
            match gcg.iterate() {
                Ok(false) => break,
                _ => {}
            }
        }
        crate::deb_msg!(1, "VICintegration CG iterations: {}, res: {}", gcg.get_iterations(), gcg.get_sigma());
        solution = gcg.into_dst();
        solution.mult_const(scale);
        crate::commonkernels::set_component(vel, &solution, c);
    }
}

/// Upstream densityFromLevelset.
pub fn density_from_levelset(phi: &RealGrid, density: &mut RealGrid, value: Real, sigma: Real) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if i < 2 || j < 2 || k < 2 || i >= sx - 2 || j >= sy - 2 || k >= sz - 2 {
            density.set(i, j, k, 0.0);
        } else if *phi.get(i, j, k) < -sigma {
            density.set(i, j, k, value);
        } else if *phi.get(i, j, k) > sigma {
            density.set(i, j, k, 0.0);
        } else {
            let v = crate::general::clamp(0.5 * value / sigma * (1.0 - phi.get(i, j, k)), 0.0, value);
            density.set(i, j, k, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Corner, Triangle};

    fn build_open_corners(mesh: &mut Mesh) {
        mesh.corners.clear();
        for t in 0..mesh.num_tris() {
            for c in 0..3 {
                mesh.add_corner(Corner { tri: t, node: mesh.tris[t as usize].c[c as usize], opposite: -1, next: t * 3 + (c + 1) % 3, prev: t * 3 + (c + 2) % 3 });
            }
        }
    }
    use crate::shapes::BoxShape;

    fn tri_mesh(fixed_node0: bool) -> VortexSheetMesh {
        let mut m = VortexSheetMesh::new();
        for p in [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)] {
            m.add_node(Node::new(p));
        }
        if fixed_node0 {
            m.mesh.nodes[0].flags |= NF_FIXED;
        }
        m.add_tri(Triangle::new(0, 1, 2));
        m
    }

    #[test] fn mark_and_smoke() {
        let mut m = tri_mesh(false);
        let shape = BoxShape::from_p0_p1(Vec3::new(-0.1, -0.1, -0.1), Vec3::new(0.4, 0.4, 0.4));
        mark_as_fixed(&mut m.mesh, &shape, true);
        // node0 (0,0,0) inside; node1 (1,0,0) outside; face center (1/3,1/3,0) inside
        assert!(m.mesh.nodes[0].flags & NF_FIXED != 0);
        assert_eq!(m.mesh.nodes[1].flags & NF_FIXED, 0);
        mesh_smoke_inflow(&mut m, &shape, 2.5);
        assert_eq!(m.vorticity[0].smoke_amount, 2.5);
    }

    #[test] fn vorticity_source_exact() {
        // normal +z, gravity (0,-1,0): A*cross(fn,-g) = (1,0,0)*scale
        let mut m = tri_mesh(false);
        vorticity_source(&mut m, Vec3::new(0.0, -1.0, 0.0), None, None, 1.0, 0.0, 1.0, 1.0, 1.0);
        assert_eq!(m.vorticity[0].vorticity, Vec3::new(1.0, 0.0, 0.0));
        // clamp
        let mut m = tri_mesh(false);
        vorticity_source(&mut m, Vec3::new(0.0, -1.0, 0.0), None, None, 1.0, 0.5, 1.0, 1.0, 1.0);
        assert_eq!(m.vorticity[0].vorticity, Vec3::new(0.5, 0.0, 0.0));
        // fixed tri: source zeroed but mult still applied
        let mut m = tri_mesh(true);
        m.vorticity[0].vorticity = Vec3::new(1.0, 0.0, 0.0);
        vorticity_source(&mut m, Vec3::new(0.0, -1.0, 0.0), None, None, 1.0, 0.0, 2.0, 1.0, 1.0);
        assert_eq!(m.vorticity[0].vorticity, Vec3::new(2.0, 0.0, 0.0));
    }

    #[test] fn smooth_exact_upstream_bug() {
        // single tri, no neighbors: smoothed = vorticity, then *= alpha
        let mut m = tri_mesh(false);
        build_open_corners(&mut m.mesh);
        m.vorticity[0].vorticity = Vec3::new(2.0, 0.0, 0.0);
        smooth_vorticity(&mut m, 1, 1.0, 0.5);
        assert_eq!(m.vorticity[0].vorticity_smoothed, Vec3::new(1.0, 0.0, 0.0));
        // two tris sharing an edge: upstream weights[index[idx]] bug makes
        // tri1 unchanged and tri0 weighted by exp(-1/9) (see module docs)
        let mut q = VortexSheetMesh::new();
        for p in [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)] {
            q.add_node(Node::new(p));
        }
        q.add_tri(Triangle::new(0, 1, 2));
        q.add_tri(Triangle::new(0, 2, 3));
        build_open_corners(&mut q.mesh);
        q.mesh.corner_mut(0, 1).opposite = 5;
        q.mesh.corner_mut(1, 2).opposite = 1;
        q.vorticity[0].vorticity = Vec3::new(1.0, 0.0, 0.0);
        smooth_vorticity(&mut q, 1, 1.0, 1.0);
        let w = (-1.0f32 / 9.0).exp();
        let expect0 = Vec3::new(1.0, 0.0, 0.0) / (1.0 + w);
        assert!(norm(q.vorticity[0].vorticity_smoothed - expect0) < 1e-6, "{:?} vs {:?}", q.vorticity[0].vorticity_smoothed, expect0);
        assert_eq!(q.vorticity[1].vorticity_smoothed, Vec3::ZERO);
    }

    #[test] fn texcoord_accumulates() {
        let size = Vec3i::new(9, 9, 9);
        let mut vel = VecGrid::mac_new(size, true);
        vel.set_const(Vec3::new(1.0, 0.0, 0.0));
        // shape limited to interior cells: getCentered on the last cell is UB upstream
        let shape = BoxShape::from_p0_p1(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(8.0, 8.0, 8.0));
        let mut m = tri_mesh(false);
        texcoord_inflow(&mut m, &shape, &vel, 0.5);
        let first = m.tex_offset;
        assert_eq!(first, Vec3::new(-0.5, 0.0, 0.0));
        assert_eq!(m.tex1[0], Vec3::new(-0.5, 0.0, 0.0));
        assert_eq!(m.tex2[1], Vec3::new(0.5, 0.0, 0.0));
        texcoord_inflow(&mut m, &shape, &vel, 0.5);
        assert_eq!(m.tex_offset, Vec3::new(-1.0, 0.0, 0.0));
    }

    #[test] fn seed_k41_relation() {
        let shape = BoxShape::from_p0_p1(Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 1.0));
        let mut s = VortexParticleSystem::new();
        vp_seed_k41(&mut s, &shape, Vec3i::new(1, 1, 1), true, 2.0, 0.2, 1.0, 1.0, 3.0, 1.0);
        assert_eq!(s.base.size(), 1);
        let p = s.base.data[0];
        assert!(p.sigma >= 0.2 - 1e-6 && p.sigma <= 1.0 + 1e-6, "sigma {}", p.sigma);
        let expect_mag = 2.0 * p.sigma.powf(-1.0 / 6.0);
        assert!((norm(p.vorticity) - expect_mag).abs() < 1e-5, "{} vs {}", norm(p.vorticity), expect_mag);
        assert!(p.pos.x >= 0.0 && p.pos.x <= 1.0 && p.pos.y >= 0.0 && p.pos.y <= 1.0 && p.pos.z >= 0.0 && p.pos.z <= 1.0);
        vp_seed_k41(&mut s, &shape, Vec3i::new(1, 1, 1), true, 2.0, 0.2, 1.0, 1.0, 3.0, 1.0);
        assert_eq!(s.base.size(), 2);
    }

    #[test] fn density_ls_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut phi = RealGrid::new(size, true);
        phi.set_const(-2.0);
        phi.set(4, 4, 4, 0.0);
        phi.set(3, 4, 4, 0.5);
        phi.set(5, 4, 4, 2.0);
        let mut dens = RealGrid::new(size, true);
        density_from_levelset(&phi, &mut dens, 3.0, 1.0);
        assert_eq!(dens[(4, 4, 4)], 1.5);
        assert_eq!(dens[(3, 4, 4)], 0.75);
        assert_eq!(dens[(5, 4, 4)], 0.0);
        assert_eq!(dens[(4, 5, 4)], 3.0);
        assert_eq!(dens[(0, 4, 4)], 0.0);
        assert_eq!(dens[(7, 4, 4)], 0.0);
    }

    #[test] fn vic_peskin_exact() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut m = VortexSheetMesh::new();
        for p in [Vec3::new(4.0, 4.0, 4.0), Vec3::new(6.0, 5.0, 4.0), Vec3::new(3.5, 4.5, 5.5)] {
            m.add_node(Node::new(p));
        }
        m.add_tri(Triangle::new(0, 1, 2));
        m.vorticity[0].vorticity = Vec3::new(0.0, 0.0, 1.0);
        let area = m.mesh.get_face_area(0);
        let expect = Vec3::new(0.0, 0.0, area * 16.0);
        let mut vel = VecGrid::mac_new(size, true);
        let mut vort = VecGrid::new(size, true);
        vic_integration(&m, 1.0, &mut vel, &flags, Some(&mut vort), 1.5, 1e-3, 0.01, 0, true);
        assert!(norm(vort[(4, 4, 4)] - expect) < 1e-4, "{:?} vs {:?}", vort[(4, 4, 4)], expect);
        let mut total = Vec3::ZERO;
        for v in vort.data().iter() { total += *v; }
        assert!(norm(total - expect) < 1e-3, "{:?} vs {:?}", total, expect);
        assert!(vel.data().iter().all(|v| v.is_valid()));
    }
}