//! Port of upstream source/levelset.h + levelset.cpp.
//! LevelsetGrid is Grid<Real> with type marker TypeLevelset|TypeReal (17);
//! levelset_new() constructs it, methods are inherent on Grid<Real> with
//! levelset-specific names. createMesh() is deferred to the mesh +
//! marching-cubes step (upstream includes mesh.h/mcubes.h). Also ports
//! FlagGrid::updateFromLevelset (deferred from grid step 5e).

use crate::fastmarch::{FastMarch, FLAG_INITED};
use crate::grid::{cell_type::*, FlagGrid, Grid, RealGrid, VecGrid};
use crate::kernel;
use crate::vectorbase::{Real, Vec3i};

/// Upstream neighbours order in levelset.cpp.
const NEIGHBORS: [(i32, i32, i32); 6] = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)];

/// Upstream LevelsetGrid::invalidTimeValue() (= FastMarch InvalidTime).
pub const fn invalid_time_value() -> Real { -1000.0 }

/// Upstream LevelsetGrid(parent, show): Real grid, type TypeLevelset|TypeReal.
pub fn levelset_new(size: Vec3i, is_3d: bool) -> RealGrid {
    let mut g = RealGrid::new(size, is_3d);
    g.base_mut().set_type(17);
    g
}

fn init_fm_in(flags: &FlagGrid, fm_flags: &mut Grid<i32>, phi: &RealGrid, ignore_walls: bool, obstacle_type: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let idx = flags.base().index(i, j, k) as usize;
        let v = phi.data()[idx];
        let inited = if ignore_walls { v >= 0.0 && (flags.data()[idx] & obstacle_type) == 0 } else { v >= 0.0 };
        fm_flags.data_mut()[idx] = if inited { FLAG_INITED } else { 0 };
    }
}
fn init_fm_out(flags: &FlagGrid, fm_flags: &mut Grid<i32>, phi: &mut RealGrid, ignore_walls: bool, obstacle_type: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let idx = flags.base().index(i, j, k) as usize;
        let v = phi.data()[idx];
        if ignore_walls {
            let mut f = if v < 0.0 { FLAG_INITED } else { 0 };
            if flags.data()[idx] & obstacle_type != 0 { f = 0; phi.data_mut()[idx] = 0.0; }
            fm_flags.data_mut()[idx] = f;
        } else {
            fm_flags.data_mut()[idx] = if v < 0.0 { FLAG_INITED } else { 0 };
        }
    }
}
fn set_uninitialized(flags: &FlagGrid, fm_flags: &Grid<i32>, phi: &mut RealGrid, val: Real, ignore_walls: bool, obstacle_type: i32) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let skip = fm_flags.get(i, j, k) == &FLAG_INITED || (ignore_walls && (flags.get(i, j, k) & obstacle_type) != 0);
        if !skip { phi.set(i, j, k, val); }
    }
}

impl Grid<Real> {
    /// Upstream LevelsetGrid::join (KnJoin: cellwise min).
    pub fn join_levelset(&mut self, o: &RealGrid) {
        assert_eq!(o.len(), self.len());
        for idx in 0..self.len() { let v = o.data()[idx]; if v < self.data()[idx] { self.data_mut()[idx] = v; } }
    }
    /// Upstream LevelsetGrid::subtract (does not preserve SDF).
    pub fn subtract_levelset(&mut self, o: &RealGrid, flags: Option<&FlagGrid>, subtract_type: i32) {
        assert_eq!(o.len(), self.len());
        for idx in 0..self.len() {
            if let Some(f) = flags { if f.data()[idx] & subtract_type == 0 { continue; } }
            if o.data()[idx] < 0.0 { self.data_mut()[idx] = -o.data()[idx]; }
        }
    }
    /// Upstream LevelsetGrid::initFromFlags (+/-0.5 heaviside).
    pub fn init_from_flags(&mut self, flags: &FlagGrid, ignore_walls: bool) {
        assert_eq!(flags.len(), self.len());
        for idx in 0..self.len() {
            self.data_mut()[idx] = if flags.is_fluid_idx(idx as crate::general::IndexInt) || (ignore_walls && flags.is_obstacle_idx(idx as crate::general::IndexInt)) { -0.5 } else { 0.5 };
        }
    }
    /// Upstream LevelsetGrid::reinitMarching (defaults maxTime=4, correctOuterLayer=true, obstacleType=TypeObstacle).
    pub fn reinit_marching(&mut self, flags: &FlagGrid, max_time: Real, vel_transport: Option<&mut VecGrid>, ignore_walls: bool, correct_outer_layer: bool, obstacle_type: i32) {
        do_reinit_march(self, flags, max_time, vel_transport, ignore_walls, correct_outer_layer, obstacle_type);
    }
    /// Upstream LevelsetGrid::fillHoles(maxDepth=10, boundaryWidth=1).
    pub fn fill_holes(&mut self, max_depth: usize, boundary_width: i32) {
        let (sx, sy, sz) = (self.get_size_x(), self.get_size_y(), self.get_size_z());
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, self.is_3d(), boundary_width) {
            let cur_val = *self.get(i, j, k);
            if cur_val < 0.0 { continue; }
            if cur_val > 0.0
                && *self.get(i - 1, j, k) > 0.0 && *self.get(i + 1, j, k) > 0.0
                && *self.get(i, j - 1, k) > 0.0 && *self.get(i, j + 1, k) > 0.0
                && *self.get(i, j, k - 1) > 0.0 && *self.get(i, j, k + 1) > 0.0 { continue; }
            let mut c = Vec3i::new(i, j, k);
            let mut undo_pos: Vec<Vec3i> = Vec::new();
            let mut undo_val: Vec<Real> = Vec::new();
            let mut todo: Vec<Vec3i> = Vec::new();
            undo_pos.push(c); undo_val.push(cur_val); todo.push(c);
            self.set(c.x, c.y, c.z, -0.5);
            while todo.pop().is_some() {
                let cands = [
                    (c.x > 0, Vec3i::new(c.x - 1, c.y, c.z)),
                    (c.y > 0, Vec3i::new(c.x, c.y - 1, c.z)),
                    (c.z > 0, Vec3i::new(c.x, c.y, c.z - 1)),
                    (c.x < sx - 1, Vec3i::new(c.x + 1, c.y, c.z)),
                    (c.y < sy - 1, Vec3i::new(c.x, c.y + 1, c.z)),
                    (c.z < sz - 1, Vec3i::new(c.x, c.y, c.z + 1)),
                ];
                for (valid, ct) in cands {
                    if valid && *self.get_pos(ct) > 0.0 {
                        undo_pos.push(ct); undo_val.push(*self.get_pos(ct)); todo.push(ct);
                        self.set(ct.x, ct.y, ct.z, -0.5);
                    }
                }
                if undo_pos.len() > max_depth {
                    todo.clear();
                    while let Some(cp) = undo_pos.pop() {
                        let v = undo_val.pop().unwrap();
                        self.set(cp.x, cp.y, cp.z, v);
                        c = cp;
                    }
                    break;
                }
                if todo.is_empty() {
                    undo_pos.clear(); undo_val.clear();
                } else {
                    c = *todo.last().unwrap();
                }
            }
        }
    }
}

fn do_reinit_march(phi: &mut RealGrid, flags: &FlagGrid, max_time: Real, vel_transport: Option<&mut VecGrid>, ignore_walls: bool, correct_outer_layer: bool, obstacle_type: i32) {
    let dim = if phi.is_3d() { 3 } else { 2 };
    let size = phi.get_size();
    let mut fm_flags = Grid::<i32>::new(size, phi.is_3d());
    // --- march inside ---
    init_fm_in(flags, &mut fm_flags, phi, ignore_walls, obstacle_type);
    {
        let mut march_in = FastMarch::new(flags, &mut fm_flags, phi, max_time, -1, None);
        for (i, j, k) in kernel::for_ijk_bnd(size.x, size.y, size.z, flags.is_3d(), 1) {
            if march_in.fm_flag_at(Vec3i::new(i, j, k)) == FLAG_INITED { continue; }
            if ignore_walls && (flags.get(i, j, k) & obstacle_type) != 0 { continue; }
            let p = Vec3i::new(i, j, k);
            if march_in.is_at_interface(true, p) {
                march_in.set_fm_flag(p, FLAG_INITED);
                for nb in 0..2 * dim {
                    let (dx, dy, dz) = NEIGHBORS[nb];
                    let pn = Vec3i::new(p.x + dx, p.y + dy, p.z + dz);
                    if ignore_walls && (flags.get_pos(pn) & obstacle_type) != 0 { continue; }
                    if march_in.phi_at(pn) < 0.0 && !march_in.is_at_interface(true, pn) {
                        march_in.add_to_list(pn, p);
                    }
                }
            }
        }
        march_in.perform_marching().unwrap();
        drop(march_in);
    }
    set_uninitialized(flags, &fm_flags, phi, -max_time - 1.0, ignore_walls, obstacle_type);
    init_fm_out(flags, &mut fm_flags, phi, ignore_walls, obstacle_type);
    // --- march outside ---
    {
        let mut march_out = FastMarch::new(flags, &mut fm_flags, phi, max_time, 1, vel_transport);
        if correct_outer_layer {
            for (i, j, k) in kernel::for_ijk_bnd(size.x, size.y, size.z, flags.is_3d(), 1) {
                if ignore_walls && (flags.get(i, j, k) & obstacle_type) != 0 { continue; }
                let p = Vec3i::new(i, j, k);
                for nb in 0..2 * dim {
                    let (dx, dy, dz) = NEIGHBORS[nb];
                    let pn = Vec3i::new(p.x + dx, p.y + dy, p.z + dz);
                    if march_out.fm_flag_at(pn) != FLAG_INITED { continue; }
                    if ignore_walls && (flags.get_pos(pn) & obstacle_type) != 0 { continue; }
                    let nb_phi = march_out.phi_at(pn);
                    if nb_phi < 0.0 && nb_phi >= -2.0 { march_out.add_to_list(p, pn); }
                }
            }
        } else {
            for (i, j, k) in kernel::for_ijk_bnd(size.x, size.y, size.z, flags.is_3d(), 1) {
                if ignore_walls && (flags.get(i, j, k) & obstacle_type) != 0 { continue; }
                let p = Vec3i::new(i, j, k);
                if march_out.phi_at(p) < 0.0 { continue; }
                if march_out.is_at_interface(false, p) {
                    march_out.set_fm_flag(p, FLAG_INITED);
                    for nb in 0..2 * dim {
                        let (dx, dy, dz) = NEIGHBORS[nb];
                        let pn = Vec3i::new(p.x + dx, p.y + dy, p.z + dz);
                        if ignore_walls && (flags.get_pos(pn) & obstacle_type) != 0 { continue; }
                        if march_out.phi_at(pn) > 0.0 && !march_out.is_at_interface(false, pn) {
                            march_out.add_to_list(pn, p);
                        }
                    }
                }
            }
        }
        march_out.perform_marching().unwrap();
        drop(march_out);
    }
    set_uninitialized(flags, &fm_flags, phi, max_time + 1.0, ignore_walls, obstacle_type);
}

impl Grid<i32> {
    /// Upstream FlagGrid::updateFromLevelset (deferred from grid step 5e).
    pub fn update_from_levelset(&mut self, levelset: &RealGrid) {
        assert_eq!(levelset.len(), self.len());
        for idx in 0..self.len() {
            if !self.is_obstacle_idx(idx as crate::general::IndexInt) && !self.is_outflow_idx(idx as crate::general::IndexInt) {
                let phi = levelset.data()[idx];
                if phi <= invalid_time_value() { continue; }
                self.data_mut()[idx] &= !(TYPE_EMPTY | TYPE_FLUID);
                self.data_mut()[idx] |= if phi <= 0.0 { TYPE_FLUID } else { TYPE_EMPTY };
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LevelsetGrid::createMesh (upstream levelset.cpp marching cubes).
// ---------------------------------------------------------------------------

use crate::general::Error;
use crate::mcubes::{MC_EDGE_TABLE, MC_EDGES, MC_TRI_TABLE, CUBIE_OFFSET_X, CUBIE_OFFSET_Y, CUBIE_OFFSET_Z};
use crate::mesh::{Mesh, Node, Triangle};
use crate::vectorbase::{get_normalized, Vec3};

/// Upstream getGradient (grid.h inline helper; clamped central differences).
pub fn get_gradient(data: &RealGrid, i0: i32, j0: i32, k0: i32) -> Vec3 {
    let mut i = i0.min(data.get_size_x() - 2).max(1);
    let mut j = j0.min(data.get_size_y() - 2).max(1);
    let mut k = k0;
    let mut v = Vec3::new(data.get(i + 1, j, k) - data.get(i - 1, j, k), data.get(i, j + 1, k) - data.get(i, j - 1, k), 0.0);
    if data.is_3d() {
        if k > data.get_size_z() - 2 { k = data.get_size_z() - 2; }
        if k < 1 { k = 1; }
        v.z = data.get(i, j, k + 1) - data.get(i, j, k - 1);
    }
    let _ = (&mut i, &mut j);
    v
}

/// Upstream LevelsetGrid::createMesh(mesh).
pub fn create_mesh(phi: &RealGrid, mesh: &mut Mesh) -> Result<(), Error> {
    if !phi.is_3d() {
        return Err(Error::new("Only 3D grids supported so far"));
    }
    mesh.clear();
    let invalid_time = invalid_time_value();
    let iso_value = 1e-4f32;
    let size = phi.get_size();
    let mut edge_vx = Grid::<i32>::new(size, true);
    let mut edge_vy = Grid::<i32>::new(size, true);
    let mut edge_vz = Grid::<i32>::new(size, true);
    for k in 0..size.z - 1 {
        for j in 0..size.y - 1 {
            for i in 0..size.x - 1 {
                let mut values = [
                    *phi.get(i, j, k), *phi.get(i + 1, j, k), *phi.get(i + 1, j + 1, k), *phi.get(i, j + 1, k),
                    *phi.get(i, j, k + 1), *phi.get(i + 1, j, k + 1), *phi.get(i + 1, j + 1, k + 1), *phi.get(i, j + 1, k + 1),
                ];
                let mut skip = false;
                let mut cube_idx = 0i32;
                for l in 0..8 {
                    values[l] *= -1.0;
                    if -values[l] <= invalid_time { skip = true; }
                    if values[l] < iso_value { cube_idx |= 1 << l; }
                }
                if skip || MC_EDGE_TABLE[cube_idx as usize] == 0 { continue; }
                // edge-vertex lookup grids, in upstream order
                let evert_pos: [(i32, i32, i32); 12] = [
                    (i, j, k), (i + 1, j, k), (i, j + 1, k), (i, j, k),
                    (i, j, k + 1), (i + 1, j, k + 1), (i, j + 1, k + 1), (i, j, k + 1),
                    (i, j, k), (i + 1, j, k), (i + 1, j + 1, k), (i, j + 1, k),
                ];
                let evert_kind = [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2]; // 0=VX 1=VY 2=VZ
                let pos = [
                    Vec3::new(i as Real, j as Real, k as Real), Vec3::new(i as Real + 1.0, j as Real, k as Real),
                    Vec3::new(i as Real + 1.0, j as Real + 1.0, k as Real), Vec3::new(i as Real, j as Real + 1.0, k as Real),
                    Vec3::new(i as Real, j as Real, k as Real + 1.0), Vec3::new(i as Real + 1.0, j as Real, k as Real + 1.0),
                    Vec3::new(i as Real + 1.0, j as Real + 1.0, k as Real + 1.0), Vec3::new(i as Real, j as Real + 1.0, k as Real + 1.0),
                ];
                let mut tri_indices = [0i32; 12];
                for e in 0..12 {
                    if MC_EDGE_TABLE[cube_idx as usize] & (1 << e) != 0 {
                        let (ex, ey, ez) = evert_pos[e];
                        let existing = match evert_kind[e] {
                            0 => *edge_vx.get(ex, ey, ez),
                            1 => *edge_vy.get(ex, ey, ez),
                            _ => *edge_vz.get(ex, ey, ez),
                        };
                        if existing == 0 {
                            let e1 = MC_EDGES[e][0] as usize;
                            let e2 = MC_EDGES[e][1] as usize;
                            let (p1, p2) = (pos[e1], pos[e2]);
                            let mu = (iso_value - values[e1]) / (values[e2] - values[e1]);
                            let mut node = Node::new(p1 + (p2 - p1) * mu + Vec3::new(0.5, 0.5, 0.5));
                            node.normal = get_normalized(
                                get_gradient(phi, i + CUBIE_OFFSET_X[e1], j + CUBIE_OFFSET_Y[e1], k + CUBIE_OFFSET_Z[e1]) * (1.0 - mu)
                                    + get_gradient(phi, i + CUBIE_OFFSET_X[e2], j + CUBIE_OFFSET_Y[e2], k + CUBIE_OFFSET_Z[e2]) * mu);
                            tri_indices[e] = mesh.add_node(node) + 1;
                            match evert_kind[e] {
                                0 => edge_vx.set(ex, ey, ez, tri_indices[e]),
                                1 => edge_vy.set(ex, ey, ez, tri_indices[e]),
                                _ => edge_vz.set(ex, ey, ez, tri_indices[e]),
                            }
                        } else {
                            tri_indices[e] = existing;
                        }
                    }
                }
                let mut e = 0usize;
                while MC_TRI_TABLE[cube_idx as usize][e] != -1 {
                    let (a, b, c) = (MC_TRI_TABLE[cube_idx as usize][e], MC_TRI_TABLE[cube_idx as usize][e + 1], MC_TRI_TABLE[cube_idx as usize][e + 2]);
                    mesh.add_tri(Triangle::new(tri_indices[a as usize] - 1, tri_indices[b as usize] - 1, tri_indices[c as usize] - 1));
                    e += 3;
                }
            }
        }
    }
    mesh.update_data_fields();
    Ok(())
}

#[cfg(test)]
mod create_mesh_tests {
    use super::*;
    #[test] fn sphere_isosurface() {
        let size = Vec3i::new(9, 9, 9);
        let mut phi = levelset_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 {
            let p = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5) - Vec3::new(4.5, 4.5, 4.5);
            phi.set(i, j, k, crate::vectorbase::norm(p) - 2.0);
        } } }
        let mut m = Mesh::new();
        create_mesh(&phi, &mut m).unwrap();
        assert!(m.num_nodes() > 20, "nodes {}", m.num_nodes());
        assert!(m.num_tris() > 20, "tris {}", m.num_tris());
        for n in &m.nodes {
            let d = (n.pos - Vec3::new(4.5, 4.5, 4.5)).length();
            assert!(d > 1.0 && d < 3.2, "node dist {d} at {:?}", n.pos);
            assert!(n.normal.is_valid());
        }
        for t in &m.tris {
            for c in t.c.iter() { assert!(*c >= 0 && *c < m.num_nodes()); }
        }
        let (vol, _) = m.compute_center_of_mass();
        assert!(vol.abs() > 10.0 && vol.abs() < 45.0, "vol {vol} (sphere r=2: ~33.5)");
    }
    #[test] fn plane_and_2d_error() {
        let size = Vec3i::new(7, 7, 7);
        let mut phi = levelset_new(size, true);
        for k in 0..7 { for j in 0..7 { for i in 0..7 { phi.set(i, j, k, i as Real - 3.0); } } }
        let mut m = Mesh::new();
        create_mesh(&phi, &mut m).unwrap();
        assert!(m.num_tris() > 10);
        let mut phi2 = levelset_new(Vec3i::new(7, 7, 1), false);
        assert!(create_mesh(&phi2, &mut m).is_err());
    }
}
trait LenChk2 { fn length(&self) -> Real; }
impl LenChk2 for Vec3 { fn length(&self) -> Real { crate::vectorbase::norm(*self) } }#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn basics() {
        let g = levelset_new(Vec3i::new(4, 4, 4), true);
        assert_eq!(g.get_grid_type(), 17);
        assert_eq!(invalid_time_value(), -1000.0);
        let size = Vec3i::new(5, 5, 5);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        flags.set(2, 2, 2, TYPE_FLUID);
        flags.set(1, 1, 1, TYPE_OBSTACLE);
        let mut phi = levelset_new(size, true);
        phi.init_from_flags(&flags, false);
        assert_eq!(phi[(2, 2, 2)], -0.5);
        assert_eq!(phi[(0, 0, 0)], 0.5);
        phi.init_from_flags(&flags, true);
        assert_eq!(phi[(1, 1, 1)], -0.5);
    }
    #[test] fn join_subtract_update() {
        let size = Vec3i::new(3, 3, 3);
        let mut a = levelset_new(size, true); a.set_const(2.0);
        let mut b = levelset_new(size, true); b.set_const(-3.0); b.set(0, 0, 0, 5.0);
        a.join_levelset(&b);
        assert_eq!(a[(1, 1, 1)], -3.0); assert_eq!(a[(0, 0, 0)], 2.0);
        a.subtract_levelset(&b, None, 0);
        assert_eq!(a[(1, 1, 1)], 3.0);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY); flags.set(0, 0, 0, TYPE_OBSTACLE);
        let mut phi = levelset_new(size, true);
        phi.set_const(1.0); phi.set(1, 1, 1, -1.0); phi.set(0, 0, 0, -1.0); phi.set(2, 2, 2, -2000.0);
        flags.update_from_levelset(&phi);
        assert_eq!(flags[(1, 1, 1)], TYPE_FLUID);
        assert_eq!(flags[(0, 0, 0)], TYPE_OBSTACLE);
        assert_eq!(flags[(2, 2, 2)], TYPE_EMPTY);
        assert_eq!(flags[(0, 1, 0)], TYPE_EMPTY);
    }
    #[test] fn reinit_sdf() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        for k in 3..6 { for j in 3..6 { for i in 3..6 { flags.set(i, j, k, TYPE_FLUID); } } }
        let mut phi = levelset_new(size, true);
        phi.init_from_flags(&flags, false);
        phi.reinit_marching(&flags, 4.0, None, false, true, TYPE_OBSTACLE);
        assert!(phi[(4, 4, 4)] < 0.0, "{}", phi[(4, 4, 4)]);
        assert!(phi[(5, 4, 4)] < 0.0 && phi[(5, 4, 4)] >= -2.0, "{}", phi[(5, 4, 4)]);
        assert!(phi[(6, 4, 4)] >= 0.0 && phi[(6, 4, 4)] <= 2.0, "{}", phi[(6, 4, 4)]);
        assert!(phi[(1, 4, 4)] > 0.0 && phi[(1, 4, 4)] <= 2.5, "{}", phi[(1, 4, 4)]);
    }
    #[test] fn fill_holes_cases() {
        let size = Vec3i::new(9, 9, 9);
        let mut phi = levelset_new(size, true);
        phi.set_const(-1.0);
        phi.set(4, 4, 4, 2.0);
        phi.fill_holes(10, 1);
        assert_eq!(phi[(4, 4, 4)], -0.5);
        let mut phi2 = levelset_new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 { phi2.set(i, j, k, if i < 4 { -1.0 } else { 3.0 }); } } }
        phi2.fill_holes(10, 1);
        assert_eq!(phi2[(5, 4, 4)], 3.0);
        assert_eq!(phi2[(8, 4, 4)], 3.0);
    }
}