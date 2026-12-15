//! Port of upstream source/fastmarch.h + fastmarch.cpp.
//! Template TDIR (-1 In / +1 Out) -> runtime tdir; heap entry classes ->
//! one entry type with Ord mirroring both operator< definitions.
//! FmValueTransport* classes -> transp_touch_* free functions (borrowed
//! grids instead of stored pointers). LevelsetGrid binding arrives at
//! roadmap step 10; here the marching field is a plain RealGrid.
//! Flat neighbor semantics of extrapolateIntoBnd (later axis assignments
//! overwrite earlier ones, then divide by count) are kept faithful.

use crate::general::Error;
use crate::grid::{FlagGrid, Grid, RealGrid, VecGrid};
use crate::interpol::InterpCell;
use crate::kernel;
use crate::vectorbase::{dot, normalize, Real, Vec3, Vec3i};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Upstream InvalidTime().
pub const INVALID_TIME: Real = -1000.0;
/// Upstream InvtOffset().
pub const INVT_OFFSET: Real = 500.0;
/// Upstream FlagInited.
pub const FLAG_INITED: i32 = 1;
/// Upstream FlagIsOnHeap.
pub const FLAG_IS_ON_HEAP: i32 = 2;

/// Upstream fmInterpolateNeighbors (weights order +x,-x,+y,-y,+z,-z).
pub fn fm_interpolate_neighbors<T: InterpCell>(grid: &Grid<T>, x: i32, y: i32, z: i32, weights: &[Real; 6]) -> T {
    let mut val = T::default();
    if weights[0] > 0.0 { val = val.add_cell(grid.get(x + 1, y, z).mul_real(weights[0])); }
    if weights[1] > 0.0 { val = val.add_cell(grid.get(x - 1, y, z).mul_real(weights[1])); }
    if weights[2] > 0.0 { val = val.add_cell(grid.get(x, y + 1, z).mul_real(weights[2])); }
    if weights[3] > 0.0 { val = val.add_cell(grid.get(x, y - 1, z).mul_real(weights[3])); }
    if grid.is_3d() {
        if weights[4] > 0.0 { val = val.add_cell(grid.get(x, y, z + 1).mul_real(weights[4])); }
        if weights[5] > 0.0 { val = val.add_cell(grid.get(x, y, z - 1).mul_real(weights[5])); }
    }
    val
}

/// Upstream FmValueTransportScalar::transpTouch.
pub fn transp_touch_scalar(val: &mut RealGrid, flags: &FlagGrid, x: i32, y: i32, z: i32, weights: &[Real; 6]) {
    if !flags.is_empty_cell(x, y, z) { return; }
    let v = fm_interpolate_neighbors(val, x, y, z, weights);
    val.set(x, y, z, v);
}

/// Upstream FmValueTransportVec3::transpTouch.
pub fn transp_touch_vec3(val: &mut VecGrid, flags: &FlagGrid, x: i32, y: i32, z: i32, weights: &[Real; 6]) {
    if !flags.is_empty_cell(x, y, z) { return; }
    let v = fm_interpolate_neighbors(val, x, y, z, weights);
    if flags.is_empty_cell(x - 1, y, z) { val.get_mut(x, y, z).x = v.x; }
    if flags.is_empty_cell(x, y - 1, z) { val.get_mut(x, y, z).y = v.y; }
    if val.is_3d() && flags.is_empty_cell(x, y, z - 1) { val.get_mut(x, y, z).z = v.z; }
}

/// Heap entry (upstream FmHeapEntryIn/Out; direction set by FastMarch tdir).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FmHeapEntry { pub p: Vec3i, pub time: Real, pub out_dir: bool }
impl FmHeapEntry {
    /// Upstream COMP::compare.
    pub fn compare(x: Real, y: Real, out_dir: bool) -> bool { if out_dir { x > y } else { x < y } }
}
impl Eq for FmHeapEntry {}
impl PartialOrd for FmHeapEntry { fn partial_cmp(&self, o: &Self) -> Option<Ordering> { Some(self.cmp(o)) } }
impl Ord for FmHeapEntry {
    fn cmp(&self, o: &Self) -> Ordering {
        // Ties (both classes): larger z/y/x is "less" upstream.
        let tc = if self.out_dir { o.time.partial_cmp(&self.time).unwrap_or(Ordering::Equal) } else { self.time.partial_cmp(&o.time).unwrap_or(Ordering::Equal) };
        if tc != Ordering::Equal { return tc; }
        if self.p.z != o.p.z { return o.p.z.cmp(&self.p.z); }
        if self.p.y != o.p.y { return o.p.y.cmp(&self.p.y); }
        o.p.x.cmp(&self.p.x)
    }
}

/// Upstream template<class T,int TDIR> class FastMarch (owned refs via lifetimes).
pub struct FastMarch<'a> {
    levelset: &'a mut RealGrid,
    flags: &'a FlagGrid,
    fm_flags: &'a mut Grid<i32>,
    vel_transport: Option<&'a mut VecGrid>,
    max_time: Real,
    tdir: i32,
    heap: BinaryHeap<FmHeapEntry>,
    weights: [Real; 6],
}
impl<'a> FastMarch<'a> {
    /// Upstream constructor; mMaxTime = maxTime * TDIR.
    pub fn new(flags: &'a FlagGrid, fm_flags: &'a mut Grid<i32>, levelset: &'a mut RealGrid, max_time: Real, tdir: i32, vel_transport: Option<&'a mut VecGrid>) -> Self {
        Self { levelset, flags, fm_flags, vel_transport, max_time: max_time * tdir as Real, tdir, heap: BinaryHeap::new(), weights: [0.0; 6] }
    }
    pub fn is_invalid(&self, v: Real) -> bool { v <= INVALID_TIME }
    pub fn phi2time(&self, phival: Real) -> Real { (phival - INVALID_TIME + INVT_OFFSET) * -1.0 }
    pub fn time2phi(&self, tval: Real) -> Real { INVALID_TIME - INVT_OFFSET - tval }
    fn compare(&self, x: Real, y: Real) -> bool { FmHeapEntry::compare(x, y, self.tdir > 0) }
    fn idx(&self, p: Vec3i) -> usize { self.levelset.base().index(p.x, p.y, p.z) as usize }

    fn calc_weights(&mut self, c: usize, okcnt: &mut i32, invcnt: &mut i32, v: &mut [Real; 3], idx: Vec3i) -> Real {
        let mut plus = idx; plus[c] += 1;
        let mut minus = idx; minus[c] -= 1;
        self.weights[c * 2] = 0.0; self.weights[c * 2 + 1] = 0.0;
        if *self.fm_flags.get_pos(plus) == FLAG_INITED {
            let val = *self.levelset.get_pos(plus);
            v[*okcnt as usize] = val; *okcnt += 1;
            self.weights[c * 2] = 1.0;
            val
        } else if *self.fm_flags.get_pos(minus) == FLAG_INITED {
            let val = *self.levelset.get_pos(minus);
            v[*okcnt as usize] = val; *okcnt += 1;
            self.weights[c * 2 + 1] = 1.0;
            val
        } else {
            *invcnt += 1;
            0.0
        }
    }
    fn normalize_weights(&mut self) {
        let norm: Real = self.weights.iter().sum();
        let norm = 1.0 / norm;
        for w in self.weights.iter_mut() { *w *= norm; }
    }

    /// Upstream calculateDistance (Err mirrors errMsg "Invalid invcnt").
    pub fn calculate_distance(&mut self, idx: Vec3i) -> Result<Real, Error> {
        let (mut okcnt, mut invcnt) = (0i32, 0i32);
        let mut v = [0.0f32; 3];
        let a_val = self.calc_weights(0, &mut okcnt, &mut invcnt, &mut v, idx);
        let b_val = self.calc_weights(1, &mut okcnt, &mut invcnt, &mut v, idx);
        let c_val = if self.levelset.is_3d() {
            self.calc_weights(2, &mut okcnt, &mut invcnt, &mut v, idx)
        } else {
            invcnt += 1; self.weights[4] = 0.0; self.weights[5] = 0.0; 0.0
        };
        let tdir = self.tdir as Real;
        let ret = match invcnt {
            0 => {
                let (ca, cb, cc) = (v[0], v[1], v[2]);
                let csqrt = (-2.0 * (ca * ca + cb * cb - cb * cc + cc * cc - ca * (cb + cc)) + 3.0).max(0.0);
                let r = 0.333333 * (ca + cb + cc + tdir * csqrt.sqrt());
                self.weights[0] *= (r - ca).abs(); self.weights[1] *= (r - ca).abs();
                self.weights[2] *= (r - cb).abs(); self.weights[3] *= (r - cb).abs();
                self.weights[4] *= (r - cc).abs(); self.weights[5] *= (r - cc).abs();
                self.normalize_weights();
                r
            }
            1 => {
                let csqrt = (2.0 - (v[1] - v[0]) * (v[1] - v[0])).max(0.0);
                let r = 0.5 * (v[0] + v[1] + tdir * csqrt.sqrt());
                self.weights[0] *= (r - a_val).abs(); self.weights[1] *= (r - a_val).abs();
                self.weights[2] *= (r - b_val).abs(); self.weights[3] *= (r - b_val).abs();
                self.weights[4] *= (r - c_val).abs(); self.weights[5] *= (r - c_val).abs();
                self.normalize_weights();
                r
            }
            2 => v[0] + tdir,
            _ => return Err(Error::new("FastMarch :: Invalid invcnt")),
        };
        Ok(ret)
    }

    /// Upstream addToList(p, src).
    pub fn add_to_list(&mut self, p: Vec3i, src: Vec3i) {
        if !self.levelset.is_in_bounds_bnd(p, 1) { return; }
        let idx = self.idx(p);
        if self.fm_flags.data()[idx] == FLAG_INITED { return; }
        let srct = *self.levelset.get_pos(src);
        if self.compare(srct, self.max_time) { return; }
        let ttime = match self.calculate_distance(p) { Ok(v) => v, Err(_) => return };
        let mut found = false;
        let oldt = self.levelset.data()[idx];
        if self.fm_flags.data()[idx] == FLAG_IS_ON_HEAP {
            found = true;
            if self.compare(ttime, oldt) { return; }
        }
        self.fm_flags.data_mut()[idx] = FLAG_IS_ON_HEAP;
        self.levelset.data_mut()[idx] = ttime;
        if let Some(vel) = self.vel_transport.as_deref_mut() {
            let weights = self.weights;
            transp_touch_vec3(vel, self.flags, p.x, p.y, p.z, &weights);
        }
        if !found {
            self.heap.push(FmHeapEntry { p, time: self.levelset.data()[idx], out_dir: self.tdir > 0 });
        }
    }

    /// Read accessors for seeding loops in levelset reinit (levelset.cpp).
    pub fn phi_at(&self, p: Vec3i) -> Real { *self.levelset.get_pos(p) }
    pub fn fm_flag_at(&self, p: Vec3i) -> i32 { *self.fm_flags.get_pos(p) }
    pub fn set_fm_flag(&mut self, p: Vec3i, v: i32) { self.fm_flags.set(p.x, p.y, p.z, v); }
    /// Upstream isAtInterface<inward> (levelset.cpp helper).
    pub fn is_at_interface(&self, inward: bool, p: Vec3i) -> bool {
        const NB: [(i32, i32, i32); 6] = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)];
        let max = if self.levelset.is_3d() { 6 } else { 4 };
        for nb in 0..max {
            let (dx, dy, dz) = NB[nb];
            let pn = Vec3i::new(p.x + dx, p.y + dy, p.z + dz);
            if !self.fm_flags.is_in_bounds(pn) { continue; }
            if self.fm_flag_at(pn) != FLAG_INITED { continue; }
            let v = self.phi_at(pn);
            if (inward && v >= 0.0) || (!inward && v < 0.0) { return true; }
        }
        false
    }

    /// Recover the borrowed grids (levelset reinit sequencing).
    pub fn into_parts(self) -> (&'a mut RealGrid, &'a mut Grid<i32>) { (self.levelset, self.fm_flags) }

    /// Upstream performMarching().
    pub fn perform_marching(&mut self) -> Result<(), Error> {
        while let Some(ce) = self.heap.pop() {
            let p = ce.p;
            self.fm_flags.set(p.x, p.y, p.z, FLAG_INITED);
            self.add_to_list(Vec3i::new(p.x - 1, p.y, p.z), p);
            self.add_to_list(Vec3i::new(p.x + 1, p.y, p.z), p);
            self.add_to_list(Vec3i::new(p.x, p.y - 1, p.z), p);
            self.add_to_list(Vec3i::new(p.x, p.y + 1, p.z), p);
            if self.levelset.is_3d() {
                self.add_to_list(Vec3i::new(p.x, p.y, p.z - 1), p);
                self.add_to_list(Vec3i::new(p.x, p.y, p.z + 1), p);
            }
        }
        set_levelset_boundaries(self.levelset);
        Ok(())
    }
}

/// Upstream SetLevelsetBoundaries kernel (sequential, full grid).
pub fn set_levelset_boundaries(phi: &mut RealGrid) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if i == 0 { let v = *phi.get(1, j, k); phi.set(i, j, k, v); }
        if i == sx - 1 { let v = *phi.get(sx - 2, j, k); phi.set(i, j, k, v); }
        if j == 0 { let v = *phi.get(i, 1, k); phi.set(i, j, k, v); }
        if j == sy - 1 { let v = *phi.get(i, sy - 2, k); phi.set(i, j, k, v); }
        if is3 && k == 0 { let v = *phi.get(i, j, 1); phi.set(i, j, k, v); }
        if is3 && k == sz - 1 { let v = *phi.get(i, j, sz - 2); phi.set(i, j, k, v); }
    }
}

/// Upstream getNormal (clamped central differences; 2D z-difference is 0).
pub fn get_normal(data: &RealGrid, i0: i32, j0: i32, k0: i32) -> Vec3 {
    let (mut i, mut j, mut k) = (i0, j0, k0);
    if i > data.get_size_x() - 2 { i = data.get_size_x() - 2; }
    if i < 1 { i = 1; }
    if j > data.get_size_y() - 2 { j = data.get_size_y() - 2; }
    if j < 1 { j = 1; }
    let kd = if data.is_3d() {
        if k > data.get_size_z() - 2 { k = data.get_size_z() - 2; }
        if k < 1 { k = 1; }
        1
    } else { 0 };
    Vec3::new(
        data.get(i + 1, j, k) - data.get(i - 1, j, k),
        data.get(i, j + 1, k) - data.get(i, j - 1, k),
        data.get(i, j, k + kd) - data.get(i, j, k - kd))
}

/// Upstream knUnprojectNormalComp (bnd=1).
pub fn kn_unproject_normal_comp(_flags: &FlagGrid, vel: &mut VecGrid, phi: &RealGrid, max_dist: Real) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *phi.get(i, j, k) > 0.0 || *phi.get(i, j, k) < -max_dist { continue; }
        let n = get_normal(phi, i, j, k);
        let v = *vel.get(i, j, k);
        if dot(n, v) < 0.0 {
            let mut nn = n;
            normalize(&mut nn);
            let l = dot(nn, v);
            vel.set(i, j, k, v - nn * l);
        }
    }
}

const NB6: [(i32, i32, i32); 6] = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)];

fn extrapolate_mac_step(vel: &mut VecGrid, tmp: &Grid<i32>, tmp_mut: &mut Grid<i32>, d: i32, c: usize) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    let dim = if is3 { 3 } else { 2 };
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *tmp.get(i, j, k) != 0 { continue; }
        let mut nbs = 0i32;
        let mut avg = 0.0f32;
        for n in 0..2 * dim {
            let (dx, dy, dz) = NB6[n as usize];
            if *tmp.get(i + dx, j + dy, k + dz) == d {
                avg += vel.get(i + dx, j + dy, k + dz)[c];
                nbs += 1;
            }
        }
        if nbs > 0 {
            tmp_mut.set(i, j, k, d + 1);
            vel.get_mut(i, j, k)[c] = avg / nbs as Real;
        }
    }
}

/// Upstream knExtrapolateIntoBnd (bnd=0; later axes overwrite, then /count — faithful).
pub fn kn_extrapolate_into_bnd(flags: &FlagGrid, vel: &mut VecGrid, vel_tmp: &VecGrid) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut v = Vec3::ZERO;
        let mut c = 0i32;
        let is_obs = flags.is_obstacle(i, j, k);
        if i == 0 {
            v = *vel_tmp.get(i + 1, j, k);
            if is_obs && v.x < 0.0 { v.x = 0.0; }
            c += 1;
        } else if i == sx - 1 {
            v = *vel_tmp.get(i - 1, j, k);
            if is_obs && v.x > 0.0 { v.x = 0.0; }
            c += 1;
        }
        if j == 0 {
            v = *vel_tmp.get(i, j + 1, k);
            if is_obs && v.y < 0.0 { v.y = 0.0; }
            c += 1;
        } else if j == sy - 1 {
            v = *vel_tmp.get(i, j - 1, k);
            if is_obs && v.y > 0.0 { v.y = 0.0; }
            c += 1;
        }
        if is3 {
            if k == 0 {
                v = *vel_tmp.get(i, j, k + 1);
                if is_obs && v.z < 0.0 { v.z = 0.0; }
                c += 1;
            } else if k == sz - 1 {
                v = *vel_tmp.get(i, j, k - 1);
                if is_obs && v.z > 0.0 { v.z = 0.0; }
                c += 1;
            }
        }
        if c > 0 { vel.set(i, j, k, v / c as Real); }
    }
}

/// Upstream extrapolateMACSimple(flags, vel, distance=4, phiObs, intoObs).
pub fn extrapolate_mac_simple(flags: &FlagGrid, vel: &mut VecGrid, distance: i32, phi_obs: Option<&RealGrid>, into_obs: bool) {
    let size = flags.get_size();
    let dim = if flags.is_3d() { 3 } else { 2 };
    let mut tmp = Grid::<i32>::new(size, flags.is_3d());
    for c in 0..dim {
        let mut dir = Vec3i::ZERO; dir[c] = 1;
        tmp.clear();
        for (i, j, k) in kernel::for_ijk_bnd(size.x, size.y, size.z, flags.is_3d(), 1) {
            let p = Vec3i::new(i, j, k);
            let pm = Vec3i::new(i - dir.x, j - dir.y, k - dir.z);
            let mark = if !into_obs {
                flags.is_fluid_pos(p) || flags.is_fluid_pos(pm)
            } else {
                (flags.is_fluid_pos(p) || flags.is_fluid_pos(pm)) && !flags.is_obstacle_pos(p) && !flags.is_obstacle_pos(pm)
            };
            if mark { tmp.set(i, j, k, 1); }
        }
        for d in 1..1 + distance {
            // kernel reads/writes the same tmp grid; split via clone-per-step semantics of upstream sequential kernel:
            let snapshot = tmp.clone();
            extrapolate_mac_step(vel, &snapshot, &mut tmp, d, c as usize);
        }
    }
    if let Some(phi) = phi_obs {
        kn_unproject_normal_comp(flags, vel, phi, distance as Real);
    }
    let vel_tmp = vel.clone();
    kn_extrapolate_into_bnd(flags, vel, &vel_tmp);
}

/// Upstream extrapolateMACFromWeight(vel, weight, distance=2) (weight destroyed).
pub fn extrapolate_mac_from_weight(vel: &mut VecGrid, weight: &mut VecGrid, distance: i32) {
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    let dim = if is3 { 3 } else { 2 };
    for c in 0..dim {
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
            if weight.get(i, j, k)[c] > 0.0 { weight.get_mut(i, j, k)[c] = 1.0; }
        }
        for d in 1..1 + distance {
            let dim2 = dim;
            for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
                if weight.get(i, j, k)[c] != 0.0 { continue; }
                let mut nbs = 0i32;
                let mut avg = 0.0f32;
                for n in 0..2 * dim2 {
                    let (dx, dy, dz) = NB6[n as usize];
                    if weight.get(i + dx, j + dy, k + dz)[c] == d as Real {
                        avg += vel.get(i + dx, j + dy, k + dz)[c];
                        nbs += 1;
                    }
                }
                if nbs > 0 {
                    weight.get_mut(i, j, k)[c] = (d + 1) as Real;
                    vel.get_mut(i, j, k)[c] = avg / nbs as Real;
                }
            }
        }
    }
}

fn ls_mark_layer<T>(grid: &Grid<T>, tmp: &mut Grid<i32>, inside: bool, mark: impl Fn(&T) -> bool) {
    let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
    let dim = if is3 { 3 } else { 2 };
    let _ = inside;
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if mark(grid.get(i, j, k)) { tmp.set(i, j, k, 1); }
    }
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *tmp.get(i, j, k) != 0 { continue; }
        for n in 0..2 * dim {
            let (dx, dy, dz) = NB6[n as usize];
            if *tmp.get(i + dx, j + dy, k + dz) == 1 {
                tmp.set(i, j, k, 2);
                break;
            }
        }
    }
}
fn ls_extrapolate_steps_real(phi: &mut RealGrid, tmp: &mut Grid<i32>, distance: i32, direction: Real) {
    let (sx, sy, sz, is3) = (phi.get_size_x(), phi.get_size_y(), phi.get_size_z(), phi.is_3d());
    let dim = if is3 { 3 } else { 2 };
    for d in 2..1 + distance {
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
            if *tmp.get(i, j, k) != 0 { continue; }
            let mut nbs = 0i32;
            let mut avg = 0.0f32;
            for n in 0..2 * dim {
                let (dx, dy, dz) = NB6[n as usize];
                if *tmp.get(i + dx, j + dy, k + dz) == d {
                    avg += phi.get(i + dx, j + dy, k + dz);
                    nbs += 1;
                }
            }
            if nbs > 0 {
                tmp.set(i, j, k, d + 1);
                phi.set(i, j, k, avg / nbs as Real + direction);
            }
        }
    }
    let rem = direction * (distance + 2) as Real;
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *tmp.get(i, j, k) == 0 { phi.set(i, j, k, rem); }
    }
}

/// Upstream extrapolateLsSimple(phi, distance=4, inside=false).
pub fn extrapolate_ls_simple(phi: &mut RealGrid, distance: i32, inside: bool) {
    let mut tmp = Grid::<i32>::new(phi.get_size(), phi.is_3d());
    tmp.clear();
    let direction = if inside {
        ls_mark_layer(phi, &mut tmp, true, |v| *v > 0.0);
        -1.0
    } else {
        ls_mark_layer(phi, &mut tmp, false, |v| *v < 0.0);
        1.0
    };
    ls_extrapolate_steps_real(phi, &mut tmp, distance, direction);
}

/// Upstream extrapolateVec3Simple(vel, phi, distance=4, inside=false).
pub fn extrapolate_vec3_simple(vel: &mut VecGrid, phi: &RealGrid, distance: i32, inside: bool) {
    let mut tmp = Grid::<i32>::new(phi.get_size(), phi.is_3d());
    tmp.clear();
    if inside {
        ls_mark_layer(phi, &mut tmp, true, |v| *v > 0.0);
    } else {
        ls_mark_layer(phi, &mut tmp, false, |v| *v < 0.0);
    }
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    let dim = if is3 { 3 } else { 2 };
    for d in 2..1 + distance {
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
            if *tmp.get(i, j, k) != 0 { continue; }
            let mut nbs = 0i32;
            let mut avg = Vec3::ZERO;
            for n in 0..2 * dim {
                let (dx, dy, dz) = NB6[n as usize];
                if *tmp.get(i + dx, j + dy, k + dz) == d {
                    avg += *vel.get(i + dx, j + dy, k + dz);
                    nbs += 1;
                }
            }
            if nbs > 0 {
                tmp.set(i, j, k, d + 1);
                vel.set(i, j, k, avg / nbs as Real);
            }
        }
    }
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        if *tmp.get(i, j, k) == 0 { vel.set(i, j, k, Vec3::ZERO); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    #[test] fn heap_order() {
        let mut h = BinaryHeap::new();
        h.push(FmHeapEntry { p: Vec3i::new(1, 0, 0), time: 5.0, out_dir: true });
        h.push(FmHeapEntry { p: Vec3i::new(2, 0, 0), time: 3.0, out_dir: true });
        h.push(FmHeapEntry { p: Vec3i::new(3, 0, 0), time: 4.0, out_dir: true });
        assert_eq!(h.pop().unwrap().time, 3.0); // Out: smallest first
        let mut h2 = BinaryHeap::new();
        for t in [5.0f32, 3.0, 4.0] { h2.push(FmHeapEntry { p: Vec3i::new(0, 0, 0), time: t, out_dir: false }); }
        assert_eq!(h2.pop().unwrap().time, 5.0); // In: largest first
    }
    #[test] fn marching_in_and_out() {
        let size = Vec3i::new(7, 7, 7);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        // inside march (TDIR=-1): seed phi=-1 at center
        let mut phi = RealGrid::new(size, true);
        phi.set_const(99.0); phi.set(3, 3, 3, -1.0);
        let mut fmflags = Grid::<i32>::new(size, true);
        fmflags.set(3, 3, 3, FLAG_INITED);
        let mut fm = FastMarch::new(&flags, &mut fmflags, &mut phi, 2.5, -1, None);
        assert!(fm.phi2time(0.0) < 0.0);
        assert_eq!(fm.time2phi(fm.phi2time(2.0)), 2.0);
        fm.add_to_list(Vec3i::new(4, 3, 3), Vec3i::new(3, 3, 3));
        fm.perform_marching().unwrap();
        assert!(fm.is_invalid(-2000.0));
        drop(fm);
        assert!((phi[(4, 3, 3)] + 2.0).abs() < 1e-6, "{}", phi[(4, 3, 3)]);
        assert!(phi[(5, 3, 3)] <= -2.0, "{}", phi[(5, 3, 3)]);
        // outside march (TDIR=+1): seed phi=1
        let mut phi2 = RealGrid::new(size, true);
        phi2.set_const(-99.0); phi2.set(3, 3, 3, 1.0);
        let mut ff2 = Grid::<i32>::new(size, true);
        ff2.set(3, 3, 3, FLAG_INITED);
        let mut fm2 = FastMarch::new(&flags, &mut ff2, &mut phi2, 2.5, 1, None);
        fm2.add_to_list(Vec3i::new(3, 4, 3), Vec3i::new(3, 3, 3));
        fm2.perform_marching().unwrap();
        assert!((phi2[(3, 4, 3)] - 2.0).abs() < 1e-6, "{}", phi2[(3, 4, 3)]);
    }
    #[test] fn transport_and_boundaries() {
        let size = Vec3i::new(5, 5, 5);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        let mut val = RealGrid::new(size, true);
        val.set_const(3.0);
        transp_touch_scalar(&mut val, &flags, 2, 2, 2, &[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(val[(2, 2, 2)], 3.0);
        flags.set(2, 2, 2, TYPE_FLUID);
        val.set(2, 2, 2, 7.0);
        transp_touch_scalar(&mut val, &flags, 2, 2, 2, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(val[(2, 2, 2)], 7.0); // non-empty: untouched
        let mut phi = RealGrid::new(size, true);
        for k in 0..5 { for j in 0..5 { for i in 0..5 { phi.set(i, j, k, i as Real); } } }
        set_levelset_boundaries(&mut phi);
        assert_eq!(phi[(0, 2, 2)], 1.0);
        assert_eq!(phi[(4, 2, 2)], 3.0);
        let n = get_normal(&phi, 2, 2, 2);
        assert!((n.x - 2.0).abs() < 1e-6);
    }
    #[test] fn extrapolate_ls_and_mac() {
        let size = Vec3i::new(7, 7, 7);
        let mut phi = RealGrid::new(size, true);
        for k in 0..7 { for j in 0..7 { for i in 0..7 { phi.set(i, j, k, if i < 3 { -1.0 } else { 5.0 }); } } }
        extrapolate_ls_simple(&mut phi, 4, false);
        assert_eq!(phi[(3, 3, 3)], 5.0); // first outside layer keeps its value
        assert_eq!(phi[(4, 3, 3)], 6.0); // avg(5)+direction(1)
        assert_eq!(phi[(5, 5, 5)], 7.0); // reached at d=3: avg(6)+direction(1)
        assert_eq!(phi[(6, 3, 3)], 5.0); // boundary index 6 not processed (bnd=1)
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_EMPTY);
        for k in 1..6 { for j in 1..6 { for i in 1..3 { flags.set(i, j, k, TYPE_FLUID); } } }
        let mut vel = VecGrid::new(size, true);
        for k in 1..6 { for j in 1..6 { for i in 1..4 { vel.set(i, j, k, Vec3::new(2.0, 0.0, 0.0)); } } }
        extrapolate_mac_simple(&flags, &mut vel, 2, None, false);
        assert!((vel[(4, 3, 3)].x - 2.0).abs() < 1e-6, "{:?}", vel[(4, 3, 3)]);
        assert!(vel.data().iter().all(|v| v.is_valid()));
    }
}