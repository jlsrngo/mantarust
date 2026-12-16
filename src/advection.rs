
use crate::general::{clamp as scalar_clamp, Error};
use crate::grid::{cell_type::*, FlagGrid, Grid, GridCellType, RealGrid, VecGrid};
use crate::interpol::CubicCell;
use crate::kernel;
use crate::vectorbase::{Real, Vec3, Vec3i};

pub trait MacVal: Clone + Default + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> + std::ops::Mul<Real, Output = Self> {}
impl MacVal for Real {}
impl MacVal for Vec3 {}

fn interior_cell(i: i32, j: i32, k: i32, sx: i32, sy: i32, sz: i32, is_3d: bool) -> bool {
    i >= 1 && i < sx - 1 && j >= 1 && j < sy - 1 && if is_3d { k >= 1 && k < sz - 1 } else { k == 0 }
}

fn fill_interior<T: Clone + Send, F: Fn(i32, i32, i32) -> Result<T, Error> + Sync>(dst: &mut Grid<T>, f: &F) -> Result<(), Error> {
    let (sx, sy, sz, is3) = (dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.is_3d());
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        dst.data_mut().par_iter_mut().enumerate().for_each(|(idx, slot)| {
            if err.lock().unwrap().is_some() { return; }
            let idx = idx as i32;
            let i = idx % sx;
            let rem = idx / sx;
            let j = rem % sy;
            let k = rem / sy;
            if !interior_cell(i, j, k, sx, sy, sz, is3) { return; }
            match f(i, j, k) {
                Ok(v) => *slot = v,
                Err(e) => {
                    let mut g = err.lock().unwrap();
                    if g.is_none() { *g = Some(e.to_string()); }
                }
            }
        });
        if let Some(m) = err.into_inner().unwrap() { return Err(Error::new(m)); }
        return Ok(());
    }
    #[cfg(not(feature = "parallel"))]
    {
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
            dst.set(i, j, k, f(i, j, k)?);
        }
        Ok(())
    }
}

pub fn semi_lagrange<T: CubicCell + Clone + Send + Sync>(vel: &VecGrid, dst: &mut Grid<T>, src: &Grid<T>, dt: Real, order_space: i32, order_trace: i32) -> Result<(), Error> {
    let cell = |i: i32, j: i32, k: i32| -> Result<T, Error> {
        let p0 = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
        let pos = match order_trace {
            1 => p0 - vel.get_centered(i, j, k) * dt,
            2 => {
                let p1 = p0 - vel.get_centered(i, j, k) * dt * 0.5;
                p0 - vel.mac_get_interpolated(p1) * dt
            }
            _ => return Err(Error::new(format!("Unknown backtracing order {}", order_trace))),
        };
        src.get_interpolated_hi(pos, order_space)
    };
    fill_interior(dst, &cell)
}

pub fn semi_lagrange_mac(vel: &VecGrid, dst: &mut VecGrid, src: &VecGrid, dt: Real, order_space: i32, order_trace: i32) -> Result<(), Error> {
    let cell = |i: i32, j: i32, k: i32| -> Result<Vec3, Error> {
        let p0 = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
        let v = match order_trace {
            1 => Vec3::new(
                src.mac_get_interpolated_component(0, p0 - vel.get_at_mac_x(i, j, k) * dt, order_space)?,
                src.mac_get_interpolated_component(1, p0 - vel.get_at_mac_y(i, j, k) * dt, order_space)?,
                src.mac_get_interpolated_component(2, p0 - vel.get_at_mac_z(i, j, k) * dt, order_space)?),
            2 => {
                let xp0 = Vec3::new(i as Real, j as Real + 0.5, k as Real + 0.5);
                let xp1 = xp0 - src.get_at_mac_x(i, j, k) * dt * 0.5;
                let xp2 = p0 - src.mac_get_interpolated(xp1) * dt;
                let yp0 = Vec3::new(i as Real + 0.5, j as Real, k as Real + 0.5);
                let yp1 = yp0 - src.get_at_mac_y(i, j, k) * dt * 0.5;
                let yp2 = p0 - src.mac_get_interpolated(yp1) * dt;
                let zp0 = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real);
                let zp1 = zp0 - src.get_at_mac_z(i, j, k) * dt * 0.5;
                let zp2 = p0 - src.mac_get_interpolated(zp1) * dt;
                Vec3::new(
                    src.mac_get_interpolated_component(0, xp2, order_space)?,
                    src.mac_get_interpolated_component(1, yp2, order_space)?,
                    src.mac_get_interpolated_component(2, zp2, order_space)?)
            }
            _ => return Err(Error::new(format!("Unknown backtracing order {}", order_trace))),
        };
        Ok(v)
    };
    fill_interior(dst, &cell)
}

pub fn maccormack_correct<T: MacVal + Send + Sync>(flags: &FlagGrid, dst: &mut Grid<T>, old: &Grid<T>, fwd: &Grid<T>, bwd: &Grid<T>, strength: Real) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        dst.data_mut().par_iter_mut().enumerate().for_each(|(idx, slot)| {
            let mut v = fwd.data()[idx].clone();
            if flags.is_fluid_idx(idx as crate::general::IndexInt) {
                v = v + (old.data()[idx].clone() - bwd.data()[idx].clone()) * (strength * 0.5);
            }
            *slot = v;
        });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    for idx in 0..dst.len() {
        let mut v = fwd.data()[idx].clone();
        if flags.is_fluid_idx(idx as crate::general::IndexInt) {
            v = v + (old.data()[idx].clone() - bwd.data()[idx].clone()) * (strength * 0.5);
        }
        dst.data_mut()[idx] = v;
    }
}

pub fn maccormack_correct_mac(flags: &FlagGrid, dst: &mut VecGrid, old: &VecGrid, fwd: &VecGrid, bwd: &VecGrid, strength: Real, is_mac: bool) {
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let (sx, sy, sz, is3) = (dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.is_3d());
        dst.data_mut().par_iter_mut().enumerate().for_each(|(idx, slot)| {
            let idx = idx as i32;
            let i = idx % sx;
            let rem = idx / sx;
            let j = rem % sy;
            let k = rem / sy;
            let _ = sz;
            let mut skip = [false; 3];
            if !flags.is_fluid(i, j, k) { skip = [true; 3]; }
            if is_mac {
                if i > 0 && !flags.is_fluid(i - 1, j, k) { skip[0] = true; }
                if j > 0 && !flags.is_fluid(i, j - 1, k) { skip[1] = true; }
                if k > 0 && !flags.is_fluid(i, j, k - 1) { skip[1] = skip[1]; skip[2] = true; }
            }
            let (o, f, b) = (old.get(i, j, k), fwd.get(i, j, k), bwd.get(i, j, k));
            let mut dst_c = *f;
            if !skip[0] { dst_c.x = f.x + strength * 0.5 * (o.x - b.x); }
            if !skip[1] { dst_c.y = f.y + strength * 0.5 * (o.y - b.y); }
            if !skip[2] { dst_c.z = f.z + strength * 0.5 * (o.z - b.z); }
            *slot = dst_c;
        });
        return;
    }
    let (sx, sy, sz, is3) = (dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut skip = [false; 3];
        if !flags.is_fluid(i, j, k) { skip = [true; 3]; }
        if is_mac {
            if i > 0 && !flags.is_fluid(i - 1, j, k) { skip[0] = true; }
            if j > 0 && !flags.is_fluid(i, j - 1, k) { skip[1] = true; }
            if k > 0 && !flags.is_fluid(i, j, k - 1) { skip[1] = skip[1]; skip[2] = true; }
        }
        let (o, f, b) = (old.get(i, j, k), fwd.get(i, j, k), bwd.get(i, j, k));
        let mut dst_c = *f;
        if !skip[0] { dst_c.x = f.x + strength * 0.5 * (o.x - b.x); }
        if !skip[1] { dst_c.y = f.y + strength * 0.5 * (o.y - b.y); }
        if !skip[2] { dst_c.z = f.z + strength * 0.5 * (o.z - b.z); }
        dst.set(i, j, k, dst_c);
    }
}

pub trait ClampVal: Clone {
    fn init_minmax() -> (Self, Self);
    fn update_minmax(&mut self, maxv: &mut Self, val: &Self);
    fn clamp_to(&self, minv: &Self, maxv: &Self) -> Self;
    fn out_of_range(&self, minv: &Self, maxv: &Self) -> bool;
}
impl ClampVal for Real {
    fn init_minmax() -> (Self, Self) { (Real::MAX, -Real::MAX) }
    fn update_minmax(&mut self, maxv: &mut Self, val: &Self) { if *val < *self { *self = *val; } if *val > *maxv { *maxv = *val; } }
    fn clamp_to(&self, minv: &Self, maxv: &Self) -> Self { scalar_clamp(*self, *minv, *maxv) }
    fn out_of_range(&self, minv: &Self, maxv: &Self) -> bool { *self < *minv || *self > *maxv }
}
impl ClampVal for Vec3 {
    fn init_minmax() -> (Self, Self) { (Vec3::splat(Real::MAX), Vec3::splat(-Real::MAX)) }
    fn update_minmax(&mut self, maxv: &mut Self, val: &Self) {
        self.x.update_minmax(&mut maxv.x, &val.x);
        self.y.update_minmax(&mut maxv.y, &val.y);
        self.z.update_minmax(&mut maxv.z, &val.z);
    }
    fn clamp_to(&self, minv: &Self, maxv: &Self) -> Self { crate::vectorbase::clamp_vec3(*self, *minv, *maxv) }
    fn out_of_range(&self, minv: &Self, maxv: &Self) -> bool {
        crate::vectorbase::norm_square(*self - *minv) >= 0.0 && (self.x < minv.x || self.x > maxv.x || self.y < minv.y || self.y > maxv.y || self.z < minv.z || self.z > maxv.z)
    }
}

fn check_flag_flat(flags: &FlagGrid, i: i32, j: i32, k: i32) -> bool {
    let idx = flags.base().index(i, j, k);
    if idx < 0 || idx as usize >= flags.len() { return false; }
    flags.data()[idx as usize] & (TYPE_FLUID | TYPE_EMPTY) != 0
}
fn orig_get<T: Clone + Default>(orig: &Grid<T>, i: i32, j: i32, k: i32) -> T {
    let idx = orig.base().index(i, j, k);
    if idx < 0 || idx as usize >= orig.len() { T::default() }
    else { orig.data()[idx as usize].clone() }
}

pub fn do_clamp_component<T: ClampVal + Default>(grid_upper: Vec3i, flags: &FlagGrid, dst: T, orig: &Grid<T>, fwd: T, pos: Vec3, vel: Vec3, clamp_mode: i32) -> T {
    let (mut minv, mut maxv) = T::init_minmax();
    let mut have_fl = false;
    let mut positions = [Vec3i::ZERO, Vec3i::ZERO];
    let mut num_pos = 1;
    positions[0] = Vec3i::new((pos.x - vel.x) as i32, (pos.y - vel.y) as i32, (pos.z - vel.z) as i32);
    if clamp_mode == 1 {
        num_pos = 2;
        positions[1] = Vec3i::new((pos.x + vel.x) as i32, (pos.y + vel.y) as i32, (pos.z + vel.z) as i32);
    }
    for l in 0..num_pos {
        let curr = positions[l as usize];
        let i0 = curr.x.clamp(0, grid_upper.x - 1);
        let j0 = curr.y.clamp(0, grid_upper.y - 1);
        let k0 = curr.z.clamp(0, if orig.is_3d() { grid_upper.z - 1 } else { 1 });
        let (i1, j1, k1) = (i0 + 1, j0 + 1, if orig.is_3d() { k0 + 1 } else { k0 });
        for (ii, jj, kk) in [(i0, j0, k0), (i1, j0, k0), (i0, j1, k0), (i1, j1, k0)] {
            if check_flag_flat(flags, ii, jj, kk) {
                let v = orig_get(orig, ii, jj, kk);
                minv.update_minmax(&mut maxv, &v);
                have_fl = true;
            }
        }
        if orig.is_3d() {
            for (ii, jj, kk) in [(i0, j0, k1), (i1, j0, k1), (i0, j1, k1), (i1, j1, k1)] {
                if check_flag_flat(flags, ii, jj, kk) {
                    let v = orig_get(orig, ii, jj, kk);
                    minv.update_minmax(&mut maxv, &v);
                    have_fl = true;
                }
            }
        }
    }
    if !have_fl { return fwd; }
    if clamp_mode == 1 {
        dst.clamp_to(&minv, &maxv)
    } else if dst.out_of_range(&minv, &maxv) {
        fwd
    } else {
        dst
    }
}

pub fn do_clamp_component_mac(c: usize, flags: &FlagGrid, grid_upper: Vec3i, dst: Real, orig: &VecGrid, fwd: Real, pos: Vec3, vel: Vec3, clamp_mode: i32) -> Real {
    let (mut minv, mut maxv) = (Real::MAX, -Real::MAX);
    let mut positions = [Vec3i::ZERO, Vec3i::ZERO];
    let mut num_pos = 1;
    positions[0] = Vec3i::new((pos.x - vel.x) as i32, (pos.y - vel.y) as i32, (pos.z - vel.z) as i32);
    if clamp_mode == 1 {
        num_pos = 2;
        positions[1] = Vec3i::new((pos.x + vel.x) as i32, (pos.y + vel.y) as i32, (pos.z + vel.z) as i32);
    }
    let opos = Vec3i::new(pos.x as i32, pos.y as i32, pos.z as i32);
    let mut nbpos = opos;
    nbpos[c] -= 1;
    if clamp_mode == 2 && !(check_flag_flat(flags, opos.x, opos.y, opos.z) && check_flag_flat(flags, nbpos.x, nbpos.y, nbpos.z)) {
        return fwd;
    }
    for l in 0..num_pos {
        let curr = positions[l as usize];
        let i0 = curr.x.clamp(0, grid_upper.x - 1);
        let j0 = curr.y.clamp(0, grid_upper.y - 1);
        let k0 = curr.z.clamp(0, if orig.is_3d() { grid_upper.z - 1 } else { 0 });
        let (i1, j1, k1) = (i0 + 1, j0 + 1, if orig.is_3d() { k0 + 1 } else { k0 });
        let upd = |minv: &mut Real, maxv: &mut Real, v: Real| {
            if v < *minv { *minv = v; }
            if v > *maxv { *maxv = v; }
        };
        for (ii, jj, kk) in [(i0, j0, k0), (i1, j0, k0), (i0, j1, k0), (i1, j1, k0)] {
            upd(&mut minv, &mut maxv, orig_get(orig, ii, jj, kk)[c]);
        }
        if orig.is_3d() {
            for (ii, jj, kk) in [(i0, j0, k1), (i1, j0, k1), (i0, j1, k1), (i1, j1, k1)] {
                upd(&mut minv, &mut maxv, orig_get(orig, ii, jj, kk)[c]);
            }
        }
    }
    if clamp_mode == 1 {
        scalar_clamp(dst, minv, maxv)
    } else if dst < minv || dst > maxv {
        fwd
    } else {
        dst
    }
}

pub fn maccormack_clamp<T: ClampVal + Default + Send + Sync>(flags: &FlagGrid, vel: &VecGrid, dst: &mut Grid<T>, orig: &Grid<T>, fwd: &Grid<T>, dt: Real, clamp_mode: i32) {
    #[cfg(feature = "parallel")]
    {
        let grid_upper = flags.get_size() - Vec3i::splat(1);
        let snapshot = dst.clone();
        let cell = |i: i32, j: i32, k: i32| -> Result<T, Error> {
            let center_vel = vel.get_centered(i, j, k);
            let mut dval = do_clamp_component(grid_upper, flags, snapshot.get(i, j, k).clone(), orig, fwd.get(i, j, k).clone(),
                Vec3::new(i as Real, j as Real, k as Real), center_vel * dt, clamp_mode);
            if clamp_mode == 1 {
                let base = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
                let pf = base - center_vel * dt;
                let pb = base + center_vel * dt;
                let pos_fwd = Vec3i::new(pf.x as i32, pf.y as i32, pf.z as i32);
                let pos_bwd = Vec3i::new(pb.x as i32, pb.y as i32, pb.z as i32);
                if pos_fwd.x < 0 || pos_fwd.y < 0 || pos_fwd.z < 0
                    || pos_bwd.x < 0 || pos_bwd.y < 0 || pos_bwd.z < 0
                    || pos_fwd.x > grid_upper.x || pos_fwd.y > grid_upper.y || ((pos_fwd.z > grid_upper.z) && flags.is_3d())
                    || pos_bwd.x > grid_upper.x || pos_bwd.y > grid_upper.y || ((pos_bwd.z > grid_upper.z) && flags.is_3d())
                    || flags.is_obstacle_pos(pos_fwd) || flags.is_obstacle_pos(pos_bwd) {
                    dval = fwd.get(i, j, k).clone();
                }
            }
            Ok(dval)
        };
        let _ = fill_interior(dst, &cell);
        return;
    }
    let (sx, sy, sz, is3) = (dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.is_3d());
    let grid_upper = flags.get_size() - Vec3i::splat(1);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let center_vel = vel.get_centered(i, j, k);
        let mut dval = do_clamp_component(grid_upper, flags, dst.get(i, j, k).clone(), orig, fwd.get(i, j, k).clone(),
            Vec3::new(i as Real, j as Real, k as Real), center_vel * dt, clamp_mode);
        if clamp_mode == 1 {
            let base = Vec3::new(i as Real + 0.5, j as Real + 0.5, k as Real + 0.5);
            let pf = base - center_vel * dt;
            let pb = base + center_vel * dt;
            let pos_fwd = Vec3i::new(pf.x as i32, pf.y as i32, pf.z as i32);
            let pos_bwd = Vec3i::new(pb.x as i32, pb.y as i32, pb.z as i32);
            if pos_fwd.x < 0 || pos_fwd.y < 0 || pos_fwd.z < 0
                || pos_bwd.x < 0 || pos_bwd.y < 0 || pos_bwd.z < 0
                || pos_fwd.x > grid_upper.x || pos_fwd.y > grid_upper.y || ((pos_fwd.z > grid_upper.z) && flags.is_3d())
                || pos_bwd.x > grid_upper.x || pos_bwd.y > grid_upper.y || ((pos_bwd.z > grid_upper.z) && flags.is_3d())
                || flags.is_obstacle_pos(pos_fwd) || flags.is_obstacle_pos(pos_bwd) {
                dval = fwd.get(i, j, k).clone();
            }
        }
        dst.set(i, j, k, dval);
    }
}

pub fn maccormack_clamp_mac(flags: &FlagGrid, vel: &VecGrid, dst: &mut VecGrid, orig: &VecGrid, fwd: &VecGrid, dt: Real, clamp_mode: i32) {
    #[cfg(feature = "parallel")]
    {
        let grid_upper = flags.get_size() - Vec3i::splat(1);
        let snapshot = dst.clone();
        let cell = |i: i32, j: i32, k: i32| -> Result<Vec3, Error> {
            let pos = Vec3::new(i as Real, j as Real, k as Real);
            let mut dval = *snapshot.get(i, j, k);
            let dfwd = *fwd.get(i, j, k);
            dval.x = do_clamp_component_mac(0, flags, grid_upper, dval.x, orig, dfwd.x, pos, vel.get_at_mac_x(i, j, k) * dt, clamp_mode);
            dval.y = do_clamp_component_mac(1, flags, grid_upper, dval.y, orig, dfwd.y, pos, vel.get_at_mac_y(i, j, k) * dt, clamp_mode);
            if flags.is_3d() {
                dval.z = do_clamp_component_mac(2, flags, grid_upper, dval.z, orig, dfwd.z, pos, vel.get_at_mac_z(i, j, k) * dt, clamp_mode);
            }
            Ok(dval)
        };
        let _ = fill_interior(dst, &cell);
        return;
    }
    let (sx, sy, sz, is3) = (dst.get_size_x(), dst.get_size_y(), dst.get_size_z(), dst.is_3d());
    let grid_upper = flags.get_size() - Vec3i::splat(1);
    for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
        let pos = Vec3::new(i as Real, j as Real, k as Real);
        let mut dval = *dst.get(i, j, k);
        let dfwd = *fwd.get(i, j, k);
        dval.x = do_clamp_component_mac(0, flags, grid_upper, dval.x, orig, dfwd.x, pos, vel.get_at_mac_x(i, j, k) * dt, clamp_mode);
        dval.y = do_clamp_component_mac(1, flags, grid_upper, dval.y, orig, dfwd.y, pos, vel.get_at_mac_y(i, j, k) * dt, clamp_mode);
        if flags.is_3d() {
            dval.z = do_clamp_component_mac(2, flags, grid_upper, dval.z, orig, dfwd.z, pos, vel.get_at_mac_z(i, j, k) * dt, clamp_mode);
        }
        dst.set(i, j, k, dval);
    }
}

pub fn get_bulk_vel(flags: &FlagGrid, vel: &VecGrid, i: i32, j: i32, k: i32) -> Vec3 {
    let mut avg = Vec3::ZERO;
    let mut count = 0i32;
    let size = 1;
    let nmax = if flags.is_3d() { size } else { 0 };
    for n in -nmax..=nmax {
        for m in -size..=size {
            for l in -size..=size {
                if flags.is_in_bounds(Vec3i::new(i + l, j + m, k + n)) && (flags.is_fluid(i + l, j + m, k + n) || flags.is_outflow(i + l, j + m, k + n)) {
                    avg += *vel.get(i + l, j + m, k + n);
                    count += 1;
                }
            }
        }
    }
    if count > 0 { avg / count as Real } else { avg }
}

pub fn extrapolate_vel_convective_bc(flags: &FlagGrid, vel: &VecGrid, vel_dst: &mut VecGrid, vel_prev: &VecGrid, time_step: Real) {
    let (sx, sy, sz, is3) = (flags.get_size_x(), flags.get_size_y(), flags.get_size_z(), flags.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if !flags.is_outflow(i, j, k) { continue; }
        let bulk_vel = get_bulk_vel(flags, vel, i, j, k);
        let dim = if is3 { 3 } else { 2 };
        let cur = Vec3i::new(i, j, k);
        let mut cnt = 0i32;
        for c in 0..dim {
            let (mut low, mut up) = (cur, cur);
            let (mut fl_low, mut fl_up) = (cur, cur);
            let factor = time_step * (1.0 as Real).max(bulk_vel[c]);
            low[c] = cur[c] - 1; fl_low[c] = cur[c] - 1;
            up[c] = cur[c] + 1; fl_up[c] = cur[c] + 1;
            for _d in 0..2 {
                let from_lower = flags.is_in_bounds(fl_low) && flags.is_fluid_pos(fl_low);
                let from_upper = flags.is_in_bounds(fl_up) && flags.is_fluid_pos(fl_up);
                if from_lower || from_upper {
                    if from_lower {
                        let add = (*vel.get(i, j, k) - *vel_prev.get(i, j, k)) / factor + *vel.get_pos(low);
                        *vel_dst.get_mut(i, j, k) += add;
                        cnt += 1;
                    }
                    if from_upper {
                        let add = (*vel.get(i, j, k) - *vel_prev.get(i, j, k)) / factor + *vel.get_pos(up);
                        *vel_dst.get_mut(i, j, k) += add;
                        cnt += 1;
                    }
                    break;
                }
                fl_low[c] -= 1;
                fl_up[c] += 1;
            }
        }
        if cnt > 0 {
            let cell = vel_dst.get_mut(i, j, k);
            *cell /= cnt as Real;
        }
    }
}

pub fn apply_outflow_bc(flags: &FlagGrid, vel: &mut VecGrid, vel_prev: &VecGrid, time_step: Real) {
    let mut vel_dst = VecGrid::mac_new(vel.get_size(), vel.is_3d());
    extrapolate_vel_convective_bc(flags, vel, &mut vel_dst, vel_prev, (1.0 as Real).max(time_step * 4.0));
    let (sx, sy, sz, is3) = (vel.get_size_x(), vel.get_size_y(), vel.get_size_z(), vel.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_outflow(i, j, k) {
            let v = *vel_dst.get(i, j, k);
            vel.set(i, j, k, v);
        }
    }
}

pub fn reset_phi_in_obs(flags: &FlagGrid, sdf: &mut RealGrid) {
    let (sx, sy, sz, is3) = (sdf.get_size_x(), sdf.get_size_y(), sdf.get_size_z(), sdf.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        if flags.is_obstacle(i, j, k) && *sdf.get(i, j, k) < 0.0 {
            sdf.set(i, j, k, 0.1);
        }
    }
}

pub fn advect_semi_lagrange<T: CubicCell + MacVal + ClampVal + Default + GridCellType + Send + Sync>(flags: &FlagGrid, vel: &VecGrid, grid: &mut Grid<T>, order: i32, strength: Real, order_space: i32, clamp_mode: i32, order_trace: i32, dt: Real) -> Result<(), Error> {
    if order != 1 && order != 2 {
        return Err(Error::new("AdvectSemiLagrange: Only order 1 (regular SL) and 2 (MacCormack) supported"));
    }
    let mut fwd = Grid::new(grid.get_size(), grid.is_3d());
    semi_lagrange(vel, &mut fwd, grid, dt, order_space, order_trace)?;
    if order == 1 {
        grid.swap(&mut fwd)?;
    } else {
        let orig = grid.clone();
        let mut bwd = Grid::new(grid.get_size(), grid.is_3d());
        semi_lagrange(vel, &mut bwd, &fwd, -dt, order_space, order_trace)?;
        let mut new_grid = Grid::new(grid.get_size(), grid.is_3d());
        maccormack_correct(flags, &mut new_grid, &orig, &fwd, &bwd, strength);
        maccormack_clamp(flags, vel, &mut new_grid, &orig, &fwd, dt, clamp_mode);
        grid.swap(&mut new_grid)?;
    }
    Ok(())
}

pub fn advect_semi_lagrange_mac(flags: &FlagGrid, vel: &VecGrid, grid: &mut VecGrid, order: i32, strength: Real, order_space: i32, clamp_mode: i32, order_trace: i32, dt: Real) -> Result<(), Error> {
    if order != 1 && order != 2 {
        return Err(Error::new("AdvectSemiLagrange: Only order 1 (regular SL) and 2 (MacCormack) supported"));
    }
    let mut fwd = VecGrid::mac_new(grid.get_size(), grid.is_3d());
    semi_lagrange_mac(vel, &mut fwd, grid, dt, order_space, order_trace)?;
    if order_space != 1 {
        crate::deb_msg!(1, "Warning higher order for MAC grids not yet implemented...");
    }
    if order == 1 {
        let orig = grid.clone();
        apply_outflow_bc(flags, &mut fwd, &orig, dt);
        grid.swap(&mut fwd)?;
    } else {
        let orig = grid.clone();
        let mut bwd = VecGrid::mac_new(grid.get_size(), grid.is_3d());
        semi_lagrange_mac(vel, &mut bwd, &fwd, -dt, order_space, order_trace)?;
        let mut new_grid = VecGrid::mac_new(grid.get_size(), grid.is_3d());
        maccormack_correct_mac(flags, &mut new_grid, &orig, &fwd, &bwd, strength, true);
        maccormack_clamp_mac(flags, vel, &mut new_grid, &orig, &fwd, dt, clamp_mode);
        apply_outflow_bc(flags, &mut new_grid, &orig, dt);
        grid.swap(&mut new_grid)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn const_vel(size: Vec3i, v: Vec3) -> VecGrid {
        let mut g = VecGrid::mac_new(size, size.z > 1);
        g.set_const(v);
        g
    }
    #[test] fn advect_linear() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let vel = const_vel(size, Vec3::new(1.0, 0.0, 0.0));
        let mut src = RealGrid::new(size, true);
        for k in 0..9 { for j in 0..9 { for i in 0..9 { src.set(i, j, k, i as Real); } } }
        let mut dst = src.clone();
        advect_semi_lagrange(&flags, &vel, &mut dst, 1, 1.0, 1, 2, 1, 0.5).unwrap();
        assert!((dst[(4, 4, 4)] - 3.5).abs() < 1e-5, "{}", dst[(4, 4, 4)]);
        let mut dst2 = src.clone();
        advect_semi_lagrange(&flags, &vel, &mut dst2, 2, 1.0, 1, 1, 1, 0.5).unwrap();
        assert!((dst2[(4, 4, 4)] - 3.5).abs() < 1e-5, "{}", dst2[(4, 4, 4)]);
        let mut dst3 = src.clone();
        advect_semi_lagrange(&flags, &vel, &mut dst3, 2, 1.0, 1, 1, 2, 0.5).unwrap();
        assert!((dst3[(4, 4, 4)] - 3.5).abs() < 1e-4, "{}", dst3[(4, 4, 4)]);
        assert!(advect_semi_lagrange(&flags, &vel, &mut dst3, 3, 1.0, 1, 1, 1, 0.5).is_err());
        assert!(advect_semi_lagrange(&flags, &vel, &mut dst3, 1, 1.0, 1, 1, 9, 0.5).is_err());
    }
    #[test] fn advect_mac_and_outflow() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let vel = const_vel(size, Vec3::new(1.0, 2.0, 0.0));
        let mut mac = const_vel(size, Vec3::new(3.0, 4.0, 5.0));
        advect_semi_lagrange_mac(&flags, &vel, &mut mac, 1, 1.0, 1, 2, 1, 0.25).unwrap();
        assert!((mac[(4, 4, 4)].x - 3.0).abs() < 1e-5);
        let mut mac2 = const_vel(size, Vec3::new(3.0, 4.0, 5.0));
        advect_semi_lagrange_mac(&flags, &vel, &mut mac2, 2, 1.0, 1, 1, 1, 0.25).unwrap();
        assert!((mac2[(4, 4, 4)].y - 4.0).abs() < 1e-5);
        let mut flags2 = FlagGrid::flag_new(size, true);
        flags2.set_const(TYPE_FLUID);
        for k in 0..9 { for j in 0..9 { flags2.set(8, j, k, TYPE_OUTFLOW); } }
        let mut v2 = const_vel(size, Vec3::new(2.0, 0.0, 0.0));
        let vprev = const_vel(size, Vec3::new(1.0, 0.0, 0.0));
        apply_outflow_bc(&flags2, &mut v2, &vprev, 0.1);
        assert!(v2[(8, 4, 4)].x.is_finite());
        let mut sdf = RealGrid::new(size, true);
        sdf.set_const(-1.0);
        flags2.set(4, 4, 4, TYPE_OBSTACLE);
        reset_phi_in_obs(&flags2, &mut sdf);
        assert_eq!(sdf[(4, 4, 4)], 0.1);
        assert_eq!(sdf[(3, 3, 3)], -1.0);
    }
}
