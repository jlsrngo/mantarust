//! Port of upstream source/particle.h + particle.cpp.
//! ParticleBase/ParticleSystem templates -> one owned ParticleSystem<S>
//! struct (S: PartLike). save/load (uni/vdb/gz) deferred to fileio step.
//! projectOutside uses a fresh RandomStream(3123984) per call (upstream
//! keeps a static stream across calls).

use crate::general::{clamp as scalar_clamp, Error, IndexInt, SafeDivide};
use crate::grid::{FlagGrid, Grid, RealGrid, VecGrid};
use crate::integrator::{integrate_point_set, ParticleLike};
use crate::mesh::MdataTypeTag;
use crate::randomstream::RandomStream;
use crate::vectorbase::{clamp_vec3, normalize, Real, Vec3, Vec3i};

/// Upstream ParticleBase::SystemType.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SystemType { Base = 0, Particle = 1, Vortex = 2, Filament = 3, Flip = 4, Turbulence = 5, Index = 6 }
impl SystemType { pub const fn as_i32(self) -> i32 { self as i32 } }

/// Upstream ParticleBase::ParticleStatus bits.
pub const PNONE: i32 = 0;
pub const PNEW: i32 = 1 << 0;
pub const PSPRAY: i32 = 1 << 1;
pub const PBUBBLE: i32 = 1 << 2;
pub const PFOAM: i32 = 1 << 3;
pub const PTRACER: i32 = 1 << 4;
pub const PDELETE: i32 = 1 << 10;
pub const PINVALID: i32 = 1 << 30;
/// Upstream DELETE_PART compression chunk divisor.
pub const DELETE_PART: i64 = 20;

/// Particle element requirements (upstream: at least flag+pos fields).
pub trait PartLike: ParticleLike + Clone + Default {
    fn flag_part(&self) -> i32;
    fn set_flag_part(&mut self, f: i32);
    fn system_type() -> i32;
}

/// Upstream struct BasicParticleData.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BasicParticleData {
    pub pos: Vec3,
    pub flag: i32,
}
impl BasicParticleData {
    pub fn new(p: Vec3) -> Self { Self { pos: p, flag: 0 } }
}
impl ParticleLike for BasicParticleData {
    fn pos(&self) -> Vec3 { self.pos }
    fn set_pos(&mut self, p: Vec3) { self.pos = p; }
}
impl PartLike for BasicParticleData {
    fn flag_part(&self) -> i32 { self.flag }
    fn set_flag_part(&mut self, f: i32) { self.flag = f; }
    fn system_type() -> i32 { SystemType::Particle.as_i32() }
}

/// Upstream struct ParticleIndexData (pos/flag are statics upstream; unused).
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleIndexData {
    pub source_index: IndexInt,
}
impl ParticleLike for ParticleIndexData {
    fn pos(&self) -> Vec3 { Vec3::ZERO }
    fn set_pos(&mut self, _p: Vec3) {}
}
impl PartLike for ParticleIndexData {
    fn flag_part(&self) -> i32 { 0 }
    fn set_flag_part(&mut self, _f: i32) {}
    fn system_type() -> i32 { SystemType::Index.as_i32() }
}

/// Upstream ParticleDataBase interface.
pub trait ParticleDataBase {
    fn add_entry(&mut self);
    fn resize_pdata(&mut self, s: usize);
    fn copy_value_slow(&mut self, from: usize, to: usize);
    fn get_type_pdata(&self) -> i32;
    fn size_pdata(&self) -> usize;
    fn clone_box_pdata(&self) -> Box<dyn ParticleDataBase>;
    fn init_new_value(&mut self, idx: usize, pos: Vec3);
    fn entry_string(&self, i: usize) -> String;
}

/// Upstream template<class T> class ParticleDataImpl.
#[derive(Debug, Clone)]
pub struct ParticleDataImpl<T> {
    pub data: Vec<T>,
    source: Option<Grid<T>>,
    source_is_mac: bool,
}
impl<T: Clone + Default> ParticleDataImpl<T> {
    pub fn new() -> Self { Self { data: Vec::new(), source: None, source_is_mac: false } }
    pub fn from_data(data: Vec<T>) -> Self { Self { data, source: None, source_is_mac: false } }
    pub fn size(&self) -> usize { self.data.len() }
    pub fn get(&self, idx: usize) -> &T { &self.data[idx] }
    pub fn get_mut(&mut self, idx: usize) -> &mut T { &mut self.data[idx] }
    pub fn set(&mut self, idx: usize, val: T) { self.data[idx] = val; }
    pub fn clear_zero(&mut self) { for v in self.data.iter_mut() { *v = T::default(); } }
    pub fn set_const(&mut self, s: T) { for v in self.data.iter_mut() { *v = s.clone(); } }
    pub fn set_const_range(&mut self, s: T, begin: i32, end: i32) {
        for i in begin..end { self.data[i as usize] = s.clone(); }
    }
    pub fn copy_from(&mut self, a: &ParticleDataImpl<T>) -> Result<(), Error> {
        if a.data.len() != self.data.len() {
            return Err(Error::new(format!("different pdata size {} vs {}", a.data.len(), self.data.len())));
        }
        self.data.clone_from(&a.data);
        Ok(())
    }
    pub fn set_const_int_flag(&mut self, s: T, t: &ParticleDataImpl<i32>, flag: i32) {
        for (i, tv) in t.data.iter().enumerate() {
            if *tv & flag != 0 && i < self.data.len() { self.data[i] = s.clone(); }
        }
    }
    pub fn print_pdata(&self, start: i32, stop: i32, print_index: bool) -> String where T: std::fmt::Display {
        let s = if start > 0 { start } else { 0 };
        let e = if stop > 0 { stop } else { self.data.len() as i32 };
        let s = s.clamp(0, self.data.len() as i32) as usize;
        let e = e.clamp(0, self.data.len() as i32) as usize;
        let mut out = String::new();
        for i in s..e {
            if print_index { out += &format!("{}: ", i); }
            out += &format!("{} \n", self.data[i]);
        }
        out
    }
}
impl<T: Clone + Default> Default for ParticleDataImpl<T> { fn default() -> Self { Self::new() } }

impl<T: Clone + Default + MdataTypeTag + std::fmt::Display + 'static> ParticleDataBase for ParticleDataImpl<T> {
    fn add_entry(&mut self) { self.data.push(T::default()); }
    fn resize_pdata(&mut self, s: usize) { self.data.resize(s, T::default()); }
    fn copy_value_slow(&mut self, from: usize, to: usize) { let v = self.data[from].clone(); self.data[to] = v; }
    fn get_type_pdata(&self) -> i32 { T::TYPE }
    fn size_pdata(&self) -> usize { self.data.len() }
    fn clone_box_pdata(&self) -> Box<dyn ParticleDataBase> { Box::new(self.clone()) }
    fn init_new_value(&mut self, idx: usize, _pos: Vec3) { if idx < self.data.len() { self.data[idx] = T::default(); } }
    fn entry_string(&self, i: usize) -> String { format!("{}", self.data[i]) }
}

impl ParticleDataImpl<Real> {
    pub fn set_source(&mut self, grid: &RealGrid, is_mac: bool) { self.source = Some(grid.clone()); self.source_is_mac = is_mac; let _ = is_mac; }
    pub fn init_new_value_source(&mut self, idx: usize, pos: Vec3) {
        self.data[idx] = match &self.source { None => 0.0, Some(g) => g.get_interpolated(pos) };
    }
    pub fn add(&mut self, a: &ParticleDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += o; } }
    pub fn sub(&mut self, a: &ParticleDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v -= o; } }
    pub fn add_const(&mut self, s: Real) { for v in self.data.iter_mut() { *v += s; } }
    pub fn add_scaled(&mut self, a: &ParticleDataImpl<Real>, factor: Real) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += o * factor; } }
    pub fn mult(&mut self, a: &ParticleDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v *= o; } }
    pub fn mult_const(&mut self, s: Real) { for v in self.data.iter_mut() { *v *= s; } }
    pub fn safe_div(&mut self, a: &ParticleDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v = v.safe_divide(*o); } }
    pub fn clamp(&mut self, vmin: Real, vmax: Real) { for v in self.data.iter_mut() { *v = scalar_clamp(*v, vmin, vmax); } }
    pub fn clamp_min(&mut self, vmin: Real) { for v in self.data.iter_mut() { *v = (*v).max(vmin); } }
    pub fn clamp_max(&mut self, vmax: Real) { for v in self.data.iter_mut() { *v = (*v).min(vmax); } }
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(-f32::MAX, f32::max) }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(f32::MAX, f32::min) }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
    pub fn sum_flagged(&self, t: Option<&ParticleDataImpl<i32>>, itype: i32) -> Real {
        let mut s = 0.0f32;
        for (i, v) in self.data.iter().enumerate() {
            if let Some(tt) = t { if tt.data[i] & itype == 0 { continue; } }
            s += v;
        }
        s
    }
    pub fn sum_square(&self) -> Real { self.data.iter().map(|v| v * v).sum() }
    pub fn sum_magnitude(&self) -> Real { self.data.iter().map(|v| v.abs()).sum() }
}
impl ParticleDataImpl<Vec3> {
    pub fn set_source(&mut self, grid: &VecGrid, is_mac: bool) { self.source = Some(grid.clone()); self.source_is_mac = is_mac; }
    pub fn init_new_value_source(&mut self, idx: usize, pos: Vec3) {
        self.data[idx] = match &self.source {
            None => Vec3::ZERO,
            Some(g) => if self.source_is_mac { g.mac_get_interpolated(pos) } else { g.get_interpolated(pos) },
        };
    }
    pub fn add(&mut self, a: &ParticleDataImpl<Vec3>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += *o; } }
    pub fn sub(&mut self, a: &ParticleDataImpl<Vec3>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v -= *o; } }
    pub fn add_const(&mut self, s: Vec3) { for v in self.data.iter_mut() { *v += s; } }
    pub fn add_scaled(&mut self, a: &ParticleDataImpl<Vec3>, factor: Vec3) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += *o * factor; } }
    pub fn mult(&mut self, a: &ParticleDataImpl<Vec3>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v *= *o; } }
    pub fn mult_const(&mut self, s: Vec3) { for v in self.data.iter_mut() { *v *= s; } }
    pub fn safe_div(&mut self, a: &ParticleDataImpl<Vec3>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v = crate::vectorbase::safe_divide_vec3(*v, *o); } }
    pub fn clamp(&mut self, vmin: Real, vmax: Real) { for v in self.data.iter_mut() { *v = clamp_vec3(*v, Vec3::splat(vmin), Vec3::splat(vmax)); } }
    pub fn clamp_min(&mut self, vmin: Real) { for v in self.data.iter_mut() { *v = crate::vectorbase::vmax(*v, Vec3::splat(vmin)); } }
    pub fn clamp_max(&mut self, vmax: Real) { for v in self.data.iter_mut() { *v = crate::vectorbase::vmin(*v, Vec3::splat(vmax)); } }
    pub fn get_max(&self) -> Real { self.data.iter().map(|v| crate::vectorbase::norm_square(*v)).fold(f32::MIN, f32::max).sqrt() }
    pub fn get_min(&self) -> Real { self.data.iter().map(|v| crate::vectorbase::norm_square(*v)).fold(-f32::MAX, f32::min).sqrt() }
    pub fn get_max_abs(&self) -> Real { self.get_max() }
    pub fn sum_flagged(&self, t: Option<&ParticleDataImpl<i32>>, itype: i32) -> Vec3 {
        let mut s = Vec3::ZERO;
        for (i, v) in self.data.iter().enumerate() {
            if let Some(tt) = t { if tt.data[i] & itype == 0 { continue; } }
            s += *v;
        }
        s
    }
    pub fn sum_square(&self) -> Real { self.data.iter().map(|v| crate::vectorbase::norm_square(*v)).sum() }
    pub fn sum_magnitude(&self) -> Real { self.data.iter().map(|v| crate::vectorbase::norm(*v)).sum() }
}
impl ParticleDataImpl<i32> {
    pub fn add(&mut self, a: &ParticleDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += o; } }
    pub fn sub(&mut self, a: &ParticleDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v -= o; } }
    pub fn add_const(&mut self, s: i32) { for v in self.data.iter_mut() { *v += s; } }
    pub fn add_scaled(&mut self, a: &ParticleDataImpl<i32>, factor: i32) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += *o * factor; } }
    pub fn mult(&mut self, a: &ParticleDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v *= o; } }
    pub fn mult_const(&mut self, s: i32) { for v in self.data.iter_mut() { *v *= s; } }
    pub fn safe_div(&mut self, a: &ParticleDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v = v.safe_divide(*o); } }
    pub fn clamp(&mut self, vmin: Real, vmax: Real) { for v in self.data.iter_mut() { *v = scalar_clamp(*v, vmin as i32, vmax as i32); } }
    pub fn clamp_min(&mut self, vmin: Real) { for v in self.data.iter_mut() { *v = (*v).max(vmin as i32); } }
    pub fn clamp_max(&mut self, vmax: Real) { for v in self.data.iter_mut() { *v = (*v).min(vmax as i32); } }
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(i32::MIN, i32::max) as Real }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(i32::MAX, i32::min) as Real }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
    pub fn sum_flagged(&self, t: Option<&ParticleDataImpl<i32>>, itype: i32) -> i32 {
        let mut s = 0i32;
        for (i, v) in self.data.iter().enumerate() {
            if let Some(tt) = t { if tt.data[i] & itype == 0 { continue; } }
            s += v;
        }
        s
    }
    pub fn sum_square(&self) -> Real { self.data.iter().map(|v| (*v as Real) * (*v as Real)).sum() }
    pub fn sum_magnitude(&self) -> Real { self.data.iter().map(|v| (*v as Real).abs()).sum() }
}

/// Upstream alias ParticleDataImpl<int>.
pub type PdataInt = ParticleDataImpl<i32>;
/// Upstream alias ParticleDataImpl<Real>.
pub type PdataReal = ParticleDataImpl<Real>;
/// Upstream alias ParticleDataImpl<Vec3>.
pub type PdataVec3 = ParticleDataImpl<Vec3>;

/// Upstream countParticles(t, flag) (declared in particle.h).
pub fn count_particles(t: &ParticleDataImpl<i32>, flag: i32) -> i32 {
    t.data.iter().filter(|v| **v & flag != 0).count() as i32
}

/// Upstream template<class S> class ParticleSystem (+ParticleBase fields).
pub struct ParticleSystem<S: PartLike> {
    pub data: Vec<S>,
    deletes: i64,
    delete_chunk: i64,
    buffered_pos: Vec<Vec3>,
    buffered_flag: Vec<i32>,
    pub allow_compress: bool,
    pdata: Vec<Box<dyn ParticleDataBase>>,
    pub name: String,
}
impl<S: PartLike> ParticleSystem<S> {
    pub fn new() -> Self {
        Self { data: Vec::new(), deletes: 0, delete_chunk: 0, buffered_pos: Vec::new(), buffered_flag: Vec::new(), allow_compress: true, pdata: Vec::new(), name: String::new() }
    }
    pub fn size(&self) -> IndexInt { self.data.len() as IndexInt }
    pub fn py_size(&self) -> i32 { self.data.len() as i32 }
    pub fn get(&self, idx: i64) -> &S { &self.data[idx as usize] }
    pub fn get_mut(&mut self, idx: i64) -> &mut S { let i = idx as usize; &mut self.data[i] }
    pub fn get_status(&self, idx: i64) -> i32 { self.data[idx as usize].flag_part() }
    pub fn is_active(&self, idx: i64) -> bool { self.data[idx as usize].flag_part() & PDELETE == 0 }
    pub fn is_spray(&self, idx: i64) -> bool { self.data[idx as usize].flag_part() & PSPRAY != 0 }
    pub fn is_bubble(&self, idx: i64) -> bool { self.data[idx as usize].flag_part() & PBUBBLE != 0 }
    pub fn is_foam(&self, idx: i64) -> bool { self.data[idx as usize].flag_part() & PFOAM != 0 }
    pub fn is_tracer(&self, idx: i64) -> bool { self.data[idx as usize].flag_part() & PTRACER != 0 }
    pub fn set_status(&mut self, idx: i64, status: i32) { self.data[idx as usize].set_flag_part(status); }
    pub fn set_pos(&mut self, idx: i64, pos: Vec3) { self.data[idx as usize].set_pos(pos); }
    pub fn get_pos(&self, idx: i64) -> Vec3 { self.data[idx as usize].pos() }
    pub fn check_part_index(&self, idx: i64) -> Result<(), Error> {
        let my = self.size();
        if idx < 0 || idx > my {
            return Err(Error::new(format!("ParticleBase  size {} : index {} out of bound ", my, idx)));
        }
        Ok(())
    }
    pub fn get_system_type(&self) -> i32 { S::system_type() }

    pub fn add_buffered(&mut self, pos: Vec3, flag: i32) {
        self.buffered_pos.push(pos);
        self.buffered_flag.push(flag);
    }
    pub fn register_pdata_box(&mut self, pd: Box<dyn ParticleDataBase>) { self.pdata.push(pd); }
    pub fn register_pdata_real(&mut self, data: Vec<Real>) { self.pdata.push(Box::new(ParticleDataImpl::<Real>::from_data(data))); }
    pub fn register_pdata_vec3(&mut self, data: Vec<Vec3>) { self.pdata.push(Box::new(ParticleDataImpl::<Vec3>::from_data(data))); }
    pub fn register_pdata_int(&mut self, data: Vec<i32>) { self.pdata.push(Box::new(ParticleDataImpl::<i32>::from_data(data))); }
    pub fn num_pdata(&self) -> usize { self.pdata.len() }
    pub fn pdata(&self, i: usize) -> &dyn ParticleDataBase { &*self.pdata[i] }
    pub fn add_all_pdata(&mut self) { for pd in self.pdata.iter_mut() { pd.add_entry(); } }

    pub fn clear(&mut self) {
        self.delete_chunk = 0;
        self.deletes = 0;
        self.resize_all(0);
    }
    pub fn resize_all(&mut self, newsize: i64) {
        self.data.resize(newsize.max(0) as usize, S::default());
        for pd in self.pdata.iter_mut() { pd.resize_pdata(newsize.max(0) as usize); }
    }
    pub fn add(&mut self, data: S) -> IndexInt {
        self.data.push(data);
        self.delete_chunk = self.data.len() as i64 / DELETE_PART;
        self.add_all_pdata();
        (self.data.len() - 1) as IndexInt
    }
    pub fn kill(&mut self, idx: i64) -> Result<(), Error> {
        if idx < 0 || idx >= self.size() {
            return Err(Error::new("Index out of bounds"));
        }
        let f = self.data[idx as usize].flag_part();
        self.data[idx as usize].set_flag_part(f | PDELETE);
        self.deletes += 1;
        if self.deletes > self.delete_chunk && self.allow_compress {
            self.compress();
        }
        Ok(())
    }
    pub fn do_compress(&mut self) {
        if self.deletes > self.delete_chunk { self.compress(); }
    }
    /// Upstream compress() (swap-with-tail removal).
    pub fn compress(&mut self) {
        let mut next_read = self.data.len() as i64;
        for i in 0..self.data.len() as i64 {
            while self.data[i as usize].flag_part() & PDELETE != 0 {
                next_read -= 1;
                let v = self.data[next_read as usize].clone();
                self.data[i as usize] = v;
                for pd in self.pdata.iter_mut() { pd.copy_value_slow(next_read as usize, i as usize); }
                let f = self.data[next_read as usize].flag_part();
                self.data[next_read as usize].set_flag_part(PINVALID | (f & !PDELETE));
            }
        }
        if next_read < self.data.len() as i64 {
            crate::deb_msg!(1, "Deleted {} particles", self.data.len() as i64 - next_read);
        }
        self.resize_all(next_read);
        self.deletes = 0;
        self.delete_chunk = self.data.len() as i64 / DELETE_PART;
    }
    pub fn insert_buffered_particles(&mut self) {
        for p in self.data.iter_mut() {
            let f = p.flag_part();
            p.set_flag_part(f & !PNEW);
        }
        if self.buffered_pos.is_empty() { return; }
        let mut new_cnt = self.data.len() as i64;
        self.resize_all(new_cnt + self.buffered_pos.len() as i64);
        for i in 0..self.buffered_pos.len() {
            let flag = if !self.buffered_flag.is_empty() { self.buffered_flag[i] } else { 0 };
            let pos = self.buffered_pos[i];
            self.data[new_cnt as usize].set_pos(pos);
            self.data[new_cnt as usize].set_flag_part(PNEW | flag);
            for pd in self.pdata.iter_mut() { pd.init_new_value(new_cnt as usize, pos); }
            new_cnt += 1;
        }
        crate::deb_msg!(2, "Added & initialized {} particles", self.buffered_pos.len());
        self.buffered_pos.clear();
        self.buffered_flag.clear();
    }
    pub fn get_pos_pdata(&self, target: &mut ParticleDataImpl<Vec3>) {
        for i in 0..self.data.len() {
            target.data[i] = self.data[i].pos();
        }
    }
    pub fn set_pos_pdata(&mut self, source: &ParticleDataImpl<Vec3>) {
        for i in 0..self.data.len() {
            let p = source.data[i];
            self.data[i].set_pos(p);
        }
    }
    pub fn transform_positions(&mut self, dim_old: Vec3i, dim_new: Vec3i) {
        let factor = crate::grid::calc_grid_size_factor(dim_new, dim_old);
        for p in self.data.iter_mut() {
            let np = p.pos() * factor;
            p.set_pos(np);
        }
    }
    /// Upstream clone() (compress first if allowed, then deep copy).
    pub fn clone_system(&mut self) -> ParticleSystem<S> {
        if self.allow_compress { self.compress(); }
        ParticleSystem {
            data: self.data.clone(),
            deletes: self.deletes, delete_chunk: self.delete_chunk,
            buffered_pos: self.buffered_pos.clone(), buffered_flag: self.buffered_flag.clone(),
            allow_compress: self.allow_compress,
            pdata: self.pdata.iter().map(|pd| pd.clone_box_pdata()).collect(),
            name: self.name.clone(),
        }
    }
    /// Upstream infoString().
    pub fn info_string(&self) -> String {
        let mut s = format!("ParticleSys '{}'\n-> ", self.name);
        if self.num_pdata() > 0 { s += &format!("pdata: {}", self.num_pdata()); }
        s += &format!("parts: {}", self.size());
        s
    }

    /// Upstream advectInGrid(flags, vel, mode, deleteInObstacle, stopInObstacle, skipNew, ptype, exclude, dt).
    pub fn advect_in_grid(&mut self, flags: &FlagGrid, vel: &VecGrid, mode: i32, delete_in_obstacle: bool, stop_in_obstacle: bool, skip_new: bool, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32, dt: Real) -> Result<(), Error> {
        let pos_old: Vec<Vec3> = if !delete_in_obstacle {
            self.data.iter().map(|p| p.pos()).collect()
        } else { Vec::new() };
        integrate_point_set(&mut self.data, |x: &mut [S]| {
            let mut u = vec![Vec3::ZERO; x.len()];
            for idx in 0..x.len() {
                let excluded = ptype.map(|t| t.data[idx] & exclude != 0).unwrap_or(false);
                if x[idx].flag_part() & PDELETE != 0 || excluded || (skip_new && x[idx].flag_part() & PNEW != 0) {
                    continue;
                }
                let pos = x[idx].pos();
                if (delete_in_obstacle || stop_in_obstacle) && (!flags.is_in_bounds_vec3(pos, 1) || flags.is_obstacle_at(pos)) {
                    if delete_in_obstacle {
                        let f = x[idx].flag_part();
                        x[idx].set_flag_part(f | PDELETE);
                    }
                    continue;
                }
                u[idx] = vel.mac_get_interpolated(pos) * dt;
            }
            u
        }, mode)?;
        if !delete_in_obstacle {
            self.clamp_positions(flags, Some(&pos_old), stop_in_obstacle, ptype, exclude);
        } else {
            for idx in 0..self.data.len() {
                if self.data[idx].flag_part() & PDELETE != 0 { continue; }
                let pos = self.data[idx].pos();
                if !flags.is_in_bounds_vec3(pos, 1) || flags.is_obstacle_at(pos) {
                    let f = self.data[idx].flag_part();
                    self.data[idx].set_flag_part(f | PDELETE);
                }
            }
        }
        Ok(())
    }
    fn clamp_positions(&mut self, flags: &FlagGrid, pos_old: Option<&[Vec3]>, stop_in_obstacle: bool, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
        let fsize = flags.get_size();
        let max_pos = Vec3::new(fsize.x as Real - 1.0, fsize.y as Real - 1.0, fsize.z as Real - 1.0);
        for idx in 0..self.data.len() {
            if self.data[idx].flag_part() & PDELETE != 0 { continue; }
            if ptype.map(|t| t.data[idx] & exclude != 0).unwrap_or(false) {
                if let Some(old) = pos_old { let p = old[idx]; self.data[idx].set_pos(p); }
                continue;
            }
            let mut pos = self.data[idx].pos();
            if !flags.is_in_bounds_vec3(pos, 0) {
                pos = clamp_vec3(pos, Vec3::ZERO, max_pos);
            }
            if stop_in_obstacle && flags.is_obstacle_at(pos) {
                if let Some(old) = pos_old {
                    pos = bisect_backtrace_pos(flags, old[idx], pos);
                }
            }
            self.data[idx].set_pos(pos);
        }
    }
    /// Upstream projectOutside(gradient).
    pub fn project_outside(&mut self, gradient: &VecGrid) {
        let mut rand = RandomStream::new(3123984);
        for idx in 0..self.data.len() {
            if !self.is_active(idx as i64) { continue; }
            let mut p = self.data[idx].pos();
            if gradient.is_in_bounds_vec3(p, 0) {
                let mut n = gradient.get_interpolated(p); // centered grid (upstream Grid<Vec3>::getInterpolated)
                let dist = normalize(&mut n);
                let dx = n * (-dist + 0.1 * (1.0 + rand.get_real()));
                p += dx;
            }
            let jitter = 0.1 * rand.get_vec3();
            let gs = gradient.get_size();
            let hi = Vec3::new(gs.x as Real - 1.0, gs.y as Real - 1.0, gs.z as Real - 1.0) - jitter;
            let lo = Vec3::new(1.0, 1.0, 1.0) + jitter;
            self.data[idx].set_pos(clamp_vec3(p, lo, hi));
        }
    }
    /// Upstream projectOutOfBnd(flags, bnd, plane, ptype, exclude).
    pub fn project_out_of_bnd(&mut self, flags: &FlagGrid, bnd: Real, plane: &str, ptype: Option<&ParticleDataImpl<i32>>, exclude: i32) {
        let mut axis = [false; 6];
        for c in plane.chars() {
            match c {
                'x' => axis[0] = true,
                'X' => axis[1] = true,
                'y' => axis[2] = true,
                'Y' => axis[3] = true,
                'z' => axis[4] = true,
                'Z' => axis[5] = true,
                _ => {}
            }
        }
        for idx in 0..self.data.len() {
            if !self.is_active(idx as i64) { continue; }
            if ptype.map(|t| t.data[idx] & exclude != 0).unwrap_or(false) { continue; }
            let mut pos = self.data[idx].pos();
            if axis[0] { pos.x = pos.x.max(bnd); }
            if axis[1] { pos.x = pos.x.min(flags.get_size_x() as Real - bnd); }
            if axis[2] { pos.y = pos.y.max(bnd); }
            if axis[3] { pos.y = pos.y.min(flags.get_size_y() as Real - bnd); }
            if flags.is_3d() {
                if axis[4] { pos.z = pos.z.max(bnd); }
                if axis[5] { pos.z = pos.z.min(flags.get_size_z() as Real - bnd); }
            }
            self.data[idx].set_pos(pos);
        }
    }
}

/// Upstream bisectBacktracePos helper.
pub fn bisect_backtrace_pos(flags: &FlagGrid, oldp: Vec3, newp: Vec3) -> Vec3 {
    let mut s = 0.0f32;
    for i in 1..5 {
        let ds = 1.0 / (1i32 << i) as Real;
        if !flags.is_obstacle_at(oldp * (1.0 - (s + ds)) + newp * (s + ds)) { s += ds; }
    }
    oldp * (1.0 - s) + newp * s
}

impl ParticleSystem<BasicParticleData> {
    /// Upstream BasicParticleSystem ctor (mAllowCompress=false).
    pub fn basic_new() -> Self {
        let mut s = Self::new();
        s.allow_compress = false;
        s
    }
    pub fn add_particle(&mut self, pos: Vec3) -> IndexInt { self.add(BasicParticleData::new(pos)) }
    /// Upstream printParts (returns string instead of debMsg).
    pub fn print_parts(&self, start: i32, stop: i32, print_index: bool) -> String {
        let s = if start > 0 { start } else { 0 };
        let e = if stop > 0 { stop } else { self.data.len() as i32 };
        let s = s.clamp(0, self.data.len() as i32) as usize;
        let e = e.clamp(0, self.data.len() as i32) as usize;
        let mut out = String::new();
        for i in s..e {
            if print_index { out += &format!("{}: ", i); }
            out += &format!("{} {}\n", self.data[i].pos, self.data[i].flag);
        }
        out
    }
    /// Upstream readParticles(from) with position transform.
    pub fn read_particles(&mut self, from: &ParticleSystem<BasicParticleData>, dim_old: Vec3i, dim_new: Vec3i) {
        self.resize_all(from.size());
        for i in 0..self.data.len() {
            self.data[i] = from.data[i];
        }
        self.transform_positions(dim_old, dim_new);
    }
}

/// Upstream BasicParticleSystem alias.
pub type BasicParticleSystem = ParticleSystem<BasicParticleData>;
/// Upstream ParticleIndexSystem alias.
pub type ParticleIndexSystem = ParticleSystem<ParticleIndexData>;

/// Segment requirements for ConnectedParticleSystem (upstream CON).
pub trait SegLike: Clone + Default {
    fn seg_flag(&self) -> i32;
    fn renumber_seg(&mut self, renumber: &[i64]);
}

/// Upstream template<class DATA,class CON> class ConnectedParticleSystem.
pub struct ConnectedParticleSystem<DATA: PartLike, CON: SegLike> {
    pub base: ParticleSystem<DATA>,
    pub segments: Vec<CON>,
}
impl<DATA: PartLike, CON: SegLike> ConnectedParticleSystem<DATA, CON> {
    pub fn new() -> Self { Self { base: ParticleSystem::new(), segments: Vec::new() } }
    pub fn is_seg_active(&self, i: i32) -> bool { self.segments[i as usize].seg_flag() & PDELETE == 0 }
    pub fn seg_size(&self) -> i32 { self.segments.len() as i32 }
    /// Upstream ConnectedParticleSystem::compress (pdata NOT resized upstream).
    pub fn compress_connected(&mut self) {
        let sz = self.base.size();
        let mut renumber_back = vec![-1i64; sz.max(0) as usize];
        let mut renumber = vec![-1i64; sz.max(0) as usize];
        let mut next_read = sz;
        let mut i = 0i64;
        while i < next_read {
            if self.base.data[i as usize].flag_part() & PDELETE != 0 {
                next_read -= 1;
                let v = self.base.data[next_read as usize].clone();
                self.base.data[i as usize] = v;
                self.base.data[next_read as usize].set_flag_part(0);
                renumber_back[i as usize] = next_read;
            } else {
                renumber_back[i as usize] = i;
            }
            i += 1;
        }
        for j in 0..next_read {
            renumber[renumber_back[j as usize] as usize] = j;
        }
        for seg in self.segments.iter_mut() { seg.renumber_seg(&renumber); }
        self.base.data.resize(next_read.max(0) as usize, DATA::default());
        self.base.deletes = 0;
        self.base.delete_chunk = self.base.size() / DELETE_PART;
    }
    pub fn clone_connected(&mut self) -> ConnectedParticleSystem<DATA, CON> {
        if self.base.allow_compress { self.compress_connected(); }
        ConnectedParticleSystem {
            base: self.base.clone_system(),
            segments: self.segments.clone(),
        }
    }
}
impl<DATA: PartLike, CON: SegLike> Default for ConnectedParticleSystem<DATA, CON> {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    fn mac_const(size: Vec3i, v: Vec3) -> VecGrid {
        let mut g = VecGrid::mac_new(size, size.z > 1);
        g.set_const(v);
        g
    }
    #[test] fn add_kill_compress() {
        let mut s = ParticleSystem::<BasicParticleData>::new();
        for i in 0..5 { s.add_particle(Vec3::new(i as Real, 0.0, 0.0)); }
        s.register_pdata_real(vec![10.0, 11.0, 12.0, 13.0, 14.0]);
        assert_eq!(s.size(), 5);
        s.kill(1).unwrap();
        assert_eq!(s.size(), 4);
        assert!(s.data.iter().all(|p| p.flag & PDELETE == 0));
        assert!(s.kill(99).is_err());
        let mut b = ParticleSystem::basic_new();
        for i in 0..3 { b.add_particle(Vec3::new(i as Real, 1.0, 0.0)); }
        b.kill(0).unwrap();
        assert_eq!(b.size(), 3);
        assert!(b.data[0].flag & PDELETE != 0);
        b.clear();
        assert_eq!(b.size(), 0);
    }
    #[test] fn buffered_insert() {
        let mut s = ParticleSystem::basic_new();
        s.add_buffered(Vec3::new(1.0, 2.0, 3.0), PSPRAY);
        s.add_buffered(Vec3::new(4.0, 5.0, 6.0), 0);
        s.insert_buffered_particles();
        assert_eq!(s.size(), 2);
        assert_eq!(s.data[0].pos, Vec3::new(1.0, 2.0, 3.0));
        assert!(s.data[0].flag & PNEW != 0 && s.data[0].flag & PSPRAY != 0);
        s.insert_buffered_particles();
        assert!(s.data[0].flag & PNEW == 0);
    }
    #[test] fn advect_uniform() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let vel = mac_const(size, Vec3::new(1.0, 0.0, 0.0));
        let mut s = ParticleSystem::basic_new();
        s.add_particle(Vec3::new(4.5, 4.5, 4.5));
        s.advect_in_grid(&flags, &vel, 0, false, true, false, None, 0, 0.5).unwrap();
        assert!((s.data[0].pos.x - 5.0).abs() < 1e-5, "{:?}", s.data[0].pos);
        let mut s2 = ParticleSystem::basic_new();
        s2.add_particle(Vec3::new(4.5, 4.5, 4.5));
        s2.advect_in_grid(&flags, &vel, 2, false, true, false, None, 0, 0.5).unwrap();
        assert!((s2.data[0].pos.x - 5.0).abs() < 1e-5);
        assert!(s2.advect_in_grid(&flags, &vel, 99, false, true, false, None, 0, 0.5).is_err());
    }
    #[test] fn advect_obstacle_modes() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        flags.set(5, 4, 4, TYPE_OBSTACLE);
        let vel = mac_const(size, Vec3::new(4.0, 0.0, 0.0));
        let mut s = ParticleSystem::basic_new();
        s.add_particle(Vec3::new(5.5, 4.5, 4.5));
        s.advect_in_grid(&flags, &vel, 0, true, false, false, None, 0, 1.0).unwrap();
        assert!(s.data[0].flag & PDELETE != 0);
        let vel_slow = mac_const(size, Vec3::new(1.0, 0.0, 0.0));
        let mut s2 = ParticleSystem::basic_new();
        s2.add_particle(Vec3::new(4.5, 4.5, 4.5));
        s2.advect_in_grid(&flags, &vel_slow, 0, false, true, false, None, 0, 1.0).unwrap();
        assert!(s2.data[0].flag & PDELETE == 0);
        assert!(s2.data[0].pos.x < 5.0, "{:?}", s2.data[0].pos);
    }
    #[test] fn project_and_pdata() {
        let size = Vec3i::new(9, 9, 9);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut s = ParticleSystem::basic_new();
        s.add_particle(Vec3::new(0.1, 4.5, 4.5));
        s.project_out_of_bnd(&flags, 0.5, "x", None, 0);
        assert!(s.data[0].pos.x >= 0.5);
        let grad = mac_const(size, Vec3::new(1.0, 0.0, 0.0));
        let mut s2 = ParticleSystem::basic_new();
        s2.add_particle(Vec3::new(4.5, 4.5, 4.5));
        s2.project_outside(&grad);
        assert!(s2.data[0].pos.x < 4.5 && s2.data[0].pos.x > 0.5, "{:?}", s2.data[0].pos);
        let mut pd = PdataReal::from_data(vec![1.0, 3.0, 2.0]);
        pd.add_const(1.0);
        assert_eq!(pd.data, vec![2.0, 4.0, 3.0]);
        pd.clamp(2.5, 3.5);
        assert_eq!(pd.data, vec![2.5, 3.5, 3.0]);
        assert_eq!(count_particles(&PdataInt::from_data(vec![1, 2, 3]), 2), 2); // 2&2 and 3&2
        let mut s3 = ParticleSystem::basic_new();
        s3.add_particle(Vec3::new(2.0, 2.0, 2.0));
        s3.transform_positions(Vec3i::new(10, 10, 10), Vec3i::new(20, 10, 10));
        assert_eq!(s3.data[0].pos.x, 4.0);
        assert!(s3.info_string().contains("parts: 1"));
        let cloned = s3.clone_system();
        assert_eq!(cloned.size(), 1);
    }
    #[derive(Clone, Default)]
    struct Seg { a: i32, b: i32, flag: i32 }
    impl SegLike for Seg {
        fn seg_flag(&self) -> i32 { self.flag }
        fn renumber_seg(&mut self, renumber: &[i64]) {
            self.a = renumber[self.a as usize] as i32;
            self.b = renumber[self.b as usize] as i32;
        }
    }
    #[test] fn connected_compress() {
        let mut c = ConnectedParticleSystem::<BasicParticleData, Seg>::new();
        c.base.allow_compress = false;
        for i in 0..4 { c.base.add_particle(Vec3::new(i as Real, 0.0, 0.0)); }
        c.segments.push(Seg { a: 3, b: 2, flag: 0 });
        c.base.set_status(1, PDELETE);
        c.compress_connected();
        assert_eq!(c.base.size(), 3);
        assert_eq!(c.segments[0].a, 1);
    }
}