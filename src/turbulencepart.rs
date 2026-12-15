//! Port of upstream source/turbulencepart.h + turbulencepart.cpp.
//! seed() uses a fresh RandomStream(34894231) per call (upstream static
//! persists across calls); synthesize() keeps ctime/inflow as instance
//! fields instead of function statics, and takes (time, dx) explicitly
//! for the noise field parent. alpha is forced to 1.0 exactly as upstream.

use crate::grid::{FlagGrid, RealGrid};
use crate::integrator::ParticleLike;
use crate::noisefield::WaveletNoiseField;
use crate::particle::{PartLike, ParticleSystem, SystemType, PDELETE};
use crate::general::NMod;
use crate::randomstream::RandomStream;
use crate::shapes::Shape;
use crate::vectorbase::{Real, Vec3, Vec3i};

/// Upstream struct TurbulenceParticleData.
#[derive(Debug, Clone, Copy)]
pub struct TurbulenceParticleData {
    pub pos: Vec3,
    pub color: Vec3,
    pub tex0: Vec3,
    pub tex1: Vec3,
    pub flag: i32,
}
impl Default for TurbulenceParticleData {
    fn default() -> Self { Self { pos: Vec3::ZERO, color: Vec3::splat(1.0), tex0: Vec3::ZERO, tex1: Vec3::ZERO, flag: 0 } }
}
impl TurbulenceParticleData {
    pub fn new(p: Vec3, color: Vec3) -> Self { Self { pos: p, color, tex0: p, tex1: p, flag: 0 } }
}
impl ParticleLike for TurbulenceParticleData {
    fn pos(&self) -> Vec3 { self.pos }
    fn set_pos(&mut self, p: Vec3) { self.pos = p; }
}
impl PartLike for TurbulenceParticleData {
    fn flag_part(&self) -> i32 { self.flag }
    fn set_flag_part(&mut self, f: i32) { self.flag = f; }
    fn system_type() -> i32 { SystemType::Turbulence.as_i32() }
}

/// Upstream hsv2rgb helper (turbulencepart.cpp).
pub fn hsv2rgb(h: Real, s: Real, v: Real) -> Vec3 {
    let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
    let i = (h * 6.0) as i32;
    let f = h * 6.0 - i as Real;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i % 6 {
        0 => { r = v; g = t; b = p; }
        1 => { r = q; g = v; b = p; }
        2 => { r = p; g = v; b = t; }
        3 => { r = p; g = q; b = v; }
        4 => { r = t; g = p; b = v; }
        5 => { r = v; g = p; b = q; }
        _ => {}
    }
    Vec3::new(r, g, b)
}

/// Upstream class TurbulenceParticleSystem.
pub struct TurbulenceParticleSystem {
    pub base: ParticleSystem<TurbulenceParticleData>,
    noise: WaveletNoiseField,
    ctime: Real,
    inflow: Vec3,
    pub name: String,
}
impl TurbulenceParticleSystem {
    pub fn new(noise: WaveletNoiseField) -> Self {
        Self { base: ParticleSystem::new(), noise, ctime: 0.0, inflow: Vec3::ZERO, name: String::new() }
    }
    pub fn reset_tex_coords(&mut self, num: i32, inflow: Vec3) {
        if num == 0 {
            for p in self.base.data.iter_mut() { p.tex0 = p.pos - inflow; }
        } else {
            for p in self.base.data.iter_mut() { p.tex1 = p.pos - inflow; }
        }
    }
    /// Upstream seed(shape, num).
    pub fn seed(&mut self, shape: &dyn Shape, num: i32) {
        let mut rand = RandomStream::new(34894231);
        let sz = shape.get_extent();
        let p0 = shape.get_center() - sz * 0.5;
        for _ in 0..num {
            let mut p = Vec3::ZERO;
            loop {
                p = rand.get_vec3() * sz + p0;
                if shape.is_inside(p) { break; }
            }
            let z = (p.z - p0.z) / sz.z;
            let d = TurbulenceParticleData::new(p, hsv2rgb(z, 0.75, 1.0));
            self.base.add(d);
        }
    }
    /// Upstream synthesize(flags, k, octaves, switchLength, L0, scale, inflowBias, dt, time, dx).
    pub fn synthesize(&mut self, flags: &FlagGrid, k_grid: &RealGrid, octaves: i32, switch_length: Real, l0: Real, scale: Real, inflow_bias: Vec3, dt: Real, time: Real, dx: Real) {
        self.inflow += inflow_bias * dt;
        let old_alpha = 2.0 * (self.ctime / switch_length).nmod(1.0);
        self.ctime += dt;
        let mut alpha = 2.0 * (self.ctime / switch_length).nmod(1.0);
        if old_alpha < 1.0 && alpha >= 1.0 { let inf = self.inflow; self.reset_tex_coords(0, inf); }
        if old_alpha > alpha { let inf = self.inflow; self.reset_tex_coords(1, inf); }
        if alpha > 1.0 { alpha = 2.0 - alpha; }
        alpha = 1.0; // upstream forcibly overwrites alpha (kept faithful)
        const PERSISTENCE: Real = 0.56123;
        let kmin = 1.5 * 0.1f32 * 0.1f32;
        let inv_l0 = 1.0 / l0;
        for pi in 0..self.base.data.len() {
            let pos = self.base.data[pi].pos;
            if !flags.is_in_bounds_vec3(pos, 0) { continue; }
            let k2 = k_grid.get_interpolated(pos) - kmin;
            let ks = if k2 < 0.0 { 0.0 } else { k2.sqrt() };
            let mut amplitude = scale * ks;
            let mut multiplier = inv_l0;
            let mut vel = Vec3::ZERO;
            for _ in 0..octaves {
                let n0 = self.noise.evaluate_curl(self.base.data[pi].tex0 * multiplier, time, dx) * amplitude;
                let n1 = self.noise.evaluate_curl(self.base.data[pi].tex1 * multiplier, time, dx) * amplitude;
                vel += alpha * n0 + (1.0 - alpha) * n1;
                amplitude *= PERSISTENCE;
                multiplier *= 2.0;
            }
            let dxv = vel * dt;
            self.base.data[pi].pos += dxv;
            self.base.data[pi].tex0 += dxv;
            self.base.data[pi].tex1 += dxv;
        }
    }
    /// Upstream deleteInObstacle(flags).
    pub fn delete_in_obstacle(&mut self, flags: &FlagGrid) {
        for p in self.base.data.iter_mut() {
            if flags.is_obstacle_at(p.pos) { p.flag |= PDELETE; }
        }
        self.base.compress();
    }
    /// Upstream clone().
    pub fn clone_turbulence(&mut self) -> TurbulenceParticleSystem {
        self.base.compress();
        TurbulenceParticleSystem {
            base: self.base.clone_system(),
            noise: self.noise.clone(),
            ctime: self.ctime, inflow: self.inflow,
            name: self.name.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::cell_type::*;
    use crate::noisefield::WaveletNoiseField;
    use crate::shapes::BoxShape;
    #[test] fn hsv() {
        assert_eq!(hsv2rgb(0.0, 1.0, 1.0), Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(hsv2rgb(0.34, 0.0, 0.5), Vec3::new(0.5, 0.5, 0.5));
    }
    #[test] fn seed_and_synthesize() {
        let noise = WaveletNoiseField::new(Vec3i::new(32, 32, 32), true, 42, false);
        let mut s = TurbulenceParticleSystem::new(noise);
        let b = BoxShape::from_p0_p1(Vec3::new(2.0, 2.0, 2.0), Vec3::new(8.0, 8.0, 8.0));
        s.seed(&b, 20);
        assert_eq!(s.base.size(), 20);
        for p in &s.base.data {
            assert!(b.is_inside(p.pos), "{:?}", p.pos);
            assert_eq!(p.tex0, p.pos);
        }
        let size = Vec3i::new(16, 16, 16);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.set_const(TYPE_FLUID);
        let mut k = RealGrid::new(size, true);
        k.set_const(1.0);
        let before = s.base.data[0].pos;
        s.synthesize(&flags, &k, 2, 10.0, 0.1, 1.0, Vec3::ZERO, 0.1, 0.0, 1.0 / 16.0);
        assert!(s.base.data[0].pos.is_valid());
        assert_ne!(s.base.data[0].pos, before);
        s.reset_tex_coords(0, Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(s.base.data[0].tex0.x, s.base.data[0].pos.x - 1.0);
        let mut cl = s.clone_turbulence();
        assert_eq!(cl.base.size(), 20);
        cl.delete_in_obstacle(&flags);
        assert_eq!(cl.base.size(), 20);
    }
}