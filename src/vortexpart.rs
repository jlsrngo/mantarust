//! Port of upstream source/vortexpart.h + vortexpart.cpp
//! (experimental upstream, as its header warns).

use crate::integrator::{integrate_point_set, ParticleLike};
use crate::mesh::{Mesh, Node, NF_FIXED};
use crate::particle::{PartLike, ParticleSystem, SystemType, PDELETE};
use crate::vectorbase::{cross, dot, norm_square, normalize, Real, Vec3};

/// Upstream struct VortexParticleData.
#[derive(Debug, Clone, Copy)]
pub struct VortexParticleData {
    pub pos: Vec3,
    pub vorticity: Vec3,
    pub sigma: Real,
    pub flag: i32,
}
impl Default for VortexParticleData {
    fn default() -> Self { Self { pos: Vec3::ZERO, vorticity: Vec3::ZERO, sigma: 0.0, flag: 0 } }
}
impl VortexParticleData {
    pub fn new(p: Vec3, v: Vec3, sig: Real) -> Self { Self { pos: p, vorticity: v, sigma: sig, flag: 0 } }
}
impl ParticleLike for VortexParticleData {
    fn pos(&self) -> Vec3 { self.pos }
    fn set_pos(&mut self, p: Vec3) { self.pos = p; }
}
impl PartLike for VortexParticleData {
    fn flag_part(&self) -> i32 { self.flag }
    fn set_flag_part(&mut self, f: i32) { self.flag = f; }
    fn system_type() -> i32 { SystemType::Vortex.as_i32() }
}
impl ParticleLike for Node {
    fn pos(&self) -> Vec3 { self.pos }
    fn set_pos(&mut self, p: Vec3) { self.pos = p; }
}

/// Upstream VortexKernel (Gaussian vortex particle velocity at point p).
pub fn vortex_kernel(p: Vec3, vp: &[VortexParticleData], scale: Real) -> Vec3 {
    let mut u = Vec3::ZERO;
    for vp_i in vp.iter() {
        if vp_i.flag & PDELETE != 0 { continue; }
        let r = p - vp_i.pos;
        let rlen2 = norm_square(r);
        let sigma2 = vp_i.sigma * vp_i.sigma;
        if rlen2 > 6.0 * sigma2 || rlen2 < 1e-8 { continue; }
        let mut vort_norm = vp_i.vorticity;
        let strength = normalize(&mut vort_norm) * scale;
        let rlen = rlen2.sqrt();
        let z = dot(r, vort_norm);
        let e_phi = cross(r, vort_norm) / rlen;
        let rho2 = rlen2 - z * z;
        let mut vortex = 0.0f32;
        if rho2 > 1e-10 {
            vortex = strength * rho2.sqrt() * (rlen2 * -0.5 / sigma2).exp();
        }
        u += vortex * e_phi;
    }
    u
}

/// Upstream class VortexParticleSystem.
pub struct VortexParticleSystem {
    pub base: ParticleSystem<VortexParticleData>,
    pub name: String,
}
impl VortexParticleSystem {
    pub fn new() -> Self { Self { base: ParticleSystem::new(), name: String::new() } }
    /// Upstream advectSelf(scale=1, mode=IntRK4); dt from the solver upstream.
    pub fn advect_self(&mut self, scale: Real, mode: i32, dt: Real) -> Result<(), crate::general::Error> {
        let strengths: Vec<(Vec3, Real, i32)> = self.base.data.iter().map(|p| (p.vorticity, p.sigma, p.flag)).collect();
        let s = scale * dt;
        integrate_point_set(&mut self.base.data, |x: &mut [VortexParticleData]| {
            let cur: Vec<VortexParticleData> = x.iter().enumerate().map(|(i, p)| {
                let mut d = *p;
                d.vorticity = strengths[i].0;
                d.sigma = strengths[i].1;
                d.flag = strengths[i].2;
                d
            }).collect();
            x.iter().map(|p| {
                if p.flag & PDELETE != 0 { Vec3::ZERO } else { vortex_kernel(p.pos, &cur, s) }
            }).collect()
        }, mode)
    }
    /// Upstream applyToMesh(mesh, scale=1, mode=IntRK4).
    pub fn apply_to_mesh(&self, mesh: &mut Mesh, scale: Real, mode: i32, dt: Real) -> Result<(), crate::general::Error> {
        let vp: Vec<VortexParticleData> = self.base.data.clone();
        let s = scale * dt;
        integrate_point_set(&mut mesh.nodes, |x: &mut [Node]| {
            x.iter().map(|n| {
                if n.flags & NF_FIXED != 0 { Vec3::ZERO } else { vortex_kernel(n.pos, &vp, s) }
            }).collect()
        }, mode)
    }
    /// Upstream clone().
    pub fn clone_vortex(&mut self) -> VortexParticleSystem {
        self.base.compress();
        VortexParticleSystem { base: self.base.clone_system(), name: self.name.clone() }
    }
}
impl Default for VortexParticleSystem { fn default() -> Self { Self::new() } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn kernel_values() {
        let vp = vec![VortexParticleData::new(Vec3::ZERO, Vec3::new(0.0, 0.0, 2.0), 1.0)];
        let u = vortex_kernel(Vec3::new(1.0, 0.0, 0.0), &vp, 1.0);
        let expect = -2.0 * (-0.5f32).exp(); // cross((1,0,0),(0,0,1)) = -y
        assert!((u.y - expect).abs() < 1e-6, "{u:?} expect y={expect}");
        assert!(u.x.abs() < 1e-6 && u.z.abs() < 1e-6);
        assert_eq!(vortex_kernel(Vec3::new(10.0, 0.0, 0.0), &vp, 1.0), Vec3::ZERO);
        assert_eq!(vortex_kernel(Vec3::ZERO, &vp, 1.0), Vec3::ZERO);
        let mut del = vp.clone();
        del[0].flag = PDELETE;
        assert_eq!(vortex_kernel(Vec3::new(1.0, 0.0, 0.0), &del, 1.0), Vec3::ZERO);
    }
    #[test] fn advect_and_mesh() {
        let mut s = VortexParticleSystem::new();
        s.base.add(VortexParticleData::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0));
        s.base.add(VortexParticleData::new(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0), 1.0));
        s.advect_self(1.0, 0, 0.1).unwrap();
        assert!(s.base.data[1].pos.y < 0.0, "{:?}", s.base.data[1].pos);
        let mut m = Mesh::new();
        m.add_node(Node::new(Vec3::new(1.0, 0.0, 0.0)));
        m.add_node(Node::new(Vec3::new(0.0, 1.0, 0.0)));
        m.add_node(Node::new(Vec3::new(0.0, 0.0, 1.0)));
        s.apply_to_mesh(&mut m, 1.0, 0, 0.1).unwrap();
        assert!(m.nodes[0].pos.y < 0.0);
        let mut cl = s.clone_vortex();
        assert_eq!(cl.base.size(), 2);
    }
}