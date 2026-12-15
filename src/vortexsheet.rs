//! Port of upstream source/vortexsheet.h + vortexsheet.cpp
//! (experimental upstream, as its header warns).
//! VortexSheetMesh owns its channel vectors (upstream registers pointers
//! into the base Mesh channel lists); add_node/add_tri keep them sized.

use crate::mesh::{Mesh, Node, Triangle};
use crate::solvana::solve_overconstraint34;
use crate::vectorbase::{norm_square, Real, Vec3};

/// Upstream struct VortexSheetInfo.
#[derive(Debug, Clone, Copy)]
pub struct VortexSheetInfo {
    pub vorticity: Vec3,
    pub vorticity_smoothed: Vec3,
    pub circulation: Vec3,
    pub smoke_amount: Real,
    pub smoke_particles: Real,
}
impl Default for VortexSheetInfo {
    fn default() -> Self {
        Self { vorticity: Vec3::ZERO, vorticity_smoothed: Vec3::ZERO, circulation: Vec3::ZERO, smoke_amount: 1.0, smoke_particles: 0.0 }
    }
}

/// Upstream struct TurbulenceInfo.
#[derive(Debug, Clone, Copy, Default)]
pub struct TurbulenceInfo {
    pub k: Real,
    pub epsilon: Real,
}
impl TurbulenceInfo {
    pub fn lerp(a: &TurbulenceInfo, b: &TurbulenceInfo, alpha: Real) -> Self {
        Self { k: (1.0 - alpha) * a.k + alpha * b.k, epsilon: (1.0 - alpha) * a.epsilon + alpha * b.epsilon }
    }
}
impl crate::mesh::NodeChanVal for TurbulenceInfo {
    fn interp_new(a: &Self, b: &Self, alpha: Real) -> Self { TurbulenceInfo::lerp(a, b, alpha) }
    fn merge_val(a: &Self, b: &Self) -> Self { TurbulenceInfo::lerp(a, b, 0.5) }
}

/// Upstream MeshType::TypeVortexSheet value.
pub const TYPE_VORTEX_SHEET: i32 = 1;

/// Upstream class VortexSheetMesh (typed mesh with sheet/tex/turb channels).
#[derive(Default)]
pub struct VortexSheetMesh {
    pub mesh: Mesh,
    pub vorticity: Vec<VortexSheetInfo>,
    pub tex1: Vec<Vec3>,
    pub tex2: Vec<Vec3>,
    pub turb: Vec<TurbulenceInfo>,
    pub tex_offset: Vec3,
}
impl VortexSheetMesh {
    pub fn new() -> Self { Self::default() }
    pub fn get_type_vortex_sheet(&self) -> i32 { TYPE_VORTEX_SHEET }
    pub fn num_nodes(&self) -> i32 { self.mesh.num_nodes() }
    pub fn num_tris(&self) -> i32 { self.mesh.num_tris() }
    pub fn sheet(&mut self, i: i32) -> &mut VortexSheetInfo { &mut self.vorticity[i as usize] }
    pub fn tex1_at(&mut self, i: i32) -> &mut Vec3 { &mut self.tex1[i as usize] }
    pub fn tex2_at(&mut self, i: i32) -> &mut Vec3 { &mut self.tex2[i as usize] }
    pub fn turb_at(&mut self, i: i32) -> &mut TurbulenceInfo { &mut self.turb[i as usize] }
    pub fn set_reference_tex_offset(&mut self, r: Vec3) { self.tex_offset = r; }
    fn sync_channels(&mut self) {
        self.mesh.rebuild_channels();
        self.vorticity.resize(self.mesh.tris.len(), VortexSheetInfo::default());
        self.tex1.resize(self.mesh.nodes.len(), Vec3::ZERO);
        self.tex2.resize(self.mesh.nodes.len(), Vec3::ZERO);
        self.turb.resize(self.mesh.nodes.len(), TurbulenceInfo::default());
    }
    pub fn add_node(&mut self, n: Node) -> i32 {
        let id = self.mesh.add_node(n);
        self.tex1.push(Vec3::ZERO);
        self.tex2.push(Vec3::ZERO);
        self.turb.push(TurbulenceInfo::default());
        id
    }
    pub fn add_tri(&mut self, t: Triangle) -> i32 {
        let id = self.mesh.add_tri(t);
        self.vorticity.push(VortexSheetInfo::default());
        id
    }
    pub fn clear(&mut self) {
        self.mesh.clear();
        self.vorticity.clear();
        self.tex1.clear();
        self.tex2.clear();
        self.turb.clear();
    }
    /// Upstream clone().
    pub fn clone_vortex_sheet(&self) -> VortexSheetMesh {
        VortexSheetMesh {
            mesh: self.mesh.clone_mesh(),
            vorticity: self.vorticity.clone(),
            tex1: self.tex1.clone(),
            tex2: self.tex2.clone(),
            turb: self.turb.clone(),
            tex_offset: self.tex_offset,
        }
    }
    /// Upstream calcVorticity().
    pub fn calc_vorticity(&mut self) {
        self.sync_channels();
        for tri in 0..self.mesh.num_tris() {
            let (e0, e1, e2) = (self.mesh.get_edge(tri, 0), self.mesh.get_edge(tri, 1), self.mesh.get_edge(tri, 2));
            let area = self.mesh.get_face_area(tri);
            let v = &mut self.vorticity[tri as usize];
            if area < 1e-10 {
                v.smoke_amount = 0.0;
                v.vorticity = Vec3::ZERO;
            } else {
                v.smoke_amount = 0.0;
                v.vorticity = (v.circulation.x * e0 + v.circulation.y * e1 + v.circulation.z * e2) / area;
            }
        }
    }
    /// Upstream calcCirculation().
    pub fn calc_circulation(&mut self) {
        self.sync_channels();
        for tri in 0..self.mesh.num_tris() {
            let (e0, e1, e2) = (self.mesh.get_edge(tri, 0), self.mesh.get_edge(tri, 1), self.mesh.get_edge(tri, 2));
            let area = self.mesh.get_face_area(tri);
            let vort = self.vorticity[tri as usize].vorticity;
            if area < 1e-10 || norm_square(vort) < 1e-10 {
                self.vorticity[tri as usize].circulation = Vec3::ZERO;
                continue;
            }
            let (cx, cy, cz) = solve_overconstraint34(
                e0.x, e0.y, e0.z, e1.x, e1.y, e1.z, e2.x, e2.y, e2.z,
                vort.x, vort.y, vort.z);
            self.vorticity[tri as usize].circulation = Vec3::new(cx, cy, cz) * area;
        }
    }
    pub fn reset_tex1(&mut self) {
        self.sync_channels();
        for i in 0..self.mesh.nodes.len() {
            self.tex1[i] = self.mesh.nodes[i].pos + self.tex_offset;
        }
    }
    pub fn reset_tex2(&mut self) {
        self.sync_channels();
        for i in 0..self.mesh.nodes.len() {
            self.tex2[i] = self.mesh.nodes[i].pos + self.tex_offset;
        }
    }
    /// Upstream reinitTexCoords().
    pub fn reinit_tex_coords(&mut self) {
        self.reset_tex1();
        self.reset_tex2();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Node, Triangle};
    fn sheet_cube() -> VortexSheetMesh {
        let mut s = VortexSheetMesh::new();
        for v in [Vec3::new(0.0,0.0,0.0), Vec3::new(1.0,0.0,0.0), Vec3::new(1.0,1.0,0.0), Vec3::new(0.0,1.0,0.0)] {
            s.add_node(Node::new(v));
        }
        s.add_tri(Triangle::new(0, 1, 2));
        s.add_tri(Triangle::new(0, 2, 3));
        s.add_tri(Triangle::new(1, 1, 2)); // degenerate (zero area)
        s
    }
    #[test] fn vorticity_roundtrip() {
        let mut s = sheet_cube();
        s.sheet(0).vorticity = Vec3::new(1.0, 0.0, 0.0);
        s.calc_circulation();
        let circ = s.vorticity[0].circulation;
        assert!(circ.is_valid() && circ != Vec3::ZERO);
        s.calc_vorticity();
        let v = s.vorticity[0].vorticity;
        assert!(v.x > 0.5 && v.is_valid(), "roundtrip vorticity {v:?} from circ {circ:?}");
        assert_eq!(s.vorticity[2].smoke_amount, 0.0);
        assert_eq!(s.vorticity[2].vorticity, Vec3::ZERO);
    }
    #[test] fn tex_reset_and_clone() {
        let mut s = sheet_cube();
        s.set_reference_tex_offset(Vec3::new(10.0, 0.0, 0.0));
        s.reinit_tex_coords();
        assert_eq!(s.tex1[1], Vec3::new(11.0, 0.0, 0.0));
        assert_eq!(s.tex2[2], Vec3::new(11.0, 1.0, 0.0));
        s.turb_at(0).k = 3.0;
        let mut cl = s.clone_vortex_sheet();
        assert_eq!(cl.num_nodes(), 4);
        assert_eq!(cl.turb[0].k, 3.0);
        cl.sheet(0).smoke_amount = 0.25;
        assert_eq!(cl.vorticity[0].smoke_amount, 0.25);
        let ti = TurbulenceInfo::lerp(&TurbulenceInfo { k: 0.0, epsilon: 2.0 }, &TurbulenceInfo { k: 2.0, epsilon: 4.0 }, 0.25);
        assert!((ti.k - 0.5).abs() < 1e-6 && (ti.epsilon - 2.5).abs() < 1e-6);
    }
}