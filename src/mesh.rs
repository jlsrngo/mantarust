//! Port of upstream source/mesh.h + mesh.cpp (core mesh container).
//! Deferred: load/save (fileio step), advectInGrid (integrator util step),
//! meshSDF/computeLevelset/applyMeshToGrid (next sub-commit),
//! fromShape/generateMesh wiring (shapes completion, mesh step 14d),
//! Python create() (pwrapper phase). MeshData grid-source sampling:
//! concrete init_new_value_source() for Real/Vec3; trait-object
//! update_data_fields() zeroes (documented deviation).

use crate::general::{clamp as scalar_clamp, Error, IndexInt, SafeDivide};
use crate::grid::{FlagGrid, Grid, RealGrid, VecGrid};
use crate::vectorbase::{clamp_vec3, cross, dot, get_normalized, norm, norm_square, normalize, to_vec3d, Real, Vec3, Vec3i};
use std::collections::{BTreeMap, BTreeSet};

/// Upstream Mesh::NodeFlags.
pub const NF_NONE: i32 = 0;
pub const NF_FIXED: i32 = 1;
pub const NF_MARKED: i32 = 2;
pub const NF_KILLME: i32 = 4;
pub const NF_COLLIDE: i32 = 8;
/// Upstream Mesh::FaceFlags.
pub const FF_NONE: i32 = 0;
pub const FF_DOUBLED: i32 = 1;
pub const FF_MARKED: i32 = 2;

/// Upstream struct Node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    pub flags: i32,
    pub pos: Vec3,
    pub normal: Vec3,
}
impl Default for Node {
    fn default() -> Self { Self { flags: 0, pos: Vec3::ZERO, normal: Vec3::ZERO } }
}
impl Node {
    pub fn new(pos: Vec3) -> Self { Self { flags: 0, pos, normal: Vec3::ZERO } }
}

/// Upstream struct Triangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Triangle {
    pub c: [i32; 3],
    pub flags: i32,
}
impl Default for Triangle {
    fn default() -> Self { Self { c: [0, 0, 0], flags: 0 } }
}
impl Triangle {
    pub fn new(n0: i32, n1: i32, n2: i32) -> Self { Self { c: [n0, n1, n2], flags: 0 } }
}

/// Upstream struct Corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Corner {
    pub tri: i32,
    pub node: i32,
    pub opposite: i32,
    pub next: i32,
    pub prev: i32,
}
impl Default for Corner {
    fn default() -> Self { Self { tri: -1, node: -1, opposite: -1, next: -1, prev: -1 } }
}
impl Corner {
    pub fn new(tri: i32, node: i32) -> Self { Self { tri, node, opposite: -1, next: -1, prev: -1 } }
}

/// Upstream struct OneRing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OneRing {
    pub nodes: BTreeSet<i32>,
    pub tris: BTreeSet<i32>,
}

/// Values usable in SimpleNodeChannel interpolation (upstream vortexsheet semantics).
pub trait NodeChanVal: Clone + Default {
    fn interp_new(a: &Self, b: &Self, alpha: Real) -> Self;
    fn merge_val(a: &Self, b: &Self) -> Self;
}
macro_rules! chan_val_num {
    ($T:ty) => {
        impl NodeChanVal for $T {
            fn interp_new(a: &Self, b: &Self, alpha: Real) -> Self { ((1.0 - alpha) * (*a as Real) + alpha * (*b as Real)) as $T }
            fn merge_val(a: &Self, b: &Self) -> Self { ((*a as Real + *b as Real) * 0.5) as $T }
        }
    };
}
chan_val_num!(f32);
chan_val_num!(i32);
impl NodeChanVal for Vec3 {
    fn interp_new(a: &Self, b: &Self, alpha: Real) -> Self { (1.0 - alpha) * *a + alpha * *b }
    fn merge_val(a: &Self, b: &Self) -> Self { 0.5 * (*a + *b) }
}

/// Upstream NodeChannel interface.
pub trait NodeChannel {
    fn resize_chan(&mut self, num: usize);
    fn size_chan(&self) -> usize;
    fn clone_box(&self) -> Box<dyn NodeChannel>;
    fn add_interpol(&mut self, a: usize, b: usize, alpha: Real);
    fn merge_with(&mut self, node: usize, delnode: usize, alpha: Real);
    fn renumber(&mut self, new_index: &[i32], newsize: usize);
}
/// Upstream template<class T> struct SimpleNodeChannel.
#[derive(Debug, Clone)]
pub struct SimpleNodeChannel<T: NodeChanVal> { pub data: Vec<T> }
impl<T: NodeChanVal> SimpleNodeChannel<T> {
    pub fn new() -> Self { Self { data: Vec::new() } }
}
impl<T: NodeChanVal> Default for SimpleNodeChannel<T> { fn default() -> Self { Self::new() } }
impl<T: NodeChanVal + 'static> NodeChannel for SimpleNodeChannel<T> {
    fn resize_chan(&mut self, num: usize) { self.data.resize(num, T::default()); }
    fn size_chan(&self) -> usize { self.data.len() }
    fn clone_box(&self) -> Box<dyn NodeChannel> { Box::new(self.clone()) }
    fn add_interpol(&mut self, a: usize, b: usize, alpha: Real) {
        let v = T::interp_new(&self.data[a], &self.data[b], alpha);
        self.data.push(v);
    }
    fn merge_with(&mut self, node: usize, delnode: usize, alpha: Real) {
        let _ = alpha; // upstream vortexsheet mergeWith uses fixed 0.5
        let v = T::merge_val(&self.data[node].clone(), &self.data[delnode].clone());
        self.data[node] = v;
    }
    fn renumber(&mut self, new_index: &[i32], newsize: usize) {
        for i in 0..new_index.len() {
            if new_index[i] != -1 {
                let (dst, src) = (new_index[i] as usize, newsize + i);
                let v = self.data[src].clone();
                self.data[dst] = v;
            }
        }
        self.data.resize(newsize, T::default());
    }
}

/// Upstream TriChannel interface.
pub trait TriChannel {
    fn resize_chan(&mut self, num: usize);
    fn size_chan(&self) -> usize;
    fn clone_box(&self) -> Box<dyn TriChannel>;
    fn add_new(&mut self);
    fn add_split(&mut self, from: usize, alpha: Real);
    fn remove_tri_chan(&mut self, tri: usize);
}
/// Upstream template<class T> struct SimpleTriChannel.
#[derive(Debug, Clone)]
pub struct SimpleTriChannel<T: Clone + Default> { pub data: Vec<T> }
impl<T: Clone + Default> SimpleTriChannel<T> {
    pub fn new() -> Self { Self { data: Vec::new() } }
}
impl<T: Clone + Default> Default for SimpleTriChannel<T> { fn default() -> Self { Self::new() } }
impl<T: Clone + Default + 'static> TriChannel for SimpleTriChannel<T> {
    fn resize_chan(&mut self, num: usize) { self.data.resize(num, T::default()); }
    fn size_chan(&self) -> usize { self.data.len() }
    fn clone_box(&self) -> Box<dyn TriChannel> { Box::new(self.clone()) }
    fn add_new(&mut self) { self.data.push(T::default()); }
    fn add_split(&mut self, from: usize, _alpha: Real) { let v = self.data[from].clone(); self.data.push(v); }
    fn remove_tri_chan(&mut self, tri: usize) {
        if tri != self.data.len() - 1 {
            let last = self.data.last().unwrap().clone();
            self.data[tri] = last;
        }
        self.data.pop();
    }
}

/// Upstream MeshDataBase::MdataType tags.
pub trait MdataTypeTag { const TYPE: i32; }
impl MdataTypeTag for Real { const TYPE: i32 = 1; }
impl MdataTypeTag for i32 { const TYPE: i32 = 2; }
impl MdataTypeTag for Vec3 { const TYPE: i32 = 4; }

/// Upstream MeshDataBase interface (subset used by Mesh).
pub trait MeshDataBase {
    fn add_entry(&mut self);
    fn resize_mdata(&mut self, s: usize);
    fn copy_value_slow(&mut self, from: usize, to: usize);
    fn get_type_mdata(&self) -> i32;
    fn size_nodes_mdata(&self) -> usize;
    fn clone_box_mdata(&self) -> Box<dyn MeshDataBase>;
    /// Upstream initNewValue (no-source semantics through trait objects).
    fn init_new_value(&mut self, idx: usize, pos: Vec3);
}

/// Upstream template<class T> class MeshDataImpl.
#[derive(Debug, Clone)]
pub struct MeshDataImpl<T> {
    pub data: Vec<T>,
    source: Option<Grid<T>>,
    source_is_mac: bool,
}
impl<T: Clone + Default> MeshDataImpl<T> {
    pub fn new() -> Self { Self { data: Vec::new(), source: None, source_is_mac: false } }
    pub fn from_data(data: Vec<T>) -> Self { Self { data, source: None, source_is_mac: false } }
    pub fn size(&self) -> usize { self.data.len() }
    pub fn get(&self, idx: usize) -> &T { &self.data[idx] }
    pub fn get_mut(&mut self, idx: usize) -> &mut T { &mut self.data[idx] }
    /// Upstream clear(): zero entries, keep size.
    pub fn clear_zero(&mut self) { for v in self.data.iter_mut() { *v = T::default(); } }
    pub fn set_const(&mut self, s: T) { for v in self.data.iter_mut() { *v = s.clone(); } }
    pub fn set_const_range(&mut self, s: T, begin: i32, end: i32) {
        let (b, e) = ((begin.max(0) as usize).min(self.data.len()), (end.max(0) as usize).min(self.data.len()));
        for v in self.data[b..e].iter_mut() { *v = s.clone(); }
    }
    pub fn copy_from(&mut self, a: &MeshDataImpl<T>) { self.data.clone_from(&a.data); }
    pub fn set_const_int_flag(&mut self, s: T, t: &MeshDataImpl<i32>, flag: i32) {
        for (i, tv) in t.data.iter().enumerate() {
            if *tv & flag != 0 && i < self.data.len() { self.data[i] = s.clone(); }
        }
    }
}
impl<T: Clone + Default> Default for MeshDataImpl<T> { fn default() -> Self { Self::new() } }

impl<T: Clone + Default + MdataTypeTag + 'static> MeshDataBase for MeshDataImpl<T> {
    fn add_entry(&mut self) { self.data.push(T::default()); }
    fn resize_mdata(&mut self, s: usize) { self.data.resize(s, T::default()); }
    fn copy_value_slow(&mut self, from: usize, to: usize) { let v = self.data[from].clone(); self.data[to] = v; }
    fn get_type_mdata(&self) -> i32 { T::TYPE }
    fn size_nodes_mdata(&self) -> usize { self.data.len() }
    fn clone_box_mdata(&self) -> Box<dyn MeshDataBase> { Box::new(self.clone()) }
    fn init_new_value(&mut self, idx: usize, _pos: Vec3) { if idx < self.data.len() { self.data[idx] = T::default(); } }
}

impl MeshDataImpl<Real> {
    /// Upstream setSource (owned clone of the grid here).
    pub fn set_source(&mut self, grid: &RealGrid, is_mac: bool) { self.source = Some(grid.clone()); self.source_is_mac = is_mac; let _ = is_mac; }
    pub fn init_new_value_source(&mut self, idx: usize, pos: Vec3) {
        self.data[idx] = match &self.source { None => 0.0, Some(g) => g.get_interpolated(pos) };
    }
    pub fn add(&mut self, a: &MeshDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += o; } }
    pub fn sub(&mut self, a: &MeshDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v -= o; } }
    pub fn add_const(&mut self, s: Real) { for v in self.data.iter_mut() { *v += s; } }
    pub fn add_scaled(&mut self, a: &MeshDataImpl<Real>, factor: Real) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += o * factor; } }
    pub fn mult(&mut self, a: &MeshDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v *= o; } }
    pub fn mult_const(&mut self, s: Real) { for v in self.data.iter_mut() { *v *= s; } }
    pub fn safe_div(&mut self, a: &MeshDataImpl<Real>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v = v.safe_divide(*o); } }
    pub fn clamp(&mut self, vmin: Real, vmax: Real) { for v in self.data.iter_mut() { *v = scalar_clamp(*v, vmin, vmax); } }
    pub fn clamp_min(&mut self, vmin: Real) { for v in self.data.iter_mut() { *v = (*v).max(vmin); } }
    pub fn clamp_max(&mut self, vmax: Real) { for v in self.data.iter_mut() { *v = (*v).min(vmax); } }
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(-f32::MAX, f32::max) }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(f32::MAX, f32::min) }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
    pub fn sum_flagged(&self, t: Option<&MeshDataImpl<i32>>, itype: i32) -> Real {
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
impl MeshDataImpl<Vec3> {
    pub fn set_source(&mut self, grid: &VecGrid, is_mac: bool) { self.source = Some(grid.clone()); self.source_is_mac = is_mac; }
    pub fn init_new_value_source(&mut self, idx: usize, pos: Vec3) {
        self.data[idx] = match &self.source {
            None => Vec3::ZERO,
            Some(g) => if self.source_is_mac { g.mac_get_interpolated(pos) } else { g.get_interpolated(pos) },
        };
    }
    pub fn add(&mut self, a: &MeshDataImpl<Vec3>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += *o; } }
    pub fn sub(&mut self, a: &MeshDataImpl<Vec3>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v -= *o; } }
    pub fn add_const(&mut self, s: Vec3) { for v in self.data.iter_mut() { *v += s; } }
    pub fn add_scaled(&mut self, a: &MeshDataImpl<Vec3>, factor: Vec3) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += *o * factor; } }
    pub fn mult(&mut self, a: &MeshDataImpl<Vec3>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v *= *o; } }
    pub fn mult_const(&mut self, s: Vec3) { for v in self.data.iter_mut() { *v *= s; } }
    pub fn safe_div(&mut self, a: &MeshDataImpl<Vec3>) {
        for (v, o) in self.data.iter_mut().zip(a.data.iter()) {
            *v = crate::vectorbase::safe_divide_vec3(*v, *o);
        }
    }
    pub fn clamp(&mut self, vmin: Real, vmax: Real) { for v in self.data.iter_mut() { *v = clamp_vec3(*v, Vec3::splat(vmin), Vec3::splat(vmax)); } }
    pub fn clamp_min(&mut self, vmin: Real) { for v in self.data.iter_mut() { *v = crate::vectorbase::vmax(*v, Vec3::splat(vmin)); } }
    pub fn clamp_max(&mut self, vmax: Real) { for v in self.data.iter_mut() { *v = crate::vectorbase::vmin(*v, Vec3::splat(vmax)); } }
    pub fn get_max(&self) -> Real { self.data.iter().map(|v| norm_square(*v)).fold(f32::MIN, f32::max).sqrt() }
    pub fn get_min(&self) -> Real { self.data.iter().map(|v| norm_square(*v)).fold(-f32::MAX, f32::min).sqrt() }
    pub fn get_max_abs(&self) -> Real { self.get_max() }
    pub fn sum_flagged(&self, t: Option<&MeshDataImpl<i32>>, itype: i32) -> Vec3 {
        let mut s = Vec3::ZERO;
        for (i, v) in self.data.iter().enumerate() {
            if let Some(tt) = t { if tt.data[i] & itype == 0 { continue; } }
            s += *v;
        }
        s
    }
    pub fn sum_square(&self) -> Real { self.data.iter().map(|v| norm_square(*v)).sum() }
    pub fn sum_magnitude(&self) -> Real { self.data.iter().map(|v| norm(*v)).sum() }
}
impl MeshDataImpl<i32> {
    pub fn add(&mut self, a: &MeshDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += o; } }
    pub fn sub(&mut self, a: &MeshDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v -= o; } }
    pub fn add_const(&mut self, s: i32) { for v in self.data.iter_mut() { *v += s; } }
    pub fn add_scaled(&mut self, a: &MeshDataImpl<i32>, factor: i32) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v += *o * factor; } }
    pub fn mult(&mut self, a: &MeshDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v *= o; } }
    pub fn mult_const(&mut self, s: i32) { for v in self.data.iter_mut() { *v *= s; } }
    pub fn safe_div(&mut self, a: &MeshDataImpl<i32>) { for (v, o) in self.data.iter_mut().zip(a.data.iter()) { *v = v.safe_divide(*o); } }
    pub fn clamp(&mut self, vmin: Real, vmax: Real) { for v in self.data.iter_mut() { *v = scalar_clamp(*v, vmin as i32, vmax as i32); } }
    pub fn clamp_min(&mut self, vmin: Real) { for v in self.data.iter_mut() { *v = (*v).max(vmin as i32); } }
    pub fn clamp_max(&mut self, vmax: Real) { for v in self.data.iter_mut() { *v = (*v).min(vmax as i32); } }
    pub fn get_max(&self) -> Real { self.data.iter().copied().fold(i32::MIN, i32::max) as Real }
    pub fn get_min(&self) -> Real { self.data.iter().copied().fold(i32::MAX, i32::min) as Real }
    pub fn get_max_abs(&self) -> Real { self.get_min().abs().max(self.get_max().abs()) }
    pub fn sum_flagged(&self, t: Option<&MeshDataImpl<i32>>, itype: i32) -> i32 {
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

/// Upstream alias MeshDataImpl<Real>.
pub type MdataReal = MeshDataImpl<Real>;
/// Upstream alias MeshDataImpl<Vec3>.
pub type MdataVec3 = MeshDataImpl<Vec3>;
/// Upstream alias MeshDataImpl<int>.
pub type MdataInt = MeshDataImpl<i32>;

impl SafeDivide for Vec3 {
    fn safe_divide(self, b: Self) -> Self { crate::vectorbase::safe_divide_vec3(self, b) }
}

/// Upstream class Mesh (core container; see module doc for deferred parts).
#[derive(Default)]
pub struct Mesh {
    pub nodes: Vec<Node>,
    pub tris: Vec<Triangle>,
    pub corners: Vec<Corner>,
    ring: Vec<OneRing>,
    node_channels: Vec<Box<dyn NodeChannel>>,
    tri_channels: Vec<Box<dyn TriChannel>>,
    mdata: Vec<Box<dyn MeshDataBase>>,
}
impl Mesh {
    pub fn new() -> Self { Self::default() }
    pub fn num_nodes(&self) -> i32 { self.nodes.len() as i32 }
    pub fn num_tris(&self) -> i32 { self.tris.len() as i32 }
    pub fn num_node_channels(&self) -> usize { self.node_channels.len() }
    pub fn num_tri_channels(&self) -> usize { self.tri_channels.len() }
    pub fn num_mdata(&self) -> usize { self.mdata.len() }
    pub fn size(&self) -> IndexInt { self.nodes.len() as IndexInt }
    pub fn node(&self, i: i32) -> &Node { &self.nodes[i as usize] }
    pub fn node_mut(&mut self, i: i32) -> &mut Node { &mut self.nodes[i as usize] }
    pub fn tri(&self, i: i32) -> &Triangle { &self.tris[i as usize] }
    pub fn tri_mut(&mut self, i: i32) -> &mut Triangle { &mut self.tris[i as usize] }
    pub fn corner(&self, tri: i32, c: i32) -> &Corner { &self.corners[(tri * 3 + c) as usize] }
    pub fn corner_mut(&mut self, tri: i32, c: i32) -> &mut Corner { let i = (tri * 3 + c) as usize; &mut self.corners[i] }
    pub fn corner_flat(&self, c: i32) -> &Corner { &self.corners[c as usize] }
    pub fn ring(&self, node: i32) -> &OneRing { &self.ring[node as usize] }
    pub fn ring_mut(&mut self, node: i32) -> &mut OneRing { let i = node as usize; &mut self.ring[i] }
    pub fn node_channel(&self, i: usize) -> &dyn NodeChannel { &*self.node_channels[i] }
    pub fn node_channel_mut(&mut self, i: usize) -> &mut dyn NodeChannel { &mut *self.node_channels[i] }
    pub fn tri_channel(&self, i: usize) -> &dyn TriChannel { &*self.tri_channels[i] }
    pub fn tri_channel_mut(&mut self, i: usize) -> &mut dyn TriChannel { &mut *self.tri_channels[i] }
    pub fn mdata(&self, i: usize) -> &dyn MeshDataBase { &*self.mdata[i] }

    pub fn is_node_fixed(&self, n: i32) -> bool { self.nodes[n as usize].flags & NF_FIXED != 0 }
    pub fn is_triangle_fixed(&self, t: i32) -> bool {
        let tr = self.tris[t as usize];
        self.is_node_fixed(tr.c[0]) || self.is_node_fixed(tr.c[1]) || self.is_node_fixed(tr.c[2])
    }
    pub fn get_node_pos(&self, tri: i32, c: i32) -> Vec3 { self.nodes[self.tris[tri as usize].c[c as usize] as usize].pos }
    pub fn get_edge(&self, tri: i32, e: i32) -> Vec3 { self.get_node_pos(tri, (e + 1) % 3) - self.get_node_pos(tri, e) }
    pub fn get_face_area(&self, t: i32) -> Real {
        let c0 = self.get_node_pos(t, 0);
        0.5 * norm(cross(self.get_node_pos(t, 1) - c0, self.get_node_pos(t, 2) - c0))
    }
    pub fn get_face_normal(&self, t: i32) -> Vec3 {
        let c0 = self.get_node_pos(t, 0);
        get_normalized(cross(self.get_node_pos(t, 1) - c0, self.get_node_pos(t, 2) - c0))
    }
    pub fn get_face_center(&self, t: i32) -> Vec3 {
        (self.get_node_pos(t, 0) + self.get_node_pos(t, 1) + self.get_node_pos(t, 2)) / 3.0
    }

    /// Upstream clear().
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.tris.clear();
        self.corners.clear();
        self.ring.clear();
        for c in self.node_channels.iter_mut() { c.resize_chan(0); }
        for c in self.tri_channels.iter_mut() { c.resize_chan(0); }
        for m in self.mdata.iter_mut() { m.resize_mdata(0); }
    }

    /// Upstream Mesh::clone (deep copy; channels cloned via clone_box).
    pub fn clone_mesh(&self) -> Mesh {
        Mesh {
            nodes: self.nodes.clone(),
            tris: self.tris.clone(),
            corners: self.corners.clone(),
            ring: self.ring.clone(),
            node_channels: self.node_channels.iter().map(|c| c.clone_box()).collect(),
            tri_channels: self.tri_channels.iter().map(|c| c.clone_box()).collect(),
            mdata: self.mdata.iter().map(|m| m.clone_box_mdata()).collect(),
        }
    }
    /// Upstream operator= channel-count check (then deep copy).
    pub fn copy_from(&mut self, o: &Mesh) -> Result<(), Error> {
        if self.node_channels.len() != o.node_channels.len() || self.tri_channels.len() != o.tri_channels.len() {
            return Err(Error::new("can't copy mesh, channels not identical"));
        }
        let cloned = o.clone_mesh();
        *self = cloned;
        Ok(())
    }

    /// Upstream computeCenterOfMass (returns (volume, center)).
    pub fn compute_center_of_mass(&self) -> (Real, Vec3) {
        let mut vol = 0f64;
        let mut cmd = to_vec3d(Vec3::ZERO);
        for tri in 0..self.tris.len() as i32 {
            let p1 = to_vec3d(self.get_node_pos(tri, 0));
            let p2 = to_vec3d(self.get_node_pos(tri, 1));
            let p3 = to_vec3d(self.get_node_pos(tri, 2));
            let cvol = dot(cross(p1, p2), p3) / 6.0;
            cmd += (p1 + p2 + p3) * (cvol / 4.0);
            vol += cvol;
        }
        if vol != 0.0 { cmd /= vol; }
        (vol as Real, crate::vectorbase::to_vec3f(cmd))
    }

    pub fn resize_tris(&mut self, num: usize) { self.tris.resize(num, Triangle::default()); self.rebuild_channels(); }
    pub fn resize_nodes(&mut self, num: usize) { self.nodes.resize(num, Node::default()); self.rebuild_channels(); }
    pub fn rebuild_channels(&mut self) {
        let (nt, nn) = (self.tris.len(), self.nodes.len());
        for c in self.tri_channels.iter_mut() { c.resize_chan(nt); }
        for c in self.node_channels.iter_mut() { c.resize_chan(nn); }
    }
    pub fn rebuild_quick_check(&mut self) -> Result<(), Error> {
        if self.corners.len() != 3 * self.tris.len() { self.rebuild_corners(0, -1)?; }
        if self.ring.len() != self.nodes.len() { self.rebuild_lookup(0, -1); }
        Ok(())
    }

    /// Upstream rebuildCorners(from, to) — Err when a corner lacks an opposite.
    pub fn rebuild_corners(&mut self, from: i32, to: i32) -> Result<(), Error> {
        let to = if to < 0 { self.tris.len() as i32 } else { to };
        self.corners.resize(3 * self.tris.len(), Corner::default());
        for tri in from..to {
            for c in 0..3 {
                let idx = (tri * 3 + c) as usize;
                self.corners[idx].tri = tri;
                self.corners[idx].node = self.tris[tri as usize].c[c as usize];
                self.corners[idx].next = 3 * tri + ((c + 1) % 3);
                self.corners[idx].prev = 3 * tri + ((c + 2) % 3);
                self.corners[idx].opposite = -1;
            }
        }
        let maxc = to * 3;
        for c in from * 3..maxc {
            let (next, prev) = {
                let cn = self.corners[c as usize];
                (self.corners[cn.next as usize].node, self.corners[cn.prev as usize].node)
            };
            for c2 in c + 1..maxc {
                let (next2, prev2) = {
                    let cn = self.corners[c2 as usize];
                    (self.corners[cn.next as usize].node, self.corners[cn.prev as usize].node)
                };
                if next2 != next && next2 != prev { continue; }
                if prev2 != next && prev2 != prev { continue; }
                self.corners[c as usize].opposite = c2;
                self.corners[c2 as usize].opposite = c;
                break;
            }
            if self.corners[c as usize].opposite < 0 {
                return Err(Error::new("can't rebuild corners, index without an opposite"));
            }
        }
        self.rebuild_channels();
        Ok(())
    }

    /// Upstream rebuildLookup(from, to).
    pub fn rebuild_lookup(&mut self, from: i32, to: i32) {
        let full = from == 0 && to < 0;
        let to = if to < 0 { self.tris.len() as i32 } else { to };
        if full { self.ring.clear(); }
        self.ring.resize(self.nodes.len(), OneRing::default());
        for i in from * 3..to * 3 {
            let cn = self.corners[i as usize];
            let node = cn.node as usize;
            if node >= self.ring.len() { continue; }
            let (nn, np) = (self.corners[cn.next as usize].node, self.corners[cn.prev as usize].node);
            self.ring[node].nodes.insert(nn);
            self.ring[node].nodes.insert(np);
            self.ring[node].tris.insert(cn.tri);
        }
    }

    /// Upstream addNode.
    pub fn add_node(&mut self, a: Node) -> i32 {
        self.nodes.push(a);
        if self.ring.len() < self.nodes.len() { self.ring.resize(self.nodes.len(), OneRing::default()); }
        self.add_all_mdata();
        (self.nodes.len() - 1) as i32
    }
    /// Upstream addTri (ring update; corners are built by rebuildCorners).
    pub fn add_tri(&mut self, a: Triangle) -> i32 {
        self.tris.push(a);
        for c in 0..3 {
            let node = a.c[c];
            let nextnode = a.c[(c + 1) % 3];
            if (self.ring.len() as i32) <= node { self.ring.resize((node + 1) as usize, OneRing::default()); }
            if (self.ring.len() as i32) <= nextnode { self.ring.resize((nextnode + 1) as usize, OneRing::default()); }
            self.ring[node as usize].nodes.insert(nextnode);
            self.ring[nextnode as usize].nodes.insert(node);
            let t = (self.tris.len() - 1) as i32;
            self.ring[node as usize].tris.insert(t);
        }
        (self.tris.len() - 1) as i32
    }
    pub fn add_corner(&mut self, a: Corner) { self.corners.push(a); }
    /// Upstream addNodeChannel.
    pub fn add_node_channel(&mut self, c: Box<dyn NodeChannel>) { self.node_channels.push(c); self.rebuild_channels(); }
    /// Upstream addTriChannel.
    pub fn add_tri_channel(&mut self, c: Box<dyn TriChannel>) { self.tri_channels.push(c); self.rebuild_channels(); }

    /// Upstream computeVertexNormals.
    pub fn compute_vertex_normals(&mut self) {
        for n in self.nodes.iter_mut() { n.normal = Vec3::ZERO; }
        for t in 0..self.tris.len() as i32 {
            let (p0, p1, p2) = (self.get_node_pos(t, 0), self.get_node_pos(t, 1), self.get_node_pos(t, 2));
            let (n0, n1, n2) = (p0 - p1, p1 - p2, p2 - p0);
            let (l0, l1, l2) = (norm_square(n0), norm_square(n1), norm_square(n2));
            let nm = cross(n0, n1);
            let tr = self.tris[t as usize].c;
            // upstream: scalar operator* is templated on the scalar type,
            // so nm * (1.0/(l0*l2)) multiplies in double and only then
            // rounds each component to Real (bit-exact vs the C++ build)
            let term = |prod: Real| -> Vec3 {
                let w = 1.0f64 / prod as f64;
                Vec3::new((nm.x as f64 * w) as Real, (nm.y as f64 * w) as Real, (nm.z as f64 * w) as Real)
            };
            self.nodes[tr[0] as usize].normal += term(l0 * l2);
            self.nodes[tr[1] as usize].normal += term(l0 * l1);
            self.nodes[tr[2] as usize].normal += term(l1 * l2);
        }
        for n in self.nodes.iter_mut() { normalize(&mut n.normal); }
    }

    pub fn scale(&mut self, s: Vec3) { for n in self.nodes.iter_mut() { n.pos *= s; } }
    pub fn offset(&mut self, o: Vec3) { for n in self.nodes.iter_mut() { n.pos += o; } }
    /// Upstream rotate(thetas) (radians; rotations about x, then y (sign-flipped), then z).
    pub fn rotate(&mut self, thetas: Vec3) {
        let rot = |mesh: &mut Mesh, theta: Real, first_axis: usize, second_axis: usize| {
            if theta == 0.0 { return; }
            let mut sin_t = theta.sin();
            let cos_t = theta.cos();
            if first_axis == 0 && second_axis == 2 { sin_t = -sin_t; }
            for n in mesh.nodes.iter_mut() {
                let (a, b) = (n.pos[first_axis], n.pos[second_axis]);
                n.pos[first_axis] = a * cos_t - b * sin_t;
                n.pos[second_axis] = b * cos_t + a * sin_t;
            }
        };
        rot(self, thetas.x, 1, 2);
        rot(self, thetas.y, 0, 2);
        rot(self, thetas.z, 0, 1);
    }

    /// Upstream computeVelocity(oldMesh, vel) — is_2d from the solver upstream.
    pub fn compute_velocity(&self, old: &Mesh, vel: &mut VecGrid, is_2d: bool) {
        if old.nodes.len() != self.nodes.len() { return; }
        let mut counter = VecGrid::new(vel.get_size(), vel.is_3d());
        counter.set_const(Vec3::ZERO);
        for i in 0..self.nodes.len() {
            if is_2d && (self.nodes[i].pos.z < -0.5 || self.nodes[i].pos.z > 0.5) { continue; }
            let velo = self.nodes[i].pos - old.nodes[i].pos;
            let pos = self.nodes[i].pos;
            vel.mac_set_interpolated(pos, velo, counter.data_mut());
        }
        vel.safe_divide(&counter);
    }

    /// Upstream removeTriFromLookup.
    pub fn remove_tri_from_lookup(&mut self, tri: i32) {
        let tr = self.tris[tri as usize];
        for c in 0..3 {
            let node = tr.c[c] as usize;
            if node < self.ring.len() { self.ring[node].tris.remove(&tri); }
        }
    }

    /// Upstream removeTri (swap-with-last; ring fixups as upstream).
    pub fn remove_tri(&mut self, tri: i32) {
        let last = self.tris.len() as i32 - 1;
        if tri != last {
            let old_corners: Vec<Corner> = (0..3).map(|c| self.corners[(last * 3 + c) as usize]).collect();
            self.tris[tri as usize] = self.tris[last as usize];
            for c in 0..3 {
                let ni = (tri * 3 + c) as usize;
                self.corners[ni].node = self.tris[tri as usize].c[c as usize];
                self.corners[ni].opposite = old_corners[c as usize].opposite;
            }
            for c in 0..3 {
                let opp = self.corners[(tri * 3 + c) as usize].opposite;
                if opp >= 0 { self.corners[opp as usize].opposite = tri * 3 + c; }
            }
            let tr = self.tris[tri as usize];
            for c in 0..3 {
                let node = tr.c[c] as usize;
                if node < self.ring.len() {
                    self.ring[node].tris.remove(&last);
                    self.ring[node].tris.insert(tri);
                }
            }
        }
        for ch in self.tri_channels.iter_mut() { ch.remove_tri_chan(tri as usize); }
        self.tris.pop();
        let n = self.tris.len() * 3;
        self.corners.resize(n, Corner::default());
    }

    /// Upstream mergeNode(node, delnode).
    pub fn merge_node(&mut self, node: i32, delnode: i32) {
        let ring_nodes: Vec<i32> = self.ring[delnode as usize].nodes.iter().copied().collect();
        for it in &ring_nodes {
            let it = *it;
            self.ring[it as usize].nodes.remove(&delnode);
            if it != node {
                self.ring[it as usize].nodes.insert(node);
                self.ring[node as usize].nodes.insert(it);
            }
        }
        let ring_tris: Vec<i32> = self.ring[delnode as usize].tris.iter().copied().collect();
        for t in ring_tris {
            for c in 0..3 {
                let ci = (3 * t + c) as usize;
                if self.corners[ci].node == delnode {
                    self.corners[ci].node = node;
                    self.tris[t as usize].c[c as usize] = node;
                }
            }
            self.ring[node as usize].tris.insert(t);
        }
        for ch in self.node_channels.iter_mut() { ch.merge_with(node as usize, delnode as usize, 0.5); }
    }

    /// Upstream removeNodes(deletedNodes) (swap-with-tail renumbering).
    pub fn remove_nodes(&mut self, deleted_nodes: &[i32]) {
        let newsize = (self.nodes.len() - deleted_nodes.len()) as i32;
        let mut new_index = vec![0i32; deleted_nodes.len()];
        for di in 0..deleted_nodes.len() {
            if deleted_nodes[di] >= newsize { new_index[(deleted_nodes[di] - newsize) as usize] = -1; }
        }
        let (mut di, mut ni) = (0usize, 0usize);
        while ni < new_index.len() {
            while ni < new_index.len() && new_index[ni] == -1 { ni += 1; }
            if ni >= new_index.len() { break; }
            while di < deleted_nodes.len() && deleted_nodes[di] >= newsize { di += 1; }
            if di >= deleted_nodes.len() { break; }
            new_index[ni] = deleted_nodes[di];
            ni += 1; di += 1;
        }
        for i in 0..new_index.len() {
            if new_index[i] != -1 {
                let (dst, src) = (new_index[i] as usize, (newsize as usize) + i);
                let nd = self.nodes[src];
                self.nodes[dst] = nd;
            }
        }
        self.nodes.resize(newsize.max(0) as usize, Node::default());
        for ch in self.node_channels.iter_mut() { ch.renumber(&new_index, newsize.max(0) as usize); }
        let mut n = 0usize;
        for tri in 0..self.tris.len() {
            for c in 0..3 {
                if self.corners[n].node >= newsize {
                    let newindex = new_index[(self.corners[n].node - newsize) as usize];
                    self.corners[n].node = newindex;
                    self.tris[tri].c[c] = newindex;
                }
                n += 1;
            }
        }
        for i in 0..new_index.len() {
            if new_index[i] != -1 {
                let (dst, src) = (new_index[i] as usize, (newsize as usize) + i);
                if dst < self.ring.len() && src < self.ring.len() && dst != src {
                    let (dn, dt) = (std::mem::take(&mut self.ring[dst].nodes), std::mem::take(&mut self.ring[dst].tris));
                    let _ = (dn, dt);
                    self.ring[dst].nodes = std::mem::take(&mut self.ring[src].nodes);
                    self.ring[dst].tris = std::mem::take(&mut self.ring[src].tris);
                }
            }
        }
        self.ring.resize(newsize.max(0) as usize, OneRing::default());
        for i in 0..newsize.max(0) as usize {
            let mut stack: Vec<i32> = Vec::new();
            {
                let cs = &self.ring[i].nodes;
                for it in cs.iter().rev() {
                    if *it < newsize { break; }
                    stack.push(*it);
                }
            }
            if !stack.is_empty() {
                let first_old = *stack.last().unwrap();
                self.ring[i].nodes.retain(|v| *v < first_old);
                for j in 0..stack.len() {
                    let nv = new_index[(stack[j] - newsize) as usize];
                    assert!(nv != -1, "invalid node present in 1-ring set");
                    self.ring[i].nodes.insert(nv);
                }
            }
        }
    }

    /// Upstream fastNodeLookupRebuild(corner).
    pub fn fast_node_lookup_rebuild(&mut self, corner: i32) -> Result<(), Error> {
        let node = self.corners[corner as usize].node as usize;
        self.ring[node].nodes.clear();
        self.ring[node].tris.clear();
        let start = self.corners[corner as usize].prev;
        let mut current = start;
        let mut guard = 0usize;
        loop {
            let cn = self.corners[current as usize];
            self.ring[node].nodes.insert(cn.node);
            self.ring[node].tris.insert(cn.tri);
            let opp = cn.opposite;
            if opp < 0 {
                return Err(Error::new("Can't use fastNodeLookupRebuild on incomplete surfaces"));
            }
            current = self.corners[opp as usize].next;
            guard += 1;
            if guard > self.corners.len().saturating_mul(2).max(16) {
                return Err(Error::new("Can't use fastNodeLookupRebuild on incomplete surfaces"));
            }
            if current == start { break; }
        }
        Ok(())
    }

    /// Upstream sanityCheck(strict, deletedNodes, taintedTris).
    pub fn sanity_check(&self, strict: bool, deleted_nodes: Option<&[i32]>, tainted_tris: Option<&BTreeSet<i32>>) -> Result<(), Error> {
        let (nodes, tris) = (self.nodes.len() as i32, self.tris.len() as i32);
        let corners = 3 * tris;
        for c in self.node_channels.iter() {
            if c.size_chan() as i32 != nodes { return Err(Error::new("Node channel size mismatch")); }
        }
        for c in self.tri_channels.iter() {
            if c.size_chan() as i32 != tris { return Err(Error::new("Tri channel size mismatch")); }
        }
        if self.ring.len() as i32 != nodes { return Err(Error::new("1Ring size wrong")); }
        for t in 0..tris {
            if let Some(tt) = tainted_tris { if tt.contains(&t) { continue; } }
            for c in 0..3 {
                let corner = (t * 3 + c) as usize;
                let cn = self.corners[corner];
                let (node, next, prev) = (self.tris[t as usize].c[c as usize], self.tris[t as usize].c[((c + 1) % 3) as usize], self.tris[t as usize].c[((c + 2) % 3) as usize]);
                if node < 0 || node >= nodes || next < 0 || next >= nodes || prev < 0 || prev >= nodes {
                    return Err(Error::new("invalid node entry"));
                }
                if cn.node != node || cn.tri != t { return Err(Error::new("invalid basic corner entry")); }
                if cn.next < 0 || cn.next >= corners || cn.prev < 0 || cn.prev >= corners || cn.opposite >= corners {
                    return Err(Error::new("invalid corner links"));
                }
                if self.corners[cn.next as usize].node != next || self.corners[cn.prev as usize].node != prev {
                    return Err(Error::new("invalid corner next/prev"));
                }
                if strict && cn.opposite < 0 { return Err(Error::new("opposite missing")); }
                if cn.opposite >= 0 && self.corners[cn.opposite as usize].opposite != corner as i32 {
                    return Err(Error::new("invalid opposite ref"));
                }
                let rnodes = &self.ring[node as usize].nodes;
                let rtris = &self.ring[node as usize].tris;
                if !rnodes.contains(&next) || !rnodes.contains(&prev) {
                    return Err(Error::new("node missing in 1ring"));
                }
                if !rtris.contains(&t) { return Err(Error::new("tri missing in 1ring")); }
            }
        }
        for n in 0..nodes {
            let docheck = match deleted_nodes { None => true, Some(d) => !d.contains(&n) };
            if docheck {
                let mut sn2: BTreeSet<i32> = BTreeSet::new();
                for it in self.ring[n as usize].tris.iter() {
                    let mut found = false;
                    for c in 0..3 {
                        let v = self.tris[*it as usize].c[c as usize];
                        if v == n { found = true; } else { sn2.insert(v); }
                    }
                    if !found { return Err(Error::new("invalid triangle in 1ring")); }
                    if let Some(tt) = tainted_tris {
                        if tt.contains(it) { return Err(Error::new("tainted tri still is use")); }
                    }
                }
                if self.ring[n as usize].nodes != sn2 { return Err(Error::new("invalid nodes in 1ring")); }
            }
        }
        Ok(())
    }

    // --- mesh data fields ---
    pub fn register_mdata_box(&mut self, m: Box<dyn MeshDataBase>) { self.mdata.push(m); }
    pub fn register_mdata_real(&mut self, data: Vec<Real>) { self.mdata.push(Box::new(MeshDataImpl::<Real>::from_data(data))); }
    pub fn register_mdata_vec3(&mut self, data: Vec<Vec3>) { self.mdata.push(Box::new(MeshDataImpl::<Vec3>::from_data(data))); }
    pub fn register_mdata_int(&mut self, data: Vec<i32>) { self.mdata.push(Box::new(MeshDataImpl::<i32>::from_data(data))); }
    pub fn add_all_mdata(&mut self) { for m in self.mdata.iter_mut() { m.add_entry(); } }
    /// Upstream updateDataFields (trait-object version: initNewValue per node).
    pub fn update_data_fields(&mut self) {
        let positions: Vec<Vec3> = self.nodes.iter().map(|n| n.pos).collect();
        for id in 0..positions.len() {
            let pos = positions[id];
            for m in self.mdata.iter_mut() { m.init_new_value(id, pos); }
        }
    }
}
impl std::fmt::Debug for Mesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mesh").field("nodes", &self.nodes.len()).field("tris", &self.tris.len()).finish()
    }
}

/// Shared sanity maps type used by edgecollapse (upstream map<int,bool>).
pub type TaintedTris = BTreeMap<i32, bool>;

// ---------------------------------------------------------------------------
// Part 14c: meshSDF rasterization + levelset-from-mesh
// (upstream mesh.cpp rasterization section). parent_grid_size parameter
// replaces the FluidSolver parent (mult factor), as upstream derives it
// from mesh.getParent()->getGridSize().
// ---------------------------------------------------------------------------

use crate::levelset::levelset_new;

fn c_index(pos: Vec3, s: Vec3i) -> i64 {
    let p = Vec3i::new(pos.x as i32, pos.y as i32, pos.z as i32);
    if p.x < 0 || p.y < 0 || p.z < 0 || p.x >= s.x || p.y >= s.y || p.z >= s.z { return -1; }
    (p.x + s.x * (p.y + s.y * p.z)) as i64
}

/// Upstream meshSDF(mesh, levelset, sigma, cutoff).
pub fn mesh_sdf(mesh: &Mesh, levelset: &mut RealGrid, sigma: Real, cutoff_in: Real, parent_grid_size: Vec3i) {
    let mut cutoff = cutoff_in;
    if cutoff < 0.0 { cutoff = 2.0 * sigma; }
    let max_edge_length = 0.75f32;
    let num_samples_per_cell = 0.75f32;
    let grid_res = levelset.get_size();
    let mult = Vec3::new(grid_res.x as Real / parent_grid_size.x as Real, grid_res.y as Real / parent_grid_size.y as Real, grid_res.z as Real / parent_grid_size.z as Real);
    let mut center: Vec<Vec3> = Vec::new();
    let mut normals: Vec<Vec3> = Vec::new();
    let mut sample_points: Vec<Vec3> = Vec::new();
    for i in 0..mesh.num_tris() {
        center.push(mesh.get_face_center(i) * mult);
        normals.push(mesh.get_face_normal(i));
        let mut big_edges: i32 = 0;
        for edge in 0..3 {
            if norm(mesh.get_edge(i, edge)) > max_edge_length { big_edges += 1 << edge; }
        }
        if big_edges > 0 {
            sample_points.clear();
            let num_samples0 = (norm(mesh.get_edge(i, 1)) * num_samples_per_cell) as i32;
            let num_samples1 = (norm(mesh.get_edge(i, 2)) * num_samples_per_cell) as i32;
            let num_samples2 = (norm(mesh.get_edge(i, 0)) * num_samples_per_cell) as i32;
            let (iter_a, point_a, iter_b, point_b) = if big_edges & (1 << 0) == 0 {
                (num_samples1, 0i32, num_samples2, 1i32)
            } else if big_edges & (1 << 1) == 0 {
                (num_samples2, 1i32, num_samples0, 2i32)
            } else {
                (num_samples0, 2i32, num_samples1, 0i32)
            };
            for sample0 in 0..iter_a {
                let u = sample0 as Real / iter_a as Real;
                for sample1 in 0..iter_b {
                    let v = sample1 as Real / iter_b as Real;
                    let w = 1.0 - u - v;
                    if w < 0.0 { continue; }
                    let sp = mesh.get_node_pos(i, point_a) * mult * u
                        + mesh.get_node_pos(i, point_b) * mult * v
                        + mesh.get_node_pos(i, 3 - point_a - point_b) * mult * w;
                    sample_points.push(sp);
                    normals.push(mesh.get_face_normal(i));
                }
            }
            center.extend(sample_points.iter().copied());
        }
    }
    levelset.set_const(-cutoff);
    // 1. count sources per cell
    let mut src_per_cell = vec![0i32; levelset.len()];
    let mut src_cell_start = vec![0i32; levelset.len()];
    for c in &center {
        let idx = c_index(*c, grid_res);
        if idx >= 0 { src_per_cell[idx as usize] += 1; }
    }
    // 2. start index lookup (flat order = FOR_IJK order)
    let mut cnt = 0i32;
    for idx in 0..src_cell_start.len() {
        src_cell_start[idx] = cnt;
        cnt += src_per_cell[idx];
    }
    // 3. reorder sources
    let mut reorder_pos = vec![Vec3::ZERO; center.len()];
    let mut reorder_normal = vec![Vec3::ZERO; center.len()];
    {
        let mut cur = vec![0i32; levelset.len()];
        for i in 0..center.len() {
            let idx = c_index(center[i], grid_res);
            if idx < 0 { continue; }
            let idx2 = (src_cell_start[idx as usize] + cur[idx as usize]) as usize;
            reorder_pos[idx2] = center[i];
            reorder_normal[idx2] = normals[i];
            cur[idx as usize] += 1;
        }
    }
    let safe_radius = cutoff + 3.0f32.sqrt() * 0.5;
    let safe_radius2 = safe_radius * safe_radius;
    let cutoff2 = cutoff * cutoff;
    let isigma2 = 1.0 / (sigma * sigma);
    let int_radius = (cutoff + 0.5) as i32;
    // SDFKernel
    let (sx, sy, sz) = (grid_res.x, grid_res.y, grid_res.z);
    for cell_z in 0..sz {
        for cell_y in 0..sy {
            for cell_x in 0..sx {
                let cpos = Vec3::new(cell_x as Real + 0.5, cell_y as Real + 0.5, cell_z as Real + 0.5);
                let mut sum = 0.0f32;
                let mut dist = 0.0f32;
                let min_x = (cell_x - int_radius).max(0);
                let max_x = (cell_x + int_radius).min(sx - 1);
                let min_y = (cell_y - int_radius).max(0);
                let max_y = (cell_y + int_radius).min(sy - 1);
                let min_z = (cell_z - int_radius).max(0);
                let max_z = (cell_z + int_radius).min(sz - 1);
                for bi in min_x..=max_x {
                    for bj in min_y..=max_y {
                        for bk in min_z..=max_z {
                            let d = Vec3::new((cell_x - bi) as Real, (cell_y - bj) as Real, (cell_z - bk) as Real);
                            if norm_square(d) > safe_radius2 { continue; }
                            let block = (bi + sx * (bj + sy * bk)) as usize;
                            let slen = src_per_cell[block];
                            if slen == 0 { continue; }
                            let start = src_cell_start[block] as usize;
                            for s in 0..slen {
                                let si = start + s as usize;
                                if si >= reorder_pos.len() { continue; }
                                let r = cpos - reorder_pos[si];
                                let r2 = norm_square(r);
                                if r2 < cutoff2 {
                                    let w = (-r2 * isigma2).exp();
                                    sum += w;
                                    dist += dot(reorder_normal[si], r) * w;
                                }
                            }
                        }
                    }
                }
                if sum > 0.0 { levelset.set(cell_x, cell_y, cell_z, dist / sum); }
            }
        }
    }
    // floodfill outside (upstream stack algorithm)
    let mut outside: Vec<Vec3i> = Vec::new();
    for k in 0..sz {
        for j in 0..sy {
            for i in 0..sx {
                if *levelset.get(i, j, k) >= cutoff - 1.0 { outside.push(Vec3i::new(i, j, k)); }
            }
        }
    }
    while let Some(c) = outside.pop() {
        levelset.set(c.x, c.y, c.z, cutoff);
        if c.x > 0 && *levelset.get(c.x - 1, c.y, c.z) < 0.0 { outside.push(Vec3i::new(c.x - 1, c.y, c.z)); }
        if c.y > 0 && *levelset.get(c.x, c.y - 1, c.z) < 0.0 { outside.push(Vec3i::new(c.x, c.y - 1, c.z)); }
        if c.z > 0 && *levelset.get(c.x, c.y, c.z - 1) < 0.0 { outside.push(Vec3i::new(c.x, c.y, c.z - 1)); }
        if c.x < sx - 1 && *levelset.get(c.x + 1, c.y, c.z) < 0.0 { outside.push(Vec3i::new(c.x + 1, c.y, c.z)); }
        if c.y < sy - 1 && *levelset.get(c.x, c.y + 1, c.z) < 0.0 { outside.push(Vec3i::new(c.x, c.y + 1, c.z)); }
        if c.z < sz - 1 && *levelset.get(c.x, c.y, c.z + 1) < 0.0 { outside.push(Vec3i::new(c.x, c.y, c.z + 1)); }
    }
}

impl Mesh {
    /// Upstream Mesh::computeLevelset(levelset, sigma, cutoff=-1).
    pub fn compute_levelset(&self, levelset: &mut RealGrid, sigma: Real, cutoff: Real, parent_grid_size: Vec3i) {
        mesh_sdf(self, levelset, sigma, cutoff, parent_grid_size);
    }
    /// Upstream Mesh::getLevelset(sigma, cutoff=-1).
    pub fn get_levelset(&self, sigma: Real, cutoff: Real, parent_grid_size: Vec3i) -> RealGrid {
        let mut phi = levelset_new(parent_grid_size, parent_grid_size.z > 1);
        mesh_sdf(self, &mut phi, sigma, cutoff, parent_grid_size);
        phi
    }
    /// Upstream Mesh::applyMeshToGrid (typed grid; MAC handled as Vec3 grid).
    pub fn apply_mesh_to_grid<T: Clone>(&self, grid: &mut Grid<T>, value: T, respect_flags: Option<&FlagGrid>, cutoff: Real, mesh_sigma: Real, parent_grid_size: Vec3i) {
        let mut sdf = levelset_new(grid.get_size(), grid.is_3d());
        mesh_sdf(self, &mut sdf, mesh_sigma, cutoff, parent_grid_size);
        let (sx, sy, sz, is3) = (grid.get_size_x(), grid.get_size_y(), grid.get_size_z(), grid.is_3d());
        for (i, j, k) in crate::kernel::for_ijk(sx, sy, sz, is3) {
            if let Some(f) = respect_flags { if f.is_obstacle(i, j, k) { continue; } }
            if *sdf.get(i, j, k) < 0.0 { grid.set(i, j, k, value.clone()); }
        }
    }
}

#[cfg(test)]
mod mesh_sdf_tests {
    use super::*;
    fn big_tetra() -> Mesh {
        // axis-aligned cube [3,6]^3, outward windings
        let mut m = Mesh::new();
        for v in [Vec3::new(3.0,3.0,3.0), Vec3::new(6.0,3.0,3.0), Vec3::new(6.0,6.0,3.0), Vec3::new(3.0,6.0,3.0),
                  Vec3::new(3.0,3.0,6.0), Vec3::new(6.0,3.0,6.0), Vec3::new(6.0,6.0,6.0), Vec3::new(3.0,6.0,6.0)] {
            m.add_node(Node::new(v));
        }
        for t in [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(3,7,6),(3,6,2),(0,4,7),(0,7,3),(1,2,6),(1,6,5)] {
            m.add_tri(Triangle::new(t.0, t.1, t.2));
        }
        m
    }
    #[test] fn sdf_inside_outside() {
        let m = big_tetra();
        let size = Vec3i::new(9, 9, 9);
        let mut phi = levelset_new(size, true);
        m.compute_levelset(&mut phi, 1.0, -1.0, size);
        assert!(phi[(4, 4, 4)] < 0.0, "inside {}", phi[(4, 4, 4)]);
        assert!(phi[(8, 8, 8)] > 0.0, "outside {}", phi[(8, 8, 8)]);
        assert!(phi[(0, 0, 0)] > 0.0, "corner {}", phi[(0, 0, 0)]);
        let phi2 = m.get_levelset(1.0, -1.0, size);
        assert_eq!(phi2.data(), phi.data());
        let mut g = Grid::<i32>::new(size, true);
        m.apply_mesh_to_grid(&mut g, 7, None, -1.0, 1.0, size);
        assert_eq!(g[(4, 4, 4)], 7);
        assert_eq!(g[(8, 8, 8)], 0);
        let small = Mesh::new();
        let mut phi3 = levelset_new(Vec3i::new(4, 4, 4), true);
        mesh_sdf(&small, &mut phi3, 1.0, 2.0, Vec3i::new(4, 4, 4)); // no nodes: must not panic
        assert!(phi3.data().iter().all(|v| v.is_finite()));
    }
}#[cfg(test)]
mod tests {
    use super::*;
    fn tetra() -> Mesh {
        let mut m = Mesh::new();
        m.add_node(Node::new(Vec3::new(0.0, 0.0, 0.0)));
        m.add_node(Node::new(Vec3::new(1.0, 0.0, 0.0)));
        m.add_node(Node::new(Vec3::new(0.0, 1.0, 0.0)));
        m.add_node(Node::new(Vec3::new(0.0, 0.0, 1.0)));
        m.add_tri(Triangle::new(0, 2, 1));
        m.add_tri(Triangle::new(0, 1, 3));
        m.add_tri(Triangle::new(0, 3, 2));
        m.add_tri(Triangle::new(1, 2, 3));
        m
    }
    #[test] fn build_rebuild_sanity() {
        let mut m = tetra();
        assert_eq!(m.num_nodes(), 4);
        assert_eq!(m.num_tris(), 4);
        m.rebuild_corners(0, -1).unwrap();
        m.rebuild_lookup(0, -1);
        m.sanity_check(true, None, None).unwrap();
        assert!(m.ring(0).nodes.contains(&1));
        assert!((m.get_face_area(3) - (3.0f32.sqrt() / 2.0)).abs() < 1e-6);
    }
    #[test] fn normals_center_mass() {
        let mut m = tetra();
        m.compute_vertex_normals();
        for n in &m.nodes {
            assert!(n.normal.is_valid());
        }
        let (vol, cm) = m.compute_center_of_mass();
        assert!((vol - 1.0 / 6.0).abs() < 1e-6, "{vol}");
        let d = cm - Vec3::new(0.25, 0.25, 0.25);
        assert!(d.x.abs() < 1e-5 && d.y.abs() < 1e-5 && d.z.abs() < 1e-5, "{cm:?}");
    }
    #[test] fn transforms_and_remove() {
        let mut m = tetra();
        m.offset(Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(m.node(0).pos.x, 1.0);
        m.scale(Vec3::splat(2.0));
        assert_eq!(m.node(1).pos.x, 4.0);
        m.rotate(Vec3::new(std::f32::consts::FRAC_PI_2, 0.0, 0.0));
        assert!((m.node(2).pos.y).abs() < 1e-6 && (m.node(2).pos.z - 2.0).abs() < 1e-6, "{:?}", m.node(2).pos);
        let mut m2 = tetra();
        m2.rebuild_corners(0, -1).unwrap();
        m2.remove_tri_from_lookup(3);
        m2.remove_tri(3);
        assert_eq!(m2.num_tris(), 3);
        assert_eq!(m2.corners.len(), 9);
    }
    #[test] fn channels_and_mdata() {
        let mut m = tetra();
        m.add_node_channel(Box::new(SimpleNodeChannel::<Real> { data: vec![0.0; 4] }));
        m.add_tri_channel(Box::new(SimpleTriChannel::<i32> { data: vec![0; 4] }));
        m.register_mdata_real(vec![1.0; 4]);
        assert_eq!(m.node_channel(0).size_chan(), 4);
        assert_eq!(m.mdata(0).size_nodes_mdata(), 4);
        assert_eq!(m.mdata(0).get_type_mdata(), 1);
        let id = m.add_node(Node::new(Vec3::new(1.0, 1.0, 1.0)));
        assert_eq!(id, 4);
        assert_eq!(m.mdata(0).size_nodes_mdata(), 5);
        assert_eq!(m.node_channel(0).size_chan(), 4);
        m.rebuild_channels();
        assert_eq!(m.node_channel(0).size_chan(), 5);
        let cloned = m.clone_mesh();
        assert_eq!(cloned.num_nodes(), 5);
        let mut md = MdataReal::from_data(vec![1.0, 2.0, 3.0]);
        md.add_const(1.0);
        assert_eq!(md.data, vec![2.0, 3.0, 4.0]);
        assert_eq!(md.get_max(), 4.0);
        assert_eq!(md.sum_square(), 4.0 + 9.0 + 16.0);
        let mut ch = SimpleNodeChannel::<Real> { data: vec![0.0, 10.0, 20.0] };
        ch.merge_with(0, 1, 0.5);
        assert_eq!(ch.data[0], 5.0);
        ch.add_interpol(0, 2, 0.5);
        assert_eq!(ch.data[3], 12.5);
    }
    #[test] fn merge_and_remove_nodes() {
        let mut m = tetra();
        m.rebuild_corners(0, -1).unwrap();
        m.rebuild_lookup(0, -1);
        m.merge_node(0, 1);
        assert_eq!(m.tri(0).c[2], 0);
        let mut m2 = tetra();
        m2.rebuild_corners(0, -1).unwrap();
        m2.rebuild_lookup(0, -1);
        m2.add_node(Node::new(Vec3::new(2.0, 2.0, 2.0))); // isolated node 4
        m2.remove_nodes(&[4]);
        assert_eq!(m2.num_nodes(), 4);
        m2.sanity_check(true, None, None).unwrap();
    }
}