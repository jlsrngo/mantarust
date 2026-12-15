//! Port of upstream source/multigrid.h + multigrid.cpp (Dick et al. MG,
//! without topology awareness, as upstream).
//! Deviations: kernels -> sequential loops (multicolor GS order preserved
//! by color; within a color upstream is parallel-but-independent);
//! assertMsg -> panic with the same message; KERNEL(pts) index = flat id.
//! Implements conjugategrad::MgPrecondition for the real GridMg.

use crate::general::Error;
use crate::grid::{FlagGrid, RealGrid};
use crate::vectorbase::{vmax, vmax_sv, vmin, Real, Vec3i};

/// Upstream VertexType enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VertexType { VtInactive = 0, VtActive = 1, VtActiveTrivial = 2, VtRemoved = 3, VtZero = 4, VtFree = 5 }

/// Upstream CoarseningPath.
#[derive(Debug, Clone, Copy)]
pub struct CoarseningPath {
    pub u: Vec3i,
    pub w: Vec3i,
    pub n: Vec3i,
    pub sc: i32,
    pub sf: i32,
    pub rw: Real,
    pub iw: Real,
    pub in_u_stencil: bool,
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry { key: i32, prev: i32, next: i32 }
impl HeapEntry { const EMPTY: HeapEntry = HeapEntry { key: -1, prev: -1, next: -1 }; }

/// Upstream NKMinHeap (bucketed doubly-linked-list min heap).
pub struct NkMinHeap {
    n: i32,
    k: i32,
    size: i32,
    min_key: i32,
    entries: Vec<HeapEntry>,
}
impl NkMinHeap {
    pub fn new(n: i32, k: i32) -> Self { Self { n, k, size: 0, min_key: -1, entries: vec![HeapEntry::EMPTY; (n + k) as usize] } }
    pub fn size(&self) -> i32 { self.size }
    pub fn get_key(&self, id: i32) -> i32 { self.entries[(self.k + id) as usize].key }
    pub fn set_key(&mut self, id: i32, key: i32) {
        assert!((0..self.n).contains(&id), "NKMinHeap::setKey: ID out of range");
        assert!((-1..self.k).contains(&key), "NKMinHeap::setKey: key out of range");
        let kid = (self.k + id) as usize;
        if self.entries[kid].key == key { return; }
        if self.entries[kid].key != -1 {
            let pred = self.entries[kid].prev as usize;
            let succ = self.entries[kid].next;
            let removed_key = self.entries[kid].key;
            self.entries[pred].next = succ;
            if succ != -1 { self.entries[succ as usize].prev = pred as i32; }
            if removed_key == self.min_key {
                if self.size == 1 { self.min_key = -1; }
                else {
                    while self.min_key < self.k && self.entries[self.min_key as usize].next == -1 { self.min_key += 1; }
                }
            }
            self.size -= 1;
        }
        self.entries[kid].key = key;
        if key == -1 {
            self.entries[kid].next = -1; self.entries[kid].prev = -1;
            return;
        }
        self.size += 1;
        if self.min_key == -1 { self.min_key = key; } else { self.min_key = self.min_key.min(key); }
        let keyu = key as usize;
        let tmp = self.entries[keyu].next;
        self.entries[keyu].next = kid as i32;
        self.entries[kid].prev = key;
        self.entries[kid].next = tmp;
        if tmp != -1 { self.entries[tmp as usize].prev = kid as i32; }
    }
    pub fn peek_min(&self) -> (i32, i32) {
        if self.size == 0 { return (-1, -1); }
        (self.entries[self.min_key as usize].next - self.k, self.min_key)
    }
    pub fn pop_min(&mut self) -> (i32, i32) {
        if self.size == 0 { return (-1, -1); }
        let kid = self.entries[self.min_key as usize].next;
        let id = kid - self.k;
        let key = self.min_key;
        let pred = self.entries[kid as usize].prev as usize;
        let succ = self.entries[kid as usize].next;
        self.entries[pred].next = succ;
        if succ != -1 { self.entries[succ as usize].prev = pred as i32; }
        self.entries[kid as usize] = HeapEntry::EMPTY;
        self.size -= 1;
        if self.size == 0 { self.min_key = -1; }
        else {
            while self.min_key < self.k && self.entries[self.min_key as usize].next == -1 { self.min_key += 1; }
        }
        (id, key)
    }
    pub fn print(&self) -> String {
        let mut out = format!("Size: {}, MinKey: {}\n", self.size, self.min_key);
        for key in 0..self.k {
            if self.entries[key as usize].next != -1 {
                out += &format!("Key {}: ", key);
                let mut kid = self.entries[key as usize].next;
                while kid != -1 {
                    out += &format!("{} ", kid - self.k);
                    kid = self.entries[kid as usize].next;
                }
                out += "\n";
            }
        }
        out + "\n"
    }
}

/// Upstream class GridMg.
pub struct GridMg {
    num_pre_smooth: i32,
    num_post_smooth: i32,
    coarsest_level_accuracy: Real,
    trivial_equation_scale: Real,
    a: Vec<Vec<Real>>,
    x: Vec<Vec<Real>>,
    b: Vec<Vec<Real>>,
    r: Vec<Vec<Real>>,
    typ: Vec<Vec<VertexType>>,
    cg_tmp1: Vec<Vec<f64>>,
    cg_tmp2: Vec<Vec<f64>>,
    cg_tmp3: Vec<Vec<f64>>,
    cg_tmp4: Vec<Vec<f64>>,
    size: Vec<Vec3i>,
    pitch: Vec<Vec3i>,
    coarsening_paths0: Vec<CoarseningPath>,
    is_3d: bool,
    dim: i32,
    stencil_size: i32,
    stencil_size0: i32,
    stencil_min: Vec3i,
    stencil_max: Vec3i,
    is_a_set: bool,
    is_rhs_set: bool,
}
impl GridMg {
    pub fn new(grid_size: Vec3i) -> Self {
        let is_3d = grid_size.z > 1;
        let dim = if is_3d { 3 } else { 2 };
        let stencil_size = if is_3d { 14 } else { 5 };
        let stencil_size0 = if is_3d { 4 } else { 3 };
        let stencil_min = Vec3i::new(-1, -1, if is_3d { -1 } else { 0 });
        let stencil_max = Vec3i::new(1, 1, if is_3d { 1 } else { 0 });
        let mut mg = Self {
            num_pre_smooth: 1, num_post_smooth: 1,
            coarsest_level_accuracy: 1e-8, trivial_equation_scale: 1e-6,
            a: Vec::new(), x: Vec::new(), b: Vec::new(), r: Vec::new(), typ: Vec::new(),
            cg_tmp1: Vec::new(), cg_tmp2: Vec::new(), cg_tmp3: Vec::new(), cg_tmp4: Vec::new(),
            size: Vec::new(), pitch: Vec::new(), coarsening_paths0: Vec::new(),
            is_3d, dim, stencil_size, stencil_size0, stencil_min, stencil_max,
            is_a_set: false, is_rhs_set: false,
        };
        let push_level = |mg: &mut GridMg, sz: Vec3i, a_entries: usize| {
            mg.pitch.push(Vec3i::new(1, sz.x, sz.x * sz.y));
            mg.size.push(sz);
            mg.a.push(vec![0.0; a_entries]);
            let n = (sz.x * sz.y * sz.z) as usize;
            mg.x.push(vec![0.0; n]); mg.b.push(vec![0.0; n]); mg.r.push(vec![0.0; n]);
            mg.typ.push(vec![VertexType::VtInactive; n]);
            mg.cg_tmp1.push(Vec::new()); mg.cg_tmp2.push(Vec::new()); mg.cg_tmp3.push(Vec::new()); mg.cg_tmp4.push(Vec::new());
        };
        let n0 = (grid_size.x * grid_size.y * grid_size.z) as usize;
        push_level(&mut mg, grid_size, n0 * stencil_size0 as usize);
        crate::deb_msg!(2, "GridMg::GridMg level 0: {} x {} x {} x ", grid_size.x, grid_size.y, grid_size.z);
        let mut n = n0;
        for l in 1..=100 {
            let prev = mg.size[(l - 1) as usize];
            if prev.x <= 5 && prev.y <= 5 && prev.z <= 5 { break; }
            if n <= 1000 { break; }
            let sz = (prev + 2) / 2;
            n = (sz.x * sz.y * sz.z) as usize;
            push_level(&mut mg, sz, n * stencil_size as usize);
            crate::deb_msg!(2, "GridMg::GridMg level {}: {} x {} x {} x ", l, sz.x, sz.y, sz.z);
        }
        let last = mg.a.len() - 1;
        mg.cg_tmp1[last] = vec![0.0; n]; mg.cg_tmp2[last] = vec![0.0; n];
        mg.cg_tmp3[last] = vec![0.0; n]; mg.cg_tmp4[last] = vec![0.0; n];
        // Precalculate coarsening paths
        let p7 = [Vec3i::new(0, 0, 0), Vec3i::new(-1, 0, 0), Vec3i::new(1, 0, 0), Vec3i::new(0, -1, 0), Vec3i::new(0, 1, 0), Vec3i::new(0, 0, -1), Vec3i::new(0, 0, 1)];
        let v_ref = Vec3i::new(1, 1, 1);
        let dot139 = |v: Vec3i| v.x + 3 * v.y + 9 * v.z;
        for uz in (v_ref.z * 2 + stencil_min.z)..=(v_ref.z * 2 + stencil_max.z) {
            for uy in (v_ref.y * 2 + stencil_min.y)..=(v_ref.y * 2 + stencil_max.y) {
                for ux in (v_ref.x * 2 + stencil_min.x)..=(v_ref.x * 2 + stencil_max.x) {
                    let u = Vec3i::new(ux, uy, uz);
                    for (i, p7i) in p7.iter().enumerate() {
                        let w = u + *p7i;
                        for nz in (w.z / 2)..=((w.z + 1) / 2) {
                            for ny in (w.y / 2)..=((w.y + 1) / 2) {
                                for nx in (w.x / 2)..=((w.x + 1) / 2) {
                                    let nvec = Vec3i::new(nx, ny, nz);
                                    let s = dot139(nvec);
                                    if s >= 13 {
                                        mg.coarsening_paths0.push(CoarseningPath {
                                            n: nvec - Vec3i::new(1, 1, 1),
                                            u: u - v_ref * 2,
                                            w: w - v_ref * 2,
                                            sc: s - 13,
                                            sf: ((i as i32 + 1) / 2),
                                            in_u_stencil: i % 2 == 0,
                                            rw: 1.0 / (1 << ((u.x % 2) + (u.y % 2) + (u.z % 2))) as Real,
                                            iw: 1.0 / (1 << ((w.x % 2) + (w.y % 2) + (w.z % 2))) as Real,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        mg.coarsening_paths0.sort_by(|p1, p2| {
            if p1.sc == p2.sc { dot139(p1.u + Vec3i::new(1, 1, 1)).cmp(&dot139(p2.u + Vec3i::new(1, 1, 1))) } else { p1.sc.cmp(&p2.sc) }
        });
        mg
    }

    pub fn is_a_set(&self) -> bool { self.is_a_set }
    pub fn is_rhs_set(&self) -> bool { self.is_rhs_set }
    pub fn num_levels(&self) -> usize { self.a.len() }
    pub fn level_size(&self, l: usize) -> Vec3i { self.size[l] }
    pub fn set_coarsest_level_accuracy(&mut self, acc: Real) { self.coarsest_level_accuracy = acc; }
    pub fn get_coarsest_level_accuracy(&self) -> Real { self.coarsest_level_accuracy }
    pub fn set_smoothing(&mut self, pre: i32, post: i32) { self.num_pre_smooth = pre; self.num_post_smooth = post; }
    pub fn get_num_pre_smooth(&self) -> i32 { self.num_pre_smooth }
    pub fn get_num_post_smooth(&self) -> i32 { self.num_post_smooth }
    pub fn set_trivial_equation_scale(&mut self, scale: Real) { self.trivial_equation_scale = scale; }

    fn vec_idx(&self, v: i32, l: usize) -> Vec3i {
        let s = self.size[l];
        Vec3i::new(v % s.x, (v % (s.x * s.y)) / s.x, v / (s.x * s.y))
    }
    fn lin_idx(&self, v: Vec3i, l: usize) -> i32 { v.x + v.y * self.pitch[l].y + v.z * self.pitch[l].z }
    fn in_grid(&self, v: Vec3i, l: usize) -> bool {
        let s = self.size[l];
        v.x >= 0 && v.y >= 0 && v.z >= 0 && v.x < s.x && v.y < s.y && v.z < s.z
    }

    fn analyze_stencil(&self, v: i32, is3d: bool) -> (bool, bool) {
        let vv = self.vec_idx(v, 0);
        let ss0 = self.stencil_size0 as usize;
        let a0 = &self.a[0];
        let vu = v as usize;
        let mut arr = [0.0f32; 7];
        arr[0] = a0[vu * ss0];
        arr[1] = a0[vu * ss0 + 1];
        arr[2] = a0[vu * ss0 + 2];
        arr[3] = if is3d { a0[vu * ss0 + 3] } else { 0.0 };
        arr[4] = if vv.x != 0 { a0[(vu - self.pitch[0].x as usize) * ss0 + 1] } else { 0.0 };
        arr[5] = if vv.y != 0 { a0[(vu - self.pitch[0].y as usize) * ss0 + 2] } else { 0.0 };
        arr[6] = if vv.z != 0 && is3d { a0[(vu - self.pitch[0].z as usize) * ss0 + 3] } else { 0.0 };
        let mut stencil_max = 0.0f32;
        let mut stencil_sum = 0.0f32;
        for v7 in arr.iter() { stencil_sum += v7; stencil_max = stencil_max.max(v7.abs()); }
        let non_zero = (stencil_sum / stencil_max).abs() > 1e-6;
        let trivial = arr[0] == 1.0 && arr[1..].iter().all(|v| *v == 0.0);
        (non_zero, trivial)
    }

    /// Upstream setA (pointers -> references here).
    pub fn set_a(&mut self, pa0: &RealGrid, pai: &RealGrid, paj: &RealGrid, pak: &RealGrid) {
        // knCopyA
        let ss0 = self.stencil_size0 as usize;
        for idx in 0..self.a[0].len() / ss0 {
            self.a[0][idx * ss0] = pa0.data()[idx];
            self.a[0][idx * ss0 + 1] = pai.data()[idx];
            self.a[0][idx * ss0 + 2] = paj.data()[idx];
            if self.is_3d { self.a[0][idx * ss0 + 3] = pak.data()[idx]; }
        }
        // knActivateVertices
        let mut non_zero_found = false;
        let mut trivial_found = false;
        for idx in 0..self.typ[0].len() {
            self.typ[0][idx] = VertexType::VtInactive;
            if self.a[0][idx * ss0] != 0.0 {
                self.typ[0][idx] = VertexType::VtActive;
                let (nz, triv) = self.analyze_stencil(idx as i32, self.is_3d);
                if nz { non_zero_found = true; }
                if triv {
                    self.typ[0][idx] = VertexType::VtActiveTrivial;
                    self.a[0][idx * ss0] *= self.trivial_equation_scale;
                    trivial_found = true;
                }
            }
        }
        if trivial_found { crate::deb_msg!(2, "GridMg::setA: Found at least one trivial equation"); }
        if !non_zero_found { crate::deb_msg!(1, "GridMg::setA: Found constant mode: A*1=0! A does not have full rank and multigrid may not converge. (forgot to fix a pressure value?)"); }
        for l in 1..self.a.len() {
            self.gen_coarse_grid(l);
            self.gen_coarse_grid_operator(l);
        }
        self.is_a_set = true;
        self.is_rhs_set = false;
    }

    /// Upstream setRhs.
    pub fn set_rhs(&mut self, rhs: &RealGrid) {
        assert!(self.is_a_set, "GridMg::setRhs Error: A has not been set.");
        for idx in 0..self.b[0].len() {
            let mut v = rhs.data()[idx];
            if self.typ[0][idx] == VertexType::VtActiveTrivial { v *= self.trivial_equation_scale; }
            self.b[0][idx] = v;
        }
        self.is_rhs_set = true;
    }

    fn gen_coarse_grid(&mut self, l: usize) {
        for t in self.typ[l].iter_mut() { *t = VertexType::VtFree; }
        let mut heap = NkMinHeap::new(self.b[l - 1].len() as i32, if self.is_3d { 9 } else { 5 });
        for v in 0..self.b[l - 1].len() {
            if self.typ[l - 1][v] != VertexType::VtInactive {
                let vv = self.vec_idx(v as i32, l - 1);
                let fiv = 1 << ((vv.x % 2) + (vv.y % 2) + (vv.z % 2));
                heap.set_key(v as i32, fiv);
            }
        }
        while heap.size() > 0 {
            let v = heap.pop_min().0;
            let vv = self.vec_idx(v, l - 1);
            let mut vdone = false;
            for iz in (vv.z / 2)..=((vv.z + 1) / 2) {
                for iy in (vv.y / 2)..=((vv.y + 1) / 2) {
                    for ix in (vv.x / 2)..=((vv.x + 1) / 2) {
                        let iv = Vec3i::new(ix, iy, iz);
                        let i = self.lin_idx(iv, l) as usize;
                        if self.typ[l][i] == VertexType::VtFree {
                            if vdone { self.typ[l][i] = VertexType::VtRemoved; }
                            else { self.typ[l][i] = VertexType::VtZero; vdone = true; }
                            let rmin = vmax_sv(0, iv * 2 - 1);
                            let rmax = vmin(self.size[l - 1] - Vec3i::new(1, 1, 1), iv * 2 + 1);
                            for rz in rmin.z..=rmax.z {
                                for ry in rmin.y..=rmax.y {
                                    for rx in rmin.x..=rmax.x {
                                        let r = self.lin_idx(Vec3i::new(rx, ry, rz), l - 1);
                                        let key = heap.get_key(r);
                                        if key > 1 { heap.set_key(r, key - 1); }
                                        else if key > -1 { heap.set_key(r, -1); }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // knActivateCoarseVertices (sequential conversions, as upstream)
        for t in self.typ[l].iter_mut() {
            if *t == VertexType::VtFree { *t = VertexType::VtRemoved; }
            if *t == VertexType::VtZero { *t = VertexType::VtActive; }
            if *t == VertexType::VtRemoved { *t = VertexType::VtInactive; }
        }
    }

    fn gen_coarse_grid_operator(&mut self, l: usize) {
        let ss = self.stencil_size as usize;
        let ss0 = self.stencil_size0 as usize;
        let paths: Vec<CoarseningPath> = if l == 1 { self.coarsening_paths0.clone() } else { Vec::new() };
        for idx in 0..self.typ[l].len() {
            if self.typ[l][idx] == VertexType::VtInactive { continue; }
            for i in 0..ss { self.a[l][idx * ss + i] = 0.0; }
            let v = self.vec_idx(idx as i32, l);
            if l == 1 {
                for p in &paths {
                    let n = v + p.n;
                    if !self.in_grid(n, l) { continue; }
                    let ni = self.lin_idx(n, l) as usize;
                    if self.typ[l][ni] == VertexType::VtInactive { continue; }
                    let u = v * 2 + p.u;
                    if !self.in_grid(u, l - 1) { continue; }
                    let ui = self.lin_idx(u, l - 1) as usize;
                    if self.typ[l - 1][ui] == VertexType::VtInactive { continue; }
                    let w = v * 2 + p.w;
                    if !self.in_grid(w, l - 1) { continue; }
                    let wi = self.lin_idx(w, l - 1) as usize;
                    if self.typ[l - 1][wi] == VertexType::VtInactive { continue; }
                    let entry = if p.in_u_stencil { self.a[l - 1][ui * ss0 + p.sf as usize] } else { self.a[l - 1][wi * ss0 + p.sf as usize] };
                    self.a[l][idx * ss + p.sc as usize] += p.rw * entry * p.iw;
                }
            } else {
                let umin = vmax_sv(0, v * 2 - 1);
                let umax = vmin(self.size[l - 1] - Vec3i::new(1, 1, 1), v * 2 + 1);
                for uz in umin.z..=umax.z {
                    for uy in umin.y..=umax.y {
                        for ux in umin.x..=umax.x {
                            let u = Vec3i::new(ux, uy, uz);
                            let ui = self.lin_idx(u, l - 1) as usize;
                            if self.typ[l - 1][ui] == VertexType::VtInactive { continue; }
                            let rw = 1.0 / (1 << ((u.x % 2) + (u.y % 2) + (u.z % 2))) as Real;
                            let nmin = (u - Vec3i::new(1, 1, 1)) / 2;
                            let nmax = vmin(self.size[l] - Vec3i::new(1, 1, 1), (u + 2) / 2);
                            for nz in nmin.z..=nmax.z {
                                for ny in nmin.y..=nmax.y {
                                    for nx in nmin.x..=nmax.x {
                                        let n = Vec3i::new(nx, ny, nz);
                                        let ni = self.lin_idx(n, l) as usize;
                                        if self.typ[l][ni] == VertexType::VtInactive { continue; }
                                        let scv = n - v + self.stencil_max;
                                        let sc = scv.x + 3 * scv.y + 9 * scv.z;
                                        if sc < self.stencil_size - 1 { continue; }
                                        let wmin = vmax_sv(0, vmax(u - Vec3i::new(1, 1, 1), n * 2 - Vec3i::new(1, 1, 1)));
                                        let wmax = vmin(self.size[l - 1] - Vec3i::new(1, 1, 1), vmin(u + Vec3i::new(1, 1, 1), n * 2 + Vec3i::new(1, 1, 1)));
                                        for wz in wmin.z..=wmax.z {
                                            for wy in wmin.y..=wmax.y {
                                                for wx in wmin.x..=wmax.x {
                                                    let w = Vec3i::new(wx, wy, wz);
                                                    let wi = self.lin_idx(w, l - 1) as usize;
                                                    if self.typ[l - 1][wi] == VertexType::VtInactive { continue; }
                                                    let sfv = w - u + self.stencil_max;
                                                    let sf = sfv.x + 3 * sfv.y + 9 * sfv.z;
                                                    let iw = 1.0 / (1 << ((w.x % 2) + (w.y % 2) + (w.z % 2))) as Real;
                                                    let dst = idx * ss + (sc - self.stencil_size + 1) as usize;
                                                    if sf < self.stencil_size {
                                                        let e = self.a[l - 1][wi * ss + (self.stencil_size - 1 - sf) as usize];
                                                        self.a[l][dst] += rw * e * iw;
                                                    } else {
                                                        let e = self.a[l - 1][ui * ss + (sf - self.stencil_size + 1) as usize];
                                                        self.a[l][dst] += rw * e * iw;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn smooth_gs(&mut self, l: usize, reversed: bool) {
        const A8: [Vec3i; 8] = [
            Vec3i { x: 0, y: 0, z: 0 }, Vec3i { x: 1, y: 0, z: 0 }, Vec3i { x: 0, y: 1, z: 0 }, Vec3i { x: 1, y: 1, z: 0 },
            Vec3i { x: 0, y: 0, z: 1 }, Vec3i { x: 1, y: 0, z: 1 }, Vec3i { x: 0, y: 1, z: 1 }, Vec3i { x: 1, y: 1, z: 1 },
        ];
        let colors: Vec<Vec<Vec3i>> = if self.is_3d {
            if l == 0 { vec![vec![A8[0], A8[3], A8[5], A8[6]], vec![A8[1], A8[2], A8[4], A8[7]]] }
            else { A8.iter().map(|a| vec![*a]).collect() }
        } else if l == 0 {
            vec![vec![A8[0], A8[3]], vec![A8[1], A8[2]]]
        } else {
            A8[..4].iter().map(|a| vec![*a]).collect()
        };
        let block_size = (self.size[l] + Vec3i::new(1, 1, 1)) / 2;
        let num_blocks = block_size.x * block_size.y * block_size.z;
        for c in 0..colors.len() {
            let color = if reversed { colors.len() - 1 - c } else { c };
            // knSmoothColor sequential over blocks
            for bidx in 0..num_blocks {
                let block_off = Vec3i::new(bidx % block_size.x, (bidx % (block_size.x * block_size.y)) / block_size.x, bidx / (block_size.x * block_size.y));
                for off in &colors[color] {
                    let vpos = block_off * 2 + *off;
                    if !self.in_grid(vpos, l) { continue; }
                    let v = self.lin_idx(vpos, l) as usize;
                    if self.typ[l][v] == VertexType::VtInactive { continue; }
                    let mut sum = self.b[l][v];
                    if l == 0 {
                        let ss0 = self.stencil_size0 as usize;
                        for d in 0..self.dim as usize {
                            let (coord, sz_d, pitch_d) = (vpos[d], self.size[0][d], self.pitch[0][d]);
                            if coord > 0 {
                                let n = (v as i32 - pitch_d) as usize;
                                sum -= self.a[0][n * ss0 + d + 1] * self.x[0][n];
                            }
                            if coord < sz_d - 1 {
                                let n = (v as i32 + pitch_d) as usize;
                                sum -= self.a[0][v * ss0 + d + 1] * self.x[0][n];
                            }
                        }
                        self.x[l][v] = sum / self.a[0][v * ss0];
                    } else {
                        let ss = self.stencil_size as usize;
                        let mut s = 0i32;
                        for sz_ in self.stencil_min.z..=self.stencil_max.z {
                            for sy_ in self.stencil_min.y..=self.stencil_max.y {
                                for sx_ in self.stencil_min.x..=self.stencil_max.x {
                                    if s != self.stencil_size - 1 {
                                        let npos = Vec3i::new(vpos.x + sx_, vpos.y + sy_, vpos.z + sz_);
                                        if self.in_grid(npos, l) {
                                            let n = self.lin_idx(npos, l) as usize;
                                            if self.typ[l][n] != VertexType::VtInactive {
                                                if s < self.stencil_size {
                                                    sum -= self.a[l][n * ss + (ss - 1 - s as usize)] * self.x[l][n];
                                                } else {
                                                    sum -= self.a[l][v * ss + (s - self.stencil_size + 1) as usize] * self.x[l][n];
                                                }
                                            }
                                        }
                                    }
                                    s += 1;
                                }
                            }
                        }
                        self.x[l][v] = sum / self.a[l][v * ss];
                    }
                }
            }
        }
    }

    fn calc_residual(&mut self, l: usize) {
        let ss0 = self.stencil_size0 as usize;
        let ss = self.stencil_size as usize;
        for idx in 0..self.r[l].len() {
            if self.typ[l][idx] == VertexType::VtInactive { continue; }
            let vpos = self.vec_idx(idx as i32, l);
            let mut sum = self.b[l][idx];
            if l == 0 {
                for d in 0..self.dim as usize {
                    let (coord, sz_d, pitch_d) = (vpos[d], self.size[0][d], self.pitch[0][d]);
                    if coord > 0 {
                        let n = (idx as i32 - pitch_d) as usize;
                        sum -= self.a[0][n * ss0 + d + 1] * self.x[0][n];
                    }
                    if coord < sz_d - 1 {
                        let n = (idx as i32 + pitch_d) as usize;
                        sum -= self.a[0][idx * ss0 + d + 1] * self.x[0][n];
                    }
                }
                sum -= self.a[0][idx * ss0] * self.x[0][idx];
            } else {
                let mut s = 0i32;
                for sz_ in self.stencil_min.z..=self.stencil_max.z {
                    for sy_ in self.stencil_min.y..=self.stencil_max.y {
                        for sx_ in self.stencil_min.x..=self.stencil_max.x {
                            let npos = Vec3i::new(vpos.x + sx_, vpos.y + sy_, vpos.z + sz_);
                            if self.in_grid(npos, l) {
                                let n = self.lin_idx(npos, l) as usize;
                                if self.typ[l][n] != VertexType::VtInactive {
                                    if s < self.stencil_size {
                                        sum -= self.a[l][n * ss + (ss - 1 - s as usize)] * self.x[l][n];
                                    } else {
                                        sum -= self.a[l][idx * ss + (s - self.stencil_size + 1) as usize] * self.x[l][n];
                                    }
                                }
                            }
                            s += 1;
                        }
                    }
                }
            }
            self.r[l][idx] = sum;
        }
    }

    fn calc_residual_norm(&self, l: usize) -> Real {
        let mut res = 0.0f32;
        for idx in 0..self.r[l].len() {
            if self.typ[l][idx] == VertexType::VtInactive { continue; }
            res += self.r[l][idx] * self.r[l][idx];
        }
        res.sqrt()
    }

    fn apply_a_stencil(&self, v: i32, l: usize, vec: &[f64]) -> f64 {
        let vpos = self.vec_idx(v, l);
        let mut sum = 0f64;
        if l == 0 {
            let ss0 = self.stencil_size0 as usize;
            for d in 0..self.dim as usize {
                let (coord, sz_d, pitch_d) = (vpos[d], self.size[0][d], self.pitch[0][d]);
                if coord > 0 {
                    let n = (v - pitch_d) as usize;
                    sum += self.a[0][n * ss0 + d + 1] as f64 * vec[n];
                }
                if coord < sz_d - 1 {
                    let n = (v + pitch_d) as usize;
                    sum += self.a[0][v as usize * ss0 + d + 1] as f64 * vec[n];
                }
            }
            sum += self.a[0][v as usize * ss0] as f64 * vec[v as usize];
        } else {
            let ss = self.stencil_size as usize;
            let mut s = 0i32;
            for sz_ in self.stencil_min.z..=self.stencil_max.z {
                for sy_ in self.stencil_min.y..=self.stencil_max.y {
                    for sx_ in self.stencil_min.x..=self.stencil_max.x {
                        let npos = Vec3i::new(vpos.x + sx_, vpos.y + sy_, vpos.z + sz_);
                        if self.in_grid(npos, l) {
                            let n = self.lin_idx(npos, l) as usize;
                            if self.typ[l][n] != VertexType::VtInactive {
                                if s < self.stencil_size {
                                    sum += self.a[l][n * ss + (ss - 1 - s as usize)] as f64 * vec[n];
                                } else {
                                    sum += self.a[l][v as usize * ss + (s - self.stencil_size + 1) as usize] as f64 * vec[n];
                                }
                            }
                        }
                        s += 1;
                    }
                }
            }
        }
        sum
    }

    fn solve_cg(&mut self, l: usize) {
        let n = self.b[l].len();
        let mut z = vec![0.0f64; n];
        let mut p = vec![0.0f64; n];
        let mut x = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        let diag = |mg: &Self, v: usize| -> f64 {
            if l == 0 { mg.a[0][v * mg.stencil_size0 as usize] as f64 } else { mg.a[l][v * mg.stencil_size as usize] as f64 }
        };
        for v in 0..n { x[v] = self.x[l][v] as f64; }
        let mut alpha_top = 0f64;
        let mut initial_residual = 0f64;
        for v in 0..n {
            if self.typ[l][v] == VertexType::VtInactive { continue; }
            r[v] = self.b[l][v] as f64 - self.apply_a_stencil(v as i32, l, &x);
            z[v] = r[v] / diag(self, v);
            initial_residual += r[v] * r[v];
            p[v] = z[v];
            alpha_top += r[v] * z[v];
        }
        initial_residual = initial_residual.sqrt();
        let mut iter = 0i32;
        let max_iter = 10000;
        let mut residual = -1f64;
        while iter < max_iter && initial_residual > 1e-12 {
            let mut alpha_bot = 0f64;
            for v in 0..n {
                if self.typ[l][v] == VertexType::VtInactive { continue; }
                z[v] = self.apply_a_stencil(v as i32, l, &p);
                alpha_bot += p[v] * z[v];
            }
            let alpha = alpha_top / alpha_bot;
            let mut alpha_top_new = 0f64;
            residual = 0.0;
            for v in 0..n {
                if self.typ[l][v] == VertexType::VtInactive { continue; }
                x[v] += alpha * p[v];
                r[v] -= alpha * z[v];
                residual += r[v] * r[v];
                z[v] = r[v] / diag(self, v);
                alpha_top_new += r[v] * z[v];
            }
            residual = residual.sqrt();
            if residual / initial_residual < self.coarsest_level_accuracy as f64 { break; }
            let beta = alpha_top_new / alpha_top;
            alpha_top = alpha_top_new;
            for v in 0..n { p[v] = z[v] + beta * p[v]; }
            crate::deb_msg!(5, "GridMg::solveCG i={} rel-residual={} ", iter, residual / initial_residual);
            iter += 1;
        }
        for v in 0..n { self.x[l][v] = x[v] as Real; }
        if iter >= max_iter { crate::deb_msg!(1, "GridMg::solveCG Warning: Reached maximum number of CG iterations"); }
        else { crate::deb_msg!(2, "GridMg::solveCG Info: Reached residual {} in {} iterations", residual, iter); }
    }

    fn restrict(&self, l_dst: usize, src: &[Real], dst: &mut [Real]) {
        let l_src = l_dst - 1;
        for idx in 0..dst.len() {
            if self.typ[l_dst][idx] == VertexType::VtInactive { continue; }
            let v = self.vec_idx(idx as i32, l_dst);
            let rmin = vmax_sv(0, v * 2 - 1);
            let rmax = vmin(self.size[l_src] - Vec3i::new(1, 1, 1), v * 2 + 1);
            let mut sum = 0.0f32;
            for rz in rmin.z..=rmax.z {
                for ry in rmin.y..=rmax.y {
                    for rx in rmin.x..=rmax.x {
                        let rp = Vec3i::new(rx, ry, rz);
                        let r = self.lin_idx(rp, l_src) as usize;
                        if self.typ[l_src][r] == VertexType::VtInactive { continue; }
                        let rw = 1.0 / (1 << ((rp.x % 2) + (rp.y % 2) + (rp.z % 2))) as Real;
                        sum += rw * src[r];
                    }
                }
            }
            dst[idx] = sum;
        }
    }

    fn interpolate(&self, l_dst: usize, src: &[Real], dst: &mut [Real]) {
        let l_src = l_dst + 1;
        for idx in 0..dst.len() {
            if self.typ[l_dst][idx] == VertexType::VtInactive { continue; }
            let v = self.vec_idx(idx as i32, l_dst);
            let mut sum = 0.0f32;
            for iz in (v.z / 2)..=((v.z + 1) / 2) {
                for iy in (v.y / 2)..=((v.y + 1) / 2) {
                    for ix in (v.x / 2)..=((v.x + 1) / 2) {
                        let ip = Vec3i::new(ix, iy, iz);
                        let i = self.lin_idx(ip, l_src) as usize;
                        if self.typ[l_src][i] != VertexType::VtInactive { sum += src[i]; }
                    }
                }
            }
            let iw = 1.0 / (1 << ((v.x % 2) + (v.y % 2) + (v.z % 2))) as Real;
            dst[idx] = iw * sum;
        }
    }

    /// Upstream doVCycle(dst, src=nullptr): returns residual norm after cycle.
    pub fn do_v_cycle(&mut self, dst: &mut RealGrid, src: Option<&RealGrid>) -> Real {
        assert!(self.is_a_set && self.is_rhs_set, "GridMg::doVCycle Error: A and/or rhs have not been set.");
        let max_level = self.a.len() - 1;
        match src {
            Some(s) => { for i in 0..self.x[0].len() { self.x[0][i] = s.data()[i]; } }
            None => { for v in self.x[0].iter_mut() { *v = 0.0; } }
        }
        for l in 0..max_level {
            for _ in 0..self.num_pre_smooth { self.smooth_gs(l, false); }
            self.calc_residual(l);
            let (r_l, b_next) = (self.r[l].clone(), std::mem::take(&mut self.b[l + 1]));
            let mut dst_b = b_next.clone();
            self.restrict(l + 1, &r_l, &mut dst_b);
            self.b[l + 1] = dst_b;
            for v in self.x[l + 1].iter_mut() { *v = 0.0; }
        }
        self.solve_cg(max_level);
        for l in (0..max_level).rev() {
            let x_next = self.x[l + 1].clone();
            let mut r_l = std::mem::take(&mut self.r[l]);
            self.interpolate(l, &x_next, &mut r_l);
            self.r[l] = r_l;
            for i in 0..self.x[l].len() { self.x[l][i] += self.r[l][i]; }
            for _ in 0..self.num_post_smooth { self.smooth_gs(l, true); }
        }
        self.calc_residual(0);
        let res = self.calc_residual_norm(0);
        for i in 0..dst.len() { dst.data_mut()[i] = self.x[0][i]; }
        res
    }
}

impl crate::conjugategrad::MgPrecondition for GridMg {
    fn is_a_set(&self) -> bool { GridMg::is_a_set(self) }
    fn set_a(&mut self, a0: &mut RealGrid, ai: &mut RealGrid, aj: &mut RealGrid, ak: &mut RealGrid) {
        GridMg::set_a(self, a0, ai, aj, ak)
    }
    fn set_coarsest_level_accuracy(&mut self, acc: Real) { GridMg::set_coarsest_level_accuracy(self, acc) }
    fn set_smoothing(&mut self, pre: i32, post: i32) { GridMg::set_smoothing(self, pre, post) }
    fn apply_cycle(&mut self, dst: &mut RealGrid, var1: &RealGrid) {
        GridMg::set_rhs(self, var1);
        GridMg::do_v_cycle(self, dst, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conjugategrad::{make_laplace_matrix, ApplyMat, GridCg, PreconditionType};
    use crate::grid::cell_type::*;
    #[test] fn heap_ops() {
        let mut h = NkMinHeap::new(10, 5);
        h.set_key(3, 2); h.set_key(1, 0); h.set_key(2, 2);
        assert_eq!(h.peek_min(), (1, 0));
        assert_eq!(h.pop_min(), (1, 0));
        h.set_key(2, 1);
        assert_eq!(h.pop_min(), (2, 1));
        assert_eq!(h.pop_min(), (3, 2));
        assert_eq!(h.pop_min(), (-1, -1));
        h.set_key(5, 3); h.set_key(5, -1);
        assert_eq!(h.size(), 0);
        assert!(h.print().contains("Size: 0"));
    }
    fn spd_case(n: i32) -> (FlagGrid, RealGrid, RealGrid, RealGrid, RealGrid, RealGrid) {
        let size = Vec3i::new(n, n, n);
        let mut flags = FlagGrid::flag_new(size, true);
        flags.init_domain(1, "xXyYzZ", "", "", "", None);
        flags.fill_grid(TYPE_FLUID);
        let mk = || RealGrid::new(size, true);
        let (mut a0, mut ai, mut aj, mut ak) = (mk(), mk(), mk(), mk());
        make_laplace_matrix(&flags, &mut a0, &mut ai, &mut aj, &mut ak, None);
        for idx in 0..a0.len() {
            if flags.is_fluid_idx(idx as crate::general::IndexInt) { a0.data_mut()[idx] += 1.0; }
        }
        let mut rhs = mk();
        for idx in 0..rhs.len() { if flags.is_fluid_idx(idx as crate::general::IndexInt) { rhs.data_mut()[idx] = 1.0; } }
        (flags, rhs, a0, ai, aj, ak)
    }
    #[test] fn hierarchy_and_vcycle() {
        let mg0 = GridMg::new(Vec3i::new(17, 17, 17));
        assert_eq!(mg0.num_levels(), 2);
        assert_eq!(mg0.level_size(1), Vec3i::new(9, 9, 9));
        assert!(!mg0.is_a_set());
        let (flags, rhs, a0, ai, aj, ak) = spd_case(17);
        let mut mg = GridMg::new(Vec3i::new(17, 17, 17));
        mg.set_a(&a0, &ai, &aj, &ak);
        assert!(mg.is_a_set());
        mg.set_rhs(&rhs);
        let mut dst = RealGrid::new(Vec3i::new(17, 17, 17), true);
        let res1 = mg.do_v_cycle(&mut dst, None);
        assert!(res1 < 5.0 && res1 > 0.0, "res1 {res1}");
        assert!(dst.get_max() > 0.0);
        let dst_prev = dst.clone();
        let res2 = mg.do_v_cycle(&mut dst, Some(&dst_prev));
        assert!(res2 <= res1 + 1e-6, "res2 {res2} res1 {res1}");
        let _ = flags;
    }
    #[test] fn mg_as_cg_preconditioner() {
        let (flags, rhs, a0, ai, aj, ak) = spd_case(9);
        let size = flags.get_size();
        let mk = || RealGrid::new(size, true);
        let mut cg = GridCg::new(mk(), rhs.clone(), mk(), mk(), flags.clone(), mk(), a0.clone(), ai.clone(), aj.clone(), ak.clone(), ApplyMat::Matrix3D);
        cg.set_mg_preconditioner(PreconditionType::PCMGP, Box::new(GridMg::new(size))).unwrap();
        cg.set_accuracy(1e-8);
        cg.solve(200).unwrap();
        assert!(cg.get_res_norm() < 1e-5, "res {}", cg.get_res_norm());
    }
    #[test] fn mg_2d_smoke() {
        let mut mg = GridMg::new(Vec3i::new(40, 40, 1));
        assert_eq!(mg.num_levels(), 2);
        let size = Vec3i::new(40, 40, 1);
        let mut flags = FlagGrid::flag_new(size, false);
        flags.set_const(TYPE_FLUID);
        let mk = || RealGrid::new(size, false);
        let (mut a0, mut ai, mut aj, mut ak) = (mk(), mk(), mk(), mk());
        make_laplace_matrix(&flags, &mut a0, &mut ai, &mut aj, &mut ak, None);
        for idx in 0..a0.len() { a0.data_mut()[idx] += 1.0; }
        let mut rhs = mk(); rhs.set_const(1.0);
        mg.set_a(&a0, &ai, &aj, &ak);
        mg.set_rhs(&rhs);
        let mut dst = mk();
        let res = mg.do_v_cycle(&mut dst, None);
        assert!(res.is_finite() && res < 20.0, "res {res}");
    }
}