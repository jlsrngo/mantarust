//! Port of upstream source/edgecollapse.h + edgecollapse.cpp
//! (C) Chris Wojtan, as upstream header notes.
//! gAbort global -> AtomicBool. Panics mirror upstream errMsg in tube cutting.

use crate::mesh::{Corner, Mesh, Node, Triangle};
use crate::vectorbase::{cross, normalize, Real, Vec3};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};

static G_ABORT: AtomicBool = AtomicBool::new(false);
/// Upstream gAbort flag.
pub fn set_abort(v: bool) { G_ABORT.store(v, Ordering::SeqCst); }
pub fn abort_flag() -> bool { G_ABORT.load(Ordering::SeqCst) }

fn cf(m: &Mesh, c: i32) -> Corner { *m.corner_flat(c) }
fn cnode(m: &Mesh, c: i32) -> i32 { m.corner_flat(c).node }
fn set_opp(m: &mut Mesh, flat: i32, val: i32) {
    if flat >= 0 { m.corners[flat as usize].opposite = val; }
}

/// Upstream ButterflySubdivision.
pub fn butterfly_subdivision(m: &Mesh, ca: Corner, cb: Corner) -> Vec3 {
    let p = m.node(cnode(m, ca.prev)).pos + m.node(cnode(m, ca.next)).pos;
    let q = m.node(ca.node).pos + m.node(cb.node).pos;
    let r = m.node(cnode(m, cf(m, ca.next).opposite)).pos
        + m.node(cnode(m, cf(m, ca.prev).opposite)).pos
        + m.node(cnode(m, cf(m, cb.next).opposite)).pos
        + m.node(cnode(m, cf(m, cb.prev).opposite)).pos;
    (8.0 * p + 2.0 * q - r) / 16.0
}

/// Upstream OneSidedButterflySubdivision.
pub fn one_sided_butterfly_subdivision(m: &Mesh, valence: i32, c: Corner) -> Vec3 {
    let p0 = m.node(cnode(m, c.prev)).pos;
    let p1 = m.node(cnode(m, c.next)).pos;
    if valence == 3 {
        let p2 = m.node(c.node).pos;
        let p3 = m.node(cnode(m, cf(m, c.next).opposite)).pos;
        (5.0 / 12.0) * p1 - (1.0 / 12.0) * (p2 + p3) + 0.75 * p0
    } else if valence == 4 {
        let p2 = m.node(cnode(m, cf(m, c.next).opposite)).pos;
        0.375 * p1 - 0.125 * p2 + 0.75 * p0
    } else {
        let rv = 1.0 / valence as f64;
        let mut out = Vec3::ZERO;
        let mut current = c.prev;
        for j in 0..valence {
            let s = (0.25 + (2.0 * core::f64::consts::PI * j as f64 * rv).cos() + 0.5 * (4.0 * core::f64::consts::PI * j as f64 * rv).cos()) * rv;
            let p = m.node(cnode(m, cf(m, current).prev)).pos;
            out += p * s as Real;
            current = cf(m, cf(m, cf(m, current).next).opposite).next;
        }
        out + 0.75 * m.node(cnode(m, c.prev)).pos
    }
}

/// Upstream ModifiedButterflySubdivision.
pub fn modified_butterfly_subdivision(m: &Mesh, ca: Corner, cb: Corner, fallback: Vec3) -> Vec3 {
    let valence_of = |start_corner: i32| -> Option<i32> {
        let start = start_corner;
        let mut current = start;
        let mut valence = 0i32;
        loop {
            valence += 1;
            let op = cf(m, cf(m, current).next).opposite;
            if op < 0 { return None; }
            current = cf(m, op).next;
            if current == start { break; }
            if valence > 100000 { return None; }
        }
        Some(valence)
    };
    let valence_a = match valence_of(ca.prev) { Some(v) => v, None => return fallback };
    let valence_b = match valence_of(ca.next) { Some(v) => v, None => return fallback };
    if valence_a == 6 && valence_b == 6 {
        butterfly_subdivision(m, ca, cb)
    } else if valence_a == 6 {
        one_sided_butterfly_subdivision(m, valence_b, cb)
    } else if valence_b == 6 {
        one_sided_butterfly_subdivision(m, valence_a, ca)
    } else {
        0.5 * (one_sided_butterfly_subdivision(m, valence_a, ca) + one_sided_butterfly_subdivision(m, valence_b, cb))
    }
}

/// Upstream CollapseEdge.
pub fn collapse_edge(m: &mut Mesh, trinum: i32, which: i32, edgevect: Vec3, endpoint: Vec3,
                     deleted_nodes: &mut Vec<i32>, tainted_tris: &mut BTreeMap<i32, bool>, num_collapses: &mut i32, do_tube_cutting: bool) {
    if abort_flag() { return; }
    let mut ca_old: [Corner; 3] = [Corner::default(); 3];
    ca_old[0] = *m.corner(trinum, which);
    ca_old[1] = cf(m, ca_old[0].next);
    ca_old[2] = cf(m, ca_old[0].prev);
    let mut cb_old: [Corner; 3] = [Corner::default(); 3];
    let mut have_b = false;
    if ca_old[0].opposite >= 0 {
        cb_old[0] = cf(m, ca_old[0].opposite);
        cb_old[1] = cf(m, cb_old[0].next);
        cb_old[2] = cf(m, cb_old[0].prev);
        have_b = true;
    }
    if !have_b { return; }
    let p0 = ca_old[2].node;
    let p1 = ca_old[1].node;
    let ring0: BTreeSet<i32> = m.ring(p0).nodes.clone();
    let ring1: BTreeSet<i32> = m.ring(p1).nodes.clone();
    let mut cl = 0i32;
    let mut common_vert = -1i32;
    for it in ring1.iter() {
        if ring0.contains(it) {
            cl += 1;
            if *it != ca_old[0].node && *it != cb_old[0].node { common_vert = *it; }
        }
    }
    let nonmanifold = cl > 2;
    let nonmanifold2 = cl > 3;
    if nonmanifold && ca_old[1].opposite >= 0 && cb_old[1].opposite >= 0 && ca_old[2].opposite >= 0 && cb_old[2].opposite >= 0 {
        if nonmanifold2 { return; }
        let bot_tet = cnode(m, ca_old[1].opposite) == cnode(m, ca_old[2].opposite);
        let top_tet = cnode(m, cb_old[1].opposite) == cnode(m, cb_old[2].opposite);
        if top_tet ^ bot_tet {
            let mut cc_old: [Corner; 3] = [Corner::default(); 3];
            let mut cd_old: [Corner; 3] = [Corner::default(); 3];
            if bot_tet { cc_old[0] = cf(m, ca_old[1].opposite); } else { cc_old[0] = cb_old[2]; }
            cc_old[1] = cf(m, cc_old[0].next);
            cc_old[2] = cf(m, cc_old[0].prev);
            if cc_old[0].opposite < 0 { return; }
            cd_old[0] = cf(m, cc_old[0].opposite);
            cd_old[1] = cf(m, cd_old[0].next);
            cd_old[2] = cf(m, cd_old[0].prev);
            let p2v = cc_old[2].node;
            let p3v = cc_old[1].node;
            m.merge_node(p2v, p3v);
            set_opp(m, cc_old[1].opposite, cc_old[2].opposite);
            set_opp(m, cc_old[2].opposite, cc_old[1].opposite);
            set_opp(m, cd_old[1].opposite, cd_old[2].opposite);
            set_opp(m, cd_old[2].opposite, cd_old[1].opposite);
            let tmp_tri = cc_old[0].tri;
            let tmp_other = cd_old[0].tri;
            m.remove_tri_from_lookup(tmp_tri);
            m.remove_tri_from_lookup(tmp_other);
            tainted_tris.insert(tmp_tri, true);
            tainted_tris.insert(tmp_other, true);
            deleted_nodes.push(p3v);
            *num_collapses += 1;
            if bot_tet { ca_old[0] = cf(m, ca_old[2].opposite); } else { ca_old[0] = cf(m, ca_old[1].prev); }
            ca_old[1] = cf(m, ca_old[0].next);
            ca_old[2] = cf(m, ca_old[0].prev);
            cb_old[0] = cf(m, ca_old[0].opposite);
            cb_old[1] = cf(m, cb_old[0].next);
            cb_old[2] = cf(m, cb_old[0].prev);
            let ring0b: BTreeSet<i32> = m.ring(ca_old[2].node).nodes.clone();
            let ring1b: BTreeSet<i32> = m.ring(ca_old[1].node).nodes.clone();
            let mut cl2 = 0i32;
            for it in ring1b.iter() {
                if *it != ca_old[0].node && ring0b.contains(it) { cl2 += 1; }
            }
            if cl2 > 2 {
                if cf(m, ca_old[0].opposite).tri == cb_old[0].tri && cf(m, ca_old[1].opposite).tri == cb_old[0].tri && cf(m, ca_old[2].opposite).tri == cb_old[0].tri {
                    tainted_tris.insert(ca_old[0].tri, true);
                    tainted_tris.insert(cb_old[0].tri, true);
                    m.remove_tri_from_lookup(ca_old[0].tri);
                    m.remove_tri_from_lookup(cb_old[0].tri);
                    deleted_nodes.push(ca_old[0].node);
                    deleted_nodes.push(ca_old[1].node);
                    deleted_nodes.push(ca_old[2].node);
                }
                return;
            }
        } else if top_tet && bot_tet && ca_old[1].opposite >= 0 && ca_old[2].opposite >= 0 && cb_old[1].opposite >= 0 && cb_old[2].opposite >= 0 {
            let cond = cnode(m, ca_old[1].opposite) == cnode(m, ca_old[2].opposite)
                && cnode(m, cb_old[1].opposite) == cnode(m, cb_old[2].opposite)
                && (cnode(m, ca_old[1].opposite) == cnode(m, cb_old[1].opposite)
                    || (cnode(m, ca_old[1].opposite) == cb_old[0].node && cnode(m, cb_old[1].opposite) == ca_old[0].node));
            if !cond {
                collapse_tet_part(m, cf(m, ca_old[1].opposite), deleted_nodes, tainted_tris, num_collapses);
                collapse_tet_part(m, cb_old[2], deleted_nodes, tainted_tris, num_collapses);
                return;
            }
        } else if do_tube_cutting {
            tube_cutting(m, ca_old, cb_old, p0, p1, common_vert);
            return;
        }
        return;
    }
    if ca_old[1].opposite >= 0 && ca_old[2].opposite >= 0 && cb_old[1].opposite >= 0 && cb_old[2].opposite >= 0 && ca_old[0].opposite >= 0 && cb_old[0].opposite >= 0
        && ((cnode(m, ca_old[1].opposite) == cnode(m, ca_old[2].opposite)
                && cnode(m, cb_old[1].opposite) == cnode(m, cb_old[2].opposite)
                && (cnode(m, ca_old[1].opposite) == cnode(m, cb_old[1].opposite)
                    || (cnode(m, ca_old[1].opposite) == cb_old[0].node && cnode(m, cb_old[1].opposite) == ca_old[0].node)))
            || (cf(m, ca_old[0].opposite).tri == cf(m, cb_old[0].opposite).tri && cf(m, ca_old[1].opposite).tri == cf(m, cb_old[0].opposite).tri && cf(m, ca_old[2].opposite).tri == cf(m, cb_old[0].opposite).tri
                && cf(m, cb_old[0].opposite).tri == cf(m, ca_old[0].opposite).tri && cf(m, cb_old[1].opposite).tri == cf(m, ca_old[0].opposite).tri && cf(m, cb_old[2].opposite).tri == cf(m, ca_old[0].opposite).tri)) {
        let mut marked: BTreeMap<i32, bool> = BTreeMap::new();
        let mut queue: VecDeque<i32> = VecDeque::new();
        queue.push_back(trinum);
        marked.insert(trinum, true);
        while let Some(trival) = queue.pop_front() {
            for i in 0..3 {
                let oc = m.corner(trival, i).opposite;
                let newtri = cf(m, oc).tri;
                if !marked.contains_key(&newtri) {
                    queue.push_back(newtri);
                    marked.insert(newtri, true);
                }
            }
        }
        let mut marked_verts: BTreeMap<i32, bool> = BTreeMap::new();
        for (mt, _) in marked.iter() {
            tainted_tris.insert(*mt, true);
            for c in 0..3 { marked_verts.insert(m.tri(*mt).c[c as usize], true); }
        }
        for (mv, _) in marked_verts.iter() { deleted_nodes.push(*mv); }
        return;
    }
    m.merge_node(p0, p1);
    let new_pos = endpoint + 0.5 * edgevect;
    m.node_mut(p0).pos = new_pos;
    set_opp(m, ca_old[1].opposite, ca_old[2].opposite);
    set_opp(m, ca_old[2].opposite, ca_old[1].opposite);
    if have_b {
        set_opp(m, cb_old[1].opposite, cb_old[2].opposite);
        set_opp(m, cb_old[2].opposite, cb_old[1].opposite);
    }
    tainted_tris.insert(ca_old[0].tri, true);
    m.remove_tri_from_lookup(ca_old[0].tri);
    if have_b {
        tainted_tris.insert(cb_old[0].tri, true);
        m.remove_tri_from_lookup(cb_old[0].tri);
    }
    deleted_nodes.push(p1);
    *num_collapses += 1;
}

fn collapse_tet_part(m: &mut Mesh, cc0: Corner, deleted_nodes: &mut Vec<i32>, tainted_tris: &mut BTreeMap<i32, bool>, num_collapses: &mut i32) {
    let mut cc: [Corner; 3] = [Corner::default(); 3];
    let mut cd: [Corner; 3] = [Corner::default(); 3];
    cc[0] = cc0;
    cc[1] = cf(m, cc[0].next);
    cc[2] = cf(m, cc[0].prev);
    if cc[0].opposite < 0 { return; }
    cd[0] = cf(m, cc[0].opposite);
    cd[1] = cf(m, cd[0].next);
    cd[2] = cf(m, cd[0].prev);
    let (p2v, p3v) = (cc[2].node, cc[1].node);
    m.merge_node(p2v, p3v);
    set_opp(m, cc[1].opposite, cc[2].opposite);
    set_opp(m, cc[2].opposite, cc[1].opposite);
    set_opp(m, cd[1].opposite, cd[2].opposite);
    set_opp(m, cd[2].opposite, cd[1].opposite);
    tainted_tris.insert(cc[0].tri, true);
    tainted_tris.insert(cd[0].tri, true);
    m.remove_tri_from_lookup(cc[0].tri);
    m.remove_tri_from_lookup(cd[0].tri);
    deleted_nodes.push(p3v);
    *num_collapses += 1;
}

fn tube_cutting(m: &mut Mesh, ca_old: [Corner; 3], cb_old: [Corner; 3], p0: i32, p1: i32, common_vert: i32) {
    let p2v = common_vert;
    let (mut p1p2, mut p2p0) = (-1i32, -1i32);
    let (start, end) = (ca_old[0].next, cb_old[0].prev);
    let mut current = start;
    loop {
        let op = cf(m, cf(m, current).next).opposite;
        if op < 0 { panic!("tube cutting failed, no opposite"); }
        current = cf(m, op).next;
        if cnode(m, cf(m, current).prev) == p2v { p1p2 = cf(m, current).next; }
        if current == end { break; }
    }
    let (start2, end2) = (ca_old[0].prev, cb_old[0].next);
    let mut current = start2;
    loop {
        let op = cf(m, cf(m, current).prev).opposite;
        if op < 0 { panic!("tube cutting failed, no opposite"); }
        current = cf(m, op).prev;
        if cnode(m, cf(m, current).next) == p2v { p2p0 = cf(m, current).prev; }
        if current == end2 { break; }
    }
    if p1p2 < 0 || p2p0 < 0 { panic!("tube cutting failed, ill geometry"); }
    let p2p1 = cf(m, p1p2).opposite;
    let p0p2 = cf(m, p2p0).opposite;
    let p0b = m.add_node(Node::new(m.node(p0).pos));
    let p1b = m.add_node(Node::new(m.node(p1).pos));
    let p2b = m.add_node(Node::new(m.node(p2v).pos));
    for i in 0..m.num_node_channels() {
        m.node_channel_mut(i).add_interpol(p0 as usize, p0 as usize, 0.5);
        m.node_channel_mut(i).add_interpol(p1 as usize, p1 as usize, 0.5);
        m.node_channel_mut(i).add_interpol(p2v as usize, p2v as usize, 0.5);
    }
    let mut offset_vec = cross(m.node(p1).pos - m.node(p0).pos, m.node(p2v).pos - m.node(p0).pos);
    normalize(&mut offset_vec);
    offset_vec *= 0.01;
    m.node_mut(p0).pos -= offset_vec;
    m.node_mut(p1).pos -= offset_vec;
    m.node_mut(p2v).pos -= offset_vec;
    m.node_mut(p0b).pos += offset_vec;
    m.node_mut(p1b).pos += offset_vec;
    m.node_mut(p2b).pos += offset_vec;
    let mut top_tris: BTreeMap<i32, bool> = BTreeMap::new();
    let walk = |m: &Mesh, top: &mut BTreeMap<i32, bool>, start: i32, end: i32| {
        top.insert(start / 3, true);
        let mut current = start;
        loop {
            current = cf(m, cf(m, cf(m, current).next).opposite).next;
            top.insert(current / 3, true);
            if current == end { break; }
        }
    };
    walk(m, &mut top_tris, cb_old[0].next, cf(m, p0p2).prev);
    walk(m, &mut top_tris, cf(m, p0p2).next, cf(m, p2p1).prev);
    walk(m, &mut top_tris, cf(m, p2p1).next, cb_old[0].prev);
    let ta = m.add_tri(Triangle::new(p0, p1, p2v));
    let tb = m.add_tri(Triangle::new(p1b, p0b, p2b));
    for i in 0..m.num_tri_channels() {
        m.tri_channel_mut(i).add_new();
        m.tri_channel_mut(i).add_new();
    }
    for c in 0..3 { m.add_corner(Corner::new(ta, m.tri(ta).c[c as usize])); }
    for c in 0..3 { m.add_corner(Corner::new(tb, m.tri(tb).c[c as usize])); }
    for c in 0..3i32 {
        m.corner_mut(ta, c).next = 3 * ta + ((c + 1) % 3);
        m.corner_mut(ta, c).prev = 3 * ta + ((c + 2) % 3);
        m.corner_mut(tb, c).next = 3 * tb + ((c + 1) % 3);
        m.corner_mut(tb, c).prev = 3 * tb + ((c + 2) % 3);
    }
    m.corner_mut(ta, 0).opposite = p1p2;
    m.corner_mut(ta, 1).opposite = p2p0;
    m.corner_mut(ta, 2).opposite = ca_old[1].prev;
    m.corner_mut(tb, 0).opposite = p0p2;
    m.corner_mut(tb, 1).opposite = p2p1;
    m.corner_mut(tb, 2).opposite = cb_old[1].prev;
    for c in 0..3i32 {
        let oa = m.corner(ta, c).opposite;
        m.corners[oa as usize].opposite = 3 * ta + c;
        let ob = m.corner(tb, c).opposite;
        m.corners[ob as usize].opposite = 3 * tb + c;
    }
    let top_list: Vec<i32> = top_tris.keys().copied().collect();
    for tt in top_list {
        for ii in 0..3usize {
            let cn = m.tri(tt).c[ii];
            for (old_v, new_v) in [(p0, p0b), (p1, p1b), (p2v, p2b)] {
                if m.ring(cn).nodes.contains(&old_v) && cn != p0 && cn != p1 && cn != p2v && cn != p0b && cn != p1b && cn != p2b {
                    m.ring_mut(cn).nodes.remove(&old_v);
                    m.ring_mut(cn).nodes.insert(new_v);
                    m.ring_mut(old_v).nodes.remove(&cn);
                    m.ring_mut(new_v).nodes.insert(cn);
                }
            }
            if cn == p0 || cn == p1 || cn == p2v {
                let nv = if cn == p0 { p0b } else if cn == p1 { p1b } else { p2b };
                m.tri_mut(tt).c[ii] = nv;
                m.corner_mut(tt, ii as i32).node = nv;
                m.ring_mut(cn).tris.remove(&tt);
                m.ring_mut(nv).tris.insert(tt);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Node, Triangle};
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
        m.rebuild_corners(0, -1).unwrap();
        m.rebuild_lookup(0, -1);
        m
    }
    #[test] fn butterfly_fallback() {
        let m = tetra();
        let ca = *m.corner(0, 0);
        let cb = cf(&m, ca.opposite);
        let fb = Vec3::new(9.0, 9.0, 9.0);
        let r = modified_butterfly_subdivision(&m, ca, cb, fb);
        assert!(r.is_valid());
    }
    #[test] fn collapse_tetra_component() {
        let mut m = tetra();
        let mut del: Vec<i32> = Vec::new();
        let mut tainted: BTreeMap<i32, bool> = BTreeMap::new();
        let mut num = 0i32;
        collapse_edge(&mut m, 0, 0, Vec3::new(1.0, 0.0, 0.0), Vec3::ZERO, &mut del, &mut tainted, &mut num, false);
        assert_eq!(tainted.len(), 4);
        assert_eq!(del.len(), 4);
        assert_eq!(num, 0);
    }
    #[test] fn collapse_quad_edge() {
        let mut m = Mesh::new();
        m.add_node(Node::new(Vec3::new(0.0, 0.0, 0.0)));
        m.add_node(Node::new(Vec3::new(1.0, 0.0, 0.0)));
        m.add_node(Node::new(Vec3::new(1.0, 1.0, 0.0)));
        m.add_node(Node::new(Vec3::new(0.0, 1.0, 0.0)));
        m.add_tri(Triangle::new(0, 1, 2));
        m.add_tri(Triangle::new(0, 2, 3));
        for t in 0..2i32 {
            for c in 0..3i32 { m.add_corner(Corner::new(t, m.tri(t).c[c as usize])); }
        }
        for t in 0..2i32 {
            for c in 0..3i32 {
                m.corner_mut(t, c).next = 3 * t + ((c + 1) % 3);
                m.corner_mut(t, c).prev = 3 * t + ((c + 2) % 3);
            }
        }
        m.corner_mut(0, 2).opposite = 3;
        m.corner_mut(1, 0).opposite = 2;
        set_abort(true);
        let mut del: Vec<i32> = Vec::new();
        let mut tainted: BTreeMap<i32, bool> = BTreeMap::new();
        let mut num = 0i32;
        collapse_edge(&mut m, 0, 2, Vec3::new(1.0, 1.0, 0.0), Vec3::ZERO, &mut del, &mut tainted, &mut num, false);
        set_abort(false);
        assert_eq!(num, 0);
        assert!(del.is_empty());
        collapse_edge(&mut m, 0, 2, Vec3::new(1.0, 1.0, 0.0), Vec3::ZERO, &mut del, &mut tainted, &mut num, false);
        assert_eq!(num, 1);
        assert_eq!(del.len(), 1);
        assert_eq!(tainted.len(), 2);
    }
    #[test] fn butterfly_regular() {
        // closed octahedron: every vertex valence 4 (one-sided scheme)
        let mut m = Mesh::new();
        for v in [Vec3::new(1.0,0.0,0.0), Vec3::new(-1.0,0.0,0.0), Vec3::new(0.0,1.0,0.0), Vec3::new(0.0,-1.0,0.0), Vec3::new(0.0,0.0,1.0), Vec3::new(0.0,0.0,-1.0)] {
            m.add_node(Node::new(v));
        }
        for t in [(4,0,2),(4,2,1),(4,1,3),(4,3,0),(5,2,0),(5,1,2),(5,3,1),(5,0,3)] {
            m.add_tri(Triangle::new(t.0, t.1, t.2));
        }
        m.rebuild_corners(0, -1).unwrap();
        m.rebuild_lookup(0, -1);
        let ca = *m.corner(0, 0);
        let cb = cf(&m, ca.opposite);
        let r = butterfly_subdivision(&m, ca, cb);
        assert!(r.is_valid());
        let r2 = modified_butterfly_subdivision(&m, ca, cb, Vec3::ZERO);
        assert!(r2.is_valid());
    }
}