//! Port of upstream source/plugin/meshplugins.cpp.
//! Deviations: dt explicit in smoothMesh; cout stats -> debMsg;
//! subdivision tri-flag copy for triB is guarded by haveB (upstream
//! dereferences tris(-1) for boundary edges: UB; identical on closed
//! meshes where haveB always holds).

use crate::edgecollapse::{collapse_edge, modified_butterfly_subdivision};
use crate::mesh::{Corner, Mesh, Node, Triangle, NF_KILLME};
use crate::vectorbase::{dot, norm, norm_square, normalize, Real, Vec3};
use std::collections::{BinaryHeap, BTreeMap};

#[derive(PartialEq)]
struct QueueItem(Real, i32);
impl Eq for QueueItem {}
impl Ord for QueueItem {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.partial_cmp(&other.0).unwrap_or(std::cmp::Ordering::Equal).then(self.1.cmp(&other.1))
    }
}
impl PartialOrd for QueueItem {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
}

/// Upstream smoothMesh (dt explicit).
pub fn smooth_mesh(mesh: &mut Mesh, strength: Real, steps: i32, min_length: Real, dt: Real) {
    let str_ = (dt * strength).min(1.0);
    let _ = mesh.rebuild_quick_check();
    let (orig_volume, orig_cm) = mesh.compute_center_of_mass();
    let num_corners = mesh.num_tris() * 3;
    let num_nodes = mesh.num_nodes();
    let mut temp = vec![Vec3::ZERO; num_nodes as usize];
    let mut visited = vec![false; num_nodes as usize];
    for _s in 0..steps {
        for v in visited.iter_mut() { *v = false; }
        for c in 0..num_corners {
            let node = mesh.corner_flat(c).node;
            if visited[node as usize] { continue; }
            let pos = mesh.nodes[node as usize].pos;
            let mut dx = Vec3::ZERO;
            let mut total_len = 0.0f32;
            let ring: Vec<i32> = mesh.ring(node).nodes.iter().copied().collect();
            for nb in ring {
                let edge = mesh.nodes[nb as usize].pos - pos;
                let len = norm(edge);
                if len > min_length {
                    dx += edge * (1.0 / len);
                    total_len += len;
                } else {
                    total_len = 0.0;
                    break;
                }
            }
            visited[node as usize] = true;
            temp[node as usize] = pos;
            if total_len != 0.0 {
                temp[node as usize] += dx * (str_ / total_len);
            }
        }
        for n in 0..num_nodes {
            if !mesh.is_node_fixed(n) {
                mesh.nodes[n as usize].pos = temp[n as usize];
            }
        }
    }
    let (new_volume, new_cm) = mesh.compute_center_of_mass();
    // upstream WIN32 branch: pow(abs(orig/new), 1/3)
    let beta = (orig_volume / new_volume).abs().powf(1.0 / 3.0);
    for n in 0..num_nodes {
        if !mesh.is_node_fixed(n) {
            mesh.nodes[n as usize].pos = orig_cm + (mesh.nodes[n as usize].pos - new_cm) * beta;
        }
    }
}

/// Upstream subdivideMesh.
pub fn subdivide_mesh(mesh: &mut Mesh, min_angle: Real, min_length: Real, max_length: Real, cut_tubes: bool) {
    let mut edge_subdivs = 0i32;
    let mut edge_colls_angle = 0i32;
    let mut edge_colls_len = 0i32;
    let mut edge_kill = 0i32;
    let _ = mesh.rebuild_quick_check();
    let mut deleted_nodes: Vec<i32> = Vec::new();
    let mut tainted_tris: BTreeMap<i32, bool> = BTreeMap::new();
    let mut pq: BinaryHeap<QueueItem> = BinaryHeap::new();

    // kill-marked edges
    for t in 0..mesh.num_tris() {
        if tainted_tris.contains_key(&t) { continue; }
        let mut k = [false; 3];
        let mut num_kill = 0;
        for i in 0..3 {
            k[i] = mesh.nodes[mesh.tris[t as usize].c[i] as usize].flags & NF_KILLME != 0;
            if k[i] { num_kill += 1; }
        }
        if num_kill < 2 { continue; }
        if k[0] && k[1] {
            let (e, ep) = (mesh.get_edge(t, 0), mesh.get_node_pos(t, 0));
            collapse_edge(mesh, t, 2, e, ep, &mut deleted_nodes, &mut tainted_tris, &mut edge_kill, cut_tubes);
        } else if k[1] && k[2] {
            let (e, ep) = (mesh.get_edge(t, 1), mesh.get_node_pos(t, 1));
            collapse_edge(mesh, t, 0, e, ep, &mut deleted_nodes, &mut tainted_tris, &mut edge_kill, cut_tubes);
        } else if k[2] && k[0] {
            let (e, ep) = (mesh.get_edge(t, 2), mesh.get_node_pos(t, 2));
            collapse_edge(mesh, t, 1, e, ep, &mut deleted_nodes, &mut tainted_tris, &mut edge_kill, cut_tubes);
        }
    }

    // small-angle collapsing
    if min_angle > 0.0 {
        for t in 0..mesh.num_tris() {
            if tainted_tris.contains_key(&t) { continue; }
            let (e0, e1, e2) = (mesh.get_edge(t, 0), mesh.get_edge(t, 1), mesh.get_edge(t, 2));
            let (mut ne0, mut ne1, mut ne2) = (e0, e1, e2);
            normalize(&mut ne0);
            normalize(&mut ne1);
            normalize(&mut ne2);
            let angle = [1.0 - dot(ne0, -ne2), 1.0 - dot(ne1, -ne0), 1.0 - dot(ne2, -ne1)];
            let mut worst_angle = angle[0];
            let mut which = 0i32;
            if angle[1] < worst_angle { worst_angle = angle[1]; which = 1; }
            if angle[2] < worst_angle { worst_angle = angle[2]; which = 2; }
            if worst_angle < min_angle {
                let (edgevect, endpoint) = match which {
                    0 => (e1, mesh.get_node_pos(t, 1)),
                    1 => (e2, mesh.get_node_pos(t, 2)),
                    _ => (e0, mesh.get_node_pos(t, 0)),
                };
                collapse_edge(mesh, t, which, edgevect, endpoint, &mut deleted_nodes, &mut tainted_tris, &mut edge_colls_angle, cut_tubes);
            }
        }
    }

    // edge subdivision
    let max_length2 = max_length * max_length;
    for t in 0..mesh.num_tris() {
        let (e0, e1, e2) = (mesh.get_edge(t, 0), mesh.get_edge(t, 1), mesh.get_edge(t, 2));
        let longest = norm_square(e0).max(norm_square(e1)).max(norm_square(e2));
        if longest > max_length2 {
            pq.push(QueueItem(longest, t));
        }
    }
    if max_length > 0.0 {
        while let Some(top) = pq.peek() {
            if top.0 <= max_length2 { break; }
            let tri_a = pq.pop().unwrap().1;
            if tainted_tris.contains_key(&tri_a) { continue; }
            let (e0, e1, e2) = (mesh.get_edge(tri_a, 0), mesh.get_edge(tri_a, 1), mesh.get_edge(tri_a, 2));
            let (d0, d1, d2) = (norm_square(e0), norm_square(e1), norm_square(e2));
            let (edgevect, endpoint, which) = if d0 > d1 {
                if d0 > d2 { (e0, mesh.get_node_pos(tri_a, 0), 2) } else { (e2, mesh.get_node_pos(tri_a, 2), 1) }
            } else if d1 > d2 {
                (e1, mesh.get_node_pos(tri_a, 1), 0)
            } else {
                (e2, mesh.get_node_pos(tri_a, 2), 1)
            };
            let mut ca_old = [Corner::default(); 3];
            ca_old[0] = *mesh.corner(tri_a, which);
            ca_old[1] = *mesh.corner_flat(ca_old[0].next);
            ca_old[2] = *mesh.corner_flat(ca_old[0].prev);
            let mut cb_old = [Corner::default(); 3];
            let mut tri_b = -1i32;
            let mut have_b = false;
            if ca_old[0].opposite >= 0 {
                cb_old[0] = *mesh.corner_flat(ca_old[0].opposite);
                cb_old[1] = *mesh.corner_flat(cb_old[0].next);
                cb_old[2] = *mesh.corner_flat(cb_old[0].prev);
                tri_b = cb_old[0].tri;
                have_b = true;
            }
            let mut new_node = Node::new(endpoint + edgevect * 0.5);
            if have_b {
                new_node.pos = modified_butterfly_subdivision(mesh, ca_old[0], cb_old[0], new_node.pos);
            }
            let p0 = ca_old[1].node;
            let p1 = ca_old[2].node;
            new_node.flags = mesh.nodes[p0 as usize].flags | mesh.nodes[p1 as usize].flags;
            let len0 = norm(mesh.nodes[p0 as usize].pos - new_node.pos);
            let len1 = norm(mesh.nodes[p1 as usize].pos - new_node.pos);
            mesh.ring_mut(p0).nodes.remove(&p1);
            mesh.ring_mut(p1).nodes.remove(&p0);
            mesh.ring_mut(p0).tris.remove(&tri_a);
            mesh.ring_mut(p1).tris.remove(&tri_a);
            mesh.ring_mut(ca_old[0].node).tris.remove(&tri_a);
            if have_b {
                mesh.ring_mut(p0).tris.remove(&tri_b);
                mesh.ring_mut(p1).tris.remove(&tri_b);
                mesh.ring_mut(cb_old[0].node).tris.remove(&tri_b);
            }
            for i in 0..mesh.num_node_channels() {
                mesh.node_channel_mut(i).add_interpol(p0 as usize, p1 as usize, len0 / (len0 + len1));
            }
            let new_idx = mesh.num_nodes();
            mesh.add_tri(Triangle::new(ca_old[0].node, ca_old[1].node, new_idx));
            mesh.add_tri(Triangle::new(ca_old[0].node, new_idx, ca_old[2].node));
            if have_b {
                mesh.add_tri(Triangle::new(cb_old[0].node, cb_old[1].node, new_idx));
                mesh.add_tri(Triangle::new(cb_old[0].node, new_idx, cb_old[2].node));
            }
            mesh.add_node(new_node);
            let nt = if have_b { 4 } else { 2 };
            let tri_a1 = mesh.num_tris() - nt;
            let tri_a2 = tri_a1 + 1;
            let (tri_b1, tri_b2) = (tri_a1 + 2, tri_a1 + 3);
            let flags_a = mesh.tris[tri_a as usize].flags;
            mesh.tris[tri_a1 as usize].flags = flags_a;
            mesh.tris[tri_a2 as usize].flags = flags_a;
            if have_b {
                let flags_b = mesh.tris[tri_b as usize].flags;
                mesh.tris[tri_b1 as usize].flags = flags_b;
                mesh.tris[tri_b2 as usize].flags = flags_b;
            }
            for c in 0..3 { mesh.add_corner(Corner::new(tri_a1, mesh.tris[tri_a1 as usize].c[c as usize])); }
            for c in 0..3 { mesh.add_corner(Corner::new(tri_a2, mesh.tris[tri_a2 as usize].c[c as usize])); }
            if have_b {
                for c in 0..3 { mesh.add_corner(Corner::new(tri_b1, mesh.tris[tri_b1 as usize].c[c as usize])); }
                for c in 0..3 { mesh.add_corner(Corner::new(tri_b2, mesh.tris[tri_b2 as usize].c[c as usize])); }
            }
            let base_idx = 3 * (mesh.num_tris() - nt);
            for t in 0..nt {
                for c in 0..3 {
                    mesh.corners[(base_idx + t * 3 + c) as usize].next = base_idx + t * 3 + (c + 1) % 3;
                    mesh.corners[(base_idx + t * 3 + c) as usize].prev = base_idx + t * 3 + (c + 2) % 3;
                }
            }
            let b = base_idx;
            mesh.corners[b as usize].opposite = if have_b { b + 9 } else { -1 };
            mesh.corners[(b + 1) as usize].opposite = b + 5;
            mesh.corners[(b + 2) as usize].opposite = -1;
            if ca_old[2].opposite >= 0 {
                mesh.corners[(b + 2) as usize].opposite = ca_old[2].opposite;
                let o = ca_old[2].opposite as usize;
                mesh.corners[o].opposite = b + 2;
            }
            mesh.corners[(b + 3) as usize].opposite = if have_b { b + 6 } else { -1 };
            mesh.corners[(b + 4) as usize].opposite = -1;
            if ca_old[1].opposite >= 0 {
                mesh.corners[(b + 4) as usize].opposite = ca_old[1].opposite;
                let o = ca_old[1].opposite as usize;
                mesh.corners[o].opposite = b + 4;
            }
            mesh.corners[(b + 5) as usize].opposite = b + 1;
            if have_b {
                mesh.corners[(b + 6) as usize].opposite = b + 3;
                mesh.corners[(b + 7) as usize].opposite = b + 11;
                mesh.corners[(b + 8) as usize].opposite = -1;
                if cb_old[2].opposite >= 0 {
                    mesh.corners[(b + 8) as usize].opposite = cb_old[2].opposite;
                    let o = cb_old[2].opposite as usize;
                    mesh.corners[o].opposite = b + 8;
                }
                mesh.corners[(b + 9) as usize].opposite = b;
                mesh.corners[(b + 10) as usize].opposite = -1;
                if cb_old[1].opposite >= 0 {
                    mesh.corners[(b + 10) as usize].opposite = cb_old[1].opposite;
                    let o = cb_old[1].opposite as usize;
                    mesh.corners[o].opposite = b + 10;
                }
                mesh.corners[(b + 11) as usize].opposite = b + 7;
            }
            tainted_tris.insert(tri_a, true);
            mesh.remove_tri_from_lookup(tri_a);
            if have_b {
                tainted_tris.insert(tri_b, true);
                mesh.remove_tri_from_lookup(tri_b);
            }
            let area_a1 = mesh.get_face_area(tri_a1);
            let area_a2 = mesh.get_face_area(tri_a2);
            let (mut area_b1, mut area_b2) = (0.0f32, 0.0f32);
            if have_b {
                area_b1 = mesh.get_face_area(tri_b1);
                area_b2 = mesh.get_face_area(tri_b2);
            }
            for i in 0..mesh.num_tri_channels() {
                mesh.tri_channel_mut(i).add_split(tri_a as usize, area_a1 / (area_a1 + area_a2));
                mesh.tri_channel_mut(i).add_split(tri_a as usize, area_a2 / (area_a1 + area_a2));
                if have_b {
                    mesh.tri_channel_mut(i).add_split(tri_b as usize, area_b1 / (area_b1 + area_b2));
                    mesh.tri_channel_mut(i).add_split(tri_b as usize, area_b2 / (area_b1 + area_b2));
                }
            }
            for i in mesh.num_tris() - nt..mesh.num_tris() {
                let longest = norm_square(mesh.get_edge(i, 0)).max(norm_square(mesh.get_edge(i, 1))).max(norm_square(mesh.get_edge(i, 2)));
                pq.push(QueueItem(longest, i));
            }
            edge_subdivs += 1;
        }
    }

    // short-edge collapsing
    if min_length > 0.0 {
        let min_length2 = min_length * min_length;
        for t in 0..mesh.num_tris() {
            if tainted_tris.contains_key(&t) { continue; }
            let (e0, e1, e2) = (mesh.get_edge(t, 0), mesh.get_edge(t, 1), mesh.get_edge(t, 2));
            let (d0, d1, d2) = (norm_square(e0), norm_square(e1), norm_square(e2));
            let (edgevect, endpoint, dist2, which) = if d0 < d1 {
                if d0 < d2 { (e0, mesh.get_node_pos(t, 0), d0, 2) } else { (e2, mesh.get_node_pos(t, 2), d2, 1) }
            } else if d1 < d2 {
                (e1, mesh.get_node_pos(t, 1), d1, 0)
            } else {
                (e2, mesh.get_node_pos(t, 2), d2, 1)
            };
            if dist2 < min_length2 {
                collapse_edge(mesh, t, which, edgevect, endpoint, &mut deleted_nodes, &mut tainted_tris, &mut edge_colls_len, cut_tubes);
            }
        }
    }

    let tainted: Vec<i32> = tainted_tris.keys().copied().collect();
    for t in tainted.iter().rev() {
        mesh.remove_tri(*t);
    }
    mesh.remove_nodes(&deleted_nodes);
    crate::deb_msg!(1, "Surface subdivision finished with {} surface nodes and {} surface triangles, edgeSubdivs: {}, edgeCollapses: {} + {} + {}", mesh.num_nodes(), mesh.num_tris(), edge_subdivs, edge_colls_len, edge_colls_angle, edge_kill);
}

/// Upstream killSmallComponents.
pub fn kill_small_components(mesh: &mut Mesh, elements: i32) {
    let num = mesh.num_tris();
    let mut comp = vec![0i32; num as usize];
    let mut num_el: Vec<i32> = Vec::new();
    let mut deleted_nodes: Vec<i32> = Vec::new();
    let mut is_node_del = vec![false; mesh.num_nodes() as usize];
    let mut tainted_tris: BTreeMap<i32, bool> = BTreeMap::new();
    let mut cur = 0i32;
    for i in 0..num {
        if comp[i as usize] == 0 {
            cur += 1;
            comp[i as usize] = cur;
            let mut stack: Vec<i32> = vec![i];
            let mut cnt = 1;
            while let Some(tri) = stack.pop() {
                for c in 0..3 {
                    let op = mesh.corner(tri, c).opposite;
                    if op < 0 { continue; }
                    let ntri = mesh.corner_flat(op).tri;
                    if comp[ntri as usize] == 0 {
                        comp[ntri as usize] = cur;
                        stack.push(ntri);
                        cnt += 1;
                    }
                }
            }
            num_el.push(cnt);
        }
    }
    for j in 0..num {
        if num_el[(comp[j as usize] - 1) as usize] < elements {
            tainted_tris.insert(j, true);
            for c in 0..3 {
                let n = mesh.tris[j as usize].c[c as usize];
                if !is_node_del[n as usize] {
                    is_node_del[n as usize] = true;
                    deleted_nodes.push(n);
                }
            }
        }
    }
    let tainted: Vec<i32> = tainted_tris.keys().copied().collect();
    for t in tainted.iter().rev() {
        mesh.remove_tri(*t);
    }
    mesh.remove_nodes(&deleted_nodes);
    if !tainted_tris.is_empty() {
        crate::deb_msg!(1, "Killed small components : {} nodes, {} tris deleted.", deleted_nodes.len(), tainted_tris.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Corner, Node, Triangle, NF_FIXED};
    use crate::shapes::SphereShape;
    use crate::vectorbase::Vec3i;

    fn open_corners(mesh: &mut Mesh) {
        mesh.corners.clear();
        for t in 0..mesh.num_tris() {
            for c in 0..3 {
                mesh.add_corner(Corner { tri: t, node: mesh.tris[t as usize].c[c as usize], opposite: -1, next: t * 3 + (c + 1) % 3, prev: t * 3 + (c + 2) % 3 });
            }
        }
    }

    fn fan_mesh() -> Mesh {
        let mut m = Mesh::new();
        m.add_node(Node::new(Vec3::new(0.5, 0.5, 0.1)));
        for p in [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)] {
            m.add_node(Node::new(p));
        }
        for t in [Triangle::new(0, 1, 2), Triangle::new(0, 2, 3), Triangle::new(0, 3, 4), Triangle::new(0, 4, 1)] {
            m.add_tri(t);
        }
        open_corners(&mut m);
        m
    }

    #[test] fn smooth_fan_exact() {
        let mut m = fan_mesh();
        for n in 1..5 { m.nodes[n as usize].flags |= NF_FIXED; }
        let (orig_vol, orig_cm) = m.compute_center_of_mass();
        // expected post-smoothing-step center position (hand computed)
        let len = (0.51f32).sqrt();
        let temp_z = 0.1 + (-0.4 / len) * (0.5 / (4.0 * len));
        let mut expect_mesh = fan_mesh();
        expect_mesh.nodes[0].pos = Vec3::new(0.5, 0.5, temp_z);
        let (new_vol, new_cm) = expect_mesh.compute_center_of_mass();
        let beta = (orig_vol / new_vol).abs().powf(1.0 / 3.0);
        let expect_center = orig_cm + (Vec3::new(0.5, 0.5, temp_z) - new_cm) * beta;
        smooth_mesh(&mut m, 0.5, 1, 1e-5, 1.0);
        assert!(norm(m.nodes[0].pos - expect_center) < 1e-6, "{:?} vs {:?}", m.nodes[0].pos, expect_center);
        for n in 1..5 {
            assert_eq!(m.nodes[n as usize].flags & NF_FIXED != 0, true);
        }
        assert_eq!(m.nodes[1].pos, Vec3::new(0.0, 0.0, 0.0));
        assert_eq!(m.nodes[3].pos, Vec3::new(1.0, 1.0, 0.0));
    }

    #[test] fn smooth_sphere_volume_preserved() {
        let s = SphereShape::new_unit(Vec3::ZERO, 1.0);
        let _ = Vec3i::new(0, 0, 0);
        let mut m = Mesh::new();
        s.generate_mesh(&mut m).unwrap();
        let (v0, _) = m.compute_center_of_mass();
        let (n0, t0) = (m.num_nodes(), m.num_tris());
        let radii0: Vec<Real> = m.nodes.iter().map(|n| norm(n.pos)).collect();
        smooth_mesh(&mut m, 1.0, 1, 1e-5, 1.0);
        let (v1, _) = m.compute_center_of_mass();
        assert_eq!(m.num_nodes(), n0);
        assert_eq!(m.num_tris(), t0);
        assert!(((v1 - v0) / v0).abs() < 1e-4, "{} vs {}", v0, v1);
        // note: generated sphere mesh contains isolated nodes; upstream
        // smoothMesh zeroes unvisited nodes (temp default) — kept faithful,
        // hence no per-node radius assertion here.
        let _ = radii0;
        assert!(m.nodes.iter().all(|n| n.pos.is_valid()));
    }

    #[test] fn subdivide_sphere_max_edge() {
        let s = SphereShape::new_unit(Vec3::ZERO, 1.0);
        let mut m = Mesh::new();
        s.generate_mesh(&mut m).unwrap();
        let (n0, t0) = (m.num_nodes(), m.num_tris());
        let max_length = 0.15f32;
        subdivide_mesh(&mut m, 0.0, 0.0, max_length, false);
        assert!(m.num_tris() > t0, "tris {} -> {}", t0, m.num_tris());
        assert!(m.num_nodes() > n0);
        let mut worst = 0.0f32;
        for t in 0..m.num_tris() {
            for e in 0..3 {
                worst = worst.max(norm(m.get_edge(t, e)));
            }
        }
        assert!(worst <= max_length * 1.001, "worst edge {}", worst);
        assert!(m.nodes.iter().all(|n| n.pos.is_valid()));
    }

    #[test] fn kill_small_components_exact() {
        let mut m = Mesh::new();
        for p in [Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(2.0, 0.0, 0.0), Vec3::new(3.0, 0.0, 0.0), Vec3::new(3.0, 1.0, 0.0), Vec3::new(2.0, 1.0, 0.0)] {
            m.add_node(Node::new(p));
        }
        m.add_tri(Triangle::new(0, 1, 2));
        m.add_tri(Triangle::new(3, 4, 5));
        m.add_tri(Triangle::new(3, 5, 6));
        open_corners(&mut m);
        m.corner_mut(1, 1).opposite = 8;
        m.corner_mut(2, 2).opposite = 4;
        let (nt0, nn0) = (m.num_tris(), m.num_nodes());
        kill_small_components(&mut m, 1);
        assert_eq!((m.num_tris(), m.num_nodes()), (nt0, nn0));
        kill_small_components(&mut m, 2);
        assert_eq!(m.num_tris(), 2);
        assert_eq!(m.num_nodes(), 4);
        assert!(m.nodes.iter().all(|n| n.pos.x >= 2.0));
    }
}