//! Port of upstream source/fileio/iomeshes.cpp (step 19C).
//!
//! Implements writeObjFile/readObjFile (text), writeBobjFile/readBobjFile
//! (binary, gzip) and writeMdataUni/readMdataUni (UniMeshHeader, MD01).
//!
//! Upstream converts positions through the parent solver (dx, grid size):
//! file position = (pos - gs*0.5) * dx on write, and the inverse on Bobj
//! read. The Rust Mesh has no solver parent, so dx and gs are explicit
//! parameters here. Obj read applies NO inverse transform (upstream
//! asymmetry, preserved). Two more upstream quirks are preserved:
//! Obj "vn" normals are parsed but discarded (upstream copies the node
//! and never stores the normal back), and Bobj append is an error.
//! Vortex-sheet extra Bobj blocks are not written; trailing bytes after
//! the triangles are ignored on read, as upstream.

use crate::fileio::{format_f32_g, UniMeshHeader};
use crate::general::{Error, MuTime};
use crate::mesh::{Mesh, MeshDataImpl, Node, Triangle};
use crate::vectorbase::{Real, Vec3, Vec3i};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::{Read as _, Write as _};
use std::mem::size_of;

fn write_gz_bytes(path: &str, data: &[u8], what: &str) -> Result<(), Error> {
    let file = std::fs::File::create(path)
        .map_err(|e| Error::new(format!("{}: can't create '{}': {}", what, path, e)))?;
    let mut enc = GzEncoder::new(file, Compression::fast());
    enc.write_all(data)
        .map_err(|e| Error::new(format!("{}: write failed: {}", what, e)))?;
    enc.finish()
        .map_err(|e| Error::new(format!("{}: finish failed: {}", what, e)))?;
    Ok(())
}

fn read_gz_bytes(path: &str, what: &str) -> Result<Vec<u8>, Error> {
    let file = std::fs::File::open(path)
        .map_err(|e| Error::new(format!("{}: can't open '{}': {}", what, path, e)))?;
    let mut gz = GzDecoder::new(file);
    let mut buf = Vec::new();
    gz.read_to_end(&mut buf)
        .map_err(|e| Error::new(format!("{}: can't read '{}': {}", what, path, e)))?;
    Ok(buf)
}

fn obj_transform(p: Vec3, dx: Real, gs: Vec3i) -> Vec3 {
    Vec3::new(
        (p.x - gs.x as Real * 0.5) * dx,
        (p.y - gs.y as Real * 0.5) * dx,
        (p.z - gs.z as Real * 0.5) * dx,
    )
}

// ---------------------------------------------------------------------------
// Obj (text)
// ---------------------------------------------------------------------------

/// Upstream: int writeObjFile(const string& name, Mesh* mesh);
/// dx/gs mirror the upstream parent-solver normalization.
pub fn write_obj_file(name: &str, mesh: &Mesh, dx: Real, gs: Vec3i) -> Result<(), Error> {
    let file = std::fs::File::create(name)
        .map_err(|e| Error::new(format!("writeObjFile: can't open file '{}': {}", name, e)))?;
    let mut ofs = std::io::BufWriter::new(file);
    writeln!(ofs, "o MantaMesh")
        .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    for node in &mesh.nodes {
        let p = obj_transform(node.pos, dx, gs);
        writeln!(ofs, "v {} {} {} ", format_f32_g(p.x), format_f32_g(p.y), format_f32_g(p.z))
            .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    }
    for node in &mesh.nodes {
        let n = node.normal;
        writeln!(ofs, "vn {} {} {} ", format_f32_g(n.x), format_f32_g(n.y), format_f32_g(n.z))
            .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    }
    for t in &mesh.tris {
        writeln!(ofs, "f {} {} {} ", t.c[0] + 1, t.c[1] + 1, t.c[2] + 1)
            .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    }
    ofs.flush()
        .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    Ok(())
}

struct ObjTokens<'a> {
    toks: Vec<(&'a str, usize)>,
    idx: usize,
    last_line: usize,
}

impl ObjTokens<'_> {
    fn next_token(&mut self) -> Option<&str> {
        let t = self.toks.get(self.idx)?;
        self.idx += 1;
        self.last_line = t.1;
        Some(t.0)
    }
    fn kill_rest_of_line(&mut self) {
        while self.idx < self.toks.len() && self.toks[self.idx].1 == self.last_line {
            self.idx += 1;
        }
    }
    fn parse3(&mut self) -> Result<(Real, Real, Real), Error> {
        let mut vals = [0.0f32; 3];
        for slot in vals.iter_mut() {
            let tok = self.next_token().ok_or_else(|| Error::new("readObjFile: unexpected end of file"))?;
            *slot = tok.parse::<Real>().map_err(|e| Error::new(format!("readObjFile: bad number '{}': {}", tok, e)))?;
        }
        Ok((vals[0], vals[1], vals[2]))
    }
}

/// Upstream: int readObjFile(const std::string& name, Mesh* mesh, bool append);
/// Token-stream semantics mirror upstream operator>> reads (arguments may
/// span lines; the rest of the last consumed line is discarded). No inverse
/// dx/gs transform on read (upstream asymmetry), and vn normals are parsed
/// but discarded (upstream bug preserved).
pub fn read_obj_file(name: &str, mesh: &mut Mesh, append: bool) -> Result<(), Error> {
    let content = std::fs::read_to_string(name)
        .map_err(|e| Error::new(format!("readObjFile: can't open file '{}': {}", name, e)))?;
    if !append {
        mesh.clear();
    }
    let nodebase = mesh.num_nodes();
    let mut cnt = nodebase;
    let mut toks = ObjTokens {
        toks: content
            .lines()
            .enumerate()
            .flat_map(|(li, line)| line.split_whitespace().map(move |t| (t, li)))
            .collect(),
        idx: 0,
        last_line: 0,
    };
    while let Some(id) = toks.next_token() {
        if id.starts_with('#') {
            toks.kill_rest_of_line();
            continue;
        }
        match id {
            "vn" => {
                if mesh.num_nodes() == 0 {
                    return Err(Error::new("readObjFile: invalid amount of nodes"));
                }
                // upstream copies the node and never stores the normal back
                let _parsed = toks.parse3()?;
                if cnt >= mesh.num_nodes() {
                    return Err(Error::new("readObjFile: invalid amount of nodes"));
                }
                cnt += 1;
            }
            "v" => {
                let (x, y, z) = toks.parse3()?;
                mesh.add_node(Node::new(Vec3::new(x, y, z)));
            }
            "g" => {
                let _ = toks.next_token();
            }
            "f" => {
                let mut t = Triangle::new(0, 0, 0);
                for i in 0..3 {
                    let face = toks.next_token().ok_or_else(|| Error::new("readObjFile: unexpected end of file"))?;
                    let head = face.split('/').next().unwrap_or("");
                    let raw: i32 = head.parse().unwrap_or(0);
                    let idx = raw - 1;
                    if idx < 0 {
                        return Err(Error::new("readObjFile: invalid face encountered"));
                    }
                    t.c[i] = idx + nodebase;
                }
                mesh.add_tri(t);
            }
            _ => {}
        }
        toks.kill_rest_of_line();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Bobj (binary, gzip)
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn i32(&mut self) -> Result<i32, Error> {
        if self.pos + 4 > self.data.len() {
            return Err(Error::new("readBobj: truncated file"));
        }
        let v = i32::from_ne_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn f32(&mut self) -> Result<Real, Error> {
        if self.pos + 4 > self.data.len() {
            return Err(Error::new("readBobj: truncated file"));
        }
        let v = Real::from_ne_bytes(self.data[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn vec3f(&mut self) -> Result<Vec3, Error> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
}

fn push_i32(v: &mut Vec<u8>, x: i32) {
    v.extend_from_slice(&x.to_ne_bytes());
}

fn push_f32(v: &mut Vec<u8>, x: Real) {
    v.extend_from_slice(&x.to_ne_bytes());
}

/// Upstream: int writeBobjFile(const string& name, Mesh* mesh);
/// Recomputes vertex normals first (upstream), then writes vertices,
/// normals and triangles in solver-normalized coordinates.
pub fn write_bobj_file(name: &str, mesh: &mut Mesh, dx: Real, gs: Vec3i) -> Result<(), Error> {
    mesh.compute_vertex_normals();
    let mut data = Vec::new();
    push_i32(&mut data, mesh.num_nodes());
    for node in &mesh.nodes {
        let p = obj_transform(node.pos, dx, gs);
        push_f32(&mut data, p.x);
        push_f32(&mut data, p.y);
        push_f32(&mut data, p.z);
    }
    push_i32(&mut data, mesh.num_nodes());
    for node in &mesh.nodes {
        push_f32(&mut data, node.normal.x);
        push_f32(&mut data, node.normal.y);
        push_f32(&mut data, node.normal.z);
    }
    push_i32(&mut data, mesh.num_tris());
    for t in &mesh.tris {
        push_i32(&mut data, t.c[0]);
        push_i32(&mut data, t.c[1]);
        push_i32(&mut data, t.c[2]);
    }
    write_gz_bytes(name, &data, "writeBobj")
}

/// Upstream: int readBobjFile(const string& name, Mesh* mesh, bool append);
/// Append is not implemented upstream (error), preserved here.
pub fn read_bobj_file(name: &str, mesh: &mut Mesh, append: bool, dx: Real, gs: Vec3i) -> Result<(), Error> {
    if append {
        return Err(Error::new("readBobj: append not yet implemented!"));
    }
    mesh.clear();
    let data = read_gz_bytes(name, "readBobj")?;
    let mut cur = Cursor { data: &data, pos: 0 };
    let numv = cur.i32()?;
    if numv < 0 {
        return Err(Error::new("readBobj: negative vertex count"));
    }
    mesh.resize_nodes(numv as usize);
    for i in 0..numv {
        let p = cur.vec3f()?;
        mesh.nodes[i as usize].pos = Vec3::new(
            p.x / dx + gs.x as Real * 0.5,
            p.y / dx + gs.y as Real * 0.5,
            p.z / dx + gs.z as Real * 0.5,
        );
    }
    let numn = cur.i32()?;
    if numn != numv {
        return Err(Error::new(format!("readBobj: normals count {} doesn't match vertices {}", numn, numv)));
    }
    for i in 0..numv {
        mesh.nodes[i as usize].normal = cur.vec3f()?;
    }
    let numt = cur.i32()?;
    if numt < 0 {
        return Err(Error::new("readBobj: negative triangle count"));
    }
    mesh.resize_tris(numt as usize);
    for t in 0..numt {
        let a = cur.i32()?;
        let b = cur.i32()?;
        let c = cur.i32()?;
        if a < 0 || b < 0 || c < 0 {
            return Err(Error::new("readBobj: invalid face encountered"));
        }
        mesh.tris[t as usize].c = [a, b, c];
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Mdata Uni (MD01)
// ---------------------------------------------------------------------------

/// Disk serialization contract for mesh data. Note the f64 case: upstream
/// double-precision builds store single-precision floats on disk
/// (mdataConvertWrite<double>), so DISK_BYTES_PER_ELEMENT is 4 for f64.
pub trait MdataCell: Sized + Clone + Default {
    const DISK_BYTES_PER_ELEMENT: usize;
    fn write_cells(cells: &[Self], out: &mut Vec<u8>);
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self>;
}

impl MdataCell for i32 {
    const DISK_BYTES_PER_ELEMENT: usize = 4;
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * 4;
            v.push(i32::from_ne_bytes(buf[o..o + 4].try_into().unwrap()));
        }
        v
    }
}

impl MdataCell for Real {
    const DISK_BYTES_PER_ELEMENT: usize = 4;
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * 4;
            v.push(Real::from_ne_bytes(buf[o..o + 4].try_into().unwrap()));
        }
        v
    }
}

impl MdataCell for f64 {
    const DISK_BYTES_PER_ELEMENT: usize = 4;
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            let f = *c as Real;
            out.extend_from_slice(&f.to_ne_bytes());
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * 4;
            v.push(Real::from_ne_bytes(buf[o..o + 4].try_into().unwrap()) as f64);
        }
        v
    }
}

impl MdataCell for Vec3 {
    const DISK_BYTES_PER_ELEMENT: usize = 12;
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            for s in c.to_array() {
                out.extend_from_slice(&s.to_ne_bytes());
            }
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * 12;
            let x = Real::from_ne_bytes(buf[o..o + 4].try_into().unwrap());
            let y = Real::from_ne_bytes(buf[o + 4..o + 8].try_into().unwrap());
            let z = Real::from_ne_bytes(buf[o + 8..o + 12].try_into().unwrap());
            v.push(Vec3::new(x, y, z));
        }
        v
    }
}

/// Upstream: template <class T> int writeMdataUni(const std::string& name, MeshDataImpl<T>* mdata);
/// elementType is always 1 (upstream). dimX/dimY/dimZ are left 0 here;
/// upstream leaves them unundefined and its reader ignores them.
pub fn write_mdata_uni<T: MdataCell>(name: &str, mdata: &MeshDataImpl<T>) -> Result<(), Error> {
    let head = UniMeshHeader::new(mdata.data.len() as i32, 0, 0, 0, 1, T::DISK_BYTES_PER_ELEMENT as i32, [0u8; 256], MuTime::new().time);
    let mut data = b"MD01".to_vec();
    data.extend_from_slice(&head.to_bytes());
    T::write_cells(&mdata.data, &mut data);
    write_gz_bytes(name, &data, "writeMdataUni")
}

/// Upstream: template <class T> int readMdataUni(const std::string& name, MeshDataImpl<T>* mdata);
pub fn read_mdata_uni<T: MdataCell>(name: &str, mdata: &mut MeshDataImpl<T>) -> Result<(), Error> {
    let data = read_gz_bytes(name, "readMdataUni")?;
    if data.len() < 4 {
        return Err(Error::new("readMdataUni: file too short for ID"));
    }
    let id: [u8; 4] = data[0..4].try_into().unwrap();
    if id != *b"MD01" {
        return Err(Error::new(format!("readMdataUni: unknown header {:?}", String::from_utf8_lossy(&id))));
    }
    let n = size_of::<UniMeshHeader>();
    if data.len() < 4 + n {
        return Err(Error::new("readMdataUni: file too short for UniMeshHeader"));
    }
    let h = UniMeshHeader::from_bytes(&data[4..4 + n])?;
    if h.element_type != 1 {
        return Err(Error::new(format!("readMdataUni: mdata type doesn't match: elementType {} vs 1", h.element_type)));
    }
    if h.bytes_per_element as usize != T::DISK_BYTES_PER_ELEMENT {
        return Err(Error::new(format!("readMdataUni: mdata element size doesn't match: {} vs {}", h.bytes_per_element, T::DISK_BYTES_PER_ELEMENT)));
    }
    if h.dim < 0 {
        return Err(Error::new("readMdataUni: negative mdata size"));
    }
    let num = h.dim as usize;
    let expected = num * T::DISK_BYTES_PER_ELEMENT;
    let pos = 4 + n;
    if data.len() < pos + expected {
        return Err(Error::new(format!("readMdataUni: file too short: {} bytes, expected {}", data.len() - pos, expected)));
    }
    mdata.data = T::read_cells(&data[pos..pos + expected], num);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> String {
        std::env::temp_dir().join(name).to_str().unwrap().to_string()
    }

    fn tetra_mesh() -> Mesh {
        let mut m = Mesh::new();
        m.add_node(Node::new(Vec3::new(0.0, 0.0, 0.0)));
        m.add_node(Node::new(Vec3::new(2.0, 0.0, 0.0)));
        m.add_node(Node::new(Vec3::new(0.0, 2.0, 0.0)));
        m.add_node(Node::new(Vec3::new(0.0, 0.0, 2.0)));
        m.add_tri(Triangle::new(0, 2, 1));
        m.add_tri(Triangle::new(0, 1, 3));
        m.add_tri(Triangle::new(0, 3, 2));
        m.add_tri(Triangle::new(1, 2, 3));
        m
    }

    #[test]
    fn obj_roundtrip_exact() {
        let src = tetra_mesh();
        let path = temp_path("mantarust_mesh.obj");
        write_obj_file(&path, &src, 1.0, Vec3i::new(0, 0, 0)).unwrap();
        let mut dst = Mesh::new();
        read_obj_file(&path, &mut dst, false).unwrap();
        assert_eq!(dst.num_nodes(), 4);
        assert_eq!(dst.num_tris(), 4);
        for i in 0..4 {
            assert_eq!(dst.nodes[i].pos, src.nodes[i].pos);
            // upstream bug: vn normals are read but discarded
            assert_eq!(dst.nodes[i].normal, Vec3::ZERO);
        }
        for t in 0..4 {
            assert_eq!(dst.tris[t].c, src.tris[t].c);
        }
    }

    #[test]
    fn obj_write_content() {
        let mut src = tetra_mesh();
        src.nodes[0].normal = Vec3::new(1.0, 0.0, 0.0);
        let path = temp_path("mantarust_mesh_content.obj");
        write_obj_file(&path, &src, 1.0, Vec3i::new(0, 0, 0)).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("o MantaMesh\n"), "header: {:?}", text);
        assert!(text.contains("v 0 0 0 \n"), "v0: {:?}", text);
        assert!(text.contains("v 2 0 0 \n"), "v1: {:?}", text);
        assert!(text.contains("vn 1 0 0 \n"), "vn0: {:?}", text);
        assert!(text.contains("f 1 3 2 \n"), "f0: {:?}", text);
    }

    #[test]
    fn obj_fixture_and_append() {
        let path = temp_path("mantarust_mesh_fixture.obj");
        let text = concat!(
            "o MantaMesh\n",
            "v 1 2 3\n",
            "v 4 5 6\n",
            "v 7 8 9\n",
            "vn 0 1 0\n",
            "f 1/1/1 2/2/2 3/3/3\n"
        );
        std::fs::write(&path, text).unwrap();
        let mut m = Mesh::new();
        read_obj_file(&path, &mut m, false).unwrap();
        assert_eq!(m.num_nodes(), 3);
        assert_eq!(m.nodes[0].pos, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(m.nodes[2].pos, Vec3::new(7.0, 8.0, 9.0));
        assert_eq!(m.tris[0].c, [0, 1, 2]);
        assert_eq!(m.nodes[0].normal, Vec3::ZERO);
        // append: face indices are offset by the existing node count
        let path2 = temp_path("mantarust_mesh_fixture2.obj");
        std::fs::write(&path2, "v 10 10 10\nf 1 1 1\n").unwrap();
        read_obj_file(&path2, &mut m, true).unwrap();
        assert_eq!(m.num_nodes(), 4);
        assert_eq!(m.nodes[3].pos, Vec3::new(10.0, 10.0, 10.0));
        assert_eq!(m.tris.len(), 2);
        assert_eq!(m.tris[1].c, [3, 3, 3]);
    }

    #[test]
    fn obj_args_across_lines() {
        // upstream operator>> reads arguments across line boundaries;
        // the rest of the last consumed line is then discarded
        let path = temp_path("mantarust_mesh_wrapped.obj");
        std::fs::write(&path, "v 1\n2 3\nf 1 1\n1\n").unwrap();
        let mut m = Mesh::new();
        read_obj_file(&path, &mut m, false).unwrap();
        assert_eq!(m.nodes[0].pos, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(m.tris[0].c, [0, 0, 0]);
    }

    #[test]
    fn obj_invalid_face_err() {
        let path = temp_path("mantarust_mesh_badface.obj");
        std::fs::write(&path, "v 0 0 0\nf 0 1 1\n").unwrap();
        let mut m = Mesh::new();
        assert!(read_obj_file(&path, &mut m, false).is_err());
    }

    #[test]
    fn bobj_roundtrip() {
        let mut src = tetra_mesh();
        let dx = 0.5;
        let gs = Vec3i::new(8, 8, 8);
        let path = temp_path("mantarust_mesh.bobj.gz");
        write_bobj_file(&path, &mut src, dx, gs).unwrap();
        let mut dst = Mesh::new();
        read_bobj_file(&path, &mut dst, false, dx, gs).unwrap();
        assert_eq!(dst.num_nodes(), 4);
        assert_eq!(dst.num_tris(), 4);
        for i in 0..4 {
            assert_eq!(dst.nodes[i].pos, src.nodes[i].pos);
            assert_eq!(dst.nodes[i].normal, src.nodes[i].normal);
        }
        for t in 0..4 {
            assert_eq!(dst.tris[t].c, src.tris[t].c);
        }
    }

    #[test]
    fn bobj_fixture_layout() {
        // hand-built upstream layout: counts, file-space positions,
        // normals, triangle indices (all gzip compressed)
        let mut data = Vec::new();
        push_i32(&mut data, 3);
        for p in [(0.0f32, 0.0f32, 0.0f32), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)] {
            push_f32(&mut data, p.0);
            push_f32(&mut data, p.1);
            push_f32(&mut data, p.2);
        }
        push_i32(&mut data, 3);
        for _ in 0..3 {
            push_f32(&mut data, 0.0);
            push_f32(&mut data, 0.0);
            push_f32(&mut data, 1.0);
        }
        push_i32(&mut data, 1);
        push_i32(&mut data, 0);
        push_i32(&mut data, 1);
        push_i32(&mut data, 2);
        let path = temp_path("mantarust_mesh_fixture.bobj.gz");
        write_gz_bytes(&path, &data, "fixture").unwrap();
        let mut m = Mesh::new();
        read_bobj_file(&path, &mut m, false, 2.0, Vec3i::new(4, 4, 4)).unwrap();
        assert_eq!(m.nodes[0].pos, Vec3::new(2.0, 2.0, 2.0));
        assert_eq!(m.nodes[1].pos, Vec3::new(2.5, 2.0, 2.0));
        assert_eq!(m.nodes[2].pos, Vec3::new(2.0, 2.5, 2.0));
        assert_eq!(m.nodes[0].normal, Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(m.tris[0].c, [0, 1, 2]);
    }

    #[test]
    fn bobj_append_err() {
        let path = temp_path("mantarust_mesh_append.bobj.gz");
        let mut m = tetra_mesh();
        assert!(read_bobj_file(&path, &mut m, true, 1.0, Vec3i::new(0, 0, 0)).is_err());
    }

    #[test]
    fn bobj_truncated_err() {
        let mut src = tetra_mesh();
        let path = temp_path("mantarust_mesh_trunc.bobj.gz");
        write_bobj_file(&path, &mut src, 1.0, Vec3i::new(0, 0, 0)).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b.truncate(b.len() / 2);
        std::fs::write(&path, &b).unwrap();
        let mut dst = Mesh::new();
        assert!(read_bobj_file(&path, &mut dst, false, 1.0, Vec3i::new(0, 0, 0)).is_err());
    }

    #[test]
    fn mdata_int_roundtrip() {
        let src = MeshDataImpl::<i32>::from_data(vec![1, -2, 3, 0]);
        let path = temp_path("mantarust_mdata_int.gz");
        write_mdata_uni(&path, &src).unwrap();
        let mut dst = MeshDataImpl::<i32>::new();
        read_mdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn mdata_real_roundtrip() {
        let src = MeshDataImpl::<Real>::from_data(vec![0.5, -1.25, 3.0]);
        let path = temp_path("mantarust_mdata_real.gz");
        write_mdata_uni(&path, &src).unwrap();
        let mut dst = MeshDataImpl::<Real>::new();
        read_mdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn mdata_vec3_roundtrip() {
        let src = MeshDataImpl::<Vec3>::from_data(vec![Vec3::new(1.0, 2.0, 3.0), Vec3::new(-0.5, 0.25, 4.0)]);
        let path = temp_path("mantarust_mdata_vec3.gz");
        write_mdata_uni(&path, &src).unwrap();
        let mut dst = MeshDataImpl::<Vec3>::new();
        read_mdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn mdata_f64_roundtrip_via_disk_f32() {
        // upstream double builds convert f64 -> f32 on disk and back;
        // dyadic values are exact in f32, so the roundtrip is lossless
        let src = MeshDataImpl::<f64>::from_data(vec![0.5, -2.5, 123456.0, 0.125]);
        let path = temp_path("mantarust_mdata_f64.gz");
        write_mdata_uni(&path, &src).unwrap();
        let mut dst = MeshDataImpl::<f64>::new();
        read_mdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn mdata_disk_f32_fixture_to_f64_and_real() {
        let head = UniMeshHeader::new(2, 0, 0, 0, 1, 4, [0u8; 256], 0);
        let mut data = b"MD01".to_vec();
        data.extend_from_slice(&head.to_bytes());
        data.extend_from_slice(&1.5f32.to_ne_bytes());
        data.extend_from_slice(&(-0.25f32).to_ne_bytes());
        let path = temp_path("mantarust_mdata_fixture.gz");
        write_gz_bytes(&path, &data, "fixture").unwrap();
        let mut as_f64 = MeshDataImpl::<f64>::new();
        read_mdata_uni(&path, &mut as_f64).unwrap();
        assert_eq!(as_f64.data, vec![1.5, -0.25]);
        let mut as_real = MeshDataImpl::<Real>::new();
        read_mdata_uni(&path, &mut as_real).unwrap();
        assert_eq!(as_real.data, vec![1.5f32, -0.25f32]);
    }

    #[test]
    fn mdata_wrong_bytes_err() {
        let head = UniMeshHeader::new(2, 0, 0, 0, 1, 8, [0u8; 256], 0);
        let mut data = b"MD01".to_vec();
        data.extend_from_slice(&head.to_bytes());
        data.extend_from_slice(&[0u8; 16]);
        let path = temp_path("mantarust_mdata_bad.gz");
        write_gz_bytes(&path, &data, "fixture").unwrap();
        let mut dst = MeshDataImpl::<Real>::new();
        assert!(read_mdata_uni(&path, &mut dst).is_err());
    }
}

