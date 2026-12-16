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

/// Read a gzip file's available decompressed prefix plus a clean-EOF
/// flag (upstream gzreads into caller buffers; gzclose then reports
/// stream errors). A missing file is Err (upstream: gzopen null).
fn read_gz_available(path: &str, what: &str) -> Result<(Vec<u8>, bool), Error> {
    let file = std::fs::File::open(path)
        .map_err(|e| Error::new(format!("{}: can't open '{}': {}", what, path, e)))?;
    let mut gz = GzDecoder::new(file);
    let mut buf = Vec::new();
    let stream_ok = gz.read_to_end(&mut buf).is_ok();
    Ok((buf, stream_ok))
}

/// Overlay a possibly-short payload prefix onto current mdata bytes,
/// mirroring upstream gzread directly into the destination buffer.
fn overlay_mdata<T: MdataCell>(data: &mut Vec<T>, payload: &[u8]) {
    let total = data.len() * T::DISK_BYTES_PER_ELEMENT;
    let n = payload.len().min(total);
    if n == 0 {
        return;
    }
    let mut bytes = Vec::with_capacity(total);
    T::write_cells(data, &mut bytes);
    bytes[..n].copy_from_slice(&payload[..n]);
    *data = T::read_cells(&bytes, data.len());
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
    // upstream writes via text-mode ofstream (CRLF on Windows)
    let nl = if cfg!(windows) { "\r\n" } else { "\n" };
    write!(ofs, "o MantaMesh{}", nl)
        .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    for node in &mesh.nodes {
        let p = obj_transform(node.pos, dx, gs);
        write!(ofs, "v {} {} {} {}", format_f32_g(p.x), format_f32_g(p.y), format_f32_g(p.z), nl)
            .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    }
    for node in &mesh.nodes {
        let n = node.normal;
        write!(ofs, "vn {} {} {} {}", format_f32_g(n.x), format_f32_g(n.y), format_f32_g(n.z), nl)
            .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    }
    for t in &mesh.tris {
        write!(ofs, "f {} {} {} {}", t.c[0] + 1, t.c[1] + 1, t.c[2] + 1, nl)
            .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    }
    ofs.flush()
        .map_err(|e| Error::new(format!("writeObjFile: write failed: {}", e)))?;
    Ok(())
}

struct ObjStream {
    chars: Vec<char>,
    pos: usize,
    failed: bool,
}

impl ObjStream {
    fn new(content: &str) -> Self {
        ObjStream { chars: content.chars().collect(), pos: 0, failed: false }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }
    fn read_word(&mut self) -> Option<String> {
        if self.failed {
            return None;
        }
        self.skip_ws();
        if self.pos >= self.chars.len() {
            self.failed = true;
            return None;
        }
        let start = self.pos;
        while self.pos < self.chars.len() && !self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
        Some(self.chars[start..self.pos].iter().collect())
    }
    fn kill_line(&mut self) {
        if self.failed {
            return;
        }
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            self.pos += 1;
            if c == '\n' {
                return;
            }
        }
        self.failed = true;
    }
    fn scan_float(&mut self) -> Option<f32> {
        // longest valid strtod-style prefix at pos (caller skipped ws)
        let start = self.pos;
        let n = self.chars.len();
        let rest: String = self.chars[start..(start + 8).min(n)].iter().collect::<String>().to_ascii_lowercase();
        let neg = rest.starts_with('-');
        let body = rest.trim_start_matches(['-', '+']);
        if body.starts_with("inf") {
            let adv = if body.starts_with("infinity") { 8 } else { 3 };
            self.pos = start + adv + usize::from(neg || rest.starts_with('+'));
            return Some(if neg { f32::NEG_INFINITY } else { f32::INFINITY });
        }
        if body.starts_with("nan") {
            self.pos = start + 3 + usize::from(neg || rest.starts_with('+'));
            return Some(if neg { -f32::NAN } else { f32::NAN });
        }
        let mut i = start;
        if i < n && (self.chars[i] == '+' || self.chars[i] == '-') {
            i += 1;
        }
        let mut digits = 0usize;
        while i < n && self.chars[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
        if i < n && self.chars[i] == '.' {
            i += 1;
            while i < n && self.chars[i].is_ascii_digit() {
                i += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            return None;
        }
        if i < n && (self.chars[i] == 'e' || self.chars[i] == 'E') {
            let mut j = i + 1;
            if j < n && (self.chars[j] == '+' || self.chars[j] == '-') {
                j += 1;
            }
            let mut edigits = 0usize;
            while j < n && self.chars[j].is_ascii_digit() {
                j += 1;
                edigits += 1;
            }
            if edigits > 0 {
                i = j;
            }
        }
        let text: String = self.chars[start..i].iter().collect();
        self.pos = i;
        text.parse::<f64>().ok().map(|v| v as f32)
    }
    fn parse3(&mut self) -> (Real, Real, Real) {
        let mut vals = [0.0f32; 3];
        for slot in vals.iter_mut() {
            if self.failed {
                continue;
            }
            self.skip_ws();
            if self.pos >= self.chars.len() {
                self.failed = true;
                *slot = 0.0;
                continue;
            }
            match self.scan_float() {
                Some(v) => *slot = v,
                None => {
                    self.failed = true;
                    *slot = 0.0;
                }
            }
        }
        (vals[0], vals[1], vals[2])
    }
}

fn atoi_cxx(s: &str) -> i32 {
    let mut it = s.chars().peekable();
    let mut neg = false;
    if let Some(&c) = it.peek() {
        if c == '-' {
            neg = true;
            it.next();
        } else if c == '+' {
            it.next();
        }
    }
    let mut v: i64 = 0;
    let mut any = false;
    while let Some(&c) = it.peek() {
        if !c.is_ascii_digit() {
            break;
        }
        any = true;
        v = v.saturating_mul(10).saturating_add(c as i64 - '0' as i64);
        it.next();
    }
    if !any {
        return 0;
    }
    (if neg { -v } else { v }) as i32
}

/// Upstream: int readObjFile(const std::string& name, Mesh* mesh, bool append);
/// Char-stream semantics mirror upstream operator>> extraction including
/// its failbit behavior: a failed numeric extraction stores 0, later
/// extractions become no-ops, and the read then ends with success (the
/// partially built mesh is kept). Face tokens use atoi prefix parsing
/// and are only re-read while the stream is good (a failed extraction
/// reuses the previous face token, exactly like the C++ string).
/// No inverse dx/gs transform on read (upstream asymmetry), and vn
/// normals are parsed but discarded (upstream bug preserved).
pub fn read_obj_file(name: &str, mesh: &mut Mesh, append: bool) -> Result<(), Error> {
    let content = std::fs::read_to_string(name)
        .map_err(|e| Error::new(format!("readObjFile: can't open file '{}': {}", name, e)))?;
    if !append {
        mesh.clear();
    }
    let nodebase = mesh.num_nodes();
    let mut cnt = nodebase;
    let mut stream = ObjStream::new(&content);
    while !stream.failed {
        let Some(id) = stream.read_word() else { break };
        if id.starts_with('#') {
            stream.kill_line();
            continue;
        }
        match id.as_str() {
            "vn" => {
                if mesh.num_nodes() == 0 {
                    return Err(Error::new("readObjFile: invalid amount of nodes"));
                }
                // upstream copies the node and never stores the normal back
                let _parsed = stream.parse3();
                if cnt >= mesh.num_nodes() {
                    // upstream indexes nodes(cnt) unchecked (UB); keep guard
                    return Err(Error::new("readObjFile: invalid amount of nodes"));
                }
                cnt += 1;
            }
            "v" => {
                let (x, y, z) = stream.parse3();
                mesh.add_node(Node::new(Vec3::new(x, y, z)));
            }
            "g" => {
                let _ = stream.read_word();
            }
            "f" => {
                let mut face = String::new();
                let mut t = Triangle::new(0, 0, 0);
                for slot in t.c.iter_mut() {
                    if !stream.failed {
                        match stream.read_word() {
                            Some(tok) => face = tok,
                            None => stream.failed = true,
                        }
                    }
                    let head = face.split('/').next().unwrap_or("");
                    let idx = atoi_cxx(head) - 1;
                    if idx < 0 {
                        return Err(Error::new("readObjFile: invalid face encountered"));
                    }
                    *slot = idx + nodebase;
                }
                mesh.add_tri(t);
            }
            _ => {}
        }
        stream.kill_line();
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
    // upstream gzreads into zero-initialized locals: bytes past the
    // available prefix stay zero (counts and floats alike)
    fn i32_partial(&mut self) -> i32 {
        let mut b = [0u8; 4];
        let avail = self.data.len().saturating_sub(self.pos);
        let n = avail.min(4);
        if n > 0 {
            b[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
        }
        i32::from_ne_bytes(b)
    }
    fn f32_partial(&mut self) -> Real {
        Real::from_ne_bytes(self.i32_partial().to_ne_bytes())
    }
    fn vec3_partial(&mut self) -> Vec3 {
        Vec3::new(self.f32_partial(), self.f32_partial(), self.f32_partial())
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
/// Append is not implemented upstream (error), preserved here. All
/// gzreads are unchecked upstream: a short stream partially fills the
/// mesh (zero-padded counts/positions) and still returns success
/// (gzclose result); extra normals beyond the vertex count are read
/// and discarded (upstream writes them out of bounds).
pub fn read_bobj_file(name: &str, mesh: &mut Mesh, append: bool, dx: Real, gs: Vec3i) -> Result<(), Error> {
    if append {
        return Err(Error::new("readBobj: append not yet implemented!"));
    }
    mesh.clear();
    let (data, stream_ok) = read_gz_available(name, "readBobj")?;
    let mut cur = Cursor { data: &data, pos: 0 };
    let numv = cur.i32_partial();
    if numv < 0 {
        return Err(Error::new("readBobj: negative vertex count"));
    }
    mesh.resize_nodes(numv as usize);
    for i in 0..numv {
        let p = cur.vec3_partial();
        mesh.nodes[i as usize].pos = Vec3::new(
            p.x / dx + gs.x as Real * 0.5,
            p.y / dx + gs.y as Real * 0.5,
            p.z / dx + gs.z as Real * 0.5,
        );
    }
    let numn = cur.i32_partial();
    for i in 0..numn {
        let n = cur.vec3_partial();
        if i < numv {
            mesh.nodes[i as usize].normal = n;
        }
    }
    let numt = cur.i32_partial();
    if numt < 0 {
        return Err(Error::new("readBobj: negative triangle count"));
    }
    mesh.resize_tris(numt as usize);
    for t in 0..numt {
        let a = cur.i32_partial();
        let b = cur.i32_partial();
        let c = cur.i32_partial();
        mesh.tris[t as usize].c = [a, b, c];
    }
    if !stream_ok {
        return Err(Error::new("readBobj: stream length does not match (gzclose failed)"));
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
/// Upstream resizes first, then asserts type, then gzreads and asserts
/// the count: a wrong-type file leaves the resized data behind, a short
/// payload partially fills it, and a non-MD01 ID is a silent no-op
/// success (only the MD01 branch below runs).
pub fn read_mdata_uni<T: MdataCell>(name: &str, mdata: &mut MeshDataImpl<T>) -> Result<(), Error> {
    let (data, stream_ok) = read_gz_available(name, "readMdataUni")?;
    if data.len() >= 4 && data[0..4] == *b"MD01" {
        let n = size_of::<UniMeshHeader>();
        if data.len() < 4 + n {
            return Err(Error::new("readMdataUni: file too short for UniMeshHeader"));
        }
        let h = UniMeshHeader::from_bytes(&data[4..4 + n])?;
        if h.dim < 0 {
            return Err(Error::new("readMdataUni: negative mdata size"));
        }
        mdata.data.resize(h.dim as usize, T::default());
        if h.element_type != 1 {
            return Err(Error::new(format!("readMdataUni: mdata type doesn't match: elementType {} vs 1", h.element_type)));
        }
        if h.bytes_per_element as usize != T::DISK_BYTES_PER_ELEMENT {
            return Err(Error::new(format!("readMdataUni: mdata element size doesn't match: {} vs {}", h.bytes_per_element, T::DISK_BYTES_PER_ELEMENT)));
        }
        let pos = 4 + n;
        let avail: &[u8] = if pos <= data.len() { &data[pos..] } else { &[] };
        overlay_mdata(&mut mdata.data, avail);
        let expected = h.dim as usize * T::DISK_BYTES_PER_ELEMENT;
        if avail.len() < expected {
            return Err(Error::new(format!("readMdataUni: stream length does not match, {} vs {}", expected, avail.len())));
        }
    }
    if !stream_ok {
        return Err(Error::new("readMdataUni: stream length does not match (gzclose failed)"));
    }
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
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "o MantaMesh");
        assert!(lines.contains(&"v 0 0 0 "), "v0: {:?}", text);
        assert!(lines.contains(&"v 2 0 0 "), "v1: {:?}", text);
        assert!(lines.contains(&"vn 1 0 0 "), "vn0: {:?}", text);
        assert!(lines.contains(&"f 1 3 2 "), "f0: {:?}", text);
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

