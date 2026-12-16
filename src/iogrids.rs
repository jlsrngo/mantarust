//! Port of upstream source/fileio/iogrids.cpp (step 19B, part 1: raw grid I/O).
//!
//! This first part implements the raw formats: writeGridRaw/readGridRaw
//! for Grid<int>, Grid<Real> and Grid<Vec3>. The files are gzip
//! compressed (upstream uses gzFile via safeGzopen; the Rust port uses
//! flate2 directly so the gzip stream can be finalized).

use crate::general::{Error, MuTime};
use crate::grid::{Grid, GridType};
use crate::grid4d::Grid4d;
use crate::vector4d::Vec4;
use crate::vectorbase::{Real, Vec3};
use crate::fileio::{UniHeader, UniLegacyHeader, UniLegacyHeader2, UniLegacyHeader3};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::{Read as _, Write as _};
use std::mem::size_of;

/// Serialization contract for grid cell payloads (raw formats).
pub trait GridPayload: Sized {
    /// Bytes per cell in the file.
    fn cell_size() -> usize;
    /// Serialize cells (row-major, same order as grid.data()).
    fn write_cells(cells: &[Self], out: &mut Vec<u8>);
    /// Deserialize n cells from a buffer of n*cell_size bytes.
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self>;
}

impl GridPayload for i32 {
    fn cell_size() -> usize { size_of::<i32>() }
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * Self::cell_size();
            v.push(i32::from_ne_bytes(buf[o..o + 4].try_into().unwrap()));
        }
        v
    }
}

impl GridPayload for Real {
    fn cell_size() -> usize { size_of::<Real>() }
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * Self::cell_size();
            v.push(Real::from_ne_bytes(buf[o..o + 4].try_into().unwrap()));
        }
        v
    }
}

impl GridPayload for Vec3 {
    fn cell_size() -> usize { 3 * size_of::<Real>() }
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
            let o = i * Self::cell_size();
            let x = Real::from_ne_bytes(buf[o..o + 4].try_into().unwrap());
            let y = Real::from_ne_bytes(buf[o + 4..o + 8].try_into().unwrap());
            let z = Real::from_ne_bytes(buf[o + 8..o + 12].try_into().unwrap());
            v.push(Vec3::new(x, y, z));
        }
        v
    }
}

impl GridPayload for Vec4 {
    fn cell_size() -> usize { 4 * size_of::<Real>() }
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
            let o = i * Self::cell_size();
            let x = Real::from_ne_bytes(buf[o..o + 4].try_into().unwrap());
            let y = Real::from_ne_bytes(buf[o + 4..o + 8].try_into().unwrap());
            let z = Real::from_ne_bytes(buf[o + 8..o + 12].try_into().unwrap());
            let t = Real::from_ne_bytes(buf[o + 12..o + 16].try_into().unwrap());
            v.push(Vec4::new(x, y, z, t));
        }
        v
    }
}

/// Upstream: template<class T> int writeGridRaw(const string& name, Grid<T>* grid);
pub fn write_grid_raw<T: GridPayload>(name: &str, grid: &Grid<T>) -> Result<(), Error> {
    let num = grid.data().len();
    let mut payload = Vec::with_capacity(num * T::cell_size());
    T::write_cells(grid.data(), &mut payload);
    let file = std::fs::File::create(name)
        .map_err(|e| Error::new(format!("writeGridRaw: can't create '{}': {}", name, e)))?;
    let mut enc = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    enc.write_all(&payload)
        .map_err(|e| Error::new(format!("writeGridRaw: write failed: {}", e)))?;
    enc.finish()
        .map_err(|e| Error::new(format!("writeGridRaw: finish failed: {}", e)))?;
    Ok(())
}

/// Upstream: template<class T> int readGridRaw(const string& name, Grid<T>* grid);
pub fn read_grid_raw<T: GridPayload>(name: &str, grid: &mut Grid<T>) -> Result<(), Error> {
    let file = std::fs::File::open(name)
        .map_err(|e| Error::new(format!("readGridRaw: can't open '{}': {}", name, e)))?;
    let mut gz = flate2::read::GzDecoder::new(file);
    let mut buf = Vec::new();
    gz.read_to_end(&mut buf)
        .map_err(|e| Error::new(format!("readGridRaw: can't read '{}': {}", name, e)))?;
    let num = grid.data().len();
    let expected = num * T::cell_size();
    if buf.len() < expected {
        return Err(Error::new(format!("readGridRaw: file too short: {} bytes, expected {}", buf.len(), expected)));
    }
    let cells = T::read_cells(&buf[..expected], num);
    *grid.data_mut() = cells;
    Ok(())
}

// ---------------------------------------------------------------------------
// Txt (writeGridTxt only; upstream has no readGridTxt)
// ---------------------------------------------------------------------------

/// Value formatting contract for the text format: "i,j,k = v".
pub trait GridTxtVal: Sized {
    fn format_value(v: &Self) -> String;
}

impl GridTxtVal for i32 {
    fn format_value(v: &Self) -> String { v.to_string() }
}

impl GridTxtVal for Real {
    fn format_value(v: &Self) -> String { format!("{}", v) }
}

impl GridTxtVal for Vec3 {
    fn format_value(v: &Self) -> String {
        format!("{}, {}, {}", v.x, v.y, v.z)
    }
}

/// Upstream: template<class T> int writeGridTxt(const string& name, Grid<T>* grid);
pub fn write_grid_txt<T: GridTxtVal>(name: &str, grid: &Grid<T>) -> Result<(), Error> {
    let sx = grid.get_size_x();
    let sy = grid.get_size_y();
    let sz = grid.get_size_z();
    let file = std::fs::File::create(name)
        .map_err(|e| Error::new(format!("writeGridTxt: can't create '{}': {}", name, e)))?;
    let mut ofs = std::io::BufWriter::new(file);
    for i in 0..sx {
        for j in 0..sy {
            for k in 0..sz {
                let v = grid.get(i, j, k);
                let coords = format!("{},{},{}", i, j, k);
                let line = format!("{} = {}", coords, T::format_value(v));
                writeln!(ofs, "{}", line)
                    .map_err(|e| Error::new(format!("writeGridTxt: write failed: {}", e)))?;
            }
        }
    }
    ofs.flush()
        .map_err(|e| Error::new(format!("writeGridTxt: flush failed: {}", e)))?;
    Ok(())
}

/// Upstream: int writeGridsTxt(...) — not supported.
pub fn write_grids_txt(_name: &str) -> Result<(), Error> {
    Err(Error::new("writeGridsTxt: writing multiple grids to one .txt file not supported yet"))
}

// ---------------------------------------------------------------------------
// Uni (writeGridUni / readGridUni; legacy MNT2 / MNT1 / DDF2 read)
// ---------------------------------------------------------------------------

/// Upstream: static int unifyGridType(int type).
fn unify_grid_type(mut t: i32) -> i32 {
    // real <> levelset
    if t & GridType::TypeReal.as_i32() != 0 { t |= GridType::TypeLevelset.as_i32(); }
    if t & GridType::TypeLevelset.as_i32() != 0 { t |= GridType::TypeReal.as_i32(); }
    // vec3 <> mac
    if t & GridType::TypeVec3.as_i32() != 0 { t |= GridType::TypeMAC.as_i32(); }
    if t & GridType::TypeMAC.as_i32() != 0 { t |= GridType::TypeVec3.as_i32(); }
    t
}

/// Upstream elementType assignment in writeGridUni.
fn grid_element_type(t: i32) -> Option<i32> {
    if t & GridType::TypeInt.as_i32() != 0 { Some(0) }
    else if t & GridType::TypeReal.as_i32() != 0 { Some(1) }
    else if t & (GridType::TypeVec3.as_i32() | GridType::TypeMAC.as_i32()) != 0 { Some(2) }
    else { None }
}

fn write_gz_file(path: &str, data: &[u8]) -> Result<(), Error> {
    let file = std::fs::File::create(path)
        .map_err(|e| Error::new(format!("writeGridUni: can't create '{}': {}", path, e)))?;
    let mut enc = GzEncoder::new(file, Compression::default());
    enc.write_all(data)
        .map_err(|e| Error::new(format!("writeGridUni: write failed: {}", e)))?;
    enc.finish()
        .map_err(|e| Error::new(format!("writeGridUni: finish failed: {}", e)))?;
    Ok(())
}

fn read_gz_file(path: &str) -> Result<Vec<u8>, Error> {
    let file = std::fs::File::open(path)
        .map_err(|e| Error::new(format!("readGridUni: can't open '{}': {}", path, e)))?;
    let mut gz = GzDecoder::new(file);
    let mut buf = Vec::new();
    gz.read_to_end(&mut buf)
        .map_err(|e| Error::new(format!("readGridUni: can't read '{}': {}", path, e)))?;
    Ok(buf)
}

fn check_uni_dims<T>(hx: i32, hy: i32, hz: i32, grid: &Grid<T>) -> Result<(), Error> {
    if hx != grid.get_size_x() || hy != grid.get_size_y() || hz != grid.get_size_z() {
        return Err(Error::new(format!("readGridUni: grid dim doesn't match: {} vs {}x{}x{}", hx, grid.get_size_x(), grid.get_size_y(), grid.get_size_z())));
    }
    Ok(())
}

/// Upstream: template<class T> int writeGridUni(const string& name, Grid<T>* grid);
pub fn write_grid_uni<T: GridPayload>(name: &str, grid: &Grid<T>) -> Result<(), Error> {
    let sx = grid.get_size_x();
    let sy = grid.get_size_y();
    let sz = grid.get_size_z();
    let grid_type = grid.get_grid_type();
    let element_type = match grid_element_type(grid_type) {
        Some(e) => e,
        None => return Err(Error::new(format!("writeGridUni: unknown element type {}", grid_type))),
    };
    let head = UniHeader::new(sx, sy, sz, grid_type, element_type, T::cell_size() as i32, 0, MuTime::new().time);
    // info is left zero (buildInfoString is not ported)
    let mut data = b"MNT3".to_vec();
    data.extend_from_slice(&head.to_bytes());
    let mut payload = Vec::new();
    T::write_cells(grid.data(), &mut payload);
    data.extend_from_slice(&payload);
    write_gz_file(name, &data)
}

/// Upstream: template<class T> int readGridUni(const string& name, Grid<T>* grid);
pub fn read_grid_uni<T: GridPayload>(name: &str, grid: &mut Grid<T>) -> Result<(), Error> {
    let data = read_gz_file(name)?;
    if data.len() < 4 {
        return Err(Error::new("readGridUni: file too short for ID"));
    }
    let id: [u8; 4] = data[0..4].try_into().unwrap();
    let mut pos = 4usize;
    if id == *b"MNT3" || id == *b"M4T3" {
        // current format
        if data.len() < pos + size_of::<UniHeader>() {
            return Err(Error::new("readGridUni: file too short for UniHeader"));
        }
        let h = UniHeader::from_bytes(&data[pos..pos + size_of::<UniHeader>()])?;
        pos += size_of::<UniHeader>();
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if unify_grid_type(h.grid_type) != unify_grid_type(grid.get_grid_type()) {
            return Err(Error::new(format!("readGridUni: grid type doesn't match: {} vs {}", h.grid_type, grid.get_grid_type())));
        }
        let num = grid.get_size_x() * grid.get_size_y() * grid.get_size_z();
        let expected = (num as usize) * T::cell_size();
        if data.len() < pos + expected {
            return Err(Error::new(format!("readGridUni: file too short: {} bytes, expected {}", data.len() - pos, expected)));
        }
        let cells = T::read_cells(&data[pos..pos + expected], num as usize);
        *grid.data_mut() = cells;
    } else if id == *b"MNT2" || id == *b"M4T2" {
        // legacy v3
        if data.len() < pos + size_of::<UniLegacyHeader3>() {
            return Err(Error::new("readGridUni: file too short for UniLegacyHeader3"));
        }
        let h = UniLegacyHeader3::from_bytes(&data[pos..pos + size_of::<UniLegacyHeader3>()])?;
        pos += size_of::<UniLegacyHeader3>();
        if id == *b"M4T2" {
            // legacy v3 with frame index: skip the extra int32
            if data.len() < pos + 4 {
                return Err(Error::new("readGridUni: file too short for dimT"));
            }
            pos += 4;
        }
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if unify_grid_type(h.grid_type) != unify_grid_type(grid.get_grid_type()) {
            return Err(Error::new(format!("readGridUni: grid type doesn't match: {} vs {}", h.grid_type, grid.get_grid_type())));
        }
        if h.bytes_per_element as usize != T::cell_size() {
            return Err(Error::new(format!("readGridUni: grid element size doesn't match: {} vs {}", h.bytes_per_element, T::cell_size())));
        }
        let num = grid.get_size_x() * grid.get_size_y() * grid.get_size_z();
        let expected = (num as usize) * T::cell_size();
        if data.len() < pos + expected {
            return Err(Error::new(format!("readGridUni: file too short: {} bytes, expected {}", data.len() - pos, expected)));
        }
        let cells = T::read_cells(&data[pos..pos + expected], num as usize);
        *grid.data_mut() = cells;
    } else if id == *b"DDF2" {
        // legacy DDF2
        if data.len() < pos + size_of::<UniLegacyHeader>() {
            return Err(Error::new("readGridUni: file too short for UniLegacyHeader"));
        }
        let h = UniLegacyHeader::from_bytes(&data[pos..pos + size_of::<UniLegacyHeader>()])?;
        pos += size_of::<UniLegacyHeader>();
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if h.bytes_per_element as usize != T::cell_size() {
            return Err(Error::new(format!("readGridUni: grid element size doesn't match: {} vs {}", h.bytes_per_element, T::cell_size())));
        }
        let num = grid.get_size_x() * grid.get_size_y() * grid.get_size_z();
        let expected = (num as usize) * T::cell_size();
        if data.len() < pos + expected {
            return Err(Error::new(format!("readGridUni: file too short: {} bytes, expected {}", data.len() - pos, expected)));
        }
        let cells = T::read_cells(&data[pos..pos + expected], num as usize);
        *grid.data_mut() = cells;
    } else if id == *b"MNT1" {
        // legacy MNT1
        if data.len() < pos + size_of::<UniLegacyHeader2>() {
            return Err(Error::new("readGridUni: file too short for UniLegacyHeader2"));
        }
        let h = UniLegacyHeader2::from_bytes(&data[pos..pos + size_of::<UniLegacyHeader2>()])?;
        pos += size_of::<UniLegacyHeader2>();
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if h.bytes_per_element as usize != T::cell_size() {
            return Err(Error::new(format!("readGridUni: grid element size doesn't match: {} vs {}", h.bytes_per_element, T::cell_size())));
        }
        let num = grid.get_size_x() * grid.get_size_y() * grid.get_size_z();
        let expected = (num as usize) * T::cell_size();
        if data.len() < pos + expected {
            return Err(Error::new(format!("readGridUni: file too short: {} bytes, expected {}", data.len() - pos, expected)));
        }
        let cells = T::read_cells(&data[pos..pos + expected], num as usize);
        *grid.data_mut() = cells;
    } else {
        return Err(Error::new(format!("readGridUni: unknown header {:?}", String::from_utf8_lossy(&id))));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Vol (writeGridVol / readGridVol for Grid<Real>)
// ---------------------------------------------------------------------------

fn le_f32_at(b: &[u8], off: usize) -> Real {
    Real::from_ne_bytes(b[off..off + 4].try_into().unwrap())
}

/// Upstream volHeader (iogrids.cpp, writeGridVol<Real>).
#[repr(C)]
struct VolHeader {
    id: [u8; 3],
    version: u8,
    encoding: i32,
    dim_x: i32,
    dim_y: i32,
    dim_z: i32,
    channels: i32,
    bbox_min: [Real; 3],
    bbox_max: [Real; 3],
}

impl VolHeader {
    fn new(dim_x: i32, dim_y: i32, dim_z: i32) -> Self {
        VolHeader {
            id: *b"VOL",
            version: 3,
            encoding: 1,
            dim_x,
            dim_y,
            dim_z,
            channels: 1,
            bbox_min: [-0.5, -0.5, -0.5],
            bbox_max: [0.5, 0.5, 0.5],
        }
    }
    fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(size_of::<VolHeader>());
        v.extend_from_slice(&self.id);
        v.push(self.version);
        v.extend_from_slice(&self.encoding.to_ne_bytes());
        v.extend_from_slice(&self.dim_x.to_ne_bytes());
        v.extend_from_slice(&self.dim_y.to_ne_bytes());
        v.extend_from_slice(&self.dim_z.to_ne_bytes());
        v.extend_from_slice(&self.channels.to_ne_bytes());
        for s in self.bbox_min.iter() {
            v.extend_from_slice(&s.to_ne_bytes());
        }
        for s in self.bbox_max.iter() {
            v.extend_from_slice(&s.to_ne_bytes());
        }
        v
    }
    fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < size_of::<VolHeader>() {
            return Err(Error::new("VolHeader: not enough bytes"));
        }
        let b = &bytes[..size_of::<VolHeader>()];
        Ok(VolHeader {
            id: [b[0], b[1], b[2]],
            version: b[3],
            encoding: i32::from_ne_bytes(b[4..8].try_into().unwrap()),
            dim_x: i32::from_ne_bytes(b[8..12].try_into().unwrap()),
            dim_y: i32::from_ne_bytes(b[12..16].try_into().unwrap()),
            dim_z: i32::from_ne_bytes(b[16..20].try_into().unwrap()),
            channels: i32::from_ne_bytes(b[20..24].try_into().unwrap()),
            bbox_min: [le_f32_at(b, 24), le_f32_at(b, 28), le_f32_at(b, 32)],
            bbox_max: [le_f32_at(b, 36), le_f32_at(b, 40), le_f32_at(b, 44)],
        })
    }
}

/// Upstream: template<> int writeGridVol<Real>(const string& name, Grid<Real>* grid);
pub fn write_grid_vol(name: &str, grid: &Grid<Real>) -> Result<(), Error> {
    let mut data = VolHeader::new(grid.get_size_x(), grid.get_size_y(), grid.get_size_z()).to_bytes();
    let mut payload = Vec::new();
    GridPayload::write_cells(grid.data(), &mut payload);
    data.extend_from_slice(&payload);
    let mut file = std::fs::File::create(name)
        .map_err(|e| Error::new(format!("writeGridVol: can't create '{}': {}", name, e)))?;
    file.write_all(&data)
        .map_err(|e| Error::new(format!("writeGridVol: write failed: {}", e)))?;
    Ok(())
}

/// Upstream: template<> int readGridVol<Real>(const string& name, Grid<Real>* grid);
pub fn read_grid_vol(name: &str, grid: &mut Grid<Real>) -> Result<(), Error> {
    let mut data = Vec::new();
    let mut file = std::fs::File::open(name)
        .map_err(|e| Error::new(format!("readGridVol: can't open '{}': {}", name, e)))?;
    file.read_to_end(&mut data)
        .map_err(|e| Error::new(format!("readGridVol: can't read '{}': {}", name, e)))?;
    if data.len() < size_of::<VolHeader>() {
        return Err(Error::new("readGridVol: file too short for volHeader"));
    }
    let h = VolHeader::from_bytes(&data[..size_of::<VolHeader>()])?;
    if h.dim_x != grid.get_size_x() || h.dim_y != grid.get_size_y() || h.dim_z != grid.get_size_z() {
        return Err(Error::new(format!("readGridVol: grid dim doesn't match: {} vs {}x{}x{}", h.dim_x, grid.get_size_x(), grid.get_size_y(), grid.get_size_z())));
    }
    let num = grid.get_size_x() * grid.get_size_y() * grid.get_size_z();
    let expected = (num as usize) * size_of::<Real>();
    if data.len() < size_of::<VolHeader>() + expected {
        return Err(Error::new(format!("readGridVol: file too short: {} bytes, expected {}", data.len() - size_of::<VolHeader>(), expected)));
    }
    let mut cells = Vec::with_capacity(num as usize);
    for i in 0..num as usize {
        let o = size_of::<VolHeader>() + i * size_of::<Real>();
        cells.push(Real::from_ne_bytes(data[o..o + 4].try_into().unwrap()));
    }
    *grid.data_mut() = cells;
    Ok(())
}

// ---------------------------------------------------------------------------
// Grid4d (writeGrid4dRaw/readGrid4dRaw, writeGrid4dUni/readGrid4dUni)
// ---------------------------------------------------------------------------

fn write_gz_bytes(path: &str, data: &[u8], what: &str) -> Result<(), Error> {
    let file = std::fs::File::create(path)
        .map_err(|e| Error::new(format!("{}: can't create '{}': {}", what, path, e)))?;
    let mut enc = GzEncoder::new(file, Compression::default());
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

/// Upstream: template<class T> int writeGrid4dRaw(const string& name, Grid4d<T>* grid);
pub fn write_grid4d_raw<T: GridPayload>(name: &str, grid: &Grid4d<T>) -> Result<(), Error> {
    let mut payload = Vec::with_capacity(grid.data().len() * T::cell_size());
    T::write_cells(grid.data(), &mut payload);
    write_gz_bytes(name, &payload, "writeGrid4dRaw")
}

/// Upstream: template<class T> int readGrid4dRaw(const string& name, Grid4d<T>* grid);
pub fn read_grid4d_raw<T: GridPayload>(name: &str, grid: &mut Grid4d<T>) -> Result<(), Error> {
    let buf = read_gz_bytes(name, "readGrid4dRaw")?;
    let num = grid.data().len();
    let expected = num * T::cell_size();
    if buf.len() < expected {
        return Err(Error::new(format!("readGrid4dRaw: file too short: {} bytes, expected {}", buf.len(), expected)));
    }
    let cells = T::read_cells(&buf[..expected], num);
    *grid.data_mut() = cells;
    Ok(())
}

struct Uni4dInfo {
    dim_x: i32,
    dim_y: i32,
    dim_z: i32,
    dim_t: i32,
    grid_type: i32,
    bytes_per_element: i32,
    header_bytes: usize,
}

fn parse_uni4d_header(data: &[u8]) -> Result<Uni4dInfo, Error> {
    if data.len() < 4 {
        return Err(Error::new("readGrid4dUni: file too short for ID"));
    }
    let id: [u8; 4] = data[0..4].try_into().unwrap();
    if id == *b"M4T3" {
        let n = size_of::<UniHeader>();
        if data.len() < 4 + n {
            return Err(Error::new("readGrid4dUni: file too short for UniHeader"));
        }
        let h = UniHeader::from_bytes(&data[4..4 + n])?;
        Ok(Uni4dInfo {
            dim_x: h.dim_x,
            dim_y: h.dim_y,
            dim_z: h.dim_z,
            dim_t: h.dim_t,
            grid_type: h.grid_type,
            bytes_per_element: h.bytes_per_element,
            header_bytes: 4 + n,
        })
    } else if id == *b"M4T2" {
        let n = size_of::<UniLegacyHeader3>();
        if data.len() < 4 + n + 4 {
            return Err(Error::new("readGrid4dUni: file too short for UniLegacyHeader3 + dimT"));
        }
        let h = UniLegacyHeader3::from_bytes(&data[4..4 + n])?;
        let dim_t = i32::from_ne_bytes(data[4 + n..4 + n + 4].try_into().unwrap());
        Ok(Uni4dInfo {
            dim_x: h.dim_x,
            dim_y: h.dim_y,
            dim_z: h.dim_z,
            dim_t,
            grid_type: h.grid_type,
            bytes_per_element: h.bytes_per_element,
            header_bytes: 4 + n + 4,
        })
    } else {
        Err(Error::new(format!("readGrid4dUni: unknown header {:?}", String::from_utf8_lossy(&id))))
    }
}

fn check_uni4d_type(info: &Uni4dInfo, grid_type: i32) -> Result<(), Error> {
    if unify_grid_type(info.grid_type) != unify_grid_type(grid_type) {
        return Err(Error::new(format!("readGrid4dUni: grid type doesn't match: {} vs {}", info.grid_type, grid_type)));
    }
    Ok(())
}

/// Upstream elementType assignment in writeGrid4dUni (note: Vec4 also maps to 2).
fn grid4d_element_type(t: i32) -> Option<i32> {
    if t & GridType::TypeInt.as_i32() != 0 { Some(0) }
    else if t & GridType::TypeReal.as_i32() != 0 { Some(1) }
    else if t & GridType::TypeVec3.as_i32() != 0 { Some(2) }
    else if t & GridType::TypeMAC.as_i32() != 0 { Some(2) }
    else { None }
}

/// Upstream: template <class T> int writeGrid4dUni(const string& name, Grid4d<T>* grid);
pub fn write_grid4d_uni<T: GridPayload>(name: &str, grid: &Grid4d<T>) -> Result<(), Error> {
    let sx = grid.get_size_x();
    let sy = grid.get_size_y();
    let sz = grid.get_size_z();
    let st = grid.get_size_t();
    let grid_type = grid.get_grid_type();
    let element_type = match grid4d_element_type(grid_type) {
        Some(e) => e,
        None => return Err(Error::new(format!("writeGrid4dUni: unknown element type {}", grid_type))),
    };
    let head = UniHeader::new(sx, sy, sz, grid_type, element_type, T::cell_size() as i32, st, MuTime::new().time);
    let mut data = b"M4T3".to_vec();
    data.extend_from_slice(&head.to_bytes());
    let mut payload = Vec::new();
    T::write_cells(grid.data(), &mut payload);
    data.extend_from_slice(&payload);
    write_gz_bytes(name, &data, "writeGrid4dUni")
}

/// Upstream: template <class T> int readGrid4dUni(...) with readTslice < 0 (full read).
pub fn read_grid4d_uni<T: GridPayload>(name: &str, grid: &mut Grid4d<T>) -> Result<(), Error> {
    let data = read_gz_bytes(name, "readGrid4dUni")?;
    let info = parse_uni4d_header(&data)?;
    if info.dim_x != grid.get_size_x() || info.dim_y != grid.get_size_y() || info.dim_z != grid.get_size_z() {
        return Err(Error::new(format!("readGrid4dUni: grid dim doesn't match: {}x{}x{} vs {}x{}x{}", info.dim_x, info.dim_y, info.dim_z, grid.get_size_x(), grid.get_size_y(), grid.get_size_z())));
    }
    check_uni4d_type(&info, grid.get_grid_type())?;
    if info.dim_t != grid.get_size_t() {
        return Err(Error::new(format!("readGrid4dUni: grid dim4 doesn't match: {} vs {}", info.dim_t, grid.get_size_t())));
    }
    if info.bytes_per_element as usize != T::cell_size() {
        return Err(Error::new(format!("readGrid4dUni: grid element size doesn't match: {} vs {}", info.bytes_per_element, T::cell_size())));
    }
    let num = grid.data().len();
    let expected = num * T::cell_size();
    let pos = info.header_bytes;
    if data.len() < pos + expected {
        return Err(Error::new(format!("readGrid4dUni: file too short: {} bytes, expected {}", data.len() - pos, expected)));
    }
    let cells = T::read_cells(&data[pos..pos + expected], num);
    *grid.data_mut() = cells;
    Ok(())
}

/// Upstream: template <class T> int readGrid4dUni(...) slice read (readTslice >= 0).
pub fn read_grid4d_uni_slice<T: GridPayload>(name: &str, read_t: i32, slice: &mut Grid<T>) -> Result<(), Error> {
    let data = read_gz_bytes(name, "readGrid4dUni")?;
    let info = parse_uni4d_header(&data)?;
    if info.dim_x != slice.get_size_x() || info.dim_y != slice.get_size_y() || info.dim_z != slice.get_size_z() {
        return Err(Error::new(format!("readGrid4dUni: grid dim doesn't match: {}x{}x{} vs {}x{}x{}", info.dim_x, info.dim_y, info.dim_z, slice.get_size_x(), slice.get_size_y(), slice.get_size_z())));
    }
    check_uni4d_type(&info, slice.get_grid_type())?;
    if info.bytes_per_element as usize != T::cell_size() {
        return Err(Error::new(format!("readGrid4dUni: grid element size doesn't match: {} vs {}", info.bytes_per_element, T::cell_size())));
    }
    if read_t < 0 || read_t >= info.dim_t {
        return Err(Error::new(format!("readGrid4dUni: grid dim4 slice out of range: {} vs {}", read_t, info.dim_t)));
    }
    let num = slice.data().len();
    let expected = num * T::cell_size();
    let offset = info.header_bytes + (read_t as usize) * expected;
    if data.len() < offset + expected {
        return Err(Error::new(format!("readGrid4dUni: file too short: {} bytes, expected {}", data.len() - offset, expected)));
    }
    let cells = T::read_cells(&data[offset..offset + expected], num);
    *slice.data_mut() = cells;
    Ok(())
}

/// Sequential slice reader (upstream fileHandle fast path of readGrid4dUni).
pub struct Grid4dUniHandle {
    reader: GzDecoder<std::fs::File>,
    dim_x: i32,
    dim_y: i32,
    dim_z: i32,
    dim_t: i32,
    grid_type: i32,
    bytes_per_element: i32,
    slices_read: i32,
}

impl Grid4dUniHandle {
    /// Open a 4d uni file and consume its header (upstream: first readGrid4dUni call).
    pub fn open(name: &str) -> Result<Self, Error> {
        let file = std::fs::File::open(name)
            .map_err(|e| Error::new(format!("readGrid4dUni: can't open '{}': {}", name, e)))?;
        let mut reader = GzDecoder::new(file);
        let mut id = [0u8; 4];
        reader.read_exact(&mut id)
            .map_err(|e| Error::new(format!("readGrid4dUni: can't read ID: {}", e)))?;
        if id == *b"M4T3" {
            let n = size_of::<UniHeader>();
            let mut buf = vec![0u8; n];
            reader.read_exact(&mut buf)
                .map_err(|e| Error::new(format!("readGrid4dUni: can't read header: {}", e)))?;
            let h = UniHeader::from_bytes(&buf)?;
            Ok(Grid4dUniHandle {
                reader,
                dim_x: h.dim_x,
                dim_y: h.dim_y,
                dim_z: h.dim_z,
                dim_t: h.dim_t,
                grid_type: h.grid_type,
                bytes_per_element: h.bytes_per_element,
                slices_read: 0,
            })
        } else if id == *b"M4T2" {
            let n = size_of::<UniLegacyHeader3>();
            let mut buf = vec![0u8; n];
            reader.read_exact(&mut buf)
                .map_err(|e| Error::new(format!("readGrid4dUni: can't read header: {}", e)))?;
            let h = UniLegacyHeader3::from_bytes(&buf)?;
            let mut tb = [0u8; 4];
            reader.read_exact(&mut tb)
                .map_err(|e| Error::new(format!("readGrid4dUni: can't read dimT: {}", e)))?;
            Ok(Grid4dUniHandle {
                reader,
                dim_x: h.dim_x,
                dim_y: h.dim_y,
                dim_z: h.dim_z,
                dim_t: i32::from_ne_bytes(tb),
                grid_type: h.grid_type,
                bytes_per_element: h.bytes_per_element,
                slices_read: 0,
            })
        } else {
            Err(Error::new(format!("readGrid4dUni: unknown header {:?}", String::from_utf8_lossy(&id))))
        }
    }

    /// Read the next t-slice sequentially (upstream optimized fileHandle path).
    pub fn read_next_slice<T: GridPayload>(&mut self, slice: &mut Grid<T>) -> Result<(), Error> {
        if self.slices_read >= self.dim_t {
            return Err(Error::new("readGrid4dUni: no more slices in file"));
        }
        if self.dim_x != slice.get_size_x() || self.dim_y != slice.get_size_y() || self.dim_z != slice.get_size_z() {
            return Err(Error::new(format!("readGrid4dUni: grid dim doesn't match: {}x{}x{} vs {}x{}x{}", self.dim_x, self.dim_y, self.dim_z, slice.get_size_x(), slice.get_size_y(), slice.get_size_z())));
        }
        if unify_grid_type(self.grid_type) != unify_grid_type(slice.get_grid_type()) {
            return Err(Error::new(format!("readGrid4dUni: grid type doesn't match: {} vs {}", self.grid_type, slice.get_grid_type())));
        }
        if self.bytes_per_element as usize != T::cell_size() {
            return Err(Error::new(format!("readGrid4dUni: grid element size doesn't match: {} vs {}", self.bytes_per_element, T::cell_size())));
        }
        let num = slice.data().len();
        let mut buf = vec![0u8; num * T::cell_size()];
        self.reader.read_exact(&mut buf)
            .map_err(|e| Error::new(format!("readGrid4dUni: can't read slice: {}", e)))?;
        let cells = T::read_cells(&buf, num);
        *slice.data_mut() = cells;
        self.slices_read += 1;
        Ok(())
    }
}

/// Upstream: void readGrid4dUniCleanup(void** fileHandle);
pub fn read_grid4d_uni_cleanup(handle: Option<Grid4dUniHandle>) {
    drop(handle);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vectorbase::Vec3i;
    use flate2::write::GzEncoder;
    use flate2::Compression;

    fn temp_path(name: &str) -> String {
        std::env::temp_dir().join(name).to_str().unwrap().to_string()
    }

    #[test]
    fn grid4d_raw_real_roundtrip() {
        let size = crate::vector4d::Vec4i::new(2, 2, 1, 3);
        let mut src = Grid4d::<Real>::new(size);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as Real * 0.5 - 2.0;
        }
        let path = temp_path("mantarust_grid4d_raw.gz");
        write_grid4d_raw(&path, &src).unwrap();
        let mut dst = Grid4d::<Real>::new(size);
        read_grid4d_raw(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn grid4d_uni_real_roundtrip_and_file_size() {
        let size = crate::vector4d::Vec4i::new(2, 2, 2, 2);
        let mut src = Grid4d::<Real>::new(size);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as Real * 1.5;
        }
        let path = temp_path("mantarust_grid4d_uni.gz");
        write_grid4d_uni(&path, &src).unwrap();
        let mut dst = Grid4d::<Real>::new(size);
        read_grid4d_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = Some(0);
        let mut info_opt: Option<String> = None;
        crate::fileio::get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt);
        assert_eq!((x, y, z), (2, 2, 2));
        assert_eq!(t_opt, Some(2));
        assert_eq!(info_opt, Some("2,2,2,2".to_string()));
    }

    #[test]
    fn grid4d_uni_vec4_roundtrip() {
        let size = crate::vector4d::Vec4i::new(2, 2, 1, 2);
        let mut src = Grid4d::<Vec4>::new(size);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = Vec4::new(idx as Real, idx as Real * -1.0, idx as Real * 0.5, 1.0);
        }
        let path = temp_path("mantarust_grid4d_uni_vec4.gz");
        write_grid4d_uni(&path, &src).unwrap();
        let mut dst = Grid4d::<Vec4>::new(size);
        read_grid4d_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn grid4d_uni_slice_and_handle() {
        let size = crate::vector4d::Vec4i::new(2, 2, 1, 3);
        let mut src = Grid4d::<Real>::new(size);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as Real;
        }
        let path = temp_path("mantarust_grid4d_slice.gz");
        write_grid4d_uni(&path, &src).unwrap();
        // random slice access
        let mut slice = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        read_grid4d_uni_slice(&path, 2, &mut slice).unwrap();
        assert_eq!(slice.data(), &[8.0, 9.0, 10.0, 11.0]);
        // sequential handle access
        let mut handle = Grid4dUniHandle::open(&path).unwrap();
        let mut s0 = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        handle.read_next_slice(&mut s0).unwrap();
        assert_eq!(s0.data(), &[0.0, 1.0, 2.0, 3.0]);
        let mut s1 = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        handle.read_next_slice(&mut s1).unwrap();
        assert_eq!(s1.data(), &[4.0, 5.0, 6.0, 7.0]);
        read_grid4d_uni_cleanup(Some(handle));
    }

    #[test]
    fn grid4d_uni_legacy_m4t2_fixture() {
        let size = crate::vector4d::Vec4i::new(2, 2, 1, 3);
        let mut src = Grid4d::<Real>::new(size);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as Real + 100.0;
        }
        let h = UniLegacyHeader3::new(2, 2, 1, GridType::TypeReal.as_i32(), 1, 4, [0u8; 256], 0);
        let mut data = b"M4T2".to_vec();
        data.extend_from_slice(&h.to_bytes());
        data.extend_from_slice(&3i32.to_ne_bytes()); // dimT
        let mut payload = Vec::new();
        GridPayload::write_cells(src.data(), &mut payload);
        data.extend_from_slice(&payload);
        let path = temp_path("mantarust_grid4d_m4t2.gz");
        write_gz_file(&path, &data);
        let mut dst = Grid4d::<Real>::new(size);
        read_grid4d_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn grid4d_uni_dim_t_mismatch_err() {
        let size = crate::vector4d::Vec4i::new(2, 2, 1, 2);
        let src = Grid4d::<Real>::new(size);
        let path = temp_path("mantarust_grid4d_dimt.gz");
        write_grid4d_uni(&path, &src).unwrap();
        let mut dst = Grid4d::<Real>::new(crate::vector4d::Vec4i::new(2, 2, 1, 3));
        assert!(read_grid4d_uni(&path, &mut dst).is_err());
    }

    #[test]
    fn grid4d_uni_truncated_err() {
        let path = temp_path("mantarust_grid4d_trunc.gz");
        write_gz_file(&path, b"M4T3");
        let mut dst = Grid4d::<Real>::new(crate::vector4d::Vec4i::new(2, 2, 1, 1));
        assert!(read_grid4d_uni(&path, &mut dst).is_err());
    }

    #[test]
    fn raw_int_roundtrip() {
        let size = Vec3i::new(2, 3, 4);
        let mut src = Grid::<i32>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as i32 - 10;
        }
        let path = temp_path("mantarust_raw_int.gz");
        write_grid_raw(&path, &src).unwrap();
        // file must be gzip
        let mut f = std::fs::File::open(&path).unwrap();
        let mut magic = [0u8; 2];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(magic, [0x1f, 0x8b]);
        let mut dst = Grid::<i32>::new(size, true);
        read_grid_raw(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn raw_real_roundtrip() {
        let size = Vec3i::new(2, 3, 4);
        let mut src = Grid::<Real>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = (idx as Real) * 0.5 - 3.0;
        }
        let path = temp_path("mantarust_raw_real.gz");
        write_grid_raw(&path, &src).unwrap();
        let mut dst = Grid::<Real>::new(size, true);
        read_grid_raw(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn raw_vec3_roundtrip() {
        let size = Vec3i::new(2, 3, 4);
        let mut src = Grid::<Vec3>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = Vec3::new(idx as Real * 0.5, idx as Real * -1.0, idx as Real * 1.5);
        }
        let path = temp_path("mantarust_raw_vec3.gz");
        write_grid_raw(&path, &src).unwrap();
        let mut dst = Grid::<Vec3>::new(size, true);
        read_grid_raw(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn write_grid_txt_int() {
        let size = Vec3i::new(2, 2, 1);
        let mut src = Grid::<i32>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as i32 - 1;
        }
        let path = temp_path("mantarust_grid_txt_int.txt");
        write_grid_txt(&path, &src).unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0], "0,0,0 = -1");
        assert_eq!(lines[1], "0,1,0 = 1");
        assert_eq!(lines[2], "1,0,0 = 0");
        assert_eq!(lines[3], "1,1,0 = 2");
    }

    fn write_gz_file(path: &str, data: &[u8]) {
        let file = std::fs::File::create(path).unwrap();
        let mut enc = GzEncoder::new(file, Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap();
    }

    #[test]
    fn vol_real_roundtrip() {
        let size = Vec3i::new(2, 2, 2);
        let mut src = Grid::<Real>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = (idx as Real) * 1.5 - 2.0;
        }
        let path = temp_path("mantarust_vol_real.vol");
        write_grid_vol(&path, &src).unwrap();
        let mut dst = Grid::<Real>::new(size, true);
        read_grid_vol(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn vol_truncated_err() {
        let size = Vec3i::new(2, 2, 2);
        let src = Grid::<Real>::new(size, true);
        let data = VolHeader::new(2, 2, 2).to_bytes();
        // payload truncated (header only)
        let path = temp_path("mantarust_vol_trunc.vol");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&data).unwrap();
        let _ = src;
        let mut dst = Grid::<Real>::new(size, true);
        assert!(read_grid_vol(&path, &mut dst).is_err());
    }

    #[test]
    fn uni_int_roundtrip() {
        let size = Vec3i::new(2, 3, 4);
        let mut src = Grid::<i32>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as i32 * 3 - 7;
        }
        let path = temp_path("mantarust_uni_int.gz");
        write_grid_uni(&path, &src).unwrap();
        let mut dst = Grid::<i32>::new(size, true);
        read_grid_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn uni_real_roundtrip() {
        let size = Vec3i::new(2, 3, 4);
        let mut src = Grid::<Real>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = (idx as Real) * 0.5 - 3.0;
        }
        let path = temp_path("mantarust_uni_real.gz");
        write_grid_uni(&path, &src).unwrap();
        let mut dst = Grid::<Real>::new(size, true);
        read_grid_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn uni_vec3_roundtrip() {
        let size = Vec3i::new(2, 3, 4);
        let mut src = Grid::<Vec3>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = Vec3::new(idx as Real * 0.5, idx as Real * -1.5, idx as Real);
        }
        let path = temp_path("mantarust_uni_vec3.gz");
        write_grid_uni(&path, &src).unwrap();
        let mut dst = Grid::<Vec3>::new(size, true);
        read_grid_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn uni_legacy_mnt2_fixture() {
        let size = Vec3i::new(2, 2, 1);
        let src = Grid::<i32>::new(size, true);
        let h = UniLegacyHeader3::new(2, 2, 1, GridType::TypeInt.as_i32(), 0, 4, [0u8; 256], 0);
        let mut data = b"MNT2".to_vec();
        data.extend_from_slice(&h.to_bytes());
        let mut payload = Vec::new();
        GridPayload::write_cells(src.data(), &mut payload);
        data.extend_from_slice(&payload);
        let path = temp_path("mantarust_uni_mnt2.gz");
        write_gz_file(&path, &data);
        let mut dst = Grid::<i32>::new(size, true);
        read_grid_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[test]
    fn uni_truncated_err() {
        let path = temp_path("mantarust_uni_trunc.gz");
        write_gz_file(&path, b"MNT3");
        let mut dst = Grid::<i32>::new(Vec3i::new(2, 2, 1), true);
        assert!(read_grid_uni(&path, &mut dst).is_err());
    }

    #[test]
    fn read_grid_raw_truncated_err() {
        let size = Vec3i::new(2, 2, 2);
        let src = Grid::<i32>::new(size, true);
        let mut payload = Vec::new();
        GridPayload::write_cells(src.data(), &mut payload);
        // keep only half the payload
        let partial = &payload[..payload.len() / 2];
        let path = temp_path("mantarust_raw_trunc.gz");
        let file = std::fs::File::create(&path).unwrap();
        let mut enc = GzEncoder::new(file, Compression::default());
        enc.write_all(partial).unwrap();
        enc.finish().unwrap();
        let mut dst = Grid::<i32>::new(size, true);
        assert!(read_grid_raw(&path, &mut dst).is_err());
    }
}
