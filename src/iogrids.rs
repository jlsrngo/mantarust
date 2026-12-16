//! Port of upstream source/fileio/iogrids.cpp (step 19B, part 1: raw grid I/O).
//!
//! This first part implements the raw formats: writeGridRaw/readGridRaw
//! for Grid<int>, Grid<Real> and Grid<Vec3>. The files are gzip
//! compressed (upstream uses gzFile via safeGzopen; the Rust port uses
//! flate2 directly so the gzip stream can be finalized).

use crate::general::{Error, MuTime};
use crate::grid::{Grid, GridType};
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
