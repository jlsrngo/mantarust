
use crate::general::{Error, MuTime};
use crate::grid::{Grid, GridType};
use crate::grid4d::Grid4d;
use crate::vector4d::Vec4;
use crate::vectorbase::{Real, Vec3};
use crate::fileio::{get_uni_file_size, UniHeader, UniLegacyHeader, UniLegacyHeader2, UniLegacyHeader3};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::{Read as _, Write as _};
use std::mem::size_of;

pub trait GridPayload: Sized {
    fn cell_size() -> usize;
    fn write_cells(cells: &[Self], out: &mut Vec<u8>);
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self>;    fn native_cell_size() -> usize { Self::cell_size() }
    fn write_cells_native(cells: &[Self], out: &mut Vec<u8>) { Self::write_cells(cells, out) }
    fn read_cells_native(buf: &[u8], n: usize) -> Vec<Self> { Self::read_cells(buf, n) }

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
    fn cell_size() -> usize { size_of::<f32>() }
    fn native_cell_size() -> usize { size_of::<Real>() }
    fn write_cells_native(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            out.extend_from_slice(&c.to_ne_bytes());
        }
    }
    fn read_cells_native(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * Self::native_cell_size();
            v.push(Real::from_ne_bytes(buf[o..o + Self::native_cell_size()].try_into().unwrap()));
        }
        v
    }
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            out.extend_from_slice(&(*c as f32).to_ne_bytes());
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * Self::cell_size();
            v.push(f32::from_ne_bytes(buf[o..o + 4].try_into().unwrap()) as Real);
        }
        v
    }
}

impl GridPayload for Vec3 {
    fn cell_size() -> usize { 3 * size_of::<f32>() }
    fn native_cell_size() -> usize { 3 * size_of::<Real>() }
    fn write_cells_native(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            for s in c.to_array() {
                out.extend_from_slice(&s.to_ne_bytes());
            }
        }
    }
    fn read_cells_native(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        let cs = Self::native_cell_size();
        let rs = size_of::<Real>();
        for i in 0..n {
            let o = i * cs;
            let x = Real::from_ne_bytes(buf[o..o + rs].try_into().unwrap());
            let y = Real::from_ne_bytes(buf[o + rs..o + 2 * rs].try_into().unwrap());
            let z = Real::from_ne_bytes(buf[o + 2 * rs..o + 3 * rs].try_into().unwrap());
            v.push(Vec3::new(x, y, z));
        }
        v
    }
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            for s in c.to_array() {
                out.extend_from_slice(&(s as f32).to_ne_bytes());
            }
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * Self::cell_size();
            let x = f32::from_ne_bytes(buf[o..o + 4].try_into().unwrap()) as Real;
            let y = f32::from_ne_bytes(buf[o + 4..o + 8].try_into().unwrap()) as Real;
            let z = f32::from_ne_bytes(buf[o + 8..o + 12].try_into().unwrap()) as Real;
            v.push(Vec3::new(x, y, z));
        }
        v
    }
}

impl GridPayload for Vec4 {
    fn cell_size() -> usize { 4 * size_of::<f32>() }
    fn native_cell_size() -> usize { 4 * size_of::<Real>() }
    fn write_cells_native(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            for s in c.to_array() {
                out.extend_from_slice(&s.to_ne_bytes());
            }
        }
    }
    fn read_cells_native(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        let cs = Self::native_cell_size();
        let rs = size_of::<Real>();
        for i in 0..n {
            let o = i * cs;
            let x = Real::from_ne_bytes(buf[o..o + rs].try_into().unwrap());
            let y = Real::from_ne_bytes(buf[o + rs..o + 2 * rs].try_into().unwrap());
            let z = Real::from_ne_bytes(buf[o + 2 * rs..o + 3 * rs].try_into().unwrap());
            let t = Real::from_ne_bytes(buf[o + 3 * rs..o + 4 * rs].try_into().unwrap());
            v.push(Vec4::new(x, y, z, t));
        }
        v
    }
    fn write_cells(cells: &[Self], out: &mut Vec<u8>) {
        for c in cells {
            for s in c.to_array() {
                out.extend_from_slice(&(s as f32).to_ne_bytes());
            }
        }
    }
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let o = i * Self::cell_size();
            let x = f32::from_ne_bytes(buf[o..o + 4].try_into().unwrap()) as Real;
            let y = f32::from_ne_bytes(buf[o + 4..o + 8].try_into().unwrap()) as Real;
            let z = f32::from_ne_bytes(buf[o + 8..o + 12].try_into().unwrap()) as Real;
            let t = f32::from_ne_bytes(buf[o + 12..o + 16].try_into().unwrap()) as Real;
            v.push(Vec4::new(x, y, z, t));
        }
        v
    }
}

fn read_gz_available(path: &str, what: &str) -> Result<(Vec<u8>, bool), Error> {
    let file = std::fs::File::open(path)
        .map_err(|e| Error::new(format!("{}: can't open '{}': {}", what, path, e)))?;
    let mut gz = GzDecoder::new(file);
    let mut buf = Vec::new();
    let stream_ok = gz.read_to_end(&mut buf).is_ok();
    Ok((buf, stream_ok))
}

fn overlay_cells<T: GridPayload>(cur: &[T], payload: &[u8]) -> Vec<T> {
    let total = cur.len() * T::cell_size();
    let n = payload.len().min(total);
    let mut bytes = Vec::with_capacity(total);
    T::write_cells(cur, &mut bytes);
    if n > 0 {
        bytes[..n].copy_from_slice(&payload[..n]);
    }
    T::read_cells(&bytes, cur.len())
}

fn overlay_grid<T: GridPayload>(grid: &mut Grid<T>, payload: &[u8]) {
    let cells = overlay_cells(grid.data(), payload);
    *grid.data_mut() = cells;
}


fn overlay_cells_native<T: GridPayload>(cur: &[T], payload: &[u8]) -> Vec<T> {
    let total = cur.len() * T::native_cell_size();
    let n = payload.len().min(total);
    let mut bytes = Vec::with_capacity(total);
    T::write_cells_native(cur, &mut bytes);
    if n > 0 {
        bytes[..n].copy_from_slice(&payload[..n]);
    }
    T::read_cells_native(&bytes, cur.len())
}

fn overlay_grid_native<T: GridPayload>(grid: &mut Grid<T>, payload: &[u8]) {
    let cells = overlay_cells_native(grid.data(), payload);
    *grid.data_mut() = cells;
}


pub fn write_grid_raw<T: GridPayload>(name: &str, grid: &Grid<T>) -> Result<(), Error> {
    let num = grid.data().len();
    let mut payload = Vec::with_capacity(num * T::native_cell_size());
    T::write_cells_native(grid.data(), &mut payload);
    let file = std::fs::File::create(name)
        .map_err(|e| Error::new(format!("writeGridRaw: can't create '{}': {}", name, e)))?;
    let mut enc = crate::fileio::gz_encoder(file, flate2::Compression::fast());
    enc.write_all(&payload)
        .map_err(|e| Error::new(format!("writeGridRaw: write failed: {}", e)))?;
    enc.finish()
        .map_err(|e| Error::new(format!("writeGridRaw: finish failed: {}", e)))?;
    Ok(())
}

pub fn read_grid_raw<T: GridPayload>(name: &str, grid: &mut Grid<T>) -> Result<(), Error> {
    let (buf, stream_ok) = read_gz_available(name, "readGridRaw")?;
    let num = grid.data().len();
    let expected = num * T::native_cell_size();
    let available = buf.len().min(expected);
    overlay_grid_native(grid, &buf[..available]);
    if available < expected || !stream_ok {
        return Err(Error::new(format!("readGridRaw: stream length does not match, {} vs {}", expected, available)));
    }
    Ok(())
}


pub fn write_grid_txt<T>(name: &str, _grid: &Grid<T>) -> Result<(), Error> {
    let file = std::fs::File::create(name)
        .map_err(|e| Error::new(format!("writeGridTxt: can't open file '{}': {}", name, e)))?;
    drop(file);
    Err(Error::new("writeGridTxt: upstream returns 0 without writing (missing-braces bug preserved)"))
}

pub fn write_grids_txt(_name: &str) -> Result<(), Error> {
    Err(Error::new("writeGridsTxt: writing multiple grids to one .txt file not supported yet"))
}


fn unify_grid_type(mut t: i32) -> i32 {
    if t & GridType::TypeReal.as_i32() != 0 { t |= GridType::TypeLevelset.as_i32(); }
    if t & GridType::TypeLevelset.as_i32() != 0 { t |= GridType::TypeReal.as_i32(); }
    if t & GridType::TypeVec3.as_i32() != 0 { t |= GridType::TypeMAC.as_i32(); }
    if t & GridType::TypeMAC.as_i32() != 0 { t |= GridType::TypeVec3.as_i32(); }
    t
}

fn grid_element_type(t: i32) -> Option<i32> {
    if t & GridType::TypeInt.as_i32() != 0 { Some(0) }
    else if t & GridType::TypeReal.as_i32() != 0 { Some(1) }
    else if t & (GridType::TypeVec3.as_i32() | GridType::TypeMAC.as_i32()) != 0 { Some(2) }
    else { None }
}

fn write_gz_file(path: &str, data: &[u8]) -> Result<(), Error> {
    let file = std::fs::File::create(path)
        .map_err(|e| Error::new(format!("writeGridUni: can't create '{}': {}", path, e)))?;
    let mut enc = crate::fileio::gz_encoder(file, Compression::fast());
    enc.write_all(data)
        .map_err(|e| Error::new(format!("writeGridUni: write failed: {}", e)))?;
    enc.finish()
        .map_err(|e| Error::new(format!("writeGridUni: finish failed: {}", e)))?;
    Ok(())
}

fn check_uni_dims<T>(hx: i32, hy: i32, hz: i32, grid: &Grid<T>) -> Result<(), Error> {
    if hx != grid.get_size_x() || hy != grid.get_size_y() || hz != grid.get_size_z() {
        return Err(Error::new(format!("readGridUni: grid dim doesn't match: {} vs {}x{}x{}", hx, grid.get_size_x(), grid.get_size_y(), grid.get_size_z())));
    }
    Ok(())
}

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
    let mut data = b"MNT3".to_vec();
    data.extend_from_slice(&head.to_bytes());
    let mut payload = Vec::new();
    T::write_cells(grid.data(), &mut payload);
    data.extend_from_slice(&payload);
    write_gz_file(name, &data)
}

pub fn read_grid_uni<T: GridPayload>(name: &str, grid: &mut Grid<T>) -> Result<(), Error> {
    let (data, stream_ok) = read_gz_available(name, "readGridUni")?;
    if data.len() < 4 {
        return Err(Error::new("readGridUni: Unknown header ''"));
    }
    let id: [u8; 4] = data[0..4].try_into().unwrap();
    let mut pos = 4usize;
    if id == *b"MNT3" {
        if data.len() < pos + size_of::<UniHeader>() {
            return Err(Error::new("readGridUni: file too short for UniHeader"));
        }
        let h = UniHeader::from_bytes(&data[pos..pos + size_of::<UniHeader>()])?;
        pos += size_of::<UniHeader>();
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if unify_grid_type(h.grid_type) != unify_grid_type(grid.get_grid_type()) {
            return Err(Error::new(format!("readGridUni: grid type doesn't match: {} vs {}", h.grid_type, grid.get_grid_type())));
        }
        if h.bytes_per_element as usize != T::cell_size() {
            return Err(Error::new(format!("readGridUni: grid element size doesn't match: {} vs {}", h.bytes_per_element, T::cell_size())));
        }
        let avail: &[u8] = if pos <= data.len() { &data[pos..] } else { &[] };
        overlay_grid(grid, avail);
    } else if id == *b"MNT2" {
        if data.len() < pos + size_of::<UniLegacyHeader3>() {
            return Err(Error::new("readGridUni: file too short for UniLegacyHeader3"));
        }
        let h = UniLegacyHeader3::from_bytes(&data[pos..pos + size_of::<UniLegacyHeader3>()])?;
        pos += size_of::<UniLegacyHeader3>();
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if unify_grid_type(h.grid_type) != unify_grid_type(grid.get_grid_type()) {
            return Err(Error::new(format!("readGridUni: grid type doesn't match: {} vs {}", h.grid_type, grid.get_grid_type())));
        }
        if h.bytes_per_element as usize != T::cell_size() {
            return Err(Error::new(format!("readGridUni: grid element size doesn't match: {} vs {}", h.bytes_per_element, T::cell_size())));
        }
        let avail: &[u8] = if pos <= data.len() { &data[pos..] } else { &[] };
        overlay_grid(grid, avail);
    } else if id == *b"DDF2" {
        if data.len() < pos + size_of::<UniLegacyHeader>() {
            return Err(Error::new("readGridUni: file too short for UniLegacyHeader"));
        }
        let h = UniLegacyHeader::from_bytes(&data[pos..pos + size_of::<UniLegacyHeader>()])?;
        pos += size_of::<UniLegacyHeader>();
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if h.bytes_per_element as i64 * h.elements as i64 != T::cell_size() as i64 {
            return Err(Error::new(format!("readGridUni: grid element size doesn't match: {} vs {}", h.bytes_per_element as i64 * h.elements as i64, T::cell_size())));
        }
        let num = h.dim_x as i64 * h.dim_y as i64 * h.dim_z as i64;
        if num < 0 {
            return Err(Error::new("readGridUni: negative grid dim"));
        }
        pos = pos.saturating_add(num as usize);
        let avail: &[u8] = if pos <= data.len() { &data[pos..] } else { &[] };
        overlay_grid(grid, avail);
    } else if id == *b"MNT1" {
        if data.len() < pos + size_of::<UniLegacyHeader2>() {
            return Err(Error::new("readGridUni: file too short for UniLegacyHeader2"));
        }
        let h = UniLegacyHeader2::from_bytes(&data[pos..pos + size_of::<UniLegacyHeader2>()])?;
        pos += size_of::<UniLegacyHeader2>();
        check_uni_dims(h.dim_x, h.dim_y, h.dim_z, grid)?;
        if h.grid_type != grid.get_grid_type() {
            return Err(Error::new(format!("readGridUni: grid type doesn't match: {} vs {}", h.grid_type, grid.get_grid_type())));
        }
        if h.bytes_per_element as usize != T::cell_size() {
            return Err(Error::new(format!("readGridUni: grid element size doesn't match: {} vs {}", h.bytes_per_element, T::cell_size())));
        }
        let avail: &[u8] = if pos <= data.len() { &data[pos..] } else { &[] };
        overlay_grid(grid, avail);
    } else {
        return Err(Error::new(format!("readGridUni: Unknown header {:?}", String::from_utf8_lossy(&id))));
    }
    if !stream_ok {
        return Err(Error::new("readGridUni: stream length does not match (gzclose failed)"));
    }
    Ok(())
}


fn le_f32_at(b: &[u8], off: usize) -> Real {
    f32::from_ne_bytes(b[off..off + 4].try_into().unwrap()) as Real
}

const VOL_HEADER_SIZE: usize = 48;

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
        let mut v = Vec::with_capacity(VOL_HEADER_SIZE);
        v.extend_from_slice(&self.id);
        v.push(self.version);
        v.extend_from_slice(&self.encoding.to_ne_bytes());
        v.extend_from_slice(&self.dim_x.to_ne_bytes());
        v.extend_from_slice(&self.dim_y.to_ne_bytes());
        v.extend_from_slice(&self.dim_z.to_ne_bytes());
        v.extend_from_slice(&self.channels.to_ne_bytes());
        for s in self.bbox_min.iter() {
            v.extend_from_slice(&(*s as f32).to_ne_bytes());
        }
        for s in self.bbox_max.iter() {
            v.extend_from_slice(&(*s as f32).to_ne_bytes());
        }
        v
    }
    fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < VOL_HEADER_SIZE {
            return Err(Error::new("VolHeader: not enough bytes"));
        }
        let b = &bytes[..VOL_HEADER_SIZE];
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

pub fn read_grid_vol(name: &str, grid: &mut Grid<Real>) -> Result<(), Error> {
    let data = read_file_bytes(name, "readGridVol")?;
    if data.len() < VOL_HEADER_SIZE {
        return Err(Error::new("readGridVol: file too short for volHeader"));
    }
    let h = VolHeader::from_bytes(&data[..VOL_HEADER_SIZE])?;
    if h.dim_x != grid.get_size_x() || h.dim_y != grid.get_size_y() || h.dim_z != grid.get_size_z() {
        return Err(Error::new(format!("readGridVol: grid dim doesn't match: {} vs {}x{}x{}", h.dim_x, grid.get_size_x(), grid.get_size_y(), grid.get_size_z())));
    }
    let num = grid.data().len();
    let expected = num * size_of::<f32>();
    let payload = &data[VOL_HEADER_SIZE..];
    overlay_grid(grid, payload);
    if payload.len() < expected {
        return Err(Error::new(format!("readGridVol: stream length does not match, {} vs {}", expected, payload.len())));
    }
    Ok(())
}


fn write_gz_bytes(path: &str, data: &[u8], what: &str) -> Result<(), Error> {
    let file = std::fs::File::create(path)
        .map_err(|e| Error::new(format!("{}: can't create '{}': {}", what, path, e)))?;
    let mut enc = crate::fileio::gz_encoder(file, Compression::fast());
    enc.write_all(data)
        .map_err(|e| Error::new(format!("{}: write failed: {}", what, e)))?;
    enc.finish()
        .map_err(|e| Error::new(format!("{}: finish failed: {}", what, e)))?;
    Ok(())
}

pub fn write_grid4d_raw<T: GridPayload>(name: &str, grid: &Grid4d<T>) -> Result<(), Error> {
    let mut payload = Vec::with_capacity(grid.data().len() * T::cell_size());
    T::write_cells(grid.data(), &mut payload);
    write_gz_bytes(name, &payload, "writeGrid4dRaw")
}

pub fn read_grid4d_raw<T: GridPayload>(name: &str, grid: &mut Grid4d<T>) -> Result<(), Error> {
    let (buf, stream_ok) = read_gz_available(name, "readGrid4dRaw")?;
    let num = grid.data().len();
    let expected = num * T::cell_size();
    let available = buf.len().min(expected);
    let cells = overlay_cells(grid.data(), &buf[..available]);
    *grid.data_mut() = cells;
    if available < expected || !stream_ok {
        return Err(Error::new(format!("readGrid4dRaw: stream length does not match, {} vs {}", expected, available)));
    }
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

fn grid4d_element_type(t: i32) -> Option<i32> {
    if t & GridType::TypeInt.as_i32() != 0 { Some(0) }
    else if t & GridType::TypeReal.as_i32() != 0 { Some(1) }
    else if t & GridType::TypeVec3.as_i32() != 0 { Some(2) }
    else if t & GridType::TypeMAC.as_i32() != 0 { Some(2) }
    else { None }
}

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

pub fn read_grid4d_uni<T: GridPayload>(name: &str, grid: &mut Grid4d<T>) -> Result<(), Error> {
    let (data, stream_ok) = read_gz_available(name, "readGrid4dUni")?;
    if data.len() < 4 || (data[0..4] != *b"M4T3" && data[0..4] != *b"M4T2") {
        return if stream_ok {
            Ok(())
        } else {
            Err(Error::new("readGrid4dUni: stream length does not match (gzclose failed)"))
        };
    }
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
    let cells = overlay_cells(grid.data(), &data[info.header_bytes..]);
    *grid.data_mut() = cells;
    if !stream_ok {
        return Err(Error::new("readGrid4dUni: stream length does not match (gzclose failed)"));
    }
    Ok(())
}

pub fn read_grid4d_uni_slice<T: GridPayload>(name: &str, read_t: i32, slice: &mut Grid<T>) -> Result<(), Error> {
    let (data, stream_ok) = read_gz_available(name, "readGrid4dUni")?;
    if data.len() < 4 || (data[0..4] != *b"M4T3" && data[0..4] != *b"M4T2") {
        return if stream_ok {
            Ok(())
        } else {
            Err(Error::new("readGrid4dUni: stream length does not match (gzclose failed)"))
        };
    }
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
    let offset = info.header_bytes + (read_t as usize) * num * T::cell_size();
    if offset <= data.len() {
        overlay_grid(slice, &data[offset..]);
    }
    if !stream_ok {
        return Err(Error::new("readGrid4dUni: stream length does not match (gzclose failed)"));
    }
    Ok(())
}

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
        let mut got = 0usize;
        while got < buf.len() {
            match self.reader.read(&mut buf[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(_) => break,
            }
        }
        overlay_grid(slice, &buf[..got]);
        self.slices_read += 1;
        Ok(())
    }
}

pub fn read_grid4d_uni_cleanup(handle: Option<Grid4dUniHandle>) {
    drop(handle);
}


pub trait NumpyCell: GridPayload {
    const DESCR: &'static str;
    const U_DIM: usize;
}
impl NumpyCell for i32 {
    const DESCR: &'static str = "<i4";
    const U_DIM: usize = 1;
}
impl NumpyCell for Real {
    const DESCR: &'static str = "<f4";
    const U_DIM: usize = 1;
}
impl NumpyCell for Vec3 {
    const DESCR: &'static str = "<f4";
    const U_DIM: usize = 3;
}

fn write_file_bytes(path: &str, data: &[u8], what: &str) -> Result<(), Error> {
    let mut file = std::fs::File::create(path)
        .map_err(|e| Error::new(format!("{}: can't create '{}': {}", what, path, e)))?;
    file.write_all(data)
        .map_err(|e| Error::new(format!("{}: write failed: {}", what, e)))?;
    Ok(())
}

fn read_file_bytes(path: &str, what: &str) -> Result<Vec<u8>, Error> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| Error::new(format!("{}: can't open '{}': {}", what, path, e)))?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)
        .map_err(|e| Error::new(format!("{}: can't read '{}': {}", what, path, e)))?;
    Ok(buf)
}

fn npy_is_npz(name: &str) -> bool {
    match name.rfind('.') {
        Some(i) => &name[i + 1..] == "npz",
        None => false,
    }
}

fn build_npy_bytes<T: NumpyCell>(grid: &Grid<T>) -> Vec<u8> {
    let shape = [
        grid.get_size_z() as usize,
        grid.get_size_y() as usize,
        grid.get_size_x() as usize,
        T::U_DIM,
    ];
    let dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': ({}, {}, {}, {}), }}",
        T::DESCR, shape[0], shape[1], shape[2], shape[3]
    );
    let mut header_len = dict.len() + 1;
    while (10 + header_len) % 64 != 0 {
        header_len += 1;
    }
    let mut header = dict;
    while header.len() + 1 < header_len {
        header.push(' ');
    }
    header.push('\n');
    let mut out: Vec<u8> = vec![0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0];
    out.extend_from_slice(&(header_len as u16).to_ne_bytes());
    out.extend_from_slice(header.as_bytes());
    T::write_cells(grid.data(), &mut out);
    out
}

struct NpyInfo {
    descr: String,
    shape: Vec<usize>,
    data_offset: usize,
}

fn npy_extract_quoted(header: &str, key: &str) -> Option<String> {
    let idx = header.find(key)?;
    let after_key = &header[idx + key.len()..];
    let colon = after_key.find(':')?;
    let rest = &after_key[colon + 1..];
    let start = rest.find(['\'', '"'])?;
    let quote = rest[start..].chars().next()?;
    let end = rest[start + 1..].find(quote)?;
    Some(rest[start + 1..start + 1 + end].to_string())
}

fn parse_npy(data: &[u8]) -> Result<NpyInfo, Error> {
    if data.len() < 10 || data[0] != 0x93 || &data[1..6] != b"NUMPY" {
        return Err(Error::new("readGridNumpy: not a .npy file"));
    }
    let major = data[6];
    let (header_len, start) = if major == 1 {
        (u16::from_ne_bytes(data[8..10].try_into().unwrap()) as usize, 10usize)
    } else if major == 2 || major == 3 {
        if data.len() < 12 {
            return Err(Error::new("readGridNumpy: truncated .npy header"));
        }
        (u32::from_ne_bytes(data[8..12].try_into().unwrap()) as usize, 12usize)
    } else {
        return Err(Error::new(format!("readGridNumpy: unsupported .npy version {}", major)));
    };
    if data.len() < start + header_len {
        return Err(Error::new("readGridNumpy: truncated .npy header"));
    }
    let header = String::from_utf8_lossy(&data[start..start + header_len]).to_string();
    if let Some(i) = header.find("fortran_order") {
        let tail = &header[i..];
        let seg_end = tail.find(',').unwrap_or(tail.len());
        if tail[..seg_end].contains("True") {
            return Err(Error::new("readGridNumpy: fortran_order .npy not supported"));
        }
    }
    let descr = npy_extract_quoted(&header, "descr")
        .ok_or_else(|| Error::new("readGridNumpy: no descr in .npy header"))?;
    let sidx = header.find("shape")
        .ok_or_else(|| Error::new("readGridNumpy: no shape in .npy header"))?;
    let rest = &header[sidx..];
    let open = rest.find('(').ok_or_else(|| Error::new("readGridNumpy: bad shape in .npy header"))?;
    let close_rel = rest[open..].find(')').ok_or_else(|| Error::new("readGridNumpy: bad shape in .npy header"))?;
    let inner = &rest[open + 1..open + close_rel];
    let mut shape: Vec<usize> = Vec::new();
    for part in inner.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        match part.parse::<usize>() {
            Ok(v) => shape.push(v),
            Err(_) => return Err(Error::new("readGridNumpy: bad shape in .npy header")),
        }
    }
    Ok(NpyInfo { descr, shape, data_offset: start + header_len })
}

fn rd_u16(data: &[u8], off: usize) -> Result<u16, Error> {
    if off + 2 > data.len() {
        return Err(Error::new(format!("readGridNumpy: npz truncated at {}", off)));
    }
    Ok(u16::from_ne_bytes(data[off..off + 2].try_into().unwrap()))
}

fn rd_u32(data: &[u8], off: usize) -> Result<u32, Error> {
    if off + 4 > data.len() {
        return Err(Error::new(format!("readGridNumpy: npz truncated at {}", off)));
    }
    Ok(u32::from_ne_bytes(data[off..off + 4].try_into().unwrap()))
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc ^ 0xFFFF_FFFF
}

fn push_u16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_ne_bytes());
}

fn push_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_ne_bytes());
}

fn zip_store(entry_name: &str, payload: &[u8]) -> Vec<u8> {
    let name = entry_name.as_bytes();
    let crc = crc32_ieee(payload);
    let size = payload.len() as u32;
    let mut out = Vec::new();
    push_u32(&mut out, 0x0403_4b50);
    push_u16(&mut out, 20);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u32(&mut out, crc);
    push_u32(&mut out, size);
    push_u32(&mut out, size);
    push_u16(&mut out, name.len() as u16);
    push_u16(&mut out, 0);
    out.extend_from_slice(name);
    out.extend_from_slice(payload);
    let cd_offset = out.len() as u32;
    let cd_start = out.len();
    push_u32(&mut out, 0x0201_4b50);
    push_u16(&mut out, 20);
    push_u16(&mut out, 20);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u32(&mut out, crc);
    push_u32(&mut out, size);
    push_u32(&mut out, size);
    push_u16(&mut out, name.len() as u16);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u32(&mut out, 0);
    push_u32(&mut out, 0);
    out.extend_from_slice(name);
    let cd_size = (out.len() - cd_start) as u32;
    push_u32(&mut out, 0x0605_4b50);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 1);
    push_u16(&mut out, 1);
    push_u32(&mut out, cd_size);
    push_u32(&mut out, cd_offset);
    push_u16(&mut out, 0);
    out
}

fn zip_find_entry(data: &[u8], wanted: &str) -> Result<Vec<u8>, Error> {
    if data.len() < 22 {
        return Err(Error::new("readGridNumpy: npz too short"));
    }
    let sig: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    let low = data.len().saturating_sub(65557);
    let mut eocd: Option<usize> = None;
    let mut i = data.len() - 22;
    loop {
        if data[i..i + 4] == sig {
            eocd = Some(i);
            break;
        }
        if i == low {
            break;
        }
        i -= 1;
    }
    let eocd = eocd.ok_or_else(|| Error::new("readGridNumpy: npz end of central directory not found"))?;
    let total = rd_u16(data, eocd + 10)? as usize;
    let cd_offset = rd_u32(data, eocd + 16)? as usize;
    let mut off = cd_offset;
    for _ in 0..total {
        if off + 46 > data.len() {
            return Err(Error::new("readGridNumpy: npz truncated central directory"));
        }
        if rd_u32(data, off)? != 0x0201_4b50 {
            return Err(Error::new("readGridNumpy: npz bad central directory signature"));
        }
        let method = rd_u16(data, off + 10)?;
        let comp = rd_u32(data, off + 20)? as usize;
        let name_len = rd_u16(data, off + 28)? as usize;
        let extra_len = rd_u16(data, off + 30)? as usize;
        let comment_len = rd_u16(data, off + 32)? as usize;
        let local_off = rd_u32(data, off + 42)? as usize;
        let ns = off + 46;
        if ns + name_len > data.len() {
            return Err(Error::new("readGridNumpy: npz truncated entry name"));
        }
        let name = String::from_utf8_lossy(&data[ns..ns + name_len]).to_string();
        if name == wanted {
            if local_off + 30 > data.len() || rd_u32(data, local_off)? != 0x0403_4b50 {
                return Err(Error::new("readGridNumpy: npz bad local header"));
            }
            let lname = rd_u16(data, local_off + 26)? as usize;
            let lextra = rd_u16(data, local_off + 28)? as usize;
            let ds = local_off + 30 + lname + lextra;
            if ds + comp > data.len() {
                return Err(Error::new("readGridNumpy: npz truncated entry data"));
            }
            if method == 0 {
                return Ok(data[ds..ds + comp].to_vec());
            } else if method == 8 {
                let mut dec = flate2::read::DeflateDecoder::new(&data[ds..ds + comp]);
                let mut out = Vec::new();
                dec.read_to_end(&mut out)
                    .map_err(|e| Error::new(format!("readGridNumpy: npz inflate failed: {}", e)))?;
                return Ok(out);
            } else {
                return Err(Error::new(format!("readGridNumpy: npz unsupported compression method {}", method)));
            }
        }
        off += 46 + name_len + extra_len + comment_len;
    }
    Err(Error::new(format!("readGridNumpy: npz entry '{}' not found", wanted)))
}

fn load_npy_bytes(name: &str) -> Result<Vec<u8>, Error> {
    let raw = read_file_bytes(name, "readGridNumpy")?;
    if npy_is_npz(name) {
        zip_find_entry(&raw, "arr_0.npy").or_else(|_| zip_find_entry(&raw, "arr_0"))
    } else {
        Ok(raw)
    }
}

pub fn write_grid_numpy<T: NumpyCell>(name: &str, grid: &Grid<T>) -> Result<(), Error> {
    #[cfg(feature = "double-precision")]
    {
        let _ = (name, grid);
        return Err(Error::new("writeGridNumpy: Double precision not yet supported"));
    }
    let npy = build_npy_bytes(grid);
    let bytes = if npy_is_npz(name) {
        zip_store("arr_0.npy", &npy)
    } else {
        npy
    };
    write_file_bytes(name, &bytes, "writeGridNumpy")
}

pub fn read_grid_numpy<T: NumpyCell>(name: &str, grid: &mut Grid<T>) -> Result<(), Error> {
    let bytes = load_npy_bytes(name)?;
    let info = parse_npy(&bytes)?;
    let sx = grid.get_size_x();
    let sy = grid.get_size_y();
    let sz = grid.get_size_z();
    if info.shape.len() != 4
        || info.shape[0] != sz as usize
        || info.shape[1] != sy as usize
        || info.shape[2] != sx as usize
        || info.shape[3] != T::U_DIM
    {
        return Err(Error::new(format!("readGridNumpy: grid dim doesn't match: {:?} vs {}x{}x{}x{}", info.shape, sz, sy, sx, T::U_DIM)));
    }
    let body: &str = match info.descr.chars().next() {
        Some('>') => return Err(Error::new("readGridNumpy: big-endian dtype not supported")),
        Some('<') | Some('|') | Some('=') => &info.descr[1..],
        _ => &info.descr[..],
    };
    if body != &T::DESCR[1..] {
        return Err(Error::new(format!("readGridNumpy: dtype doesn't match: {} vs {}", info.descr, T::DESCR)));
    }
    let payload = &bytes[info.data_offset..];
    let num = grid.data().len();
    let expected = num * T::cell_size();
    if payload.len() < expected {
        return Err(Error::new(format!("readGridNumpy: file too short: {} bytes, expected {}", payload.len(), expected)));
    }
    let cells = T::read_cells(&payload[..expected], num);
    *grid.data_mut() = cells;
    Ok(())
}

pub fn get_npz_file_size(_name: &str, x: &mut i32, y: &mut i32, z: &mut i32, _t: &mut Option<i32>, _info: &mut Option<String>) {
    *x = 0;
    *y = 0;
    *z = 0;
}



pub fn write_grids_raw(_name: &str) -> Result<(), Error> {
    Err(Error::new("writeGridsRaw: writing multiple grids to one .raw file not supported yet"))
}

pub fn read_grids_raw(_name: &str) -> Result<(), Error> {
    Err(Error::new("readGridsRaw: reading multiple grids from one .raw file not supported yet"))
}

pub fn write_grids_uni(_name: &str) -> Result<(), Error> {
    Err(Error::new("writeGridsUni: writing multiple grids to one .uni file not supported yet"))
}

pub fn read_grids_uni(_name: &str) -> Result<(), Error> {
    Err(Error::new("readGridsUni: reading multiple grids from one .uni file not supported yet"))
}

pub fn write_grids_vol(_name: &str) -> Result<(), Error> {
    Err(Error::new("writeGridsVol: writing multiple grids to one .vol file not supported yet"))
}

pub fn read_grids_vol(_name: &str) -> Result<(), Error> {
    Err(Error::new("readGridsVol: reading multiple grids from one .vol file not supported yet"))
}

pub fn write_grids_numpy(_name: &str) -> Result<(), Error> {
    Err(Error::new("writeGridsNumpy: writing multiple grids to one .npz file not supported yet"))
}

pub fn read_grids_numpy(_name: &str) -> Result<(), Error> {
    Err(Error::new("readGridsNumpy: reading multiple grids from one .npz file not supported yet"))
}

pub fn read_grids_txt(_name: &str) -> Result<(), Error> {
    Err(Error::new("readGridsTxt: writing multiple grids from one .txt file not supported yet"))
}


pub fn print_uni_file_info_string(name: &str) -> String {
    let mut x = -1;
    let mut y = -1;
    let mut z = -1;
    let mut t: Option<i32> = Some(-1);
    let mut info: Option<String> = Some("<file not found>".to_string());
    let _ = get_uni_file_size(name, &mut x, &mut y, &mut z, &mut t, &mut info);
    info.unwrap_or_default()
}

pub fn quantize_real(v: &mut Real, step: Real) {
    let q = (*v / step + step * 0.5) as i32;
    *v = (q as f64 * step as f64) as Real;
}

pub fn quantize_grid(grid: &mut Grid<Real>, step: Real) {
    for c in grid.data_mut().iter_mut() {
        quantize_real(c, step);
    }
}

pub fn quantize_grid_vec3(grid: &mut Grid<Vec3>, step: Real) {
    for c in grid.data_mut().iter_mut() {
        quantize_real(&mut c.x, step);
        quantize_real(&mut c.y, step);
        quantize_real(&mut c.z, step);
    }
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
        crate::fileio::get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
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
        let mut slice = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        read_grid4d_uni_slice(&path, 2, &mut slice).unwrap();
        assert_eq!(slice.data(), &[8.0, 9.0, 10.0, 11.0]);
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
        data.extend_from_slice(&3i32.to_ne_bytes());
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

    #[cfg(not(feature = "double-precision"))]
    #[test]
    fn numpy_real_roundtrip_npy_and_size() {
        let size = Vec3i::new(4, 3, 2);
        let mut src = Grid::<Real>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as Real * 0.5 - 3.0;
        }
        let path = temp_path("mantarust_grid_real.npy");
        write_grid_numpy(&path, &src).unwrap();
        let mut dst = Grid::<Real>::new(size, true);
        read_grid_numpy(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = Some(7);
        let mut info_opt: Option<String> = None;
        get_npz_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt);
        assert_eq!((x, y, z), (0, 0, 0));
        assert_eq!(t_opt, Some(7));
        assert_eq!(info_opt, None);
    }

    #[cfg(not(feature = "double-precision"))]
    #[test]
    fn numpy_int_roundtrip_npy() {
        let size = Vec3i::new(2, 3, 4);
        let mut src = Grid::<i32>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as i32 * 3 - 7;
        }
        let path = temp_path("mantarust_grid_int.npy");
        write_grid_numpy(&path, &src).unwrap();
        let mut dst = Grid::<i32>::new(size, true);
        read_grid_numpy(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[cfg(not(feature = "double-precision"))]
    #[test]
    fn numpy_vec3_roundtrip_npy() {
        let size = Vec3i::new(2, 2, 1);
        let mut src = Grid::<Vec3>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = Vec3::new(idx as Real * 0.5, idx as Real * -1.5, idx as Real);
        }
        let path = temp_path("mantarust_grid_vec3.npy");
        write_grid_numpy(&path, &src).unwrap();
        let mut dst = Grid::<Vec3>::new(size, true);
        read_grid_numpy(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[cfg(not(feature = "double-precision"))]
    #[test]
    fn numpy_real_roundtrip_npz() {
        let size = Vec3i::new(3, 2, 2);
        let mut src = Grid::<Real>::new(size, true);
        for (idx, v) in src.data_mut().iter_mut().enumerate() {
            *v = idx as Real * 1.25 - 2.0;
        }
        let path = temp_path("mantarust_grid_real.npz");
        write_grid_numpy(&path, &src).unwrap();
        let mut dst = Grid::<Real>::new(size, true);
        read_grid_numpy(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), src.data());
    }

    #[cfg(not(feature = "double-precision"))]
    #[test]
    fn numpy_wrong_dims_err() {
        let src = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        let path = temp_path("mantarust_grid_wrongdims.npy");
        write_grid_numpy(&path, &src).unwrap();
        let mut dst = Grid::<Real>::new(Vec3i::new(3, 2, 1), true);
        assert!(read_grid_numpy(&path, &mut dst).is_err());
    }

    #[cfg(not(feature = "double-precision"))]
    #[test]
    fn numpy_truncated_err() {
        let src = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        let path = temp_path("mantarust_grid_trunc.npy");
        write_grid_numpy(&path, &src).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b.truncate(b.len() - 2);
        std::fs::write(&path, &b).unwrap();
        let mut dst = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        assert!(read_grid_numpy(&path, &mut dst).is_err());
    }

    #[test]
    fn uni_ddf2_fixture_int() {
        let h = UniLegacyHeader::new(2, 2, 1, 1, 1, 0, 4, 4);
        let mut data = b"DDF2".to_vec();
        data.extend_from_slice(&h.to_bytes());
        data.extend_from_slice(&[9u8, 9, 9, 9]);
        let mut payload = Vec::new();
        GridPayload::write_cells(&[10i32, 20, 30, 40], &mut payload);
        data.extend_from_slice(&payload);
        let path = temp_path("mantarust_uni_ddf2_int.gz");
        write_gz_file(&path, &data);
        let mut dst = Grid::<i32>::new(Vec3i::new(2, 2, 1), true);
        read_grid_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data(), &[10, 20, 30, 40]);
    }

    #[test]
    fn uni_ddf2_fixture_vec3() {
        let h = UniLegacyHeader::new(2, 1, 1, 1, 3, 0, 4, 4);
        let mut data = b"DDF2".to_vec();
        data.extend_from_slice(&h.to_bytes());
        data.extend_from_slice(&[7u8, 7]);
        let mut payload = Vec::new();
        GridPayload::write_cells(
            &[Vec3::new(1.0, 2.0, 3.0), Vec3::new(4.0, 5.0, 6.0)],
            &mut payload,
        );
        data.extend_from_slice(&payload);
        let path = temp_path("mantarust_uni_ddf2_vec3.gz");
        write_gz_file(&path, &data);
        let mut dst = Grid::<Vec3>::new(Vec3i::new(2, 1, 1), true);
        read_grid_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data()[0], Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(dst.data()[1], Vec3::new(4.0, 5.0, 6.0));
    }

    #[cfg(feature = "double-precision")]
    #[test]
    fn numpy_write_double_unsupported() {
        let src = Grid::<Real>::new(Vec3i::new(2, 2, 2), true);
        let path = temp_path("mantarust_double_numpy.npy");
        let err = write_grid_numpy(&path, &src).unwrap_err();
        assert!(err.to_string().contains("Double precision not yet supported"));
    }

    #[test]
    fn quantize_exact_values() {
        let mut v = 1.3;
        quantize_real(&mut v, 0.5);
        assert_eq!(v, 1.0);
        let mut v = 1.8;
        quantize_real(&mut v, 0.5);
        assert_eq!(v, 1.5);
        let mut v = -1.3;
        quantize_real(&mut v, 0.5);
        assert_eq!(v, -1.0);
        let mut g = Grid::<Real>::new(Vec3i::new(2, 1, 1), true);
        g.data_mut()[0] = 1.3;
        g.data_mut()[1] = 1.8;
        quantize_grid(&mut g, 0.5);
        assert_eq!(g.data(), &[1.0, 1.5]);
        let mut vg = Grid::<Vec3>::new(Vec3i::new(1, 1, 1), true);
        vg.data_mut()[0] = Vec3::new(1.3, 1.8, -1.3);
        quantize_grid_vec3(&mut vg, 0.5);
        assert_eq!(vg.data()[0], Vec3::new(1.0, 1.5, -1.0));
    }

    #[test]
    fn multi_grid_stubs_err() {
        assert!(write_grids_raw("x.raw").unwrap_err().to_string().contains("not supported yet"));
        assert!(read_grids_raw("x.raw").unwrap_err().to_string().contains("not supported yet"));
        assert!(write_grids_uni("x.uni").unwrap_err().to_string().contains("not supported yet"));
        assert!(read_grids_uni("x.uni").unwrap_err().to_string().contains("not supported yet"));
        assert!(write_grids_vol("x.vol").unwrap_err().to_string().contains("not supported yet"));
        assert!(read_grids_vol("x.vol").unwrap_err().to_string().contains("not supported yet"));
        assert!(write_grids_numpy("x.npz").unwrap_err().to_string().contains("not supported yet"));
        assert!(read_grids_numpy("x.npz").unwrap_err().to_string().contains("not supported yet"));
        assert!(write_grids_txt("x.txt").unwrap_err().to_string().contains("not supported yet"));
        assert!(read_grids_txt("x.txt").unwrap_err().to_string().contains("not supported yet"));
    }

    #[test]
    fn print_uni_info_missing_is_zeros() {
        assert_eq!(print_uni_file_info_string("definitely_missing_12345.uni"), "0,0,0");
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
    fn write_grid_txt_upstream_bug() {
        let src = Grid::<i32>::new(Vec3i::new(2, 2, 1), true);
        let path = temp_path("mantarust_grid_txt_bug.txt");
        assert!(write_grid_txt(&path, &src).is_err());
        assert_eq!(std::fs::read(&path).unwrap().len(), 0);
        let rsrc = Grid::<Real>::new(Vec3i::new(2, 2, 1), true);
        assert!(write_grid_txt(&path, &rsrc).is_err());
        assert_eq!(std::fs::read(&path).unwrap().len(), 0);
        let vsrc = Grid::<Vec3>::new(Vec3i::new(2, 2, 1), true);
        assert!(write_grid_txt(&path, &vsrc).is_err());
        assert_eq!(std::fs::read(&path).unwrap().len(), 0);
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
        let partial = &payload[..payload.len() / 2];
        let path = temp_path("mantarust_raw_trunc.gz");
        let file = std::fs::File::create(&path).unwrap();
        let mut enc = crate::fileio::gz_encoder(file, Compression::fast());
        enc.write_all(partial).unwrap();
        enc.finish().unwrap();
        let mut dst = Grid::<i32>::new(size, true);
        assert!(read_grid_raw(&path, &mut dst).is_err());
    }
}
