//! Port of upstream source/fileio/iogrids.cpp (step 19B, part 1: raw grid I/O).
//!
//! This first part implements the raw formats: writeGridRaw/readGridRaw
//! for Grid<int>, Grid<Real> and Grid<Vec3>. The files are gzip
//! compressed (upstream uses gzFile via safeGzopen; the Rust port uses
//! flate2 directly so the gzip stream can be finalized).

use crate::general::Error;
use crate::grid::Grid;
use crate::vectorbase::{Real, Vec3};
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
