//! Port of upstream source/fileio/mantaio.h + ioutil.cpp (step 19A).
//!
//! Contains the Uni header structs (grid / mesh / particle), the legacy
//! Uni header structs used by getUniFileSize, and the safeGzopen helper
//! (upstream uses zlib gzFile; .uni files are gzip compressed).

use crate::general::Error;
use crate::vectorbase::Real;
use std::io::{Read as _, Write as _};
use std::mem::size_of;

/// STR_LEN_GRID (upstream iogrids.cpp).
const STR_LEN_GRID: usize = 252;
/// STR_LEN_PDATA (upstream iomeshes.cpp / ioparticles.cpp).
const STR_LEN_PDATA: usize = 256;

fn le_i32(b: &[u8], off: usize) -> i32 {
    i32::from_ne_bytes(b[off..off + 4].try_into().unwrap())
}

fn le_u64(b: &[u8], off: usize) -> u64 {
    u64::from_ne_bytes(b[off..off + 8].try_into().unwrap())
}

fn le_array<const N: usize>(b: &[u8], off: usize) -> [u8; N] {
    b[off..off + N].try_into().unwrap()
}

/// Format an f32 like C++ default ostream formatting (std::defaultfloat,
/// precision 6 — equivalent to printf "%g" on the promoted double).
/// Used by the text writers (grid Txt, mesh Obj) to match upstream bytes.
pub fn format_f32_g(v: Real) -> String {
    if v.is_nan() {
        return if v.is_sign_negative() { "-nan".to_string() } else { "nan".to_string() };
    }
    if v.is_infinite() {
        return if v < 0.0 { "-inf".to_string() } else { "inf".to_string() };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0".to_string() } else { "0".to_string() };
    }
    let d = v as f64;
    // %.5e yields the exponent of the rounded (6 significant digit) value,
    // which is what %g uses for its fixed/scientific decision.
    let sci = format!("{:.5e}", d);
    let (mant_s, exp_s) = sci.split_once('e').unwrap();
    let exp: i32 = exp_s.parse().unwrap();
    if exp < -4 || exp >= 6 {
        let mant = mant_s.trim_end_matches('0').trim_end_matches('.');
        format!("{}e{:+03}", mant, exp)
    } else {
        let decimals = (5 - exp) as usize;
        let fixed = format!("{:.*}", decimals, d);
        if fixed.contains('.') {
            fixed.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            fixed
        }
    }
}

// ---------------------------------------------------------------------------
// UniHeader (v4, grid)
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniHeader {
    pub dim_x: i32,
    pub dim_y: i32,
    pub dim_z: i32,
    pub grid_type: i32,
    pub element_type: i32,
    pub bytes_per_element: i32,
    pub info: [u8; STR_LEN_GRID],
    pub dim_t: i32,
    pub timestamp: u64,
}

impl UniHeader {
    pub fn new(dim_x: i32, dim_y: i32, dim_z: i32, grid_type: i32, element_type: i32, bytes_per_element: i32, dim_t: i32, timestamp: u64) -> Self {
        UniHeader {
            dim_x,
            dim_y,
            dim_z,
            grid_type,
            element_type,
            bytes_per_element,
            info: [0; STR_LEN_GRID],
            dim_t,
            timestamp,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(size_of::<UniHeader>());
        v.extend_from_slice(&self.dim_x.to_ne_bytes());
        v.extend_from_slice(&self.dim_y.to_ne_bytes());
        v.extend_from_slice(&self.dim_z.to_ne_bytes());
        v.extend_from_slice(&self.grid_type.to_ne_bytes());
        v.extend_from_slice(&self.element_type.to_ne_bytes());
        v.extend_from_slice(&self.bytes_per_element.to_ne_bytes());
        v.extend_from_slice(&self.info);
        v.extend_from_slice(&self.dim_t.to_ne_bytes());
        v.extend_from_slice(&self.timestamp.to_ne_bytes());
        v
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < size_of::<UniHeader>() {
            return Err(Error::new("UniHeader: not enough bytes"));
        }
        let b = &bytes[..size_of::<UniHeader>()];
        Ok(UniHeader {
            dim_x: le_i32(b, 0),
            dim_y: le_i32(b, 4),
            dim_z: le_i32(b, 8),
            grid_type: le_i32(b, 12),
            element_type: le_i32(b, 16),
            bytes_per_element: le_i32(b, 20),
            info: le_array(b, 24),
            dim_t: le_i32(b, 276),
            timestamp: le_u64(b, 280),
        })
    }
}

// ---------------------------------------------------------------------------
// UniLegacyHeader3 (legacy v3, used by ID MNT2 / M4T2)
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniLegacyHeader3 {
    pub dim_x: i32,
    pub dim_y: i32,
    pub dim_z: i32,
    pub grid_type: i32,
    pub element_type: i32,
    pub bytes_per_element: i32,
    pub info: [u8; STR_LEN_PDATA],
    pub timestamp: u64,
}

impl UniLegacyHeader3 {
    pub fn new(dim_x: i32, dim_y: i32, dim_z: i32, grid_type: i32, element_type: i32, bytes_per_element: i32, info: [u8; STR_LEN_PDATA], timestamp: u64) -> Self {
        UniLegacyHeader3 {
            dim_x,
            dim_y,
            dim_z,
            grid_type,
            element_type,
            bytes_per_element,
            info,
            timestamp,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(size_of::<UniLegacyHeader3>());
        v.extend_from_slice(&self.dim_x.to_ne_bytes());
        v.extend_from_slice(&self.dim_y.to_ne_bytes());
        v.extend_from_slice(&self.dim_z.to_ne_bytes());
        v.extend_from_slice(&self.grid_type.to_ne_bytes());
        v.extend_from_slice(&self.element_type.to_ne_bytes());
        v.extend_from_slice(&self.bytes_per_element.to_ne_bytes());
        v.extend_from_slice(&self.info);
        v.extend_from_slice(&self.timestamp.to_ne_bytes());
        v
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < size_of::<UniLegacyHeader3>() {
            return Err(Error::new("UniLegacyHeader3: not enough bytes"));
        }
        let b = &bytes[..size_of::<UniLegacyHeader3>()];
        Ok(UniLegacyHeader3 {
            dim_x: le_i32(b, 0),
            dim_y: le_i32(b, 4),
            dim_z: le_i32(b, 8),
            grid_type: le_i32(b, 12),
            element_type: le_i32(b, 16),
            bytes_per_element: le_i32(b, 20),
            info: le_array(b, 24),
            timestamp: le_u64(b, 280),
        })
    }
}

// ---------------------------------------------------------------------------
// UniLegacyHeader (legacy DDF2)
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniLegacyHeader {
    pub dim_x: i32,
    pub dim_y: i32,
    pub dim_z: i32,
    pub frames: i32,
    pub elements: i32,
    pub element_type: i32,
    pub bytes_per_element: i32,
    pub bytes_per_frame: i32,
}

impl UniLegacyHeader {
    pub fn new(dim_x: i32, dim_y: i32, dim_z: i32, frames: i32, elements: i32, element_type: i32, bytes_per_element: i32, bytes_per_frame: i32) -> Self {
        UniLegacyHeader {
            dim_x,
            dim_y,
            dim_z,
            frames,
            elements,
            element_type,
            bytes_per_element,
            bytes_per_frame,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(size_of::<UniLegacyHeader>());
        v.extend_from_slice(&self.dim_x.to_ne_bytes());
        v.extend_from_slice(&self.dim_y.to_ne_bytes());
        v.extend_from_slice(&self.dim_z.to_ne_bytes());
        v.extend_from_slice(&self.frames.to_ne_bytes());
        v.extend_from_slice(&self.elements.to_ne_bytes());
        v.extend_from_slice(&self.element_type.to_ne_bytes());
        v.extend_from_slice(&self.bytes_per_element.to_ne_bytes());
        v.extend_from_slice(&self.bytes_per_frame.to_ne_bytes());
        v
    }
}

impl UniLegacyHeader {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < size_of::<UniLegacyHeader>() {
            return Err(Error::new("UniLegacyHeader: not enough bytes"));
        }
        let b = &bytes[..size_of::<UniLegacyHeader>()];
        Ok(UniLegacyHeader {
            dim_x: le_i32(b, 0),
            dim_y: le_i32(b, 4),
            dim_z: le_i32(b, 8),
            frames: le_i32(b, 12),
            elements: le_i32(b, 16),
            element_type: le_i32(b, 20),
            bytes_per_element: le_i32(b, 24),
            bytes_per_frame: le_i32(b, 28),
        })
    }
}

// ---------------------------------------------------------------------------
// UniLegacyHeader2 (legacy MNT1)
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniLegacyHeader2 {
    pub dim_x: i32,
    pub dim_y: i32,
    pub dim_z: i32,
    pub grid_type: i32,
    pub element_type: i32,
    pub bytes_per_element: i32,
}

impl UniLegacyHeader2 {
    pub fn new(dim_x: i32, dim_y: i32, dim_z: i32, grid_type: i32, element_type: i32, bytes_per_element: i32) -> Self {
        UniLegacyHeader2 {
            dim_x,
            dim_y,
            dim_z,
            grid_type,
            element_type,
            bytes_per_element,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(size_of::<UniLegacyHeader2>());
        v.extend_from_slice(&self.dim_x.to_ne_bytes());
        v.extend_from_slice(&self.dim_y.to_ne_bytes());
        v.extend_from_slice(&self.dim_z.to_ne_bytes());
        v.extend_from_slice(&self.grid_type.to_ne_bytes());
        v.extend_from_slice(&self.element_type.to_ne_bytes());
        v.extend_from_slice(&self.bytes_per_element.to_ne_bytes());
        v
    }
}

impl UniLegacyHeader2 {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < size_of::<UniLegacyHeader2>() {
            return Err(Error::new("UniLegacyHeader2: not enough bytes"));
        }
        let b = &bytes[..size_of::<UniLegacyHeader2>()];
        Ok(UniLegacyHeader2 {
            dim_x: le_i32(b, 0),
            dim_y: le_i32(b, 4),
            dim_z: le_i32(b, 8),
            grid_type: le_i32(b, 12),
            element_type: le_i32(b, 16),
            bytes_per_element: le_i32(b, 20),
        })
    }
}

// ---------------------------------------------------------------------------
// UniMeshHeader (mesh / particle Uni header; UniPartHeader is the same layout)
// ---------------------------------------------------------------------------
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniMeshHeader {
    pub dim: i32,
    pub dim_x: i32,
    pub dim_y: i32,
    pub dim_z: i32,
    pub element_type: i32,
    pub bytes_per_element: i32,
    pub info: [u8; STR_LEN_PDATA],
    pub timestamp: u64,
}

/// Alias: upstream defines the same struct for particles (UniPartHeader).
pub type UniPartHeader = UniMeshHeader;

impl UniMeshHeader {
    pub fn new(dim: i32, dim_x: i32, dim_y: i32, dim_z: i32, element_type: i32, bytes_per_element: i32, info: [u8; STR_LEN_PDATA], timestamp: u64) -> Self {
        UniMeshHeader {
            dim,
            dim_x,
            dim_y,
            dim_z,
            element_type,
            bytes_per_element,
            info,
            timestamp,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(size_of::<UniMeshHeader>());
        v.extend_from_slice(&self.dim.to_ne_bytes());
        v.extend_from_slice(&self.dim_x.to_ne_bytes());
        v.extend_from_slice(&self.dim_y.to_ne_bytes());
        v.extend_from_slice(&self.dim_z.to_ne_bytes());
        v.extend_from_slice(&self.element_type.to_ne_bytes());
        v.extend_from_slice(&self.bytes_per_element.to_ne_bytes());
        v.extend_from_slice(&self.info);
        v.extend_from_slice(&self.timestamp.to_ne_bytes());
        v
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < size_of::<UniMeshHeader>() {
            return Err(Error::new("UniMeshHeader: not enough bytes"));
        }
        let b = &bytes[..size_of::<UniMeshHeader>()];
        Ok(UniMeshHeader {
            dim: le_i32(b, 0),
            dim_x: le_i32(b, 4),
            dim_y: le_i32(b, 8),
            dim_z: le_i32(b, 12),
            element_type: le_i32(b, 16),
            bytes_per_element: le_i32(b, 20),
            info: le_array(b, 24),
            timestamp: le_u64(b, 280),
        })
    }
}

// ---------------------------------------------------------------------------
// getUniFileSize + safeGzopen
// ---------------------------------------------------------------------------

/// Upstream: void getUniFileSize(const std::string& name, int& x, int& y, int& z, int* t = NULL, std::string* info = NULL);
/// Mirrors upstream (iogrids.cpp) exactly: a missing file (safeGzopen
/// returns null) or an unknown ID leaves (0,0,0) and info "0,0,0" (plus
/// ",t" when a preset t is > 0); a valid ID with a truncated header hits
/// upstream's assertMsg, which maps to Err here.
pub fn get_uni_file_size(name: &str, x: &mut i32, y: &mut i32, z: &mut i32, t: &mut Option<i32>, info: &mut Option<String>) -> Result<(), Error> {
    *x = 0;
    *y = 0;
    *z = 0;
    if let Ok(file) = std::fs::File::open(name) {
        let mut gz = flate2::read::GzDecoder::new(file);
        let mut id = [0u8; 4];
        // upstream gzread(gzf, ID, 4) is unchecked: short reads zero-pad
        let mut got = 0usize;
        while got < 4 {
            match gz.read(&mut id[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(_) => break,
            }
        }
        if id == *b"MNT2" || id == *b"M4T2" {
            // legacy v3
            let mut buf = [0u8; size_of::<UniLegacyHeader3>()];
            gz.read_exact(&mut buf)
                .map_err(|_| Error::new("getUniFileSize: can't read file, no header present"))?;
            let h = UniLegacyHeader3::from_bytes(&buf)?;
            *x = h.dim_x;
            *y = h.dim_y;
            *z = h.dim_z;
            if id == *b"M4T2" && t.is_some() {
                // upstream: optionally read fourth dim (unchecked read
                // into a zero-initialized int, so short reads give 0)
                let mut tb = [0u8; 4];
                let mut got = 0usize;
                while got < 4 {
                    match gz.read(&mut tb[got..]) {
                        Ok(0) => break,
                        Ok(n) => got += n,
                        Err(_) => break,
                    }
                }
                if let Some(tv) = t.as_mut() {
                    *tv = i32::from_ne_bytes(tb);
                }
            }
        } else if id == *b"MNT3" || id == *b"M4T3" {
            // v4
            let mut buf = [0u8; size_of::<UniHeader>()];
            gz.read_exact(&mut buf)
                .map_err(|_| Error::new("getUniFileSize: can't read file, no header present"))?;
            let h = UniHeader::from_bytes(&buf)?;
            *x = h.dim_x;
            *y = h.dim_y;
            *z = h.dim_z;
            if let Some(tv) = t.as_mut() {
                *tv = h.dim_t;
            }
        }
        // unknown ID: fall through with zeros (upstream)
    }
    let mut s = format!("{},{},{}", x, y, z);
    if let Some(tv) = t.as_ref() {
        if *tv > 0 {
            s.push(',');
            s.push_str(&tv.to_string());
        }
    }
    *info = Some(s);
    Ok(())
}

// ---------------------------------------------------------------------------
// safeGzopen
// ---------------------------------------------------------------------------

/// Upstream: void *safeGzopen(const char *filename, const char *mode);
/// We return a handle that can be read (mode "rb") or written (mode "wb").
pub enum GzFile {
    Read(flate2::read::GzDecoder<std::fs::File>),
    Write(flate2::write::GzEncoder<std::fs::File>),
}

impl GzFile {
    pub fn is_read(&self) -> bool {
        matches!(self, GzFile::Read(_))
    }
    pub fn read_exact(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        match self {
            GzFile::Read(d) => d.read_exact(buf),
            _ => Err(std::io::Error::new(std::io::ErrorKind::Other, "GzFile is write mode")),
        }
    }
    pub fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        match self {
            GzFile::Write(e) => e.write_all(buf),
            _ => Err(std::io::Error::new(std::io::ErrorKind::Other, "GzFile is read mode")),
        }
    }
}

/// Upstream: void *safeGzopen(const char *filename, const char *mode);
pub fn safe_gzopen(filename: &str, mode: &str) -> Option<GzFile> {
    if mode.starts_with('r') {
        let file = std::fs::File::open(filename).ok()?;
        Some(GzFile::Read(flate2::read::GzDecoder::new(file)))
    } else {
        let file = std::fs::File::create(filename).ok()?;
        // upstream gzopen parses a trailing level digit ("wb1" -> level 1)
        let level = mode.chars().last().and_then(|c| c.to_digit(10)).map(flate2::Compression::new).unwrap_or_default();
        Some(GzFile::Write(flate2::write::GzEncoder::new(file, level)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::mem::size_of;

    fn temp_path(name: &str) -> String {
        std::env::temp_dir().join(name).to_str().unwrap().to_string()
    }

    fn write_gz_file(path: &str, data: &[u8]) {
        let file = std::fs::File::create(path).unwrap();
        let mut enc = GzEncoder::new(file, Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap();
    }

    #[test]
    fn uni_header_layout_and_roundtrip() {
        let h = UniHeader::new(2, 3, 4, 5, 1, 4, 0, 1234567890123456789u64);
        let bytes = h.to_bytes();
        assert_eq!(bytes.len(), size_of::<UniHeader>());
        assert_eq!(size_of::<UniHeader>(), 288);
        let h2 = UniHeader::from_bytes(&bytes).unwrap();
        assert_eq!(h, h2);
        // manual byte layout check
        assert_eq!(bytes[0..4].to_vec(), 2i32.to_ne_bytes().to_vec());
        assert_eq!(bytes[4..8].to_vec(), 3i32.to_ne_bytes().to_vec());
        assert_eq!(bytes[8..12].to_vec(), 4i32.to_ne_bytes().to_vec());
        assert_eq!(bytes[12..16].to_vec(), 5i32.to_ne_bytes().to_vec());
        assert_eq!(bytes[16..20].to_vec(), 1i32.to_ne_bytes().to_vec());
        assert_eq!(bytes[20..24].to_vec(), 4i32.to_ne_bytes().to_vec());
        assert_eq!(bytes[276..280].to_vec(), 0i32.to_ne_bytes().to_vec());
        assert_eq!(bytes[280..288].to_vec(), 1234567890123456789u64.to_ne_bytes().to_vec());
    }

    #[test]
    fn uni_mesh_header_and_part_header_layout() {
        let info = [0u8; STR_LEN_PDATA];
        let h = UniMeshHeader::new(7, 1, 2, 3, 1, 4, info, 99u64);
        let bytes = h.to_bytes();
        assert_eq!(bytes.len(), size_of::<UniMeshHeader>());
        assert_eq!(size_of::<UniMeshHeader>(), 288);
        let h2 = UniMeshHeader::from_bytes(&bytes).unwrap();
        assert_eq!(h, h2);
        // UniPartHeader is a type alias with the same layout
        let p = UniPartHeader::new(7, 1, 2, 3, 1, 4, info, 99u64);
        assert_eq!(p.to_bytes(), bytes);
    }

    #[test]
    fn uni_legacy_headers_layout() {
        assert_eq!(size_of::<UniLegacyHeader3>(), 288);
        assert_eq!(size_of::<UniLegacyHeader>(), 32);
        assert_eq!(size_of::<UniLegacyHeader2>(), 24);
        let info = [0u8; STR_LEN_PDATA];
        let h = UniLegacyHeader3::new(5, 6, 7, 8, 9, 10, info, 77u64);
        let bytes = h.to_bytes();
        assert_eq!(bytes.len(), size_of::<UniLegacyHeader3>());
        let h2 = UniLegacyHeader3::from_bytes(&bytes).unwrap();
        assert_eq!(h, h2);
        let l = UniLegacyHeader::new(1, 2, 3, 4, 5, 6, 7, 8);
        assert_eq!(l.to_bytes().len(), 32);
        let l2 = UniLegacyHeader2::new(1, 2, 3, 4, 5, 6);
        assert_eq!(l2.to_bytes().len(), 24);
    }

    #[test]
    fn get_uni_file_size_v4() {
        // build a gzipped .uni file: ID MNT3 + UniHeader(2,3,4) + payload
        let h = UniHeader::new(2, 3, 4, 5, 1, 4, 0, 0);
        let mut data = b"MNT3".to_vec();
        data.extend_from_slice(&h.to_bytes());
        data.extend_from_slice(&[0u8; 16]);
        let path = temp_path("mantarust_test_uni_v4.uni");
        write_gz_file(&path, &data);
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = None;
        let mut info_opt: Option<String> = None;
        get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
        assert_eq!((x, y, z), (2, 3, 4));
        assert_eq!(info_opt, Some("2,3,4".to_string()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn get_uni_file_size_legacy_v3() {
        // ID MNT2 + UniLegacyHeader3(5,6,7)
        let h = UniLegacyHeader3::new(5, 6, 7, 8, 9, 10, [0u8; STR_LEN_PDATA], 0);
        let mut data = b"MNT2".to_vec();
        data.extend_from_slice(&h.to_bytes());
        let path = temp_path("mantarust_test_uni_v3.uni");
        write_gz_file(&path, &data);
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = None;
        let mut info_opt: Option<String> = None;
        get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
        assert_eq!((x, y, z), (5, 6, 7));
        assert_eq!(info_opt, Some("5,6,7".to_string()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn get_uni_file_size_m4t2_reads_dim_t() {
        let h = UniLegacyHeader3::new(1, 2, 3, 4, 5, 6, [0u8; STR_LEN_PDATA], 0);
        let mut data = b"M4T2".to_vec();
        data.extend_from_slice(&h.to_bytes());
        data.extend_from_slice(&9i32.to_ne_bytes()); // dimT
        let path = temp_path("mantarust_test_uni_m4t2.uni");
        write_gz_file(&path, &data);
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = Some(0);
        let mut info_opt: Option<String> = None;
        get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
        assert_eq!((x, y, z), (1, 2, 3));
        assert_eq!(t_opt, Some(9));
        assert_eq!(info_opt, Some("1,2,3,9".to_string()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn get_uni_file_size_missing_file() {
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = None;
        let mut info_opt: Option<String> = None;
        get_uni_file_size("definitely_missing_file_12345.uni", &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
        assert_eq!((x, y, z), (0, 0, 0));
        assert_eq!(info_opt, Some("0,0,0".to_string()));
    }

    #[test]
    fn get_uni_file_size_unknown_id_zeros() {
        let path = temp_path("mantarust_test_uni_unknown.uni");
        write_gz_file(&path, b"XXXX12345678");
        let mut x = 9;
        let mut y = 9;
        let mut z = 9;
        let mut t_opt: Option<i32> = None;
        let mut info_opt: Option<String> = None;
        get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
        assert_eq!((x, y, z), (0, 0, 0));
        assert_eq!(info_opt, Some("0,0,0".to_string()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn get_uni_file_size_short_id_zeros() {
        let path = temp_path("mantarust_test_uni_short.uni");
        write_gz_file(&path, b"MN");
        let mut x = 9;
        let mut y = 9;
        let mut z = 9;
        let mut t_opt: Option<i32> = Some(4);
        let mut info_opt: Option<String> = None;
        get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
        assert_eq!((x, y, z), (0, 0, 0));
        // upstream: preset t survives and is appended when > 0
        assert_eq!(info_opt, Some("0,0,0,4".to_string()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn get_uni_file_size_truncated_header_err() {
        let path = temp_path("mantarust_test_uni_trunchead.uni");
        let mut data = b"MNT3".to_vec();
        data.extend_from_slice(&[0u8; 10]);
        write_gz_file(&path, &data);
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = None;
        let mut info_opt: Option<String> = None;
        assert!(get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).is_err());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn get_uni_file_size_m4t2_truncated_dimt() {
        // upstream reads dimT unchecked into a zero-initialized int
        let h = UniLegacyHeader3::new(1, 2, 3, 4, 5, 6, [0u8; STR_LEN_PDATA], 0);
        let mut data = b"M4T2".to_vec();
        data.extend_from_slice(&h.to_bytes());
        let path = temp_path("mantarust_test_uni_m4t2trunc.uni");
        write_gz_file(&path, &data);
        let mut x = 0;
        let mut y = 0;
        let mut z = 0;
        let mut t_opt: Option<i32> = Some(9);
        let mut info_opt: Option<String> = None;
        get_uni_file_size(&path, &mut x, &mut y, &mut z, &mut t_opt, &mut info_opt).unwrap();
        assert_eq!((x, y, z), (1, 2, 3));
        assert_eq!(t_opt, Some(0));
        assert_eq!(info_opt, Some("1,2,3".to_string()));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn format_f32_g_values() {
        assert_eq!(format_f32_g(0.5), "0.5");
        assert_eq!(format_f32_g(1.0 / 3.0), "0.333333");
        assert_eq!(format_f32_g(123456.0), "123456");
        assert_eq!(format_f32_g(1234567.0), "1.23457e+06");
        assert_eq!(format_f32_g(0.00001234), "1.234e-05");
        assert_eq!(format_f32_g(0.0001), "0.0001");
        assert_eq!(format_f32_g(100000.0), "100000");
        assert_eq!(format_f32_g(1000000.0), "1e+06");
        assert_eq!(format_f32_g(-0.0), "-0");
        assert_eq!(format_f32_g(0.0), "0");
        assert_eq!(format_f32_g(-1.25), "-1.25");
        assert_eq!(format_f32_g(f32::INFINITY), "inf");
        assert_eq!(format_f32_g(f32::NAN), "nan");
    }

    #[test]
    fn safe_gzopen_missing_file_read() {
        let f = safe_gzopen("definitely_missing_file_12345.uni", "rb");
        assert!(f.is_none());
    }

    #[test]
    fn safe_gzopen_write_creates_file() {
        let path = temp_path("mantarust_test_safegz.uni");
        let f = safe_gzopen(&path, "wb1");
        assert!(f.is_some());
        assert!(!f.as_ref().unwrap().is_read());
        let _ = std::fs::remove_file(&path);
    }
}
