//! Port of upstream source/fileio/ioparticles.cpp (step 19D).
//!
//! Implements writeParticlesUni/readParticlesUni (PB02, UniPartHeader)
//! and writePdataUni/readPdataUni (PD01) for ParticleDataImpl<T>.
//! The Rust ParticleSystem has no solver parent, so the grid size stored
//! in the header (and used to rescale positions on read, mirroring
//! upstream transformPositions) is an explicit parameter.
//!
//! PB01 files produce the upstream error message. As in the mdata code,
//! f64 cells are stored as single-precision floats on disk
//! (pdataConvertWrite<double>): the Rust as-cast rounds to nearest and
//! saturates out-of-range magnitudes to +/-inf (and tiny values to 0),
//! matching the practical result of the C++ cast; see the tests.

use crate::fileio::UniPartHeader;
use crate::general::{Error, MuTime};
use crate::particle::{BasicParticleData, ParticleDataImpl, ParticleSystem};
use crate::vectorbase::{Real, Vec3, Vec3i};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::io::{Read as _, Write as _};
use std::mem::size_of;

/// Upstream PartSysSize = sizeof(Vector3D<float>) + sizeof(int).
const PART_SYS_SIZE: usize = 16;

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

/// Overlay a possibly-short payload prefix onto current pdata bytes,
/// mirroring upstream gzread directly into the destination buffer.
fn overlay_pdata<T: PdataCell>(data: &mut Vec<T>, payload: &[u8]) {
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

/// Overlay a possibly-short particle payload prefix byte-wise onto the
/// current 16-byte records (pos xyz + flag), mirroring upstream gzread
/// straight into the resized particle array.
fn overlay_particles(parts: &mut Vec<BasicParticleData>, payload: &[u8]) {
    let total = parts.len() * PART_SYS_SIZE;
    let n = payload.len().min(total);
    if n == 0 {
        return;
    }
    let mut bytes = Vec::with_capacity(total);
    for p in parts.iter() {
        bytes.extend_from_slice(&p.pos.x.to_ne_bytes());
        bytes.extend_from_slice(&p.pos.y.to_ne_bytes());
        bytes.extend_from_slice(&p.pos.z.to_ne_bytes());
        bytes.extend_from_slice(&p.flag.to_ne_bytes());
    }
    bytes[..n].copy_from_slice(&payload[..n]);
    for (i, p) in parts.iter_mut().enumerate() {
        let o = i * PART_SYS_SIZE;
        let x = Real::from_ne_bytes(bytes[o..o + 4].try_into().unwrap());
        let y = Real::from_ne_bytes(bytes[o + 4..o + 8].try_into().unwrap());
        let z = Real::from_ne_bytes(bytes[o + 8..o + 12].try_into().unwrap());
        let flag = i32::from_ne_bytes(bytes[o + 12..o + 16].try_into().unwrap());
        p.pos = Vec3::new(x, y, z);
        p.flag = flag;
    }
}


// ---------------------------------------------------------------------------
// Particles (PB02)
// ---------------------------------------------------------------------------

/// Upstream: int writeParticlesUni(const std::string& name, const BasicParticleSystem* parts);
/// gs is stored in the header (upstream: parent solver grid size).
pub fn write_particles_uni(name: &str, parts: &ParticleSystem<BasicParticleData>, gs: Vec3i) -> Result<(), Error> {
    let head = UniPartHeader::new(parts.data.len() as i32, gs.x, gs.y, gs.z, 0, PART_SYS_SIZE as i32, [0u8; 256], MuTime::new().time);
    let mut data = b"PB02".to_vec();
    data.extend_from_slice(&head.to_bytes());
    for p in &parts.data {
        data.extend_from_slice(&p.pos.x.to_ne_bytes());
        data.extend_from_slice(&p.pos.y.to_ne_bytes());
        data.extend_from_slice(&p.pos.z.to_ne_bytes());
        data.extend_from_slice(&p.flag.to_ne_bytes());
    }
    write_gz_bytes(name, &data, "writeParticlesUni")
}

/// Upstream: int readParticlesUni(const std::string& name, BasicParticleSystem* parts);
/// Positions are rescaled from the header grid size to gs_new
/// (upstream transformPositions, only after a complete payload read).
/// PB01 yields the upstream error; any other unknown ID is a silent
/// no-op success upstream. The payload gzread is unchecked into the
/// resized array and only then asserted, so a short stream leaves the
/// resized, partially filled array behind before Err.
pub fn read_particles_uni(name: &str, parts: &mut ParticleSystem<BasicParticleData>, gs_new: Vec3i) -> Result<(), Error> {
    let (data, stream_ok) = read_gz_available(name, "readParticlesUni")?;
    if data.len() >= 4 {
        if data[0..4] == *b"PB01" {
            return Err(Error::new("readParticlesUni: particle uni file format v01 not supported anymore"));
        }
        if data[0..4] == *b"PB02" {
            let n = size_of::<UniPartHeader>();
            if data.len() < 4 + n {
                return Err(Error::new("readParticlesUni: file too short for UniPartHeader"));
            }
            let h = UniPartHeader::from_bytes(&data[4..4 + n])?;
            if h.bytes_per_element as usize != PART_SYS_SIZE || h.element_type != 0 {
                return Err(Error::new(format!("readParticlesUni: particle type doesn't match: {} bytes, elementType {}", h.bytes_per_element, h.element_type)));
            }
            if h.dim < 0 {
                return Err(Error::new("readParticlesUni: negative particle count"));
            }
            parts.resize_all(h.dim as i64);
            let pos = 4 + n;
            let avail: &[u8] = if pos <= data.len() { &data[pos..] } else { &[] };
            overlay_particles(&mut parts.data, avail);
            let expected = h.dim as usize * PART_SYS_SIZE;
            if avail.len() < expected {
                return Err(Error::new(format!("readParticlesUni: stream length does not match, {} vs {}", expected, avail.len())));
            }
            parts.transform_positions(Vec3i::new(h.dim_x, h.dim_y, h.dim_z), gs_new);
        }
        // unknown ID: fall through to success (upstream)
    }
    if !stream_ok {
        return Err(Error::new("readParticlesUni: stream length does not match (gzclose failed)"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Pdata Uni (PD01)
// ---------------------------------------------------------------------------

/// Disk serialization contract for particle data (mirrors the mdata trait;
/// f64 cells are stored as f32, cf. mdataConvertWrite<double> upstream).
pub trait PdataCell: Sized + Clone + Default {
    const DISK_BYTES_PER_ELEMENT: usize;
    fn write_cells(cells: &[Self], out: &mut Vec<u8>);
    fn read_cells(buf: &[u8], n: usize) -> Vec<Self>;
}

impl PdataCell for i32 {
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

impl PdataCell for Real {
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

impl PdataCell for f64 {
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

impl PdataCell for Vec3 {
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

/// Upstream: template <class T> int writePdataUni(const std::string& name, ParticleDataImpl<T>* pdata);
/// elementType is always 1 (upstream); gs is stored in the header.
pub fn write_pdata_uni<T: PdataCell>(name: &str, pdata: &ParticleDataImpl<T>, gs: Vec3i) -> Result<(), Error> {
    let head = UniPartHeader::new(pdata.data.len() as i32, gs.x, gs.y, gs.z, 1, T::DISK_BYTES_PER_ELEMENT as i32, [0u8; 256], MuTime::new().time);
    let mut data = b"PD01".to_vec();
    data.extend_from_slice(&head.to_bytes());
    T::write_cells(&pdata.data, &mut data);
    write_gz_bytes(name, &data, "writePdataUni")
}

/// Upstream: template <class T> int readPdataUni(const std::string& name, ParticleDataImpl<T>* pdata);
/// Upstream resizes first, then asserts type, then gzreads and asserts
/// the count: a wrong-type file leaves the resized data behind, a short
/// payload partially fills it, and a non-PD01 ID is a silent no-op
/// success (only the PD01 branch below runs).
pub fn read_pdata_uni<T: PdataCell>(name: &str, pdata: &mut ParticleDataImpl<T>) -> Result<(), Error> {
    let (data, stream_ok) = read_gz_available(name, "readPdataUni")?;
    if data.len() >= 4 && data[0..4] == *b"PD01" {
        let n = size_of::<UniPartHeader>();
        if data.len() < 4 + n {
            return Err(Error::new("readPdataUni: file too short for UniPartHeader"));
        }
        let h = UniPartHeader::from_bytes(&data[4..4 + n])?;
        if h.dim < 0 {
            return Err(Error::new("readPdataUni: negative pdata size"));
        }
        pdata.data.resize(h.dim as usize, T::default());
        if h.element_type != 1 {
            return Err(Error::new(format!("readPdataUni: pdata type doesn't match: elementType {} vs 1", h.element_type)));
        }
        if h.bytes_per_element as usize != T::DISK_BYTES_PER_ELEMENT {
            return Err(Error::new(format!("readPdataUni: pdata element size doesn't match: {} vs {}", h.bytes_per_element, T::DISK_BYTES_PER_ELEMENT)));
        }
        let pos = 4 + n;
        let avail: &[u8] = if pos <= data.len() { &data[pos..] } else { &[] };
        overlay_pdata(&mut pdata.data, avail);
        let expected = h.dim as usize * T::DISK_BYTES_PER_ELEMENT;
        if avail.len() < expected {
            return Err(Error::new(format!("readPdataUni: stream length does not match, {} vs {}", expected, avail.len())));
        }
    }
    if !stream_ok {
        return Err(Error::new("readPdataUni: stream length does not match (gzclose failed)"));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::particle::{PBUBBLE, PDELETE, PFOAM, PNEW, PSPRAY};

    fn temp_path(name: &str) -> String {
        std::env::temp_dir().join(name).to_str().unwrap().to_string()
    }

    fn flagged_system() -> ParticleSystem<BasicParticleData> {
        let mut s = ParticleSystem::<BasicParticleData>::basic_new();
        s.add_particle(Vec3::new(0.5, 1.5, 2.5));
        s.add_particle(Vec3::new(4.0, 5.0, 6.0));
        s.add_particle(Vec3::new(-1.0, 0.0, 3.0));
        s.add_particle(Vec3::new(8.0, 8.0, 8.0));
        s.data[1].flag = PDELETE;
        s.data[2].flag = PNEW | PSPRAY;
        s.data[3].flag = PBUBBLE | PFOAM;
        s
    }

    #[test]
    fn particles_roundtrip_flags() {
        let src = flagged_system();
        let gs = Vec3i::new(8, 8, 8);
        let path = temp_path("mantarust_parts.gz");
        write_particles_uni(&path, &src, gs).unwrap();
        let mut dst = ParticleSystem::<BasicParticleData>::basic_new();
        read_particles_uni(&path, &mut dst, gs).unwrap();
        assert_eq!(dst.data.len(), 4);
        for i in 0..4 {
            assert_eq!(dst.data[i].pos, src.data[i].pos);
            assert_eq!(dst.data[i].flag, src.data[i].flag);
        }
        assert!(dst.data[1].flag & PDELETE != 0);
        assert!(dst.data[2].flag & PNEW != 0);
    }

    #[test]
    fn particles_rescale_on_read() {
        let mut src = ParticleSystem::<BasicParticleData>::basic_new();
        src.add_particle(Vec3::new(2.0, 4.0, 6.0));
        let path = temp_path("mantarust_parts_rescale.gz");
        write_particles_uni(&path, &src, Vec3i::new(8, 8, 8)).unwrap();
        let mut dst = ParticleSystem::<BasicParticleData>::basic_new();
        read_particles_uni(&path, &mut dst, Vec3i::new(16, 8, 4)).unwrap();
        assert_eq!(dst.data[0].pos, Vec3::new(4.0, 4.0, 3.0));
    }

    #[test]
    fn particles_fixture_layout() {
        let head = UniPartHeader::new(2, 8, 8, 8, 0, 16, [0u8; 256], 0);
        let mut data = b"PB02".to_vec();
        data.extend_from_slice(&head.to_bytes());
        for (p, f) in [(Vec3::new(1.0, 2.0, 3.0), PDELETE), (Vec3::new(4.0, 5.0, 6.0), PNEW)] {
            data.extend_from_slice(&p.x.to_ne_bytes());
            data.extend_from_slice(&p.y.to_ne_bytes());
            data.extend_from_slice(&p.z.to_ne_bytes());
            data.extend_from_slice(&f.to_ne_bytes());
        }
        let path = temp_path("mantarust_parts_fixture.gz");
        write_gz_bytes(&path, &data, "fixture").unwrap();
        let mut dst = ParticleSystem::<BasicParticleData>::basic_new();
        read_particles_uni(&path, &mut dst, Vec3i::new(8, 8, 8)).unwrap();
        assert_eq!(dst.data.len(), 2);
        assert_eq!(dst.data[0].pos, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(dst.data[0].flag, PDELETE);
        assert_eq!(dst.data[1].pos, Vec3::new(4.0, 5.0, 6.0));
        assert_eq!(dst.data[1].flag, PNEW);
    }

    #[test]
    fn particles_pb01_err() {
        let path = temp_path("mantarust_parts_pb01.gz");
        write_gz_bytes(&path, b"PB01garbage", "fixture").unwrap();
        let mut dst = ParticleSystem::<BasicParticleData>::basic_new();
        assert!(read_particles_uni(&path, &mut dst, Vec3i::new(8, 8, 8)).is_err());
    }

    #[test]
    fn particles_truncated_err() {
        let src = flagged_system();
        let path = temp_path("mantarust_parts_trunc.gz");
        write_particles_uni(&path, &src, Vec3i::new(8, 8, 8)).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        b.truncate(b.len() / 2);
        std::fs::write(&path, &b).unwrap();
        let mut dst = ParticleSystem::<BasicParticleData>::basic_new();
        assert!(read_particles_uni(&path, &mut dst, Vec3i::new(8, 8, 8)).is_err());
    }

    #[test]
    fn pdata_int_roundtrip() {
        let src = ParticleDataImpl::<i32>::from_data(vec![7, -8, 9, 0]);
        let path = temp_path("mantarust_pdata_int.gz");
        write_pdata_uni(&path, &src, Vec3i::new(4, 4, 4)).unwrap();
        let mut dst = ParticleDataImpl::<i32>::new();
        read_pdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn pdata_real_roundtrip() {
        let src = ParticleDataImpl::<Real>::from_data(vec![0.5, -1.25, 3.0]);
        let path = temp_path("mantarust_pdata_real.gz");
        write_pdata_uni(&path, &src, Vec3i::new(4, 4, 4)).unwrap();
        let mut dst = ParticleDataImpl::<Real>::new();
        read_pdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn pdata_vec3_roundtrip() {
        let src = ParticleDataImpl::<Vec3>::from_data(vec![Vec3::new(1.0, 2.0, 3.0), Vec3::new(-0.5, 0.25, 4.0)]);
        let path = temp_path("mantarust_pdata_vec3.gz");
        write_pdata_uni(&path, &src, Vec3i::new(4, 4, 4)).unwrap();
        let mut dst = ParticleDataImpl::<Vec3>::new();
        read_pdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn pdata_f64_exact_roundtrip() {
        let src = ParticleDataImpl::<f64>::from_data(vec![0.5, -2.5, 123456.0]);
        let path = temp_path("mantarust_pdata_f64.gz");
        write_pdata_uni(&path, &src, Vec3i::new(4, 4, 4)).unwrap();
        let mut dst = ParticleDataImpl::<f64>::new();
        read_pdata_uni(&path, &mut dst).unwrap();
        assert_eq!(dst.data, src.data);
    }

    #[test]
    fn pdata_f64_out_of_range_saturates() {
        // documented C++-cast behavior: f64 -> f32 saturates out-of-range
        // magnitudes to +/-inf and underflows tiny values to 0
        let src = ParticleDataImpl::<f64>::from_data(vec![1e300, -1e300, 1e-50, 0.5]);
        let path = temp_path("mantarust_pdata_f64sat.gz");
        write_pdata_uni(&path, &src, Vec3i::new(4, 4, 4)).unwrap();
        let mut dst = ParticleDataImpl::<f64>::new();
        read_pdata_uni(&path, &mut dst).unwrap();
        assert!(dst.data[0].is_infinite() && dst.data[0] > 0.0);
        assert!(dst.data[1].is_infinite() && dst.data[1] < 0.0);
        assert_eq!(dst.data[2], 0.0);
        assert_eq!(dst.data[3], 0.5);
    }

    #[test]
    fn pdata_disk_f32_fixture_to_f64_and_real() {
        let head = UniPartHeader::new(1, 4, 4, 4, 1, 4, [0u8; 256], 0);
        let mut data = b"PD01".to_vec();
        data.extend_from_slice(&head.to_bytes());
        data.extend_from_slice(&2.5f32.to_ne_bytes());
        let path = temp_path("mantarust_pdata_fixture.gz");
        write_gz_bytes(&path, &data, "fixture").unwrap();
        let mut as_f64 = ParticleDataImpl::<f64>::new();
        read_pdata_uni(&path, &mut as_f64).unwrap();
        assert_eq!(as_f64.data, vec![2.5]);
        let mut as_real = ParticleDataImpl::<Real>::new();
        read_pdata_uni(&path, &mut as_real).unwrap();
        assert_eq!(as_real.data, vec![2.5f32]);
    }

    #[test]
    fn pdata_wrong_bytes_err() {
        let head = UniPartHeader::new(2, 4, 4, 4, 1, 12, [0u8; 256], 0);
        let mut data = b"PD01".to_vec();
        data.extend_from_slice(&head.to_bytes());
        data.extend_from_slice(&[0u8; 24]);
        let path = temp_path("mantarust_pdata_bad.gz");
        write_gz_bytes(&path, &data, "fixture").unwrap();
        let mut dst = ParticleDataImpl::<Real>::new();
        assert!(read_pdata_uni(&path, &mut dst).is_err());
    }
}

