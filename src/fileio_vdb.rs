//! Stub for upstream source/fileio/iovdb.cpp (step 19E).
//!
//! Upstream writeObjectsVDB/readObjectsVDB link against the external
//! C++ OpenVDB library (ZIP/BLOSC compression flags, optional half
//! precision). There is no faithful equivalent in this headless Rust
//! core port, so per the recorded decision (docs/REMAINING.md 19E) the
//! functions exist only as documented stubs that always return Err.
//! A full port would require an optional OpenVDB crate behind a feature
//! flag, which is out of scope for the core port.

use crate::general::Error;
use crate::vectorbase::Real;

/// Upstream COMPRESSION_NONE.
pub const COMPRESSION_NONE: i32 = 0;
/// Upstream COMPRESSION_ZIP.
pub const COMPRESSION_ZIP: i32 = 1;
/// Upstream COMPRESSION_BLOSC.
pub const COMPRESSION_BLOSC: i32 = 2;

fn unsupported() -> Error {
    Error::new("OpenVDB not supported in mantarust (stub, see docs/REMAINING.md 19E)")
}

/// Upstream: int writeObjectsVDB(const std::string& filename,
/// std::vector<PbClass*>* objects, float scale=1.0,
/// bool skipDeletedParts=false, int compression=COMPRESSION_ZIP,
/// bool precisionHalf=true);
///
/// Stub: the upstream PbClass object list has no counterpart in the
/// Rust core, and this function always returns Err.
pub fn write_objects_vdb(_name: &str, _scale: Real, _skip_deleted_parts: bool, _compression: i32, _precision_half: bool) -> Result<(), Error> {
    Err(unsupported())
}

/// Upstream: int readObjectsVDB(const std::string& filename,
/// std::vector<PbClass*>* objects, float scale=1.0);
///
/// Stub: always returns Err (see module doc).
pub fn read_objects_vdb(_name: &str, _scale: Real) -> Result<(), Error> {
    Err(unsupported())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vdb_stubs_always_err() {
        let w = write_objects_vdb("out.vdb", 1.0, false, COMPRESSION_ZIP, true);
        assert!(w.is_err());
        assert!(w.unwrap_err().to_string().contains("OpenVDB not supported"));
        let r = read_objects_vdb("in.vdb", 1.0);
        assert!(r.is_err());
        assert!(r.unwrap_err().to_string().contains("OpenVDB not supported"));
    }

    #[test]
    fn vdb_compression_constants() {
        assert_eq!(COMPRESSION_NONE, 0);
        assert_eq!(COMPRESSION_ZIP, 1);
        assert_eq!(COMPRESSION_BLOSC, 2);
    }
}
