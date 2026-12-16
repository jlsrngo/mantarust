
use crate::general::Error;
use crate::vectorbase::Real;

pub const COMPRESSION_NONE: i32 = 0;
pub const COMPRESSION_ZIP: i32 = 1;
pub const COMPRESSION_BLOSC: i32 = 2;

fn unsupported() -> Error {
    Error::new("OpenVDB not supported in mantarust (stub, see docs/REMAINING.md 19E)")
}

pub fn write_objects_vdb(_name: &str, _scale: Real, _skip_deleted_parts: bool, _compression: i32, _precision_half: bool) -> Result<(), Error> {
    Err(unsupported())
}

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
