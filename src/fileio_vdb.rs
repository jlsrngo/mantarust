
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


#[cfg(feature = "vdb")]
pub fn write_density_vdb(name: &str, grid: &crate::grid::RealGrid, grid_name: &str, voxel_size: Real) -> Result<(), Error> {
    let mut g = pyrite_vdb::FloatGrid::new(0.0).with_transform(pyrite_vdb::math::Transform::linear(voxel_size as f64));
    g.set_name(grid_name);
    {
        let mut acc = g.accessor_mut();
        let s = grid.get_size();
        for k in 0..s.z {
            for j in 0..s.y {
                for i in 0..s.x {
                    let v = *grid.get(i, j, k);
                    if v != 0.0 {
                        acc.set_value(&pyrite_vdb::math::Coord::new(i, j, k), v as f32);
                    }
                }
            }
        }
    }
    pyrite_vdb::io::write_file(name, &[g.into()], &pyrite_vdb::prelude::MetaMap::new())
        .map_err(|e| Error::new(format!("writeDensityVdb: {:?}", e)))
}

#[cfg(not(feature = "vdb"))]
pub fn write_density_vdb(_name: &str, _grid: &crate::grid::RealGrid, _grid_name: &str, _voxel_size: Real) -> Result<(), Error> {
    Err(unsupported())
}

#[cfg(feature = "vdb")]
pub fn read_density_vdb(name: &str, grid: &mut crate::grid::RealGrid) -> Result<(), Error> {
    let (_meta, grids) = pyrite_vdb::io::read_file(name)
        .map_err(|e| Error::new(format!("readDensityVdb: {:?}", e)))?;
    let s = grid.get_size();
    let mut fill = |get: &dyn Fn(&pyrite_vdb::math::Coord) -> f32| {
        for k in 0..s.z {
            for j in 0..s.y {
                for i in 0..s.x {
                    grid.set(i, j, k, get(&pyrite_vdb::math::Coord::new(i, j, k)) as Real);
                }
            }
        }
    };
    for g in &grids {
        match g {
            pyrite_vdb::AnyGrid::Float(fg) => {
                let acc = fg.accessor();
                fill(&|c| acc.get_value(c));
                return Ok(());
            }
            pyrite_vdb::AnyGrid::Double(dg) => {
                let acc = dg.accessor();
                fill(&|c| acc.get_value(c) as f32);
                return Ok(());
            }
            _ => {}
        }
    }
    Err(Error::new("readDensityVdb: no float grid in vdb file"))
}

#[cfg(not(feature = "vdb"))]
pub fn read_density_vdb(_name: &str, _grid: &mut crate::grid::RealGrid) -> Result<(), Error> {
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

    #[cfg(feature = "vdb")]
    #[test]
    fn density_vdb_roundtrip() {
        use crate::grid::RealGrid;
        use crate::vectorbase::Vec3i;
        let mut g = RealGrid::new(Vec3i::new(5, 5, 5), true);
        g.set(2, 2, 2, 2.5);
        g.set(3, 2, 2, -1.25);
        let path = std::env::temp_dir().join("mantarust_density_test.vdb");
        let p = path.to_str().unwrap();
        write_density_vdb(p, &g, "density", 0.5).unwrap();
        let mut back = RealGrid::new(Vec3i::new(5, 5, 5), true);
        read_density_vdb(p, &mut back).unwrap();
        assert!((*back.get(2, 2, 2) - 2.5).abs() < 1e-5);
        assert!((*back.get(3, 2, 2) + 1.25).abs() < 1e-5);
        assert_eq!(*back.get(0, 0, 0), 0.0);
        std::fs::remove_file(&path).ok();
    }

    #[cfg(not(feature = "vdb"))]
    #[test]
    fn density_vdb_stub_errs() {
        use crate::grid::RealGrid;
        use crate::vectorbase::Vec3i;
        let g = RealGrid::new(Vec3i::new(2, 2, 2), true);
        assert!(write_density_vdb("x.vdb", &g, "density", 1.0).is_err());
        let mut back = RealGrid::new(Vec3i::new(2, 2, 2), true);
        assert!(read_density_vdb("x.vdb", &mut back).is_err());
    }
}
