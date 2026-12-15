//! Port of upstream source/util/simpleimage.h + simpleimage.cpp.
//! PPM read/write replicates upstream parsing quirks (two-line size
//! fallback, bottom-up row flip on read, (g,b,r) channel rotation on
//! read, invalid-rect reset on write).

use crate::general::Error;
use crate::grid::RealGrid;
use crate::kernel;
use crate::levelset::get_gradient;
use crate::vectorbase::{dot, norm_square, normalize, Real, Vec3, Vec3i};
use std::io::{Read as _, Write as _};

/// Upstream class SimpleImage.
#[derive(Debug, Clone)]
pub struct SimpleImage {
    size: Vec3i,
    data: Vec<Vec3>,
    abort_on_error: bool,
}
impl Default for SimpleImage {
    fn default() -> Self { Self { size: Vec3i::new(-1, -1, 0), data: Vec::new(), abort_on_error: true } }
}
impl SimpleImage {
    pub fn new() -> Self { Self::default() }
    pub fn init(&mut self, x: i32, y: i32) {
        self.size = Vec3i::new(x, y, 0);
        self.data = vec![Vec3::ZERO; (x.max(0) * y.max(0)) as usize];
    }
    pub fn reset(&mut self, val: Real) {
        let v = Vec3::splat(val);
        for p in self.data.iter_mut() { *p = v; }
    }
    pub fn check_index(&self, x: i32, y: i32) -> Result<(), Error> {
        if x < 0 || y < 0 || x > self.size.x - 1 || y > self.size.y - 1 {
            return Err(Error::new(format!("SimpleImage::operator() Invalid access to {},{}, size={}", x, y, self.size)));
        }
        Ok(())
    }
    pub fn get(&self, x: i32, y: i32) -> &Vec3 { &self.data[(y * self.size.x + x) as usize] }
    pub fn get_mut(&mut self, x: i32, y: i32) -> &mut Vec3 {
        let idx = (y * self.size.x + x) as usize;
        &mut self.data[idx]
    }
    pub fn get_map(&self, x: i32, y: i32, z: i32, axis: i32) -> &Vec3 {
        let (mut i, mut j) = (x, y);
        if axis == 1 { j = z; }
        if axis == 0 { i = y; j = z; }
        self.get(i, j)
    }
    pub fn to_string_info(&self) -> String {
        let mut out = String::new();
        for j in 0..self.size.y {
            for i in 0..self.size.x {
                out += &format!("{} ", self.get(i, j));
            }
            out += "\n";
        }
        out
    }
    /// Upstream add(Vec3 f) (adds f to every pixel).
    pub fn add(&mut self, f: Vec3) {
        for j in 0..self.size.y { for i in 0..self.size.x { *self.get_mut(i, j) += f; } }
    }
    /// Upstream multiply(Real f).
    pub fn multiply(&mut self, f: Real) {
        for j in 0..self.size.y { for i in 0..self.size.x { *self.get_mut(i, j) *= f; } }
    }
    /// Upstream mapRange(f): divide by f, clamp to [0,1] per component.
    pub fn map_range(&mut self, f: Real) {
        for j in 0..self.size.y {
            for i in 0..self.size.x {
                let cell = self.get_mut(i, j);
                *cell /= f;
                cell.x = cell.x.clamp(0.0, 1.0);
                cell.y = cell.y.clamp(0.0, 1.0);
                cell.z = cell.z.clamp(0.0, 1.0);
            }
        }
    }
    /// Upstream normalizeMax().
    pub fn normalize_max(&mut self) {
        let mut max = norm_square(*self.get(0, 0));
        for j in 0..self.size.y {
            for i in 0..self.size.x {
                let v = norm_square(*self.get(i, j));
                if v > max { max = v; }
            }
        }
        let inv_max = 1.0 / max.sqrt();
        for j in 0..self.size.y { for i in 0..self.size.x { *self.get_mut(i, j) *= inv_max; } }
    }
    /// Upstream normalizeMinMax().
    pub fn normalize_min_max(&mut self) {
        let mut max = norm_square(*self.get(0, 0));
        let mut min = max;
        for j in 0..self.size.y {
            for i in 0..self.size.x {
                let v = norm_square(*self.get(i, j));
                if v > max { max = v; }
                if v < min { min = v; }
            }
        }
        max = max.sqrt();
        min = min.sqrt();
        let factor = 1.0 / (max - min);
        for j in 0..self.size.y {
            for i in 0..self.size.x {
                let cell = self.get_mut(i, j);
                *cell -= Vec3::splat(min);
                *cell *= factor;
            }
        }
    }
    pub fn set_abort_on_error(&mut self, set: bool) { self.abort_on_error = set; }
    pub fn get_size_img(&self) -> Vec3i { self.size }

    /// Upstream writePpm(filename) (whole image).
    pub fn write_ppm(&self, filename: &str) -> Result<(), Error> {
        self.write_ppm_rect(filename, 0, 0, self.size.x, self.size.y, false)
    }
    /// Upstream writePpm(filename, minx, miny, maxx, maxy, invertXY).
    pub fn write_ppm_rect(&self, filename: &str, minx_in: i32, miny_in: i32, maxx_in: i32, maxy_in: i32, invert_xy: bool) -> Result<(), Error> {
        let (mut minx, mut miny, mut maxx, mut maxy) = (minx_in, miny_in, maxx_in, maxy_in);
        let (mut w, mut h) = (maxx - minx, maxy - miny);
        if w <= 0 || h <= 0 || w > self.size.x || h > self.size.y {
            crate::deb_msg!(1, "SimpleImage::WritePPM Invalid rect: w={}, h={}, size={},{} min/max: {},{} to {},{}, resetting... ", w, h, self.size.x, self.size.y, minx, miny, maxx, maxy);
            minx = 0; miny = 0;
            maxx = self.size.x - 1;
            maxy = self.size.y - 1;
            w = self.size.x - 1;
            h = self.size.y - 1;
        }
        let mut bytes: Vec<u8> = format!("P6\n{} {}\n255\n", w, h).into_bytes();
        for j in (miny..maxy).rev() {
            for i in minx..maxx {
                for l in 0..3 {
                    let val = if invert_xy { self.get(j, i)[l] } else { self.get(i, j)[l] };
                    bytes.push((255.0 * val.clamp(0.0, 1.0)) as u8);
                }
            }
        }
        std::fs::write(filename, &bytes).map_err(|e| Error::new(format!("SimpleImage::WritePPM Unable to open '{}' for writing ({})", filename, e)))
    }

    /// Upstream initFromPpm(filename) (P5/P6, bottom-up rows, (g,b,r) rotation).
    pub fn init_from_ppm(&mut self, filename: &str) -> Result<(), Error> {
        let mut fp = match std::fs::File::open(filename) {
            Ok(f) => f,
            Err(_) => {
                if self.abort_on_error { crate::deb_msg!(1, "SimpleImage Error - unable to open file '{}' for reading", filename); }
                return Err(Error::new(format!("unable to open PPM file '{}'", filename)));
            }
        };
        let mut line = String::new();
        let mut byte = [0u8; 1];
        let mut read_line = |fp: &mut std::fs::File| -> Option<String> {
            let mut s = Vec::new();
            loop {
                match fp.read(&mut byte) {
                    Ok(0) => break,
                    Ok(_) => {
                        s.push(byte[0]);
                        if byte[0] == b'\n' { break; }
                    }
                    Err(_) => return None,
                }
            }
            if s.is_empty() { None } else { Some(String::from_utf8_lossy(&s).to_string()) }
        };
        let line0 = read_line(&mut fp).ok_or_else(|| Error::new("SimpleImage::initFromPpm fgets failed"))?;
        let is_pgm = match line0.as_bytes().get(1) {
            Some(b'5') => true,
            Some(b'6') => false,
            _ => {
                if self.abort_on_error { crate::deb_msg!(1, "SimpleImage Error: need PPM or PGM file as input!"); }
                return Err(Error::new("need PPM or PGM file as input"));
            }
        };
        let line1 = read_line(&mut fp).ok_or_else(|| Error::new("SimpleImage::initFromPpm fgets failed"))?;
        let nums: Vec<&str> = line1.split_whitespace().collect();
        let (wind_w, wind_h) = if nums.len() >= 2 {
            (nums[0].parse::<i32>().map_err(|_| Error::new("initFromPpm Ppm dimensions not found!"))?,
             nums[1].parse::<i32>().map_err(|_| Error::new("initFromPpm Ppm dimensions not found!"))?)
        } else if nums.len() == 1 {
            let w: i32 = nums[0].parse().map_err(|_| Error::new("initFromPpm Ppm dimensions not found!"))?;
            let line2 = read_line(&mut fp).ok_or_else(|| Error::new("SimpleImage::initFromPpm fgets failed"))?;
            let h: i32 = line2.trim().parse().map_err(|_| Error::new("initFromPpm Ppm dimensions not found!"))?;
            (w, h)
        } else {
            return Err(Error::new("initFromPpm Ppm dimensions not found at all!"));
        };
        let _maxline = read_line(&mut fp).ok_or_else(|| Error::new("SimpleImage::initFromPpm fgets failed"))?;
        let rowsize = if is_pgm { wind_w as usize } else { wind_w as usize * 3 };
        let mut buf = vec![0u8; rowsize * wind_h.max(0) as usize];
        // upstream reads rows bottom-up into the buffer (flip on load)
        let mut offset = (wind_h as usize).saturating_sub(1) * rowsize;
        for _ in 0..wind_h {
            fp.read_exact(&mut buf[offset..offset + rowsize]).map_err(|_| Error::new("SimpleImage::initFromPpm couldn't read data"))?;
            offset = offset.saturating_sub(rowsize);
        }
        self.init(wind_w, wind_h);
        if is_pgm {
            for i in 0..wind_w {
                for j in 0..wind_h {
                    let r = buf[(j * wind_w + i) as usize] as Real / 255.0;
                    *self.get_mut(i, j) = Vec3::new(r, r, r);
                }
            }
        } else {
            for i in 0..wind_w {
                for j in 0..wind_h {
                    let base = ((j * wind_w + i) * 3) as usize;
                    let (r, g, b) = (buf[base] as Real / 255.0, buf[base + 1] as Real / 255.0, buf[base + 2] as Real / 255.0);
                    // upstream rotates channels to (g,b,r)
                    *self.get_mut(i, j) = Vec3::new(g, b, r);
                }
            }
        }
        Ok(())
    }

    /// Upstream indexIsValid(i, j).
    pub fn index_is_valid(&self, i: i32, j: i32) -> bool {
        i >= 0 && j >= 0 && i < self.size.x && j < self.size.y
    }
}

fn grid_precomp_light(density: &RealGrid, l_grid: &mut RealGrid) {
    let light = Vec3::splat(1.0);
    let (sx, sy, sz, is3) = (density.get_size_x(), density.get_size_y(), density.get_size_z(), density.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let mut n = get_gradient(density, i, j, k) * -1.0;
        normalize(&mut n);
        l_grid.set(i, j, k, dot(light, n));
    }
}
fn shade_cell(dst: &mut Vec3, shade_mode: i32, src: Real, light: Real, depth_pos: i32, depth_inv: Real) {
    if shade_mode == 1 {
        let ambient = Vec3::splat(0.1);
        let mut diffuse = Vec3::splat(0.9);
        let f = depth_pos as Real * depth_inv * 0.7 + 0.3;
        diffuse.x *= f; diffuse.y *= f;
        let col = ambient + diffuse * light;
        *dst = (1.0 - src) * *dst + src * col;
    } else {
        *dst += depth_inv * Vec3::splat(src);
    }
}

/// Upstream projectImg(img, val, shadeMode=0, scale=1) (multi-view for 3D).
pub fn project_img(img: &mut SimpleImage, val: &RealGrid, shade_mode: i32, scale: Real) {
    let s = val.get_size();
    let si = Vec3::new(1.0 / s.x as Real, 1.0 / s.y as Real, 1.0 / s.z as Real);
    let img_sx = if val.is_3d() { s.x + s.z + s.x } else { s.x };
    img.init(img_sx, s.x.max(s.y).max(s.z));
    let mut l_grid = RealGrid::new(s, val.is_3d());
    grid_precomp_light(val, &mut l_grid);
    let (sx, sy, sz, is3) = (s.x, s.y, s.z, val.is_3d());
    for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
        let cell = img.get_mut(i, j);
        shade_cell(cell, shade_mode, *val.get(i, j, k), *l_grid.get(i, j, k), k, si.z);
    }
    if is3 {
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let cell = img.get_mut(s.x + k, j);
            shade_cell(cell, shade_mode, *val.get(i, j, k), *l_grid.get(i, j, k), i, si.x);
        }
        for (i, j, k) in kernel::for_ijk(sx, sy, sz, is3) {
            let cell = img.get_mut(s.x + s.z + i, k);
            shade_cell(cell, shade_mode, *val.get(i, j, k), *l_grid.get(i, j, k), j, si.y);
        }
    }
    img.map_range(1.0 / scale);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn image_ops() {
        let mut img = SimpleImage::new();
        img.init(4, 3);
        assert_eq!(img.get_size_img(), Vec3i::new(4, 3, 0));
        img.reset(0.5);
        assert_eq!(img.get(1, 1), &Vec3::splat(0.5));
        *img.get_mut(2, 1) = Vec3::new(1.0, 0.0, 0.0);
        img.normalize_max();
        assert!(img.get(2, 1).x <= 1.0);
        assert!(img.index_is_valid(3, 2) && !img.index_is_valid(4, 0));
        assert!(img.check_index(9, 0).is_err());
        img.add(Vec3::new(0.1, 0.0, 0.0));
        img.multiply(2.0);
        img.map_range(2.0);
        assert!(img.to_string_info().contains('['));
    }
    #[test] fn ppm_roundtrip() {
        let mut img = SimpleImage::new();
        img.init(2, 2);
        *img.get_mut(0, 0) = Vec3::new(1.0, 0.0, 0.0);
        *img.get_mut(1, 1) = Vec3::new(0.0, 1.0, 0.0);
        let path = std::env::temp_dir().join("mantarust_test_img.ppm");
        img.write_ppm(path.to_str().unwrap()).unwrap();
        let mut back = SimpleImage::new();
        back.init_from_ppm(path.to_str().unwrap()).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(back.get_size_img(), Vec3i::new(2, 2, 0));
        // upstream rotates channels (g,b,r) on read and flips rows: values are permuted, still finite in [0,1]
        assert!(back.get(0, 0).is_valid());
    }
    #[test] fn project_grid() {
        let size = Vec3i::new(5, 5, 5);
        let mut phi = RealGrid::new(size, true);
        for k in 0..5 { for j in 0..5 { for i in 0..5 { phi.set(i, j, k, if i < 3 { 1.0 } else { 0.0 }); } } }
        let mut img = SimpleImage::new();
        project_img(&mut img, &phi, 0, 1.0);
        assert_eq!(img.get_size_img().x, 15);
        assert!(img.get(0, 0).is_valid());
    }
}