//! Port of upstream source/noisefield.h + noisefield.cpp (wavelet noise).
//! The shared static tile becomes a process-wide OnceLock<Vec<Real>>;
//! loadFromFile reads/writes raw little-endian f32 (waveletNoiseTile.bin)
//! as upstream does with raw Real dumps. evaluate* take (time, dx)
//! explicitly instead of reading them from the FluidSolver parent.

use crate::grid::RealGrid;
use crate::kernel;
use crate::randomstream::RandomStream;
use crate::vectorbase::{Real, Vec3, Vec3i};
use std::io::Write as _;
use std::sync::OnceLock;

/// Upstream NOISE_TILE_SIZE.
pub const NOISE_TILE_SIZE: i32 = 128;
const N3: usize = (NOISE_TILE_SIZE as usize) * (NOISE_TILE_SIZE as usize) * (NOISE_TILE_SIZE as usize);

/// Upstream static randomSeed.
pub static RANDOM_SEED: i32 = 13322223;

static TILE: OnceLock<Vec<Real>> = OnceLock::new();

const A_COEFFS: [Real; 32] = [
    0.000334, -0.001528, 0.000410, 0.003545, -0.000938, -0.008233, 0.002172, 0.019120,
    -0.005040, -0.044412, 0.011655, 0.103311, -0.025936, -0.243780, 0.033979, 0.655340,
    0.655340, 0.033979, -0.243780, -0.025936, 0.103311, 0.011655, -0.044412, -0.005040,
    0.019120, 0.002172, -0.008233, -0.000938, 0.003546, 0.000410, -0.001528, 0.000334,
];
const P_COEFFS: [Real; 4] = [0.25, 0.75, 0.75, 0.25];

fn mod_fast128(x: i32) -> usize { (x & 127) as usize }
fn mod_slow(x: i32, n: i32) -> i32 { let m = x % n; if m < 0 { m + n } else { m } }

fn downsample_at(from: &[Real], base: usize, to: &mut [Real], n: i32, stride: usize) {
    let a = &A_COEFFS;
    for i in 0..n / 2 {
        let mut acc = 0.0f32;
        for k in 2 * i - 16..2 * i + 16 {
            acc += a[(k - 2 * i + 16) as usize] * from[base + mod_fast128(k) * stride];
        }
        to[base + i as usize * stride] = acc;
    }
}
fn upsample_at(from: &[Real], base: usize, to: &mut [Real], n: i32, stride: usize) {
    let pp = &P_COEFFS;
    for i in 0..n {
        let mut acc = 0.0f32;
        for k in i / 2 - 1..i / 2 + 3 {
            acc += 0.5 * pp[(k - i / 2 + 1) as usize] * from[base + mod_slow(k, n / 2) as usize * stride];
        }
        to[base + i as usize * stride] = acc;
    }
}
fn downsample_neumann_at(from: &[Real], base: usize, to: &mut [Real], n: i32, stride: usize) {
    let a = &A_COEFFS;
    for i in 0..n / 2 {
        let mut acc = 0.0f32;
        for k in 2 * i - 16..2 * i + 16 {
            let fromval = if k < 0 { from[base] } else if k > n - 1 { from[base + ((n - 1) as usize) * stride] } else { from[base + k as usize * stride] };
            acc += a[(k - 2 * i + 16) as usize] * fromval;
        }
        to[base + i as usize * stride] = acc;
    }
}
fn upsample_neumann_at(from: &[Real], base: usize, to: &mut [Real], n: i32, stride: usize) {
    let pp = &P_COEFFS;
    for i in 0..n {
        let mut acc = 0.0f32;
        for k in i / 2 - 1..i / 2 + 3 {
            let fromval = if k > n / 2 - 1 { from[base + ((n / 2 - 1) as usize) * stride] } else if k < 0 { from[base] } else { from[base + k as usize * stride] };
            acc += 0.5 * pp[(k - i / 2 + 1) as usize] * fromval;
        }
        to[base + i as usize * stride] = acc;
    }
}

fn tile_f32_bytes(data: &[Real]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for v in data.iter() { out.extend_from_slice(&v.to_le_bytes()); }
    out
}
fn generate_tile() -> Vec<Real> {
    let n = NOISE_TILE_SIZE as usize;
    let n3d = N3 * 3;
    let mut noise3 = vec![0.0f32; n3d];
    let mut temp13 = vec![0.0f32; n3d];
    let mut temp23 = vec![0.0f32; n3d];
    let mut rand = RandomStream::new(RANDOM_SEED as i64);
    for v in noise3.iter_mut() { *v = rand.get_rand_norm(0.0, 1.0); }
    for tile in 0..3usize {
        let off = tile * N3;
        for iy in 0..n {
            for iz in 0..n {
                let base = off + iy * n + iz * n * n;
                downsample_at(&noise3, base, &mut temp13, n as i32, 1);
                upsample_at(&temp13, base, &mut temp23, n as i32, 1);
            }
        }
        for ix in 0..n {
            for iz in 0..n {
                let base = off + ix + iz * n * n;
                downsample_at(&temp23, base, &mut temp13, n as i32, n);
                upsample_at(&temp13, base, &mut temp23, n as i32, n);
            }
        }
        for ix in 0..n {
            for iy in 0..n {
                let base = off + ix + iy * n;
                downsample_at(&temp23, base, &mut temp13, n as i32, n * n);
                upsample_at(&temp13, base, &mut temp23, n as i32, n * n);
            }
        }
    }
    for i in 0..n3d { noise3[i] -= temp23[i]; }
    let offset = { let mut o = (n / 2) as i32; if o % 2 == 0 { o += 1; } o };
    let mut icnt = 0usize;
    for tile in 0..3usize {
        for ix in 0..n as i32 {
            for iy in 0..n as i32 {
                for iz in 0..n as i32 {
                    temp13[icnt] = noise3[tile * N3 + mod_fast128(ix + offset) + mod_fast128(iy + offset) * n + mod_fast128(iz + offset) * n * n];
                    icnt += 1;
                }
            }
        }
    }
    for i in 0..n3d { noise3[i] += temp13[i]; }
    noise3
}

fn get_tile(load_from_file: bool) -> &'static [Real] {
    TILE.get_or_init(|| {
        if load_from_file {
            if let Ok(bytes) = std::fs::read("waveletNoiseTile.bin") {
                if bytes.len() >= N3 * 3 * 4 {
                    let mut v = vec![0.0f32; N3 * 3];
                    for (i, out) in v.iter_mut().enumerate() {
                        *out = f32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]);
                    }
                    crate::deb_msg!(1, "Noise tile loaded from file waveletNoiseTile.bin");
                    return v;
                }
            }
        }
        crate::deb_msg!(1, "Generating 3x {}^3 noise tile ", NOISE_TILE_SIZE);
        let tile = generate_tile();
        if load_from_file {
            if let Ok(mut f) = std::fs::File::create("waveletNoiseTile.bin") {
                let _ = f.write_all(&tile_f32_bytes(&tile));
                crate::deb_msg!(1, "Noise field saved to file ");
            }
        }
        tile
    })
}

fn basis(t: Real) -> [Real; 3] {
    let w0 = t * t * 0.5;
    let w2 = (1.0 - t) * (1.0 - t) * 0.5;
    [w0, 1.0 - w0 - w2, w2]
}
fn basis_d(t: Real) -> [Real; 3] { [-t, 2.0 * t - 1.0, 1.0 - t] }

/// Upstream WNoise (quadratic B-spline evaluation on a 128 tile slice).
pub fn w_noise(p: Vec3, data: &[Real]) -> Real {
    let n = NOISE_TILE_SIZE as usize;
    let mids = [(p.x - 0.5).ceil() as i32, (p.y - 0.5).ceil() as i32, (p.z - 0.5).ceil() as i32];
    let ts = [mids[0] as Real - (p.x - 0.5), mids[1] as Real - (p.y - 0.5), mids[2] as Real - (p.z - 0.5)];
    let w = [basis(ts[0]), basis(ts[1]), basis(ts[2])];
    let mut result = 0.0f32;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let weight = w[0][(dx + 1) as usize] * w[1][(dy + 1) as usize] * w[2][(dz + 1) as usize];
                let (xc, yc, zc) = (mod_fast128(mids[0] + dx), mod_fast128(mids[1] + dy), mod_fast128(mids[2] + dz));
                result += weight * data[(zc * n + yc) * n + xc];
            }
        }
    }
    result
}
/// Upstream WNoiseDx (x-derivative basis on x axis).
pub fn w_noise_dx(p: Vec3, data: &[Real]) -> Real {
    let n = NOISE_TILE_SIZE as usize;
    let mids = [(p.x - 0.5).ceil() as i32, (p.y - 0.5).ceil() as i32, (p.z - 0.5).ceil() as i32];
    let ts = [mids[0] as Real - (p.x - 0.5), mids[1] as Real - (p.y - 0.5), mids[2] as Real - (p.z - 0.5)];
    let wx = basis_d(ts[0]);
    let wy = basis(ts[1]);
    let wz = basis(ts[2]);
    let mut result = 0.0f32;
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let weight = wx[(dx + 1) as usize] * wy[(dy + 1) as usize] * wz[(dz + 1) as usize];
                let (xc, yc, zc) = (mod_fast128(mids[0] + dx), mod_fast128(mids[1] + dy), mod_fast128(mids[2] + dz));
                result += weight * data[(zc * n + yc) * n + xc];
            }
        }
    }
    result
}
/// Upstream WNoiseVec (all three derivatives at once).
pub fn w_noise_vec(p: Vec3, data: &[Real]) -> Vec3 {
    let n = NOISE_TILE_SIZE as usize;
    let mids = [(p.x - 0.5).ceil() as i32, (p.y - 0.5).ceil() as i32, (p.z - 0.5).ceil() as i32];
    let ts = [mids[0] as Real - (p.x - 0.5), mids[1] as Real - (p.y - 0.5), mids[2] as Real - (p.z - 0.5)];
    let w = [basis(ts[0]), basis(ts[1]), basis(ts[2])];
    let dw = [basis_d(ts[0]), basis_d(ts[1]), basis_d(ts[2])];
    let mut neigh = [[[0.0f32; 3]; 3]; 3];
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (xc, yc, zc) = (mod_fast128(mids[0] + dx), mod_fast128(mids[1] + dy), mod_fast128(mids[2] + dz));
                neigh[(dx + 1) as usize][(dy + 1) as usize][(dz + 1) as usize] = data[(zc * n + yc) * n + xc];
            }
        }
    }
    let mut out = Vec3::ZERO;
    for axis in 0..3 {
        let mut result = 0.0f32;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let idx = [(dx + 1) as usize, (dy + 1) as usize, (dz + 1) as usize];
                    let w0 = if axis == 0 { dw[0][idx[0]] } else { w[0][idx[0]] };
                    let w1 = if axis == 1 { dw[1][idx[1]] } else { w[1][idx[1]] };
                    let w2 = if axis == 2 { dw[2][idx[2]] } else { w[2][idx[2]] };
                    result += w0 * w1 * w2 * neigh[idx[0]][idx[1]][idx[2]];
                }
            }
        }
        out[axis] = result;
    }
    out
}

/// Upstream class WaveletNoiseField (PYTHON name=NoiseField).
#[derive(Debug, Clone)]
pub struct WaveletNoiseField {
    pub pos_offset: Vec3,
    pub pos_scale: Vec3,
    pub val_offset: Real,
    pub val_scale: Real,
    pub clamp: bool,
    pub clamp_neg: Real,
    pub clamp_pos: Real,
    pub time_anim: Real,
    gs_inv: Vec3,
    seed_offset: Vec3,
}
impl WaveletNoiseField {
    /// Upstream ctor: grid size/is_3d replace the solver parent.
    pub fn new(grid_size: Vec3i, is_3d: bool, fixed_seed: i32, load_from_file: bool) -> Self {
        let scale = 1.0 / grid_size.max() as Real;
        let gs_inv = Vec3::new(scale, scale, if is_3d { scale } else { 1.0 });
        let seed = if fixed_seed == -1 { RANDOM_SEED + 123 } else { fixed_seed };
        let mut rs = RandomStream::new(seed as i64);
        let seed_offset = rs.get_vec3_norm();
        let _ = get_tile(load_from_file);
        Self {
            pos_offset: Vec3::ZERO, pos_scale: Vec3::splat(1.0),
            val_offset: 0.0, val_scale: 1.0, clamp: false, clamp_neg: 0.0, clamp_pos: 1.0,
            time_anim: 0.0, gs_inv, seed_offset,
        }
    }
    fn transform(&self, pos: Vec3, time: Real, dx: Real) -> Vec3 {
        let mut p = Vec3::new(pos.x * self.gs_inv.x, pos.y * self.gs_inv.y, pos.z * self.gs_inv.z);
        p += self.seed_offset;
        p += Vec3::splat(time * dx * self.time_anim);
        p = Vec3::new(p.x * self.pos_scale.x, p.y * self.pos_scale.y, p.z * self.pos_scale.z);
        p + self.pos_offset
    }
    /// Upstream evaluate(pos, tile=0).
    pub fn evaluate(&self, pos: Vec3, tile: usize, time: Real, dx: Real) -> Real {
        let data = get_tile(false);
        let off = tile * N3;
        let mut v = w_noise(self.transform(pos, time, dx), &data[off..off + N3]);
        v += self.val_offset;
        v *= self.val_scale;
        if self.clamp {
            if v < self.clamp_neg { v = self.clamp_neg; }
            if v > self.clamp_pos { v = self.clamp_pos; }
        }
        v
    }
    /// Upstream evaluateVec(pos, tile=0).
    pub fn evaluate_vec(&self, pos: Vec3, tile: usize, time: Real, dx: Real) -> Vec3 {
        let data = get_tile(false);
        let off = tile * N3;
        let mut v = w_noise_vec(self.transform(pos, time, dx), &data[off..off + N3]);
        v += Vec3::splat(self.val_offset);
        v *= self.val_scale;
        if self.clamp {
            v = Vec3::new(v.x.clamp(self.clamp_neg, self.clamp_pos), v.y.clamp(self.clamp_neg, self.clamp_pos), v.z.clamp(self.clamp_neg, self.clamp_pos));
        }
        v
    }
    /// Upstream evaluateCurl(pos).
    pub fn evaluate_curl(&self, pos: Vec3, time: Real, dx: Real) -> Vec3 {
        let d0 = self.evaluate_vec(pos, 0, time, dx);
        let d1 = self.evaluate_vec(pos, 1, time, dx);
        let d2 = self.evaluate_vec(pos, 2, time, dx);
        Vec3::new(d0.y - d1.z, d2.z - d0.x, d1.x - d2.y)
    }
    pub fn to_string_info(&self) -> String {
        format!("NoiseField: pos off={} scale={}  val off={} scale={}  clamp ={} val={} to {}  timeAni ={}  gridInv ={}", self.pos_offset, self.pos_scale, self.val_offset, self.val_scale, self.clamp, self.clamp_neg, self.clamp_pos, self.time_anim, self.gs_inv)
    }
    /// Upstream computeCoefficients(input, tempIn1, tempIn2).
    pub fn compute_coefficients(input: &mut RealGrid, temp_in1: &mut RealGrid, temp_in2: &mut RealGrid) {
        let (sx, sy, sz, is3) = (input.get_size_x(), input.get_size_y(), input.get_size_z(), input.is_3d());
        let n3 = input.len();
        for v in temp_in1.data_mut().iter_mut() { *v = 0.0; }
        for v in temp_in2.data_mut().iter_mut() { *v = 0.0; }
        for iz in 0..sz {
            for iy in 0..sy {
                let base = (iz * sx * sy + iy * sx) as usize;
                let src: Vec<Real> = input.data()[base..base + sx as usize].to_vec();
                let mut down = vec![0.0f32; sx as usize];
                downsample_neumann_at(&src, 0, &mut down, sx, 1);
                let mut up = vec![0.0f32; sx as usize];
                upsample_neumann_at(&down, 0, &mut up, sx, 1);
                temp_in1.data_mut()[base..base + sx as usize].copy_from_slice(&down);
                temp_in2.data_mut()[base..base + sx as usize].copy_from_slice(&up);
            }
        }
        for iz in 0..sz {
            for ix in 0..sx {
                let base = (iz * sx * sy + ix) as usize;
                let stride = sx as usize;
                let mut src = vec![0.0f32; sy as usize];
                for j in 0..sy as usize { src[j] = temp_in2.data_mut()[base + j * stride]; }
                let mut down = vec![0.0f32; sy as usize];
                downsample_neumann_at(&src, 0, &mut down, sy, 1);
                let mut up = vec![0.0f32; sy as usize];
                upsample_neumann_at(&down, 0, &mut up, sy, 1);
                for j in 0..sy as usize {
                    temp_in1.data_mut()[base + j * stride] = down[j];
                    temp_in2.data_mut()[base + j * stride] = up[j];
                }
            }
        }
        if is3 {
            for iy in 0..sy {
                for ix in 0..sx {
                    let base = (iy * sx + ix) as usize;
                    let stride = (sx * sy) as usize;
                    let mut src = vec![0.0f32; sz as usize];
                    for k in 0..sz as usize { src[k] = temp_in2.data_mut()[base + k * stride]; }
                    let mut down = vec![0.0f32; sz as usize];
                    downsample_neumann_at(&src, 0, &mut down, sz, 1);
                    let mut up = vec![0.0f32; sz as usize];
                    upsample_neumann_at(&down, 0, &mut up, sz, 1);
                    for k in 0..sz as usize {
                        temp_in1.data_mut()[base + k * stride] = down[k];
                        temp_in2.data_mut()[base + k * stride] = up[k];
                    }
                }
            }
        }
        for i in 0..n3 {
            let residual = input.data()[i] - temp_in2.data_mut()[i];
            temp_in1.data_mut()[i] = residual.abs().sqrt();
        }
        let smoothing = if is3 { 1.0 / 6.0 } else { 1.0 / 4.0 };
        let t13: Vec<Real> = temp_in1.data().to_vec();
        for (i, j, k) in kernel::for_ijk_bnd(sx, sy, sz, is3, 1) {
            let idx = (k * sx * sy + j * sx + i) as usize;
            let mut res = t13[idx - 1] + t13[idx + 1] + t13[idx - sx as usize] + t13[idx + sx as usize];
            if is3 {
                res += t13[idx - (sx * sy) as usize] + t13[idx + (sx * sy) as usize];
            }
            input.set(i, j, k, res * smoothing);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn noise_eval() {
        let zero = vec![0.0f32; N3];
        assert_eq!(w_noise(Vec3::new(10.3, 20.7, 5.1), &zero), 0.0);
        assert_eq!(w_noise_vec(Vec3::new(1.0, 2.0, 3.0), &zero), Vec3::ZERO);
        let f = WaveletNoiseField::new(Vec3i::new(32, 32, 32), true, 42, false);
        let v = f.evaluate(Vec3::new(16.0, 16.0, 16.0), 0, 0.0, 0.03125);
        assert!(v.is_finite());
        let c = f.evaluate_curl(Vec3::new(16.0, 16.0, 16.0), 0.0, 0.03125);
        assert!(c.is_valid());
        assert!(f.to_string_info().contains("NoiseField"));
    }
    #[test] fn coefficients_constant() {
        let size = Vec3i::new(9, 9, 9);
        let mut input = RealGrid::new(size, true);
        input.set_const(2.0);
        let mut t1 = RealGrid::new(size, true);
        let mut t2 = RealGrid::new(size, true);
        WaveletNoiseField::compute_coefficients(&mut input, &mut t1, &mut t2);
        for v in input.data().iter() { assert!(v.is_finite()); }
        let center = input[(4, 4, 4)];
        assert!(center.abs() < 1.0, "constant residual should be ~0, got {center}");
    }
}