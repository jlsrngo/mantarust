//! Port of upstream source/util/randomstream.h (MTRand MT19937 +
//! RandomStream wrapper). Based on Matsumoto/Nishimura/Cokus/Wagner.
//! Default seeding uses SystemTime nanos + a process counter instead of
//! /dev/urandom + time()/clock() hash (documented deviation).

use crate::vectorbase::{normalize, Real, Vec3};
use std::sync::atomic::{AtomicU32, Ordering};

const N: usize = 624;
const M: usize = 397;
const SAVE_LEN: usize = N + 1;

/// Upstream class MTRand.
pub struct MtRand {
    state: [u32; N],
    p_next: usize,
    left: i32,
}
/// Output state size (upstream SAVE).
pub const MT_SAVE_LEN: usize = SAVE_LEN;

impl MtRand {
    pub fn new_seeded(one_seed: u32) -> Self {
        let mut m = Self { state: [0; N], p_next: 0, left: 0 };
        m.seed(one_seed);
        m
    }
    pub fn new_seeded_array(big_seed: &[u32]) -> Self {
        let mut m = Self { state: [0; N], p_next: 0, left: 0 };
        m.seed_array(big_seed);
        m
    }
    /// Upstream MTRand() auto-seed (SystemTime hash, see module doc).
    pub fn new_auto() -> Self {
        static DIFFER: AtomicU32 = AtomicU32::new(0);
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        let d = DIFFER.fetch_add(1, Ordering::SeqCst);
        Self::new_seeded(((now >> 32) as u32) ^ (now as u32) ^ d.wrapping_mul(0x9e3779b9))
    }
    pub fn seed(&mut self, one_seed: u32) {
        self.initialize(one_seed);
        self.reload();
    }
    pub fn seed_array(&mut self, big_seed: &[u32]) {
        self.initialize(19650218);
        let seed_len = big_seed.len().max(1);
        let mut i = 1usize;
        let mut j = 0usize;
        let k = N.max(seed_len);
        for _ in 0..k {
            let prev = self.state[i - 1];
            self.state[i] ^= (prev ^ (prev >> 30)).wrapping_mul(1664525);
            self.state[i] = self.state[i].wrapping_add(big_seed[j % seed_len].wrapping_add(j as u32));
            i += 1; j += 1;
            if i >= N { self.state[0] = self.state[N - 1]; i = 1; }
            if j >= seed_len { j = 0; }
        }
        let mut kk = N - 1;
        while kk > 0 {
            let prev = self.state[i - 1];
            self.state[i] ^= (prev ^ (prev >> 30)).wrapping_mul(1566083941);
            self.state[i] = self.state[i].wrapping_sub(i as u32);
            i += 1;
            if i >= N { self.state[0] = self.state[N - 1]; i = 1; }
            kk -= 1;
        }
        self.state[0] = 0x80000000;
        self.reload();
    }
    fn initialize(&mut self, intseed: u32) {
        self.state[0] = intseed & 0xffffffff;
        for i in 1..N {
            let r = self.state[i - 1];
            self.state[i] = 1812433253u32.wrapping_mul(r ^ (r >> 30)).wrapping_add(i as u32) & 0xffffffff;
        }
    }
    fn hi_bit(u: u32) -> u32 { u & 0x80000000 }
    fn lo_bit(u: u32) -> u32 { u & 0x00000001 }
    fn lo_bits(u: u32) -> u32 { u & 0x7fffffff }
    fn mix_bits(u: u32, v: u32) -> u32 { Self::hi_bit(u) | Self::lo_bits(v) }
    fn twist(m: u32, s0: u32, s1: u32) -> u32 {
        m ^ (Self::mix_bits(s0, s1) >> 1) ^ (Self::lo_bit(s1).wrapping_neg() & 0x9908b0df)
    }
    fn reload(&mut self) {
        for i in 0..N - M {
            let v = Self::twist(self.state[i + M], self.state[i], self.state[i + 1]);
            self.state[i] = v;
        }
        for i in N - M..N - 1 {
            let v = Self::twist(self.state[i + M - N], self.state[i], self.state[i + 1]);
            self.state[i] = v;
        }
        let v = Self::twist(self.state[M - 1], self.state[N - 1], self.state[0]);
        self.state[N - 1] = v;
        self.left = N as i32;
        self.p_next = 0;
    }
    pub fn rand_int(&mut self) -> u32 {
        if self.left == 0 { self.reload(); }
        self.left -= 1;
        let mut s1 = self.state[self.p_next];
        self.p_next += 1;
        s1 ^= s1 >> 11;
        s1 ^= (s1 << 7) & 0x9d2c5680;
        s1 ^= (s1 << 15) & 0xefc60000;
        s1 ^ (s1 >> 18)
    }
    pub fn rand(&mut self) -> f64 { self.rand_int() as f64 * (1.0 / 4294967295.0) }
    pub fn rand_n(&mut self, n: f64) -> f64 { self.rand() * n }
    pub fn rand_exc(&mut self) -> f64 { self.rand_int() as f64 * (1.0 / 4294967296.0) }
    pub fn rand_exc_n(&mut self, n: f64) -> f64 { self.rand_exc() * n }
    pub fn rand_dbl_exc(&mut self) -> f64 { (self.rand_int() as f64 + 0.5) * (1.0 / 4294967296.0) }
    pub fn rand_dbl_exc_n(&mut self, n: f64) -> f64 { self.rand_dbl_exc() * n }
    pub fn rand53(&mut self) -> f64 {
        let a = (self.rand_int() >> 5) as f64;
        let b = (self.rand_int() >> 6) as f64;
        (a * 67108864.0 + b) * (1.0 / 9007199254740992.0)
    }
    pub fn rand_int_n(&mut self, n: u32) -> u32 {
        let mut used = n;
        used |= used >> 1;
        used |= used >> 2;
        used |= used >> 4;
        used |= used >> 8;
        used |= used >> 16;
        loop {
            let i = self.rand_int() & used;
            if i <= n { return i; }
        }
    }
    pub fn rand_norm(&mut self, mean: f64, variance: f64) -> f64 {
        let r = (-2.0 * (1.0 - self.rand_dbl_exc()).ln()).sqrt() * variance;
        let phi = 2.0 * 3.14159265358979323846 * self.rand_exc();
        mean + r * phi.cos()
    }
    pub fn save(&self, out: &mut [u32; SAVE_LEN]) {
        out[..N].copy_from_slice(&self.state);
        out[N] = self.left as u32;
    }
    pub fn load(&mut self, arr: &[u32; SAVE_LEN]) {
        self.state.copy_from_slice(&arr[..N]);
        self.left = arr[N] as i32;
        self.p_next = N - self.left as usize;
    }
}

/// Upstream class RandomStream (simple MTRand interface).
pub struct RandomStream { mtr: MtRand }
impl RandomStream {
    pub fn new(seed: i64) -> Self { Self { mtr: MtRand::new_seeded(seed as u32) } }
    pub fn get_double(&mut self) -> f64 { self.mtr.rand() }
    pub fn get_float(&mut self) -> f32 { self.mtr.rand() as f32 }
    pub fn get_float_range(&mut self, min: f32, max: f32) -> f32 { self.mtr.rand_n((max - min) as f64) as f32 + min }
    pub fn get_rand_norm(&mut self, mean: f32, var: f32) -> f32 { self.mtr.rand_norm(mean as f64, var as f64) as f32 }
    /// Upstream getReal() (float precision build).
    pub fn get_real(&mut self) -> Real { self.get_float() }
    pub fn get_vec3(&mut self) -> Vec3 {
        let (a, b, c) = (self.get_real(), self.get_real(), self.get_real());
        Vec3::new(a, b, c)
    }
    pub fn get_vec3_norm(&mut self) -> Vec3 {
        let mut a = self.get_vec3();
        normalize(&mut a);
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn mt19937_reference() {
        let mut m = MtRand::new_seeded(5489);
        assert_eq!(m.rand_int(), 3499211612);
        let mut a = MtRand::new_seeded(42);
        let mut b = MtRand::new_seeded(42);
        for _ in 0..100 { assert_eq!(a.rand_int(), b.rand_int()); }
        let mut c = MtRand::new_seeded(7);
        for _ in 0..1000 { let v = c.rand(); assert!(v >= 0.0 && v <= 1.0); }
        let mut d = MtRand::new_seeded(1);
        for _ in 0..100 { assert!(d.rand_int_n(10) <= 10); }
        let mut e = MtRand::new_seeded(2);
        let v = e.rand53();
        assert!(v >= 0.0 && v < 1.0);
        assert!(e.rand_norm(0.0, 1.0).is_finite());
    }
    #[test] fn array_seed_save_load_stream() {
        let mut a = MtRand::new_seeded_array(&[1, 2, 3, 4]);
        let mut b = MtRand::new_seeded_array(&[1, 2, 3, 4]);
        assert_eq!(a.rand_int(), b.rand_int());
        let mut m = MtRand::new_seeded(123);
        for _ in 0..10 { m.rand_int(); }
        let mut saved = [0u32; SAVE_LEN];
        m.save(&mut saved);
        let expect: Vec<u32> = (0..5).map(|_| m.rand_int()).collect();
        let mut m2 = MtRand::new_seeded(999);
        m2.load(&saved);
        let got: Vec<u32> = (0..5).map(|_| m2.rand_int()).collect();
        assert_eq!(expect, got);
        let mut rs = RandomStream::new(3123984);
        for _ in 0..100 {
            let v = rs.get_real();
            assert!(v >= 0.0 && v <= 1.0);
            let p = rs.get_vec3();
            assert!(p.x >= 0.0 && p.x <= 1.0 && p.y >= 0.0 && p.y <= 1.0 && p.z >= 0.0 && p.z <= 1.0);
        }
    }
}