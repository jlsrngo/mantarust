//! Port of upstream source/general.h + general.cpp.
//!
//! Mapping notes (C++ -> Rust):
//! - throwError/errMsg (throw) -> Error value; assert_msg! panics with the
//!   same message text (upstream file:line suffix kept via file!/line!).
//! - gDebugLevel (mutable global) -> AtomicI32 + debug_level()/set_debug_level().
//! - Template overloads nmod/safeDivide -> NMod/SafeDivide traits (scalars).
//! - MuTime::get() used gettimeofday/QueryPerformanceCounter (ms wall clock);
//!   here SystemTime UNIX_EPOCH millis, same millisecond unit.

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, Sub, SubAssign};
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Upstream typedef long long IndexInt (for indexing large grids).
pub type IndexInt = i64;

/// Upstream class Error : public std::exception.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);
impl Error {
    pub fn new(msg: impl Into<String>) -> Self { Self(msg.into()) }
    /// Upstream throwError suffix: message + newline + "Error raised in FILE:LINE".
    pub fn at(msg: impl Into<String>, file: &str, line: u32) -> Self {
        Self(format!("{}\nError raised in {}:{}", msg.into(), file, line))
    }
}
impl fmt::Display for Error { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{}", self.0) } }
impl std::error::Error for Error {}

static G_DEBUG_LEVEL: AtomicI32 = AtomicI32::new(1);
/// Upstream extern int gDebugLevel (= 1).
pub fn debug_level() -> i32 { G_DEBUG_LEVEL.load(Ordering::SeqCst) }
pub fn set_debug_level(level: i32) { G_DEBUG_LEVEL.store(level, Ordering::SeqCst); }
/// Upstream _chklevel(level=0): gDebugLevel >= level.
pub fn chk_level(level: i32) -> bool { debug_level() >= level }

/// Upstream debMsg macro: print only if _chklevel(level).
#[macro_export]
macro_rules! deb_msg {
    ($level:expr, $($arg:tt)*) => { if $crate::general::chk_level($level) { println!($($arg)*); } };
}
/// Upstream assertMsg(cond,msg) / errMsg(msg) throwing form, as panic.
#[macro_export]
macro_rules! assert_msg {
    ($cond:expr, $($arg:tt)*) => { if !($cond) { panic!("{}\nError raised in {}:{}", format!($($arg)*), file!(), line!()) } };
}

/// Upstream dummy updateQtGui (non-GUI build): no-op.
pub fn update_qt_gui(_full: bool, _frame: i32, _time: f32, _cur_plugin: &str) {}

/// Upstream square(a) = a*a.
pub fn square<T: Copy + Mul<Output = T>>(a: T) -> T { a * a }
/// Upstream cubed(a) = a*a*a.
pub fn cubed<T: Copy + Mul<Output = T>>(a: T) -> T { a * a * a }
/// Upstream clamp(val, vmin, vmax).
pub fn clamp<T: Copy + PartialOrd>(val: T, vmin: T, vmax: T) -> T { if val < vmin { vmin } else if val > vmax { vmax } else { val } }

/// Upstream nmod: negative-safe modulo ((a%b)+b) if remainder < 0.
pub trait NMod: Copy { fn nmod(self, b: Self) -> Self; }
impl NMod for i32 { fn nmod(self, b: Self) -> Self { let c = self % b; if c < 0 { c + b } else { c } } }
impl NMod for f32 { fn nmod(self, b: Self) -> Self { let c = self % b; if c < 0.0 { c + b } else { c } } }
impl NMod for f64 { fn nmod(self, b: Self) -> Self { let c = self % b; if c < 0.0 { c + b } else { c } } }

/// Upstream safeDivide: b ? a/b : a.
pub trait SafeDivide: Copy { fn safe_divide(self, b: Self) -> Self; }
impl SafeDivide for i32 { fn safe_divide(self, b: Self) -> Self { if b != 0 { self / b } else { self } } }
impl SafeDivide for f32 { fn safe_divide(self, b: Self) -> Self { if b != 0.0 { self / b } else { self } } }
impl SafeDivide for f64 { fn safe_divide(self, b: Self) -> Self { if b != 0.0 { self / b } else { self } } }

/// Upstream c_isnan(float).
pub fn c_isnan(c: f32) -> bool { c.is_nan() }
/// f64 counterpart.
pub fn c_isnan_f64(c: f64) -> bool { c.is_nan() }

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Upstream struct MuTime (time in milliseconds, unsigned long).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuTime { pub time: u64 }
impl Default for MuTime { fn default() -> Self { Self::new() } }
impl MuTime {
    /// Upstream default constructor: calls get() (now).
    pub fn new() -> Self { let mut t = Self { time: 0 }; t.get(); t }
    /// Cleared (zero) MuTime, as after clear().
    pub fn cleared() -> Self { Self { time: 0 } }
    pub fn clear(&mut self) { self.time = 0; }
    /// Upstream get(): set to current time in ms.
    pub fn get(&mut self) { self.time = now_ms(); }
    /// Upstream update(): refresh to now, return elapsed since previous value.
    pub fn update(&mut self) -> Self { let old = *self; self.get(); *self - old }
}
impl Sub for MuTime { type Output = Self; fn sub(self, o: Self) -> Self { Self { time: self.time.wrapping_sub(o.time) } } }
impl Add for MuTime { type Output = Self; fn add(self, o: Self) -> Self { Self { time: self.time.wrapping_add(o.time) } } }
impl Div<u64> for MuTime { type Output = Self; fn div(self, a: u64) -> Self { Self { time: self.time / a } } }
impl AddAssign for MuTime { fn add_assign(&mut self, o: Self) { self.time = self.time.wrapping_add(o.time); } }
impl SubAssign for MuTime { fn sub_assign(&mut self, o: Self) { self.time = self.time.wrapping_sub(o.time); } }
impl DivAssign<u64> for MuTime { fn div_assign(&mut self, a: u64) { self.time /= a; } }
impl fmt::Display for MuTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = self.time / (60 * 1000);
        let ss = (self.time / 1000).saturating_sub(ms * 60);
        let ps = (self.time - ss * 1000) as i64;
        if ms > 0 { write!(f, "{}m{}s", ms, ss) }
        else if ps > 0 { write!(f, "{}.{}", ss, if ps < 10 { "0" } else { "" })?; if ps < 100 { write!(f, "0")?; } write!(f, "{}s", ps) }
        else { write!(f, "{}s", ss) }
    }
}

/// Upstream buildInfoString(): "mantaflow <ver> <os> <32/64bit> fp1 ... <git> from <date>".
/// Rust port substitutes crate version + upstream reference commit; precision is fp1 (Real=f32).
pub fn build_info_string() -> String {
    let bits = if usize::BITS == 64 { "64bit" } else { "32bit" };
    format!("mantaflow {} {} {} fp1 4944451", env!("CARGO_PKG_VERSION"), std::env::consts::OS, bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn helpers() {
        assert_eq!(square(3i32), 9); assert_eq!(cubed(2.0f32), 8.0);
        assert_eq!(clamp(5i32, 0, 10), 5); assert_eq!(clamp(-1i32, 0, 10), 0); assert_eq!(clamp(99i32, 0, 10), 10);
        assert_eq!((-1i32).nmod(3), 2); assert_eq!(7i32.nmod(3), 1);
        assert_eq!((-1.0f32).nmod(3.0), 2.0); assert_eq!((-1.0f64).nmod(3.0), 2.0);
        assert_eq!(6i32.safe_divide(2), 3); assert_eq!(6i32.safe_divide(0), 6);
        assert_eq!(6.0f32.safe_divide(0.0), 6.0); assert_eq!(6.0f64.safe_divide(2.0), 3.0);
        assert!(c_isnan(f32::NAN)); assert!(!c_isnan(1.0)); assert!(c_isnan_f64(f64::NAN));
    }
    #[test] fn mutime_display() {
        assert_eq!(format!("{}", MuTime { time: 65_250 }), "1m5s");
        assert_eq!(format!("{}", MuTime { time: 1_500 }), "1.500s");
        assert_eq!(format!("{}", MuTime { time: 1_050 }), "1.050s");
        assert_eq!(format!("{}", MuTime { time: 1_005 }), "1.005s");
        assert_eq!(format!("{}", MuTime { time: 0 }), "0s");
        assert_eq!(format!("{}", MuTime { time: 42_000 }), "42s");
    }
    #[test] fn mutime_arith() {
        let a = MuTime { time: 5000 }; let b = MuTime { time: 2000 };
        assert_eq!((a - b).time, 3000); assert_eq!((a + b).time, 7000); assert_eq!((a / 2).time, 2500);
        let mut c = a; c += b; assert_eq!(c.time, 7000); c -= b; assert_eq!(c.time, 5000); c /= 5; assert_eq!(c.time, 1000); c.clear(); assert_eq!(c.time, 0);
        let mut t = MuTime::new(); let d = t.update(); assert!(d.time < 60_000);
    }
    #[test] fn debug_and_error() {
        assert_eq!(debug_level(), 1); assert!(chk_level(1)); assert!(!chk_level(2));
        set_debug_level(0); assert!(!chk_level(1)); set_debug_level(1);
        let e = Error::at("boom", "general.h", 42); assert_eq!(format!("{}", e), "boom\nError raised in general.h:42");
        deb_msg!(1, "hello"); update_qt_gui(true, 0, 0.0, "");
    }
    #[test] fn build_info() { let s = build_info_string(); assert!(s.contains("fp1"), "{s}"); assert!(s.contains("4944451"), "{s}"); }
    #[test] #[should_panic(expected = "nope")] fn assert_msg_panics() { assert_msg!(false, "nope"); }
}