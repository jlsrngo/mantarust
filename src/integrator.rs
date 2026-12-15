//! Port of upstream source/util/integrator.h.
//! The VelKernel template object becomes a closure recomputing the
//! velocity field U(x) on demand (FnMut(&mut [S]) -> Vec<Vec3>).

use crate::general::Error;
use crate::vectorbase::Vec3;

/// Upstream IntegrationMode.
pub const INT_EULER: i32 = 0;
pub const INT_RK2: i32 = 1;
pub const INT_RK4: i32 = 2;

/// Particles/points with a position (upstream kernel arg0 element type).
pub trait ParticleLike {
    fn pos(&self) -> Vec3;
    fn set_pos(&mut self, p: Vec3);
}

/// Upstream integratePointSet(kernel, mode).
pub fn integrate_point_set<S: ParticleLike>(x: &mut [S], mut vel: impl FnMut(&mut [S]) -> Vec<Vec3>, mode: i32) -> Result<(), Error> {
    let n = x.len();
    if mode == INT_EULER {
        let u = vel(x);
        for i in 0..n { let p = x[i].pos() + u[i]; x[i].set_pos(p); }
    } else if mode == INT_RK2 {
        let x0: Vec<Vec3> = x.iter().map(|p| p.pos()).collect();
        let u = vel(x);
        for i in 0..n { let p = x0[i] + 0.5 * u[i]; x[i].set_pos(p); }
        let u = vel(x);
        for i in 0..n { let p = x0[i] + u[i]; x[i].set_pos(p); }
    } else if mode == INT_RK4 {
        let x0: Vec<Vec3> = x.iter().map(|p| p.pos()).collect();
        let u0 = vel(x);
        let mut u_total = u0.clone();
        for i in 0..n { let p = x0[i] + 0.5 * u0[i]; x[i].set_pos(p); }
        let u1 = vel(x);
        for i in 0..n {
            let p = x0[i] + 0.5 * u1[i];
            x[i].set_pos(p);
            u_total[i] += 2.0 * u1[i];
        }
        let u2 = vel(x);
        for i in 0..n {
            let p = x0[i] + u2[i];
            x[i].set_pos(p);
            u_total[i] += 2.0 * u2[i];
        }
        let u3 = vel(x);
        for i in 0..n { let p = x0[i] + (1.0 / 6.0) * (u_total[i] + u3[i]); x[i].set_pos(p); }
    } else {
        return Err(Error::new("unknown integration type"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(Clone, Copy)]
    struct P { p: Vec3 }
    impl ParticleLike for P {
        fn pos(&self) -> Vec3 { self.p }
        fn set_pos(&mut self, p: Vec3) { self.p = p; }
    }
    fn vel(x: &mut [P]) -> Vec<Vec3> { x.iter().map(|p| p.p).collect() }
    #[test] fn euler_rk2_rk4() {
        let mut x = [P { p: Vec3::splat(1.0) }];
        integrate_point_set(&mut x, vel, INT_EULER).unwrap();
        assert!((x[0].p.x - 2.0).abs() < 1e-6);
        let mut x = [P { p: Vec3::splat(1.0) }];
        integrate_point_set(&mut x, vel, INT_RK2).unwrap();
        assert!((x[0].p.x - 2.5).abs() < 1e-6, "{}", x[0].p.x);
        let mut x = [P { p: Vec3::splat(1.0) }];
        integrate_point_set(&mut x, vel, INT_RK4).unwrap();
        assert!((x[0].p.x - 2.7083333).abs() < 1e-5, "{}", x[0].p.x);
        assert!(integrate_point_set(&mut x, vel, 99).is_err());
    }
}