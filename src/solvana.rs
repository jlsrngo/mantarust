//! Port of upstream source/util/solvana.h.
//! Upstream is MATLAB-generated code solving the overdetermined system
//! [e1 e2 e3; 1 1 1] x = (g1,g2,g3,0) in the least-squares sense.
//! This port solves the same normal equations (3x3, f64) directly
//! instead of expanding the generated expression (documented deviation).

/// Upstream SolveOverconstraint34: least-squares solution of
/// rows (e1x,e2x,e3x), (e1y,e2y,e3y), (e1z,e2z,e3z), (1,1,1) = (g1,g2,g3,0).
pub fn solve_overconstraint34(
    e1x: f32, e1y: f32, e1z: f32,
    e2x: f32, e2y: f32, e2z: f32,
    e3x: f32, e3y: f32, e3z: f32,
    g1: f32, g2: f32, g3: f32,
) -> (f32, f32, f32) {
    // M columns are e1,e2,e3 plus the all-ones constraint row.
    let cols: [[f64; 4]; 3] = [
        [e1x as f64, e1y as f64, e1z as f64, 1.0],
        [e2x as f64, e2y as f64, e2z as f64, 1.0],
        [e3x as f64, e3y as f64, e3z as f64, 1.0],
    ];
    let rhs = [g1 as f64, g2 as f64, g3 as f64, 0.0];
    // Normal equations A = M^T M (3x3), b = M^T rhs.
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = cols[i].iter().zip(cols[j].iter()).map(|(x, y)| x * y).sum();
        }
        b[i] = cols[i].iter().zip(rhs.iter()).map(|(x, y)| x * y).sum();
    }
    // Gaussian elimination with partial pivoting.
    let mut m = [[0.0f64; 4]; 3];
    for i in 0..3 { m[i] = [a[i][0], a[i][1], a[i][2], b[i]]; }
    for col in 0..3 {
        let mut piv = col;
        for r in col + 1..3 {
            if m[r][col].abs() > m[piv][col].abs() { piv = r; }
        }
        if piv != col { m.swap(col, piv); }
        let d = m[col][col];
        if d.abs() < 1e-300 { continue; }
        for r in 0..3 {
            if r == col { continue; }
            let f = m[r][col] / d;
            for c in col..4 { let v = m[col][c] * f; m[r][c] -= v; }
        }
    }
    let inv = |i: usize| if m[i][i].abs() > 0.0 { m[i][3] / m[i][i] } else { 0.0 };
    (inv(0) as f32, inv(1) as f32, inv(2) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn exact_solution() {
        // columns e1,e2,e3; true x=(1,2,-3) (sum zero), g = first 3 rows of M*x
        let (e1, e2, e3) = ((1.0f32, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 10.0));
        let xt = (1.0f64, 2.0, -3.0);
        let g1 = (e1.0 as f64 * xt.0 + e2.0 as f64 * xt.1 + e3.0 as f64 * xt.2) as f32;
        let g2 = (e1.1 as f64 * xt.0 + e2.1 as f64 * xt.1 + e3.1 as f64 * xt.2) as f32;
        let g3 = (e1.2 as f64 * xt.0 + e2.2 as f64 * xt.1 + e3.2 as f64 * xt.2) as f32;
        let (x1, x2, x3) = solve_overconstraint34(e1.0, e1.1, e1.2, e2.0, e2.1, e2.2, e3.0, e3.1, e3.2, g1, g2, g3);
        assert!((x1 - 1.0).abs() < 1e-4 && (x2 - 2.0).abs() < 1e-4 && (x3 + 3.0).abs() < 1e-4, "{x1} {x2} {x3}");
        // degenerate zero input -> zero output (no panic)
        let z = solve_overconstraint34(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert!(z.0.is_finite() && z.1.is_finite() && z.2.is_finite());
    }
}