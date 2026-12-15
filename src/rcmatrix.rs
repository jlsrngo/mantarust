//! Port of upstream source/util/rcmatrix.h (Ryoichi Ando / Robert Bridson,
//! required for PD optimizations). Concrete index/value types (i64/Real)
//! instead of the C++ templates (upstream Matrix alias is int/Real).
//! Parallel loops are sequential here. Dynamic-iterator offset misuse
//! panics instead of upstream exit(0).

use crate::vectorbase::{Real, VECTOR_EPSILON};
use std::io::Write as _;

/// Upstream default_expected_none_zeros.
pub const DEFAULT_EXPECTED_NONE_ZEROS: i64 = 7;

/// Upstream RowEntry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RowEntry {
    pub index: Vec<i64>,
    pub value: Vec<Real>,
}

/// Upstream template<class N,T> struct RCMatrix (concrete i64/Real here).
#[derive(Debug, Clone)]
pub struct RcMatrix {
    pub n: i64,
    pub expected_none_zeros: i64,
    pub matrix: Vec<Option<RowEntry>>,
    pub offsets: Vec<i64>,
}
impl Default for RcMatrix {
    fn default() -> Self { Self { n: 0, expected_none_zeros: DEFAULT_EXPECTED_NONE_ZEROS, matrix: Vec::new(), offsets: Vec::new() } }
}
impl RcMatrix {
    pub fn new() -> Self { Self::default() }
    pub fn with_size(size: i64, expected_none_zeros: i64) -> Self {
        let mut m = Self { n: 0, expected_none_zeros: if expected_none_zeros == 0 { DEFAULT_EXPECTED_NONE_ZEROS } else { expected_none_zeros }, matrix: Vec::new(), offsets: Vec::new() };
        m.resize(size, 0);
        m
    }
    pub fn clear(&mut self) {
        for i in 0..self.n as usize {
            self.dealloc_row(i as i64);
            if !self.offsets.is_empty() && i < self.offsets.len() { self.offsets[i] = 0; }
        }
    }
    pub fn empty(&self, i: i64) -> bool { self.matrix[i as usize].is_none() }
    pub fn row_nonzero_size(&self, i: i64) -> i64 {
        match &self.matrix[i as usize] { None => 0, Some(r) => r.index.len() as i64 }
    }
    pub fn resize(&mut self, size: i64, expected_none_zeros: i64) {
        let expected = if expected_none_zeros == 0 { self.expected_none_zeros } else { expected_none_zeros };
        self.expected_none_zeros = expected;
        if self.n > size {
            let start = if size != 0 { size - 1 } else { 0 };
            for i in start..self.n { self.dealloc_row(i); }
            self.matrix.resize(size.max(0) as usize, None);
        } else if self.n < size {
            self.matrix.resize(size as usize, None);
            for i in self.n..size {
                if !self.offsets.is_empty() && (i as usize) < self.offsets.len() { self.offsets[i as usize] = 0; }
            }
        }
        self.n = size;
    }
    pub fn alloc_row(&mut self, i: i64) {
        assert!(i < self.n);
        let iu = i as usize;
        if self.matrix[iu].is_none() {
            self.matrix[iu] = Some(RowEntry::default());
            if !self.offsets.is_empty() && iu < self.offsets.len() { self.offsets[iu] = 0; }
        }
    }
    pub fn dealloc_row(&mut self, i: i64) {
        assert!(i < self.n);
        let iu = i as usize;
        if self.matrix[iu].is_some() {
            self.matrix[iu] = None;
            if !self.offsets.is_empty() && iu < self.offsets.len() { self.offsets[iu] = 0; }
        }
    }
    fn offset_of(&self, i: i64) -> i64 {
        if self.offsets.is_empty() { 0 } else { self.offsets[i as usize] }
    }
    /// Upstream operator()(i,j).
    pub fn get(&self, i: i64, j: i64) -> Real {
        assert!(i < self.n);
        let mut it = self.row_begin(i, 0);
        while it.valid() {
            if it.index() == j { return it.value(); }
            it.next_k();
        }
        0.0
    }
    pub fn add_to_element_checked(&mut self, i: i64, j: i64, val: Real) {
        if i < 0 || j < 0 || i >= self.n || j >= self.n { return; }
        self.add_to_element(i, j, val);
    }
    fn check_no_offset(&self, i: i64) {
        assert!(self.offsets.is_empty() || self.offsets[i as usize] == 0);
    }
    pub fn add_to_element(&mut self, i: i64, j: i64, increment: Real) {
        if increment.abs() > VECTOR_EPSILON {
            assert!(i < self.n);
            self.check_no_offset(i);
            self.alloc_row(i);
            let row = self.matrix[i as usize].as_mut().unwrap();
            for k in 0..row.index.len() {
                if row.index[k] == j { row.value[k] += increment; return; }
                else if row.index[k] > j {
                    row.index.insert(k, j);
                    row.value.insert(k, increment);
                    return;
                }
            }
            row.index.push(j);
            row.value.push(increment);
        }
    }
    pub fn set_element(&mut self, i: i64, j: i64, v: Real) {
        if v.abs() > VECTOR_EPSILON {
            assert!(i < self.n);
            self.check_no_offset(i);
            self.alloc_row(i);
            let row = self.matrix[i as usize].as_mut().unwrap();
            for k in 0..row.index.len() {
                if row.index[k] == j { row.value[k] = v; return; }
                else if row.index[k] > j {
                    row.index.insert(k, j);
                    row.value.insert(k, v);
                    return;
                }
            }
            row.index.push(j);
            row.value.push(v);
        }
    }
    /// Upstream fix_element: j must be the biggest column, no duplication check.
    pub fn fix_element(&mut self, i: i64, j: i64, v: Real) {
        if v.abs() > VECTOR_EPSILON {
            assert!(i < self.n);
            self.check_no_offset(i);
            self.alloc_row(i);
            let row = self.matrix[i as usize].as_mut().unwrap();
            row.index.push(j);
            row.value.push(v);
        }
    }
    /// Upstream trim_zero_entries(e) -> deleted count.
    pub fn trim_zero_entries(&mut self, e: Real) -> i64 {
        let mut deleted = vec![0i64; self.n.max(0) as usize];
        for i in 0..self.n {
            let iu = i as usize;
            if let Some(row) = &mut self.matrix[iu] {
                let len = row.index.len() as i64;
                let mut head = 0usize;
                for k in 0..row.index.len() {
                    if row.value[k].abs() > e {
                        row.index[head] = row.index[k];
                        row.value[head] = row.value[k];
                        head += 1;
                    }
                }
                if head as i64 != len {
                    row.index.truncate(head);
                    row.value.truncate(head);
                    deleted[iu] = len - head as i64;
                }
                if self.offsets.is_empty() && head == 0 {
                    self.matrix[iu] = None;
                }
            }
        }
        deleted.iter().sum()
    }
    pub fn remove_reference(&mut self, i: i64) {
        let iu = i as usize;
        if !self.offsets.is_empty() && self.offsets[iu] != 0 && self.matrix[iu].is_some() {
            let mut row = self.matrix[iu].clone().unwrap();
            for idx in row.index.iter_mut() { *idx += self.offsets[iu]; }
            self.matrix[iu] = Some(row);
            self.offsets[iu] = 0;
        }
    }
    pub fn remove_row(&mut self, i: i64) { self.dealloc_row(i); }
    pub fn is_symmetric(&self, e: Real) -> bool {
        for i in 0..self.n {
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                let (idx, val) = (it.index(), it.value());
                if val.abs() > e {
                    let mut found = false;
                    let mut jt = self.row_begin(idx, 0);
                    while jt.valid() {
                        if jt.index() == i {
                            found = true;
                            if (val - jt.value()).abs() > e { return false; }
                            break;
                        }
                        jt.next_k();
                    }
                    if !found { return false; }
                }
                it.next_k();
            }
        }
        true
    }
    /// Upstream expand().
    pub fn expand(&mut self) {
        if self.offsets.is_empty() { return; }
        for i in 1..self.n {
            let iu = i as usize;
            if self.offsets[iu] != 0 {
                if let Some(mut row) = self.matrix[iu].clone() {
                    for idx in row.index.iter_mut() { *idx += self.offsets[iu]; }
                    self.matrix[iu] = Some(row);
                }
            }
        }
        self.offsets.clear();
    }
    pub fn column(&self, i: i64) -> i64 {
        if self.empty(i) { 0 } else { self.row_begin(i, self.row_nonzero_size(i) - 1).index() }
    }
    /// Upstream getColumnSize (empty rows contribute 1 upstream; kept).
    pub fn get_column_size(&self) -> i64 {
        let mut max_column = 0i64;
        for i in 0..self.n {
            let mut mc = 0i64;
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                mc = mc.max(it.index());
                it.next_k();
            }
            max_column = max_column.max(mc + 1);
        }
        max_column
    }
    pub fn get_nonzero_size(&self) -> i64 {
        (0..self.n).map(|i| self.row_nonzero_size(i)).sum()
    }
    pub fn row_begin(&self, n: i64, k: i64) -> RcIterator<'_> {
        let offset = self.offset_of(n);
        RcIterator { entry: self.matrix[n as usize].as_ref(), k: k as usize, offset }
    }
    pub fn dynamic_row_begin(&mut self, n: i64, k: i64) -> RcDynamicIterator<'_> {
        let offset = self.offset_of(n);
        if offset != 0 {
            panic!("Dynamic iterator is not allowed for referenced rows.");
        }
        if self.matrix[n as usize].is_none() { self.matrix[n as usize] = Some(RowEntry::default()); }
        RcDynamicIterator { entry: self.matrix[n as usize].as_mut().unwrap(), k: k as usize, offset }
    }
    pub fn transpose(&self, rowsize: i64, expected_none_zeros: i64) -> RcMatrix {
        let rowsize = if rowsize == 0 { self.get_column_size() } else { rowsize };
        let mut result = RcMatrix::with_size(rowsize, expected_none_zeros);
        for i in 0..self.n {
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                result.fix_element(it.index(), i, it.value());
                it.next_k();
            }
        }
        result
    }
    pub fn get_ktk(&self) -> RcMatrix {
        let m = self.transpose(0, self.expected_none_zeros);
        let mut result = RcMatrix::with_size(self.n, self.expected_none_zeros);
        for i in 0..result.n {
            let mut ita = m.row_begin(i, 0);
            while ita.valid() {
                let (j, a) = (ita.index(), ita.value());
                assert!(j < self.n);
                if a.abs() > VECTOR_EPSILON {
                    let mut itb = self.row_begin(j, 0);
                    while itb.valid() {
                        let v = itb.value() * a;
                        if v.abs() > VECTOR_EPSILON { result.add_to_element(i, itb.index(), v); }
                        itb.next_k();
                    }
                }
                ita.next_k();
            }
        }
        result
    }
    pub fn mul_mat(&self, m: &RcMatrix) -> RcMatrix {
        let mut result = RcMatrix::with_size(self.n, self.expected_none_zeros);
        for i in 0..result.n {
            let mut ita = self.row_begin(i, 0);
            while ita.valid() {
                let (j, a) = (ita.index(), ita.value());
                assert!(j < m.n);
                if a.abs() > VECTOR_EPSILON {
                    let mut itb = m.row_begin(j, 0);
                    while itb.valid() {
                        let v = itb.value() * a;
                        if v.abs() > VECTOR_EPSILON { result.add_to_element(i, itb.index(), v); }
                        itb.next_k();
                    }
                }
                ita.next_k();
            }
        }
        result
    }
    pub fn sqrt_mat(&self) -> RcMatrix {
        let mut result = RcMatrix::with_size(self.n, self.expected_none_zeros);
        for i in 0..self.n {
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                result.set_element(i, it.index(), it.value().sqrt());
                it.next_k();
            }
        }
        result
    }
    pub fn mul_scalar(&self, k: f64) -> RcMatrix {
        let mut result = RcMatrix::with_size(self.n, self.expected_none_zeros);
        for i in 0..self.n {
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                result.add_to_element(i, it.index(), (it.value() as f64 * k) as Real);
                it.next_k();
            }
        }
        result
    }
    fn apply_kernel_impl(&self, kernel: &RcMatrix, nx: i64, ny: i64, kcols: i64, krows: i64) -> RcMatrix {
        let mut result = RcMatrix::with_size(self.n, self.expected_none_zeros);
        let (kcx, kcy) = (kcols / 2, krows / 2);
        for i in 0..result.n {
            if i >= nx { break; }
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                let j = it.index();
                if j >= ny { break; }
                for mm_r in 0..krows {
                    let mm = krows - 1 - mm_r;
                    for nn_c in 0..kcols {
                        let nn = kcols - 1 - nn_c;
                        let ii = i + (mm_r - kcy);
                        let jj = j + (nn_c - kcx);
                        if ii >= 0 && ii < nx && jj >= 0 && jj < ny {
                            let v = self.get(ii, jj) * kernel.get(mm, nn);
                            result.add_to_element(i, j, v);
                        }
                    }
                }
                it.next_k();
            }
        }
        result
    }
    pub fn apply_kernel(&self, kernel: &RcMatrix, nx: i64, ny: i64) -> RcMatrix {
        self.apply_kernel_impl(kernel, nx, ny, kernel.n, kernel.n)
    }
    pub fn apply_horizontal_kernel(&self, kernel: &RcMatrix, nx: i64, ny: i64) -> RcMatrix {
        self.apply_kernel_impl(kernel, nx, ny, kernel.n, 1)
    }
    pub fn apply_vertical_kernel(&self, kernel: &RcMatrix, nx: i64, ny: i64) -> RcMatrix {
        self.apply_kernel_impl(kernel, nx, ny, 1, kernel.n)
    }
    pub fn apply_separable_kernel(&self, kh: &RcMatrix, kv: &RcMatrix, nx: i64, ny: i64) -> RcMatrix {
        self.apply_horizontal_kernel(kh, nx, ny).apply_vertical_kernel(kv, nx, ny)
    }
    pub fn apply_separable_kernel_twice(&self, kh: &RcMatrix, kv: &RcMatrix, nx: i64, ny: i64) -> RcMatrix {
        self.apply_separable_kernel(kh, kv, nx, ny).apply_separable_kernel(kh, kv, nx, ny)
    }
    pub fn mul_vec(&self, rhs: &[Real]) -> Vec<Real> {
        let mut result = vec![0.0; self.n.max(0) as usize];
        self.multiply(rhs, &mut result);
        result
    }
    pub fn multiply(&self, rhs: &[Real], result: &mut Vec<Real>) {
        result.resize(self.n.max(0) as usize, 0.0);
        for i in 0..self.n {
            let mut nv = 0.0f32;
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                let j = it.index();
                assert!((j as usize) < rhs.len());
                nv += rhs[j as usize] * it.value();
                it.next_k();
            }
            result[i as usize] = nv;
        }
    }
    pub fn add(&mut self, m: &RcMatrix) {
        if m.n > self.n { self.resize(m.n, 0); }
        for i in 0..m.n {
            let mut it = m.row_begin(i, 0);
            while it.valid() {
                self.add_to_element(i, it.index(), it.value());
                it.next_k();
            }
        }
    }
    pub fn sub(&mut self, m: &RcMatrix) {
        if m.n > self.n { self.resize(m.n, 0); }
        for i in 0..m.n {
            let mut it = m.row_begin(i, 0);
            while it.valid() {
                self.add_to_element(i, it.index(), -it.value());
                it.next_k();
            }
        }
    }
    pub fn add_mat(&self, m: &RcMatrix) -> RcMatrix { let mut a = self.clone(); a.add(m); a }
    pub fn sub_mat(&self, m: &RcMatrix) -> RcMatrix { let mut a = self.clone(); a.sub(m); a }
    pub fn replace(&mut self, m: &RcMatrix, row_ind: i64, col_ind: i64) {
        if m.n > self.n { self.resize(m.n, 0); }
        for i in 0..m.n {
            let mut it = m.row_begin(i, 0);
            while it.valid() {
                self.set_element(i + row_ind, it.index() + col_ind, it.value());
                it.next_k();
            }
        }
    }
    pub fn max_residual(&self, lhs: &[Real], rhs: &[Real]) -> Real {
        let r = self.mul_vec(lhs);
        let mut mr = 0.0f32;
        for i in 0..rhs.len() {
            if !self.empty(i as i64) { mr = mr.max((r[i] - rhs[i]).abs()); }
        }
        mr
    }
    pub fn residual_vector(&self, lhs: &[Real], rhs: &[Real]) -> Vec<Real> {
        let mut result = self.mul_vec(lhs);
        assert_eq!(result.len(), rhs.len());
        for i in 0..result.len() { result[i] = (result[i] - rhs[i]).abs(); }
        result
    }
    pub fn norm_inf_val(&self) -> Real {
        let mut result = 0.0f32;
        for i in 0..self.n {
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                result = result.max(it.value().abs());
                it.next_k();
            }
        }
        result
    }
    pub fn norm_l2_sqr(&self) -> Real {
        let mut result = 0.0f32;
        for i in 0..self.n {
            let mut it = self.row_begin(i, 0);
            while it.valid() {
                result += it.value() * it.value();
                it.next_k();
            }
        }
        result
    }
    /// Upstream write_matlab (returns the string instead of streaming).
    pub fn write_matlab_string(&self, rows: u32, columns: u32, name: &str) -> String {
        let mut out = format!("{}=sparse([", name);
        for i in 0..self.n {
            if let Some(row) = &self.matrix[i as usize] {
                for _ in 0..row.index.len() { out += &format!("{} ", i + 1); }
            }
        }
        out += "],...\n  [";
        for i in 0..self.n {
            if let Some(row) = &self.matrix[i as usize] {
                for idx in row.index.iter() {
                    out += &format!("{} ", idx + self.offset_of(i) + 1);
                }
            }
        }
        out += "],...\n  [";
        for i in 0..self.n {
            if let Some(row) = &self.matrix[i as usize] {
                for v in row.value.iter() { out += &format!("{} ", v); }
            }
        }
        out += &format!("], {}, {});\n", rows, columns);
        out
    }
    pub fn export_matlab(&self, filename: &str, name: &str) -> Result<(), crate::general::Error> {
        let text = self.write_matlab_string(self.n as u32, self.get_column_size() as u32, name);
        let mut f = std::fs::File::create(filename).map_err(|e| crate::general::Error::new(e.to_string()))?;
        f.write_all(text.as_bytes()).map_err(|e| crate::general::Error::new(e.to_string()))
    }
    /// Upstream print_readable (returns the string instead of cout).
    pub fn print_readable_string(&self, name: &str, print_nonzero: bool) -> String {
        let mut out = format!("{} \n", name);
        for i in 0..self.n {
            for j in 0..self.n {
                let v = self.get(i, j);
                if print_nonzero {
                    if v == 0.0 { out += "  ."; continue; }
                } else if v == 0.0 { continue; }
                if v >= 0.0 { out += " "; }
                out += &format!(" {}", v);
            }
            out += " \n";
        }
        out
    }
}
impl std::ops::Add<&RcMatrix> for RcMatrix {
    type Output = RcMatrix;
    fn add(self, m: &RcMatrix) -> RcMatrix { self.add_mat(m) }
}
impl std::ops::Sub<&RcMatrix> for RcMatrix {
    type Output = RcMatrix;
    fn sub(self, m: &RcMatrix) -> RcMatrix { self.sub_mat(m) }
}
impl std::ops::Mul<&[Real]> for RcMatrix {
    type Output = Vec<Real>;
    fn mul(self, rhs: &[Real]) -> Vec<Real> { self.mul_vec(rhs) }
}

/// Upstream iterator over a row.
pub struct RcIterator<'a> {
    entry: Option<&'a RowEntry>,
    k: usize,
    offset: i64,
}
impl<'a> RcIterator<'a> {
    pub fn valid(&self) -> bool { self.entry.map(|e| self.k < e.index.len()).unwrap_or(false) }
    pub fn next_k(&mut self) { self.k += 1; }
    pub fn value(&self) -> Real { self.entry.unwrap().value[self.k] }
    pub fn index(&self) -> i64 { self.entry.unwrap().index[self.k] + self.offset }
    pub fn index_raw(&self) -> i64 { self.entry.unwrap().index[self.k] }
    pub fn size(&self) -> i64 { self.entry.map(|e| e.index.len()).unwrap_or(0) as i64 }
}
/// Upstream DynamicIterator.
pub struct RcDynamicIterator<'a> {
    entry: &'a mut RowEntry,
    k: usize,
    offset: i64,
}
impl<'a> RcDynamicIterator<'a> {
    pub fn valid(&self) -> bool { self.k < self.entry.index.len() }
    pub fn next_k(&mut self) { self.k += 1; }
    pub fn value(&self) -> Real { self.entry.value[self.k] }
    pub fn index(&self) -> i64 { self.entry.index[self.k] + self.offset }
    pub fn set_value(&mut self, v: Real) { self.entry.value[self.k] = v; }
    pub fn set_index(&mut self, idx: i64) { self.entry.index[self.k] = idx; }
}

/// Upstream operator*(diagonal vector, matrix).
pub fn diag_mul(diagonal: &[Real], a: &RcMatrix) -> RcMatrix {
    let mut result = a.clone();
    for row in 0..result.n {
        let mut it = result.dynamic_row_begin(row, 0);
        while it.valid() {
            let v = it.value() * diagonal[row as usize];
            it.set_value(v);
            it.next_k();
        }
    }
    result
}

/// Upstream template<class N,T> struct RCFixedMatrix (concrete i64/Real).
#[derive(Debug, Clone, Default)]
pub struct RcFixedMatrix {
    pub rowstart: Vec<i64>,
    pub index: Vec<i64>,
    pub value: Vec<Real>,
    pub n: i64,
    pub max_rowlength: i64,
}
impl RcFixedMatrix {
    pub fn new() -> Self { Self::default() }
    pub fn from_rc_matrix(matrix: &RcMatrix) -> Self {
        let n = matrix.n;
        let mut rowstart = vec![0i64; (n + 1).max(0) as usize];
        let mut max_rowlength = 0i64;
        for i in 0..n {
            let sz = matrix.row_nonzero_size(i);
            rowstart[(i + 1) as usize] = rowstart[i as usize] + sz;
            max_rowlength = max_rowlength.max(sz);
        }
        let total = rowstart[n as usize] as usize;
        let mut value = vec![0.0f32; total];
        let mut index = vec![0i64; total];
        let mut j = 0usize;
        for i in 0..n {
            let mut it = matrix.row_begin(i, 0);
            while it.valid() {
                value[j] = it.value();
                index[j] = it.index();
                j += 1;
                it.next_k();
            }
        }
        Self { rowstart, index, value, n, max_rowlength }
    }
    pub fn row_begin(&self, n: i64) -> FixedIterator<'_> {
        FixedIterator { index_array: &self.index, value_array: &self.value, k: self.rowstart[n as usize] as usize, start: self.rowstart[n as usize] as usize, end: self.rowstart[(n + 1) as usize] as usize }
    }
    pub fn mul_vec(&self, rhs: &[Real]) -> Vec<Real> {
        let mut result = vec![0.0; self.n.max(0) as usize];
        self.multiply(rhs, &mut result);
        result
    }
    pub fn multiply(&self, rhs: &[Real], result: &mut Vec<Real>) {
        result.resize(self.n.max(0) as usize, 0.0);
        for i in 0..self.n {
            let mut nv = 0.0f32;
            let mut it = self.row_begin(i);
            while it.valid() {
                let j = it.index();
                assert!((j as usize) < rhs.len());
                nv += rhs[j as usize] * it.value();
                it.next_k();
            }
            result[i as usize] = nv;
        }
    }
    pub fn mul_fixed(&self, m: &RcFixedMatrix) -> RcMatrix {
        let mut result = RcMatrix::with_size(self.n, self.max_rowlength);
        for i in 0..self.n {
            let mut ita = self.row_begin(i);
            while ita.valid() {
                let (j, a) = (ita.index(), ita.value());
                assert!(j < m.n);
                if a.abs() > VECTOR_EPSILON {
                    let mut itb = m.row_begin(j);
                    while itb.valid() {
                        result.add_to_element(i, itb.index(), itb.value() * a);
                        itb.next_k();
                    }
                }
                ita.next_k();
            }
        }
        result
    }
    pub fn to_rc_matrix(&self) -> RcMatrix {
        let mut result = RcMatrix::with_size(self.n, 0);
        for i in 0..self.n {
            let start = self.rowstart[i as usize] as usize;
            let len = (self.rowstart[(i + 1) as usize] - self.rowstart[i as usize]) as usize;
            result.matrix[i as usize] = Some(RowEntry {
                index: self.index[start..start + len].to_vec(),
                value: self.value[start..start + len].to_vec(),
            });
        }
        result
    }
}
/// Upstream RCFixedMatrix::Iterator.
pub struct FixedIterator<'a> {
    index_array: &'a [i64],
    value_array: &'a [Real],
    k: usize,
    start: usize,
    end: usize,
}
impl<'a> FixedIterator<'a> {
    pub fn valid(&self) -> bool { self.k < self.end }
    pub fn next_k(&mut self) { self.k += 1; }
    pub fn value(&self) -> Real { self.value_array[self.k] }
    pub fn index(&self) -> i64 { self.index_array[self.k] }
    pub fn size(&self) -> i64 { (self.end - self.start) as i64 }
}

/// Upstream typedef RCMatrix<int,Real> Matrix.
pub type Matrix = RcMatrix;
/// Upstream typedef RCFixedMatrix<int,Real> FixedMatrix.
pub type FixedMatrix = RcFixedMatrix;

#[cfg(test)]
mod tests {
    use super::*;
    fn lap() -> RcMatrix {
        let mut m = RcMatrix::with_size(3, 7);
        m.set_element(0, 0, 2.0); m.set_element(0, 1, -1.0);
        m.set_element(1, 0, -1.0); m.set_element(1, 1, 2.0); m.set_element(1, 2, -1.0);
        m.set_element(2, 1, -1.0); m.set_element(2, 2, 2.0);
        m
    }
    #[test] fn build_get_mul() {
        let m = lap();
        assert_eq!(m.get(0, 1), -1.0);
        assert_eq!(m.get(0, 2), 0.0);
        assert_eq!(m.get_nonzero_size(), 7);
        assert_eq!(m.mul_vec(&[1.0, 1.0, 1.0]), vec![1.0, 0.0, 1.0]);
        assert!(m.is_symmetric(VECTOR_EPSILON));
        let t = m.transpose(0, 7);
        assert_eq!(t.get(1, 0), -1.0);
        let ktk = m.get_ktk();
        assert!(ktk.is_symmetric(VECTOR_EPSILON));
        let prod = m.mul_mat(&m);
        assert_eq!(prod.get(0, 0), 5.0);
        assert_eq!(m.norm_inf_val(), 2.0);
        assert_eq!(m.norm_l2_sqr(), 16.0); // 3*4 diag + 4*1 off-diag
        let mut asym = lap();
        asym.set_element(0, 1, -3.0);
        assert!(!asym.is_symmetric(VECTOR_EPSILON));
    }
    #[test] fn ops_and_trim() {
        let mut m = lap();
        m.add_to_element(0, 2, 0.5);
        assert_eq!(m.get(0, 2), 0.5);
        m.set_element(0, 2, 0.0);
        assert_eq!(m.get(0, 2), 0.5);
        let deleted = m.trim_zero_entries(VECTOR_EPSILON);
        assert_eq!(deleted, 0);
        m.add_to_element(0, 2, -0.5);
        let deleted = m.trim_zero_entries(0.1);
        assert_eq!(deleted, 1);
        assert_eq!(m.get(0, 2), 0.0);
        let s = m.sqrt_mat();
        assert!((s.get(0, 0) - 2.0f32.sqrt()).abs() < 1e-6);
        let d = diag_mul(&[2.0, 1.0, 1.0], &lap());
        assert_eq!(d.get(0, 0), 4.0);
        assert!(m.write_matlab_string(3, 3, "A").contains("sparse"));
        assert!(m.print_readable_string("A", true).contains("2"));
        assert_eq!(m.max_residual(&[1.0, 0.0, 0.0], &[2.0, -1.0, 0.0]), 0.0);
    }
    #[test] fn kernels_and_fixed() {
        let m = lap();
        let mut ident = RcMatrix::with_size(3, 7);
        ident.set_element(1, 1, 1.0);
        let applied = m.apply_kernel(&ident, 3, 3);
        assert_eq!(applied.get(1, 1), 2.0);
        let fixed = RcFixedMatrix::from_rc_matrix(&m);
        assert_eq!(fixed.max_rowlength, 3);
        assert_eq!(fixed.mul_vec(&[1.0, 1.0, 1.0]), vec![1.0, 0.0, 1.0]);
        let back = fixed.to_rc_matrix();
        assert_eq!(back.get(1, 2), -1.0);
        let prod = fixed.mul_fixed(&fixed);
        assert_eq!(prod.get(0, 0), 5.0);
        let scaled = m.mul_scalar(2.0);
        assert_eq!(scaled.get(0, 0), 4.0);
    }
}