//! Port of upstream source/timing.h + timing.cpp.
//!
//! Upstream TimingData is a singleton taking FluidSolver* (only used for
//! getName() in stop()). This port is an owned struct and takes the parent
//! solver name directly ("" when there is none); FluidSolver itself is
//! ported later (roadmap step 12) and will pass its name here.
//! The Python Timings wrapper class is deferred to the pwrapper phase.

use crate::general::{Error, MuTime};
use std::collections::BTreeMap;
use std::io::Write as _;

/// Upstream TimingSet (protected member of TimingData).
#[derive(Debug, Clone)]
pub struct TimingSet {
    pub cur: MuTime,
    pub total: MuTime,
    pub num: i32,
    pub updated: bool,
    pub solver: String,
}
impl TimingSet {
    pub fn new() -> Self { Self { cur: MuTime::cleared(), total: MuTime::cleared(), num: 0, updated: false, solver: String::new() } }
}
impl Default for TimingSet { fn default() -> Self { Self::new() } }

/// Upstream class TimingData. BTreeMap mirrors std::map iteration order.
#[derive(Debug, Clone, Default)]
pub struct TimingData {
    updated: bool,
    num: i32,
    m_plugin_timer: MuTime,
    m_last_plugin: String,
    m_data: BTreeMap<String, Vec<TimingSet>>,
}
impl TimingData {
    pub fn new() -> Self { Self::default() }

    /// Upstream start(FluidSolver*, name): remember plugin, restart timer.
    pub fn start(&mut self, name: &str) {
        self.m_last_plugin = name.to_string();
        self.m_plugin_timer = MuTime::new();
    }

    /// Upstream stop(FluidSolver*, name). parent_name mirrors
    /// parent ? parent->getName() : "" in C++; pass "" for no solver.
    pub fn stop(&mut self, parent_name: &str, name: &str) {
        if self.m_last_plugin == name && name != "FluidSolver::step" {
            self.updated = true;
            let diff = self.m_plugin_timer.update();
            let sets = self.m_data.entry(name.to_string()).or_default();
            for it in sets.iter_mut() {
                if it.solver == parent_name {
                    it.cur += diff;
                    it.updated = true;
                    return;
                }
            }
            let mut s = TimingSet::new();
            s.solver = parent_name.to_string();
            s.cur = diff;
            s.updated = true;
            sets.push(s);
        }
    }

    /// Upstream protected step(): fold cur into total, clear cur.
    fn step(&mut self) {
        if self.updated { self.num += 1; }
        for sets in self.m_data.values_mut() {
            for it in sets.iter_mut() {
                if it.updated { it.total += it.cur; it.num += 1; }
                it.cur.clear();
                it.updated = false;
            }
        }
        self.updated = false;
    }

    /// Upstream print(): formats the report (returned here instead of
    /// printf) and calls step(), exactly as upstream does.
    pub fn print(&mut self) -> String {
        let mut total = MuTime::cleared();
        for sets in self.m_data.values() { for it in sets { total += it.cur; } }
        let mut out = format!("\n-- STEP {:3} ----------------------------\n", self.num);
        for (name, sets) in self.m_data.clone() {
            for it in &sets {
                if !it.updated { continue; }
                let mut label = name.clone();
                if sets.len() > 1 && !it.solver.is_empty() { label += &format!("[{}]", it.solver); }
                out += &format!("[{:4.1}%] {} ({})\n", 100.0 * (it.cur.time as f64) / (total.time as f64), label, it.cur);
            }
        }
        self.step();
        out += "----------------------------------------\n";
        out += &format!("Total : {}\n\n", total);
        out
    }

    /// Upstream saveMean(filename). Faithful port, including upstream order:
    /// step() runs before the per-set lines, so cur is already cleared when
    /// the trailing total is summed (upstream prints a zero total there).
    /// Deviation: total/num with num==0 yields a cleared MuTime instead of
    /// upstream undefined behaviour.
    pub fn save_mean(&mut self, filename: &str) -> Result<(), Error> {
        self.step();
        let mut ofs = std::fs::File::create(filename)
            .map_err(|_| Error::new(format!("can't open {} as timing log", filename)))?;
        writeln!(ofs, "Mean timings of {} steps :\n", self.num).map_err(|e| Error::new(e.to_string()))?;
        let mut total = MuTime::cleared();
        for (name, sets) in self.m_data.clone() {
            for it in &sets {
                total += it.cur;
                let mut label = name.clone();
                if sets.len() > 1 { label += &format!("[{}]", it.solver); }
                let mean = if it.num > 0 { it.total / (it.num as u64) } else { MuTime::cleared() };
                writeln!(ofs, "{} {}", label, mean).map_err(|e| Error::new(e.to_string()))?;
            }
        }
        let mean_total = if self.num > 0 { total / (self.num as u64) } else { MuTime::cleared() };
        writeln!(ofs, "\nTotal : {} (mean {})", total, mean_total).map_err(|e| Error::new(e.to_string()))?;
        Ok(())
    }

    /// Number of finished steps (upstream num, advanced by step()).
    pub fn num_steps(&self) -> i32 { self.num }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn start_stop_and_step() {
        let mut t = TimingData::new();
        t.start("Advect");
        t.stop("", "Advect");
        let sets = &t.m_data["Advect"];
        assert_eq!(sets.len(), 1);
        assert!(sets[0].updated);
        t.stop("", "Other"); // not last plugin: ignored
        assert!(!t.m_data.contains_key("Other"));
        let out = t.print(); // calls step()
        assert!(out.contains("-- STEP   0"), "{out:?}");
        assert!(out.contains("Advect"), "{out:?}");
        assert!(out.contains("Total :"), "{out:?}");
        assert_eq!(t.num_steps(), 1);
        assert_eq!(t.m_data["Advect"][0].num, 1);
        assert!(!t.m_data["Advect"][0].updated);
        assert_eq!(t.m_data["Advect"][0].cur.time, 0);
    }
    #[test] fn fluidsolver_step_ignored_and_two_solvers() {
        let mut t = TimingData::new();
        t.start("FluidSolver::step"); t.stop("s1", "FluidSolver::step");
        assert!(t.m_data.is_empty());
        t.start("Advect"); t.stop("s1", "Advect");
        t.start("Advect"); t.stop("s2", "Advect");
        t.start("Advect"); t.stop("s1", "Advect");
        assert_eq!(t.m_data["Advect"].len(), 2);
        let out = t.print();
        assert!(out.contains("Advect[s1]"), "{out:?}");
        assert!(out.contains("Advect[s2]"), "{out:?}");
    }
    #[test] fn save_mean_file() {
        let mut t = TimingData::new();
        t.start("Advect"); t.stop("", "Advect");
        let path = std::env::temp_dir().join("mantarust_timing_test.log");
        t.save_mean(path.to_str().unwrap()).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(text.starts_with("Mean timings of 1 steps :"), "{text:?}");
        assert!(text.contains("Advect "), "{text:?}");
        assert!(text.contains("Total :"), "{text:?}");
    }
    #[test] fn save_mean_bad_path() {
        let mut t = TimingData::new();
        assert!(t.save_mean("/nonexistent-dir-xyz/t.log").is_err());
    }
}