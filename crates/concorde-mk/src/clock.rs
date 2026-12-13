//! Time on the clock of `GPUStartTime` / `GPUEndTime` (`CLOCK_UPTIME_RAW`), and sample statistics.

unsafe extern "C" {
    fn clock_gettime_nsec_np(clk: libc::clockid_t) -> u64;
}

/// Nanoseconds on `CLOCK_UPTIME_RAW`: the clock Metal's `GPUStartTime` and `GPUEndTime` use (in seconds).
#[inline]
pub fn now_ns() -> u64 {
    // SAFETY: a plain clock read.
    unsafe { clock_gettime_nsec_np(libc::CLOCK_UPTIME_RAW) }
}

/// A Metal GPU time (seconds on `CLOCK_UPTIME_RAW`) in nanoseconds.
pub fn gpu_ns(seconds: f64) -> u64 {
    (seconds * 1e9) as u64
}

/// Spins until `now_ns() >= until`.
pub fn spin_until(until: u64) {
    while now_ns() < until {
        std::hint::spin_loop();
    }
}

/// Samples of one quantity (any unit) and their order statistics.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    v: Vec<f64>,
}

impl Stats {
    pub fn push(&mut self, x: f64) {
        self.v.push(x);
    }

    pub fn len(&self) -> usize {
        self.v.len()
    }

    pub fn is_empty(&self) -> bool {
        self.v.is_empty()
    }

    /// The `q`-quantile (0..=1) by the nearest rank; NaN with no samples.
    pub fn quantile(&self, q: f64) -> f64 {
        if self.v.is_empty() {
            return f64::NAN;
        }
        let mut s = self.v.clone();
        s.sort_by(|a, b| a.total_cmp(b));
        let i = ((q * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1;
        s[i]
    }

    pub fn median(&self) -> f64 {
        self.quantile(0.5)
    }

    pub fn p99(&self) -> f64 {
        self.quantile(0.99)
    }

    pub fn min(&self) -> f64 {
        self.quantile(0.0)
    }

    pub fn max(&self) -> f64 {
        self.quantile(1.0)
    }

    /// `min / median / p90 / p99 / max (n)` with `prec` decimals.
    pub fn line(&self, prec: usize) -> String {
        if self.v.is_empty() {
            return "no samples".to_string();
        }
        format!(
            "min {:.p$} | median {:.p$} | p90 {:.p$} | p99 {:.p$} | max {:.p$}  (n={})",
            self.min(),
            self.median(),
            self.quantile(0.9),
            self.p99(),
            self.max(),
            self.v.len(),
            p = prec
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_by_nearest_rank() {
        let mut s = Stats::default();
        for x in 1..=100 {
            s.push(x as f64);
        }
        assert_eq!(s.median(), 50.0);
        assert_eq!(s.p99(), 99.0);
        assert_eq!(s.min(), 1.0);
        assert_eq!(s.max(), 100.0);
        assert!(Stats::default().median().is_nan());
    }
}
