//! Header pass and body passes on the GPU and the CPU side by side, compared after every pass.

use super::{Gpu, GpuOut, Host, compare};
use concorde_syntax::bodies::Select;
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool};
use concorde_syntax::parse::ParseLimits;

/// How one lockstep run is configured.
#[derive(Clone, Default)]
pub struct Config {
    /// GPU limits of the header pass (`None`: the defaults).
    pub header: Option<ParseLimits>,
    /// `(split_big, chunk)` of the body passes (`None`: the GPU's defaults).
    pub body: Option<(u32, u32)>,
    /// The CPU uses `CpuOptions::coarse()` (arena only is compared, not the unit status words).
    pub coarse: bool,
    /// At most this many body passes (the GPU's `parse_all_bodies` stops at 8).
    pub max_passes: usize,
}

/// Which table entries a body pass parses.
pub enum Choice {
    All,
    Indices(Vec<u32>),
}

pub struct Report {
    pub passes: usize,
    /// The GPU's final result (which the CPU's equals).
    pub last: GpuOut,
}

/// Runs both paths over `h` and compares after the header pass and after every body pass. `choose(pass, entries)`
/// picks what each body pass parses; the run ends when the table is empty or after `cfg.max_passes`. `Ok(None)`: the
/// CPU path declined the input (delimiters matching across files), which the tests count.
pub fn lockstep(
    gpu: &Gpu,
    parser: &CpuParser,
    pool: &Pool,
    h: &Host,
    cfg: &Config,
    choose: &mut dyn FnMut(usize, usize) -> Choice,
) -> Result<Option<Report>, String> {
    let s = gpu.session(h);
    let exact = !cfg.coarse;
    let hdr_opts = if cfg.coarse {
        CpuOptions::coarse()
    } else {
        cfg.header.as_ref().map_or_else(CpuOptions::exact, CpuOptions::from_limits)
    };
    let mut gres = s.headers(cfg.header.clone());
    let mut cpu = match parser.parse(pool, &h.tokens(), &hdr_opts) {
        Ok(c) => c,
        Err(m) if m.contains("across the file boundary") => return Ok(None),
        Err(m) => return Err(m),
    };
    compare(&s.out(&gres), &cpu, exact).map_err(|e| format!("header pass: {e}"))?;
    let mut passes = 0;
    while passes < cfg.max_passes {
        let table = s.table(&gres);
        if table.is_empty() {
            break;
        }
        if cpu.bodies.count != table.len() {
            return Err(format!(
                "pass {passes}: body table has {} entries on the GPU, {} on the CPU",
                table.len(),
                cpu.bodies.count
            ));
        }
        let choice = choose(passes, table.len());
        let lim = s.body_limits(&gres, &table, cfg.body);
        let opts = if cfg.coarse {
            CpuOptions::coarse()
        } else {
            lim.as_ref().map_or_else(CpuOptions::exact, CpuOptions::from_limits)
        };
        let select = match &choice {
            Choice::All => Select::All,
            Choice::Indices(v) => Select::Indices(v),
        };
        gres = s.bodies(gres, &table, select, lim);
        cpu = parser.parse_bodies(pool, &h.tokens(), cpu, select, &opts).map_err(|e| format!("pass {passes}: {e}"))?;
        compare(&s.out(&gres), &cpu, exact).map_err(|e| format!("body pass {passes}: {e}"))?;
        passes += 1;
    }
    Ok(Some(Report { passes, last: s.out(&gres) }))
}
