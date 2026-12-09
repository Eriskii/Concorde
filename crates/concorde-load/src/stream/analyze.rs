//! The passes over a parsed file: cfg stripping of the header arena, the `strip` marks, and the check of the walk
//! on tokens against the arena's.

use super::StreamError;
use super::check::{Shape, atomic_u8};
use super::file::Work;
use super::worker::FileResult;
use crate::arena::ArenaView;
use crate::found::Found;
use crate::passes::{self, PassCx};
use crate::toks::NONE;
use crate::walk::{FileCx as WalkFile, Level};
use concorde_syntax::cpu::{FileParse, FileTrees};
use std::sync::atomic::Ordering;

impl Work<'_> {
    /// The passes over the header arena (cfg stripping, marks) and the check of the walk on tokens against the
    /// arena's; returns what the tables need.
    #[inline(never)]
    pub(super) fn analyze(
        &self,
        sig: &Shape,
        candidates: &[u32],
        clean: bool,
        trees: &FileTrees,
        parsed: FileParse,
    ) -> Result<FileResult, StreamError> {
        let (sh, job, n, m) = (self.sh, self.job, self.buf.n, self.buf.m);
        // SAFETY: the arrays hold `m` entries; the marks are only touched atomically from here on.
        let a = unsafe {
            ArenaView {
                head: self.buf.head(),
                parent: self.buf.parent(),
                size: self.buf.size(),
                tok_lo: self.buf.tok_lo(),
                tok_hi: self.buf.tok_hi(),
                payload: self.buf.payload(),
                mark: atomic_u8(self.buf.mark, m),
            }
        };
        let ends = passes::file_node_ends(&a, &[0, n as u32]);
        let cx = PassCx {
            t: self.t,
            a,
            known: &sh.known,
            strip: self.strip,
            file_tok: &[0, n as u32],
            file_node_end: &ends,
            sets: &[self.set],
            cfg_errors: &self.cfg_errors,
        };
        passes::dead_pass(&cx, 0, m);
        let lv = Level { a, ..self.level() };
        let wf = WalkFile { lv: &lv, crate_id: job.crate_id, set: self.set };
        let mut found2 = Found::default();
        let root = ends[0] > 0;
        if root && !a.is_dead(0) {
            wf.items(0, &self.cur, &mut found2);
        }
        // SAFETY: the classes hold `n` entries and are not written any more.
        passes::strip_marks(&cx, unsafe { self.buf.class() });
        let sites2 = passes::include_sites(&cx, candidates, &|_| job.path.clone());
        let sig2 = Shape::of(&found2, self.used(&sites2));
        if clean && !sig.same(&sig2) {
            return Err(StreamError::Mismatch(format!(
                "walk on tokens and on the arena disagree in {}: {}",
                job.path.display(),
                sig.describe_diff(&sig2)
            )));
        }
        let mut diags = Vec::new();
        if trees.err != NONE {
            diags.push((trees.err, "unmatched or mismatched delimiter".to_string()));
        }
        diags.extend(parsed.error);
        diags.sort_by_key(|d| d.0);
        Ok(FileResult {
            idx: job.idx,
            tb: 0,
            nb: 0,
            n: n as u32,
            m: m as u32,
            err: trees.err,
            root,
            mod_nodes: found2.mods.iter().map(|x| x.decl_node).collect(),
            branches: found2.branches,
            diags,
            cfg_errors: self.cfg_errors.load(Ordering::Relaxed) + found2.cfg_errors,
            doc_skipped: if sh.opts.doc_includes { 0 } else { sites2.iter().filter(|s| s.1.doc).count() as u32 },
            span: (0, 0),
        })
    }
}
