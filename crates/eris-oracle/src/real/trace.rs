//! Capturing `-Ztrace-macros` output: rustc reports every `macro_rules!`/`macro` expansion as a note, with the
//! pretty-printed input and output token trees. A wrapping emitter keeps those and forwards everything else.

use std::sync::{Arc, Mutex};

use rustc_errors::annotate_snippet_emitter_writer::AnnotateSnippetEmitter;
use rustc_errors::emitter::{Emitter, stderr_destination};
use rustc_errors::{DiagInner, DiagMessage};
use rustc_interface::interface;
use rustc_session::config::ErrorOutputType;
use rustc_span::Span;
use rustc_span::source_map::SourceMap;

/// One traced expansion.
#[derive(Clone, Debug)]
pub struct Traced {
    pub span: Span,
    /// The macro name as the note prints it.
    pub name: String,
    /// The output token trees, as rustc pretty-prints them (`None` if expansion failed).
    pub output: Option<String>,
}

pub type Shared = Arc<Mutex<Vec<Traced>>>;

struct TraceEmitter {
    inner: Box<dyn Emitter + rustc_data_structures::sync::DynSend>,
    notes: Shared,
}

fn text(m: &(DiagMessage, rustc_errors::Style)) -> String {
    match &m.0 {
        DiagMessage::Str(s) | DiagMessage::Inline(s) => s.to_string(),
    }
}

impl Emitter for TraceEmitter {
    fn emit_diagnostic(&mut self, diag: DiagInner) {
        let is_trace = diag.messages.first().map(text).as_deref() == Some("trace_macro");
        if !is_trace {
            return self.inner.emit_diagnostic(diag);
        }
        let span = diag.span.primary_span().unwrap_or(rustc_span::DUMMY_SP);
        let mut notes = self.notes.lock().unwrap();
        let mut pending: Option<String> = None;
        for c in &diag.children {
            let Some(m) = c.messages.first() else { continue };
            let t = text(m);
            if let Some(rest) = t.strip_prefix("expanding `") {
                if let Some(name) = pending.take() {
                    notes.push(Traced { span, name, output: None });
                }
                pending = Some(rest.split("! {").next().unwrap_or(rest).to_string());
            } else if let Some(rest) = t.strip_prefix("to `") {
                let out = rest.strip_suffix('`').unwrap_or(rest).to_string();
                notes.push(Traced { span, name: pending.take().unwrap_or_default(), output: Some(out) });
            }
        }
        if let Some(name) = pending {
            notes.push(Traced { span, name, output: None });
        }
    }

    fn source_map(&self) -> Option<&SourceMap> {
        self.inner.source_map()
    }
}

/// Turns on `-Ztrace-macros` and installs the capturing emitter; returns the shared note list.
pub fn install(config: &mut interface::Config) -> Shared {
    config.opts.unstable_opts.trace_macros = true;
    let notes: Shared = Arc::default();
    let shared = notes.clone();
    let color = match config.opts.error_format {
        ErrorOutputType::HumanReadable { color_config, .. } | ErrorOutputType::Json { color_config, .. } => {
            color_config
        }
    };
    config.psess_created = Some(Box::new(move |psess| {
        let sm = psess.clone_source_map();
        let inner = AnnotateSnippetEmitter::new(stderr_destination(color)).sm(Some(sm));
        psess.dcx().set_emitter(Box::new(TraceEmitter { inner: Box::new(inner), notes: shared }));
    }));
    notes
}
