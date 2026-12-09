//! Short stable labels for HIR nodes, and canonical text for adjustments.

use rustc_hir::{ExprKind, Node, PatKind};
use rustc_middle::ty::adjustment::{Adjust, AutoBorrow, AutoBorrowMutability, DerefAdjustKind, PointerCoercion};

use super::ctx::Cx;

pub fn expr_kind(k: &ExprKind<'_>) -> &'static str {
    use ExprKind::*;
    match k {
        ConstBlock(_) => "const_block",
        Array(_) => "array",
        Call(..) => "call",
        MethodCall(..) => "method_call",
        Use(..) => "use",
        Tup(_) => "tuple",
        Binary(..) => "binary",
        Unary(..) => "unary",
        Lit(_) => "lit",
        Cast(..) => "cast",
        Type(..) => "type_ascription",
        DropTemps(_) => "drop_temps",
        Let(_) => "let",
        If(..) => "if",
        Loop(..) => "loop",
        Match(..) => "match",
        Closure(_) => "closure",
        Block(..) => "block",
        Assign(..) => "assign",
        AssignOp(..) => "assign_op",
        Field(..) => "field",
        Index(..) => "index",
        Path(_) => "path",
        AddrOf(..) => "addr_of",
        Break(..) => "break",
        Continue(_) => "continue",
        Ret(_) => "return",
        Become(_) => "become",
        InlineAsm(_) => "inline_asm",
        OffsetOf(..) => "offset_of",
        Struct(..) => "struct",
        Repeat(..) => "repeat",
        Yield(..) => "yield",
        UnsafeBinderCast(..) => "unsafe_binder_cast",
        Err(_) => "err",
    }
}

pub fn pat_kind(k: &PatKind<'_>) -> &'static str {
    use PatKind::*;
    match k {
        Missing => "missing",
        Wild => "wild",
        Binding(..) => "binding",
        Struct(..) => "struct",
        TupleStruct(..) => "tuple_struct",
        Or(_) => "or",
        Never => "never",
        Tuple(..) => "tuple",
        Box(_) => "box",
        Deref(_) => "deref",
        Ref(..) => "ref",
        Expr(_) => "expr",
        Guard(..) => "guard",
        Range(..) => "range",
        Slice(..) => "slice",
        Err(_) => "err",
    }
}

/// `(tag, kind)` for a node that has a type: `("expr", "call")`, `("pat", "binding")`, ...
pub fn node_label(n: Node<'_>) -> (&'static str, &'static str) {
    match n {
        Node::Expr(e) => ("expr", expr_kind(&e.kind)),
        Node::Pat(p) => ("pat", pat_kind(&p.kind)),
        Node::Item(_) => ("item", "item"),
        Node::LetStmt(_) => ("local", "let"),
        Node::Stmt(_) => ("stmt", "stmt"),
        Node::Block(_) => ("block", "block"),
        Node::Param(_) => ("param", "param"),
        Node::Arm(_) => ("arm", "arm"),
        Node::Ty(_) => ("ty", "ty"),
        Node::PatExpr(_) => ("pat_expr", "pat_expr"),
        Node::ConstArg(_) => ("const_arg", "const_arg"),
        Node::AnonConst(_) => ("anon_const", "anon_const"),
        Node::ConstBlock(_) => ("const_block", "const_block"),
        Node::ExprField(_) => ("expr_field", "expr_field"),
        Node::PatField(_) => ("pat_field", "pat_field"),
        _ => ("node", "other"),
    }
}

fn mutbl(m: rustc_hir::Mutability) -> &'static str {
    if m.is_mut() { "mut" } else { "not" }
}

impl<'tcx> Cx<'tcx> {
    /// One adjustment as `kind->target`, e.g. `deref(overloaded:mut)->str`, `borrow(ref)->&str`, `unsize->[u8]`.
    pub fn adjust_str(&self, a: &rustc_middle::ty::adjustment::Adjustment<'tcx>) -> String {
        let k = match &a.kind {
            Adjust::NeverToAny => "never_to_any".to_string(),
            Adjust::Deref(DerefAdjustKind::Builtin) => "deref(builtin)".into(),
            Adjust::Deref(DerefAdjustKind::Overloaded(o)) => format!("deref(overloaded:{})", mutbl(o.mutbl)),
            Adjust::Deref(DerefAdjustKind::Pin) => "deref(pin)".into(),
            Adjust::Borrow(AutoBorrow::Ref(AutoBorrowMutability::Not)) => "borrow(ref:not)".into(),
            Adjust::Borrow(AutoBorrow::Ref(AutoBorrowMutability::Mut { .. })) => "borrow(ref:mut)".into(),
            Adjust::Borrow(AutoBorrow::RawPtr(m)) => format!("borrow(raw:{})", mutbl(*m)),
            Adjust::Borrow(AutoBorrow::Pin(m)) => format!("borrow(pin:{})", mutbl(*m)),
            Adjust::Pointer(PointerCoercion::ReifyFnPointer(_)) => "reify_fn_pointer".into(),
            Adjust::Pointer(PointerCoercion::UnsafeFnPointer) => "unsafe_fn_pointer".into(),
            Adjust::Pointer(PointerCoercion::ClosureFnPointer(_)) => "closure_fn_pointer".into(),
            Adjust::Pointer(PointerCoercion::MutToConstPointer) => "mut_to_const_pointer".into(),
            Adjust::Pointer(PointerCoercion::ArrayToPointer) => "array_to_pointer".into(),
            Adjust::Pointer(PointerCoercion::Unsize) => "unsize".into(),
            Adjust::GenericReborrow(m) => format!("generic_reborrow({})", mutbl(*m)),
        };
        format!("{k}->{}", self.ty(a.target))
    }
}
