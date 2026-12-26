// Token contract shared by concorde-lex and every stage that reads its output. The Rust mirror is
// `src/token.rs` and `src/sym.rs`; `tests/header_sync.rs` fails if the two drift apart.
// Plain #defines so the header can be pasted in front of any library's source.
#ifndef CONCORDE_TOKEN_DEFS_H
#define CONCORDE_TOKEN_DEFS_H

// TokenKind (u8 in the `kind` buffer).
#define TK_IDENT 0u
#define TK_LIFETIME 1u
#define TK_LIT_INT 2u
#define TK_LIT_FLOAT 3u
#define TK_LIT_CHAR 4u
#define TK_LIT_BYTE 5u
#define TK_LIT_STR 6u
#define TK_LIT_BYTE_STR 7u
#define TK_LIT_C_STR 8u
#define TK_LIT_RAW_STR 9u
#define TK_LIT_RAW_BYTE_STR 10u
#define TK_LIT_RAW_C_STR 11u
#define TK_PUNCT 12u
#define TK_OPEN_PAREN 13u
#define TK_CLOSE_PAREN 14u
#define TK_OPEN_BRACKET 15u
#define TK_CLOSE_BRACKET 16u
#define TK_OPEN_BRACE 17u
#define TK_CLOSE_BRACE 18u
#define TK_DOC_COMMENT 19u
#define TK_ERROR 20u
#define TK_COUNT 21u

// Bits of the `flags` byte.
#define TF_JOINT     1u  // punct immediately followed by another punct
#define TF_RAW       2u  // raw identifier r#foo or raw lifetime 'r#foo
#define TF_DOC_INNER 4u  // doc comment is inner (//! or /*!)
#define TF_DOC_BLOCK 8u  // doc comment is a block comment
#define TF_WEAK      32u // async/await/dyn/try in 2015, gen before 2024: an identifier (bit 4 is the expander's)

// `aux` of a literal without a suffix.
#define NO_SYM 0xFFFFFFFFu

// `aux` of an Error token.
#define LEX_ERR_UNKNOWN_CHAR         1u   // a character that starts no token
#define LEX_ERR_UNTERM_BLOCK_COMMENT 2u
#define LEX_ERR_UNTERM_STR           3u   // "..." b"..." c"..." without closing quote
#define LEX_ERR_UNTERM_CHAR          4u   // '...' b'...' without closing quote
#define LEX_ERR_UNTERM_RAW_STR       5u   // no terminator with the right number of hashes
#define LEX_ERR_RAW_BAD_START        6u   // r#x or r##y: hashes not followed by a quote
#define LEX_ERR_RAW_TOO_MANY_HASHES  7u   // more than 255 hashes
#define LEX_ERR_EMPTY_INT            8u   // 0x 0b 0o without digits
#define LEX_ERR_EMPTY_EXPONENT       9u   // 1e 1.0e+
#define LEX_ERR_BAD_DIGIT            10u  // digit out of range for base 2 or 8
#define LEX_ERR_NONDECIMAL_FLOAT     11u  // 0x1.0 0b1e3
#define LEX_ERR_BAD_LIFETIME         12u  // '1 or an emoji in a lifetime
#define LEX_ERR_BAD_IDENT            13u  // emoji in an identifier

// Pre-seeded symbol ids (see src/sym.rs).
#define SYM_KW_AS 0u
#define SYM_KW_ASYNC 1u
#define SYM_KW_AWAIT 2u
#define SYM_KW_BREAK 3u
#define SYM_KW_CONST 4u
#define SYM_KW_CONTINUE 5u
#define SYM_KW_CRATE 6u
#define SYM_KW_DYN 7u
#define SYM_KW_ELSE 8u
#define SYM_KW_ENUM 9u
#define SYM_KW_EXTERN 10u
#define SYM_KW_FALSE 11u
#define SYM_KW_FN 12u
#define SYM_KW_FOR 13u
#define SYM_KW_IF 14u
#define SYM_KW_IMPL 15u
#define SYM_KW_IN 16u
#define SYM_KW_LET 17u
#define SYM_KW_LOOP 18u
#define SYM_KW_MATCH 19u
#define SYM_KW_MOD 20u
#define SYM_KW_MOVE 21u
#define SYM_KW_MUT 22u
#define SYM_KW_PUB 23u
#define SYM_KW_REF 24u
#define SYM_KW_RETURN 25u
#define SYM_KW_SELF_LOWER 26u
#define SYM_KW_SELF_UPPER 27u
#define SYM_KW_STATIC 28u
#define SYM_KW_STRUCT 29u
#define SYM_KW_SUPER 30u
#define SYM_KW_TRAIT 31u
#define SYM_KW_TRUE 32u
#define SYM_KW_TYPE 33u
#define SYM_KW_UNSAFE 34u
#define SYM_KW_USE 35u
#define SYM_KW_WHERE 36u
#define SYM_KW_WHILE 37u
#define SYM_KW_ABSTRACT 38u
#define SYM_KW_BECOME 39u
#define SYM_KW_BOX 40u
#define SYM_KW_DO 41u
#define SYM_KW_FINAL 42u
#define SYM_KW_GEN 43u
#define SYM_KW_MACRO 44u
#define SYM_KW_OVERRIDE 45u
#define SYM_KW_PRIV 46u
#define SYM_KW_TRY 47u
#define SYM_KW_TYPEOF 48u
#define SYM_KW_UNSIZED 49u
#define SYM_KW_VIRTUAL 50u
#define SYM_KW_YIELD 51u
#define SYM_UNDERSCORE 52u
#define SYM_MACRO_RULES 53u
#define SYM_RAW 54u
#define SYM_SAFE 55u
#define SYM_UNION 56u
#define SYM_AUTO 57u
#define SYM_DEFAULT 58u
#define SYM_BUILTIN 59u
#define SYM_S_STD 60u
#define SYM_S_CORE 61u
#define SYM_S_PRELUDE 62u
#define SYM_S_RUST_2015 63u
#define SYM_S_RUST_2018 64u
#define SYM_S_RUST_2021 65u
#define SYM_S_RUST_2024 66u
#define SYM_S_I8 67u
#define SYM_S_I16 68u
#define SYM_S_I32 69u
#define SYM_S_I64 70u
#define SYM_S_I128 71u
#define SYM_S_ISIZE 72u
#define SYM_S_U8 73u
#define SYM_S_U16 74u
#define SYM_S_U32 75u
#define SYM_S_U64 76u
#define SYM_S_U128 77u
#define SYM_S_USIZE 78u
#define SYM_S_F16 79u
#define SYM_S_F32 80u
#define SYM_S_F64 81u
#define SYM_S_F128 82u
#define SYM_S_BOOL 83u
#define SYM_S_CHAR 84u
#define SYM_S_STR 85u
#define SYM_S_MACRO_EXPORT 86u
#define SYM_S_MACRO_USE 87u
#define SYM_S_PRELUDE_IMPORT 88u
#define SYM_S_NON_EXHAUSTIVE 89u
#define SYM_S_NO_IMPLICIT_PRELUDE 90u
#define SYM_S_RUSTC_BUILTIN_MACRO 91u
#define SYM_S_DOLLAR_CRATE 92u
#define SYM_S_CFG 93u
#define SYM_S_CFG_ATTR 94u
#define SYM_S_DERIVE 95u
#define SYM_S_PATH 96u
#define SYM_S_REPR 97u
#define SYM_S_TEST 98u
#define SYM_S_INLINE 99u
#define SYM_S_NO_MANGLE 100u
#define SYM_S_DOC 101u
#define SYM_S_ALLOW 102u
#define SYM_S_OUTPUT 103u
#define SYM_S_LANG 104u
#define SYM_S_RUSTC_INTRINSIC 105u
#define SYM_S_RUSTC_ALLOW_INCOHERENT_IMPL 106u
#define SYM_S_RUSTC_NOUNWIND 107u
#define SYM_S_RUSTC_INHERIT_OVERFLOW_CHECKS 108u
#define SYM_S_RUSTC_LEGACY_CONST_GENERICS 109u
#define SYM_S_RUSTC_RESERVATION_IMPL 110u
#define SYM_S_RUSTC_COMPTIME 111u
#define SYM_S_TARGET_FEATURE 112u
#define SYM_S_RUSTC_HAS_INCOHERENT_INHERENT_IMPLS 113u
#define SYM_S_RUSTC_COINDUCTIVE 114u
#define SYM_S_RUSTC_PAREN_SUGAR 115u
#define SYM_S_RUSTC_DENY_EXPLICIT_IMPL 116u
#define SYM_S_RUSTC_DYN_INCOMPATIBLE_TRAIT 117u
#define SYM_S_RUSTC_SPECIALIZATION_TRAIT 118u
#define SYM_S_RUSTC_UNSAFE_SPECIALIZATION_MARKER 119u
#define SYM_S_RUSTC_LAYOUT_SCALAR_VALID_RANGE_START 120u
#define SYM_S_RUSTC_LAYOUT_SCALAR_VALID_RANGE_END 121u
#define SYM_S_RUSTC_NONNULL_OPTIMIZATION_GUARANTEED 122u
#define SYM_S_RUSTC_SKIP_DURING_METHOD_DISPATCH 123u
#define SYM_S_RUSTC_MUST_IMPLEMENT_ONE_OF 124u
#define SYM_S_RUSTC_INTRINSIC_CONST_STABLE_INDIRECT 125u
#define SYM_S_RUSTC_FORCE_INLINE 126u
#define SYM_S_RUSTC_INSIGNIFICANT_DTOR 127u
#define SYM_S_RUSTC_STD_INTERNAL_SYMBOL 128u
#define SYM_S_RUSTC_DO_NOT_CONST_CHECK 129u
#define SYM_S_RUSTC_NEVER_RETURNS_NULL_PTR 130u
#define SYM_S_RUSTC_MAIN 131u
#define SYM_S_RUSTC_PASS_BY_VALUE 132u
#define SYM_S_RUSTC_DIAGNOSTIC_ITEM 133u
#define SYM_S_RUSTC_NON_CONST_TRAIT_METHOD 134u
#define SYM_S_REUSE 135u
#define SYM_S_PIN 136u
#define SYM_S_K 137u
#define SYM_FIRST_DYNAMIC 138u

#endif
