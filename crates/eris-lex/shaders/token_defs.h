// Token contract shared by eris-lex and every stage that reads its output. The Rust mirror is
// `src/token.rs` and `src/sym.rs`; `tests/header_sync.rs` fails if the two drift apart.
// Plain #defines so the header can be pasted in front of any library's source.
#ifndef ERIS_TOKEN_DEFS_H
#define ERIS_TOKEN_DEFS_H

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
#define SYM_FIRST_DYNAMIC 60u

#endif
