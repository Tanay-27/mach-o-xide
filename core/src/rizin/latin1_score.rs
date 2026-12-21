//! Pair weights for judging whether consecutive characters look like text
//! (used for IBM037/EBCDIC string detection). Derived clean-room by fitting
//! to observed string-scan output with an integer solver; see
//! cleanroom-specs/LATIN1_SCORE_DERIVATION.md. Rows: class of the first
//! character, columns: class of the second (other, space, digit, upper,
//! lower, Latin-1 letter, punctuation). The "other" row and column are never
//! reached (only printable characters are scored).

pub(crate) const LATIN1_SCORE: [u8; 49] = [
     0,  0,  0,  0,  0,  0,  0,
     0,  1,  6,  6,  6,  1,  3,
     0,  6, 12,  6,  6,  1,  3,
     0,  6,  6, 18,  9,  1,  3,
     0,  6,  6,  9, 18,  1,  3,
     0,  1,  1,  1,  1,  1,  1,
     0,  3,  3,  3,  3,  1,  3,
];
