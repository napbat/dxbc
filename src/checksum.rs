//! The checksum of a container: the 16-byte digest that `fxc` and `dxc`
//! store in the header (bytes 4 to 20).
//!
//! The digest is a modified MD5 over the bytes after the digest field, from
//! offset 20 to the end of the container. The MD5 block function is the
//! standard one. The last block differs: it holds the length in bits in its
//! first word and `(bits >> 2) | 1` in its last word, in place of the MD5
//! length at its end.

use crate::container::{DIGEST_END, MAGIC};
use crate::error::ContainerError;
use crate::util::leading_magic;

/// Per-round left-rotation amounts (standard MD5).
#[rustfmt::skip]
const S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

/// Per-round additive constants (standard MD5: floor(2^32 * abs(sin(i+1)))).
#[rustfmt::skip]
const K: [u32; 64] = [
    0xd76a_a478, 0xe8c7_b756, 0x2420_70db, 0xc1bd_ceee,
    0xf57c_0faf, 0x4787_c62a, 0xa830_4613, 0xfd46_9501,
    0x6980_98d8, 0x8b44_f7af, 0xffff_5bb1, 0x895c_d7be,
    0x6b90_1122, 0xfd98_7193, 0xa679_438e, 0x49b4_0821,
    0xf61e_2562, 0xc040_b340, 0x265e_5a51, 0xe9b6_c7aa,
    0xd62f_105d, 0x0244_1453, 0xd8a1_e681, 0xe7d3_fbc8,
    0x21e1_cde6, 0xc337_07d6, 0xf4d5_0d87, 0x455a_14ed,
    0xa9e3_e905, 0xfcef_a3f8, 0x676f_02d9, 0x8d2a_4c8a,
    0xfffa_3942, 0x8771_f681, 0x6d9d_6122, 0xfde5_380c,
    0xa4be_ea44, 0x4bde_cfa9, 0xf6bb_4b60, 0xbebf_bc70,
    0x289b_7ec6, 0xeaa1_27fa, 0xd4ef_3085, 0x0488_1d05,
    0xd9d4_d039, 0xe6db_99e5, 0x1fa2_7cf8, 0xc4ac_5665,
    0xf429_2244, 0x432a_ff97, 0xab94_23a7, 0xfc93_a039,
    0x655b_59c3, 0x8f0c_cc92, 0xffef_f47d, 0x8584_5dd1,
    0x6fa8_7e4f, 0xfe2c_e6e0, 0xa301_4314, 0x4e08_11a1,
    0xf753_7e82, 0xbd3a_f235, 0x2ad7_d2bb, 0xeb86_d391,
];

fn transform(state: &mut [u32; 4], block: &[u8; 64]) {
    let mut message_words = [0u32; 16];
    for (word_index, word) in message_words.iter_mut().enumerate() {
        *word = u32::from_le_bytes([
            block[word_index * 4],
            block[word_index * 4 + 1],
            block[word_index * 4 + 2],
            block[word_index * 4 + 3],
        ]);
    }

    let (mut alpha, mut bravo, mut charlie, mut delta) = (state[0], state[1], state[2], state[3]);
    for round in 0..64 {
        let (mixed, word_index) = if round < 16 {
            ((bravo & charlie) | (!bravo & delta), round)
        } else if round < 32 {
            ((delta & bravo) | (!delta & charlie), (5 * round + 1) % 16)
        } else if round < 48 {
            (bravo ^ charlie ^ delta, (3 * round + 5) % 16)
        } else {
            (charlie ^ (bravo | !delta), (7 * round) % 16)
        };
        let mixed = mixed
            .wrapping_add(alpha)
            .wrapping_add(K[round])
            .wrapping_add(message_words[word_index]);
        alpha = delta;
        delta = charlie;
        charlie = bravo;
        bravo = bravo.wrapping_add(mixed.rotate_left(S[round]));
    }

    state[0] = state[0].wrapping_add(alpha);
    state[1] = state[1].wrapping_add(bravo);
    state[2] = state[2].wrapping_add(charlie);
    state[3] = state[3].wrapping_add(delta);
}

/// Compute the checksum of the container `container`: the digest that
/// belongs in bytes 4 to 20 of its header.
///
/// # Errors
///
/// Returns [`ContainerError::Magic`] when the bytes do not start with
/// `DXBC`, [`ContainerError::Truncated`] when they end inside the digest,
/// and [`ContainerError::TooLarge`] when the container is larger than its
/// 32-bit size field states.
pub fn checksum(container: &[u8]) -> Result<[u8; 16], ContainerError> {
    checksum_of_body(body(container)?)
}

/// Write the checksum of the container `container` into its header, for
/// example after an edit of a chunk.
///
/// # Errors
///
/// Returns the errors of [`checksum`].
pub fn update_checksum(container: &mut [u8]) -> Result<(), ContainerError> {
    let digest = checksum(container)?;
    container[MAGIC.len()..DIGEST_END].copy_from_slice(&digest);
    Ok(())
}

/// Return the bytes of `container` that the checksum covers.
fn body(container: &[u8]) -> Result<&[u8], ContainerError> {
    let found = leading_magic(container);
    if found != MAGIC {
        return Err(ContainerError::Magic { found });
    }
    container
        .get(DIGEST_END..)
        .ok_or(ContainerError::Truncated {
            field: "digest",
            offset: MAGIC.len(),
            len: DIGEST_END - MAGIC.len(),
            available: container.len(),
        })
}

/// Compute the checksum over `data`, the bytes of a container after its
/// digest.
pub(crate) fn checksum_of_body(data: &[u8]) -> Result<[u8; 16], ContainerError> {
    let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    let bit_count = u32::try_from(data.len())
        .map_err(|_| ContainerError::TooLarge {
            field: "container size",
        })?
        .wrapping_mul(8);

    let (blocks, tail) = data.as_chunks::<64>();
    for block in blocks {
        transform(&mut state, block);
    }

    let left = tail.len();
    let marker = ((bit_count >> 2) | 1).to_le_bytes();
    if left >= 56 {
        // No room for the length: a padded block, then a length block.
        let mut block = [0u8; 64];
        block[..left].copy_from_slice(tail);
        block[left] = 0x80;
        transform(&mut state, &block);

        let mut last = [0u8; 64];
        last[0..4].copy_from_slice(&bit_count.to_le_bytes());
        last[60..64].copy_from_slice(&marker);
        transform(&mut state, &last);
    } else {
        // One last block: the length, the data, 0x80, and the marker.
        let mut block = [0u8; 64];
        block[0..4].copy_from_slice(&bit_count.to_le_bytes());
        block[4..4 + left].copy_from_slice(tail);
        block[4 + left] = 0x80;
        block[60..64].copy_from_slice(&marker);
        transform(&mut state, &block);
    }

    let mut out = [0u8; 16];
    for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *bytes = word.to_le_bytes();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{checksum, checksum_of_body, update_checksum};
    use crate::error::ContainerError;

    /// A regression lock of the block function. The fixtures of
    /// `tests/fixtures`, which `fxc` and `dxc` wrote, check the algorithm.
    #[test]
    fn known_answer() {
        let input = b"the quick brown fox jumps over the lazy dxbc container hash";
        assert_eq!(
            checksum_of_body(input),
            Ok([
                0xa1, 0xb2, 0xd9, 0xd5, 0x15, 0x9d, 0x4d, 0xca, 0x96, 0x58, 0x58, 0x3e, 0x71, 0x02,
                0xff, 0x1e,
            ])
        );
    }

    /// Each length of the last block, below 56 bytes, from 56 bytes and a
    /// whole number of blocks, gives its own digest.
    #[test]
    fn each_tail_length_gives_its_own_digest() {
        let mut digests = Vec::new();
        for len in [0usize, 55, 56, 63, 64, 119, 120, 128] {
            let data: Vec<u8> = (0..len)
                .map(|i| u8::try_from(i % 251).expect("a byte"))
                .collect();
            let digest = checksum_of_body(&data).expect("the data is short");
            assert!(!digests.contains(&digest), "len {len} repeats a digest");
            digests.push(digest);
        }
    }

    /// An update writes the digest that a check of the container then
    /// accepts, and bytes that are not a container fail with their error.
    #[test]
    fn an_update_writes_the_checksum_and_other_bytes_fail() {
        let mut container = b"DXBC".to_vec();
        container.extend_from_slice(&[0; 16]);
        container.extend_from_slice(b"the body");
        update_checksum(&mut container).expect("the bytes are a container");
        assert_eq!(
            container[4..20],
            checksum_of_body(b"the body").expect("the body is short")
        );

        let rows: [(&str, &[u8], ContainerError); 2] = [
            (
                "wrong magic",
                b"DXBX the rest",
                ContainerError::Magic { found: *b"DXBX" },
            ),
            (
                "cut digest",
                b"DXBC short",
                ContainerError::Truncated {
                    field: "digest",
                    offset: 4,
                    len: 16,
                    available: 10,
                },
            ),
        ];
        for (name, bytes, expected) in rows {
            assert_eq!(checksum(bytes), Err(expected), "{name}");
        }
    }
}
