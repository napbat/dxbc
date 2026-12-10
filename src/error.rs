//! The error of a container read, a checksum and an encode.

use core::fmt;

use crate::util::Fourcc;

/// Why the bytes do not hold a container, or a container cannot be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ContainerError {
    /// The bytes do not start with the magic number `DXBC`.
    Magic {
        /// The first four bytes, or fewer when the input is shorter.
        found: [u8; 4],
    },
    /// A field reaches past the end of the input.
    Truncated {
        /// The name of the field.
        field: &'static str,
        /// The offset of the field from the start of the container.
        offset: usize,
        /// The length of the field in bytes.
        len: usize,
        /// The length of the input from the start of the container.
        available: usize,
    },
    /// A field breaks a rule of the container format.
    Invalid {
        /// The name of the field.
        field: &'static str,
        /// The rule that the field breaks.
        rule: &'static str,
    },
    /// The major version of the container is not 1, the only version that
    /// Direct3D reads.
    Version {
        /// The major version of the header.
        major: u16,
    },
    /// A size, a count or an offset does not fit in its 32-bit field.
    TooLarge {
        /// The name of the field.
        field: &'static str,
    },
}

impl fmt::Display for ContainerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Magic { found } => write!(
                formatter,
                "the container does not start with DXBC but with {}",
                Fourcc(*found)
            ),
            Self::Truncated {
                field,
                offset,
                len,
                available,
            } => write!(
                formatter,
                "the {field} ({len} bytes at offset {offset:#x}) reaches past the \
                 {available} bytes of the input"
            ),
            Self::Invalid { field, rule } => write!(formatter, "the {field} is invalid: {rule}"),
            Self::Version { major } => {
                write!(formatter, "the container major version {major} is not 1")
            }
            Self::TooLarge { field } => {
                write!(formatter, "the {field} does not fit in its 32-bit field")
            }
        }
    }
}

impl core::error::Error for ContainerError {}
