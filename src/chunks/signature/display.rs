//! The text form of a signature.

use core::fmt;

use super::{ComponentType, Element, MinPrecision, Signature};

impl fmt::Display for Signature<'_> {
    /// Write the elements as a commented table under the heading of the
    /// signature kind, as `fxc /dumpbin` does. An empty signature writes
    /// nothing.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.elements.is_empty() {
            return Ok(());
        }
        let width = self
            .elements
            .iter()
            .map(Element::name_with_index_len)
            .max()
            .unwrap_or(0)
            .max(NAME_HEADING_LEN);
        writeln!(f, "// {}:", heading(self.fourcc))?;
        for element in &self.elements {
            f.write_str("//   ")?;
            element.write_name(f, width)?;
            f.write_str(" ")?;
            element.fmt_columns(f)?;
            writeln!(f)?;
        }
        writeln!(f, "//")
    }
}

/// The width of the heading `Name` of the name column.
const NAME_HEADING_LEN: usize = 4;

/// Return the heading of the signature kind that `fourcc` names.
fn heading(fourcc: [u8; 4]) -> &'static str {
    match &fourcc {
        b"ISGN" | b"ISG1" => "Input Signature",
        b"PCSG" | b"PSG1" => "Patch Constant Signature",
        _ => "Output Signature",
    }
}

impl fmt::Display for MinPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Default => Ok(()),
            Self::Float16 => write!(f, " [min16f]"),
            Self::Float2_8 => write!(f, " [min2_8f]"),
            Self::Reserved => write!(f, " [reserved]"),
            Self::SInt16 => write!(f, " [min16i]"),
            Self::UInt16 => write!(f, " [min16u]"),
            Self::Any16 => write!(f, " [any16]"),
            Self::Any10 => write!(f, " [any10]"),
            Self::Unknown(v) => write!(f, " [minprec={v}]"),
        }
    }
}

impl Element<'_> {
    /// The component type name.
    #[must_use]
    pub fn component_type_name(&self) -> &'static str {
        match ComponentType::from_u32(self.component_type) {
            Some(ct) => ct.name(),
            None => "unknown",
        }
    }

    /// Return the length in characters of the name with its index.
    fn name_with_index_len(&self) -> usize {
        let base = self.semantic_name.len();
        if self.semantic_index > 0 {
            base + digit_count(self.semantic_index)
        } else {
            base
        }
    }

    /// Write the semantic name with its index, padded with spaces to
    /// `width` characters.
    fn write_name(&self, f: &mut fmt::Formatter<'_>, width: usize) -> fmt::Result {
        f.write_str(&self.semantic_name)?;
        if self.semantic_index > 0 {
            write!(f, "{}", self.semantic_index)?;
        }
        (self.name_with_index_len()..width).try_for_each(|_| f.write_str(" "))
    }

    /// Write the columns after the name: the type and the register with its
    /// mask.
    fn fmt_columns(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:>7} v{}.", self.component_type_name(), self.register)?;
        write_mask(f, self.mask)
    }
}

impl fmt::Display for Element<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_name(f, ELEMENT_NAME_WIDTH)?;
        f.write_str(" ")?;
        self.fmt_columns(f)?;
        if let Some(s) = self.stream.filter(|stream| *stream != 0) {
            write!(f, " stream={s}")?;
        }

        if let Some(mp) = self.min_precision {
            write!(f, "{mp}")?;
        }

        Ok(())
    }
}

/// The width of the name column of one element on its own.
const ELEMENT_NAME_WIDTH: usize = 24;

fn write_mask(f: &mut fmt::Formatter<'_>, mask: u8) -> fmt::Result {
    if mask & 1 != 0 {
        f.write_str("x")?;
    }
    if mask & 2 != 0 {
        f.write_str("y")?;
    }
    if mask & 4 != 0 {
        f.write_str("z")?;
    }
    if mask & 8 != 0 {
        f.write_str("w")?;
    }
    Ok(())
}

/// Number of decimal digits in a u32.
fn digit_count(mut n: u32) -> usize {
    let mut count = 1;
    while n >= 10 {
        n /= 10;
        count += 1;
    }
    count
}
