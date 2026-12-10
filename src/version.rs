//! The stage and the version that a shader program header states.

/// The pipeline stage that runs a shader program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    /// A pixel shader (`ps`).
    Pixel,
    /// A vertex shader (`vs`).
    Vertex,
    /// A geometry shader (`gs`).
    Geometry,
    /// A hull shader (`hs`).
    Hull,
    /// A domain shader (`ds`).
    Domain,
    /// A compute shader (`cs`).
    Compute,
    /// A library of Shader Model 6 functions (`lib`).
    Library,
}

impl ShaderStage {
    /// Returns the stage of a program-type code of a Shader Model 4 to 6
    /// header: `0` pixel, `1` vertex, `2` geometry, `3` hull, `4` domain,
    /// `5` compute, and `6` library.
    ///
    /// Returns `None` for any other code.
    #[must_use]
    pub const fn from_program_type(code: u16) -> Option<Self> {
        Some(match code {
            0 => Self::Pixel,
            1 => Self::Vertex,
            2 => Self::Geometry,
            3 => Self::Hull,
            4 => Self::Domain,
            5 => Self::Compute,
            6 => Self::Library,
            _ => return None,
        })
    }

    /// Returns the stage of the type of a Direct3D 8 or 9 version token:
    /// `0xffff` pixel and `0xfffe` vertex.
    ///
    /// Returns `None` for any other type.
    #[must_use]
    pub const fn from_legacy_type(code: u16) -> Option<Self> {
        match code {
            0xffff => Some(Self::Pixel),
            0xfffe => Some(Self::Vertex),
            _ => None,
        }
    }

    /// Returns the prefix that a profile name uses for the stage, for
    /// example `ps`.
    #[must_use]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Pixel => "ps",
            Self::Vertex => "vs",
            Self::Geometry => "gs",
            Self::Hull => "hs",
            Self::Domain => "ds",
            Self::Compute => "cs",
            Self::Library => "lib",
        }
    }

    /// Tests whether the outputs of this stage can be the inputs of
    /// `downstream` in one graphics pipeline.
    ///
    /// The graphics pipeline runs vertex, hull, domain, geometry, and pixel
    /// stages in this order. The hull and domain stages run as a pair, and a
    /// pipeline can omit the pair and the geometry stage. A stage thus feeds
    /// the next stage that the pipeline holds: vertex feeds hull, geometry,
    /// or pixel; hull feeds domain; domain feeds geometry or pixel; and
    /// geometry feeds pixel. Compute and library code feed no stage.
    #[must_use]
    pub const fn feeds(self, downstream: Self) -> bool {
        matches!(
            (self, downstream),
            (Self::Vertex, Self::Hull | Self::Geometry | Self::Pixel)
                | (Self::Hull, Self::Domain)
                | (Self::Domain, Self::Geometry | Self::Pixel)
                | (Self::Geometry, Self::Pixel)
        )
    }

    /// Returns the stage that feeds this stage in a graphics pipeline that
    /// holds the stages `present`.
    ///
    /// The answer is the last stage of `present`, in pipeline order (vertex,
    /// hull, domain, geometry, pixel), that comes before this stage and
    /// [feeds](Self::feeds) it. A pipeline with a geometry stage thus feeds
    /// the pixel stage from the geometry stage, and one without it from the
    /// domain or the vertex stage. Returns `None` when no stage of `present`
    /// feeds this stage, for example for the vertex stage, which the input
    /// assembler feeds.
    #[must_use]
    pub fn upstream_in(self, present: &[Self]) -> Option<Self> {
        const ORDER: [ShaderStage; 5] = [
            ShaderStage::Vertex,
            ShaderStage::Hull,
            ShaderStage::Domain,
            ShaderStage::Geometry,
            ShaderStage::Pixel,
        ];
        let position = ORDER.iter().position(|stage| *stage == self)?;
        ORDER[..position]
            .iter()
            .rev()
            .copied()
            .find(|stage| present.contains(stage) && stage.feeds(self))
    }
}

/// The stage and the shader model version of one program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ShaderVersion {
    stage: ShaderStage,
    major: u8,
    minor: u8,
}

impl ShaderVersion {
    /// Creates the version `major.minor` of a program of `stage`.
    #[must_use]
    pub const fn new(stage: ShaderStage, major: u8, minor: u8) -> Self {
        Self {
            stage,
            major,
            minor,
        }
    }

    /// Returns the stage of the program.
    #[must_use]
    pub const fn stage(self) -> ShaderStage {
        self.stage
    }

    /// Returns the shader model major version.
    #[must_use]
    pub const fn major(self) -> u8 {
        self.major
    }

    /// Returns the shader model minor version.
    #[must_use]
    pub const fn minor(self) -> u8 {
        self.minor
    }
}

#[cfg(test)]
mod tests {
    use super::ShaderStage::{Domain, Geometry, Hull, Pixel, Vertex};

    /// A stage reads the last present stage before it that feeds it, and the
    /// vertex stage reads none.
    #[test]
    fn a_stage_reads_the_last_present_stage_that_feeds_it() {
        let rows = [
            (
                "pixel after vertex",
                Pixel,
                &[Vertex, Pixel][..],
                Some(Vertex),
            ),
            (
                "pixel after domain",
                Pixel,
                &[Pixel, Domain, Hull, Vertex],
                Some(Domain),
            ),
            (
                "pixel after geometry",
                Pixel,
                &[Vertex, Geometry, Pixel],
                Some(Geometry),
            ),
            (
                "domain after hull",
                Domain,
                &[Vertex, Hull, Domain],
                Some(Hull),
            ),
            ("vertex first", Vertex, &[Vertex, Pixel], None),
        ];
        for (name, stage, present, expected) in rows {
            assert_eq!(stage.upstream_in(present), expected, "{name}");
        }
    }
}
