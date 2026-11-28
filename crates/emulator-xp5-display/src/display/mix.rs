//! An RGB MIX approximation on the composed scanout. The 10-bit domain,
//! cubic interpolation and stage order are model choices. The surrounding
//! picture conversion, OSD conversion and output range stay in the raster.
use serde::Deserialize;

const MAX: i32 = 1023;
const ONE: i32 = 1024;
const IDENTITY: [[i32; 3]; 3] = [[ONE, 0, 0], [0, ONE, 0], [0, 0, ONE]];

/// Order of the RGB matrix relative to the inverse and forward curves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MixOrder {
    MatrixBeforeCurve,
    CurveBeforeMatrix,
}

// Byte offsets from each LCDC bank. Width words are adjacent for each curve.
// The 16 sample words per curve follow all three forward width pairs.
struct Layout {
    matrix: usize,
    inverse: usize,
    forward_widths: usize,
    forward_samples: usize,
}

const LAYOUT: [Layout; 2] = [
    Layout {
        matrix: 0x638,
        inverse: 0x668,
        forward_widths: 0x6b0,
        forward_samples: 0x6c8,
    },
    Layout {
        matrix: 0x600,
        inverse: 0x654,
        forward_widths: 0x69c,
        forward_samples: 0x6b4,
    },
];

pub(super) fn is_matrix_register(bank: usize, offset: u64) -> bool {
    let start = LAYOUT[bank].matrix as u64;
    (start..start + 24).contains(&offset)
}

#[derive(PartialEq, Eq)]
struct CurveWords {
    widths: [u32; 2],
    samples: [u32; 16],
}

impl CurveWords {
    fn read(regs: &[u32], widths: usize, samples: usize) -> Self {
        Self {
            widths: regs[widths / 4..][..2].try_into().unwrap(),
            samples: regs[samples / 4..][..16].try_into().unwrap(),
        }
    }

    fn table(&self) -> Option<Box<[u16; 1024]>> {
        let widths = u64::from(self.widths[0]) | (u64::from(self.widths[1]) << 32);
        let widths: [usize; 10] = std::array::from_fn(|n| 2 << ((widths >> (4 * n)) & 15));
        // Incomplete or unrecognized programming passes this curve through.
        if widths.iter().sum::<usize>() != 1024 {
            return None;
        }
        let sample = |n: usize| u64::from((self.samples[n / 2] >> (16 * (n % 2))) & 0x3ff);
        let mut table = Box::new([0; 1024]);
        let mut start = 0;
        for (region, width) in widths.into_iter().enumerate() {
            let end = (start + width).min(1023);
            let [a, b, c, d] = std::array::from_fn(|n| sample(3 * region + n));
            let span = (end - start) as u64;
            let divisor = span.pow(3);
            for (step, value) in table[start..end].iter_mut().enumerate() {
                let x = step as u64;
                let y = span - x;
                let cubic = a * y.pow(3) + 3 * b * x * y * y + 3 * c * x * x * y + d * x.pow(3);
                *value = ((cubic + divisor / 2) / divisor) as u16;
            }
            start = end;
        }
        table[1023] = sample(30) as u16;
        (!table.iter().enumerate().all(|(i, &v)| i == usize::from(v))).then_some(table)
    }
}

#[derive(PartialEq, Eq)]
struct MixWords {
    matrix: [u32; 6],
    matrix_programmed: bool,
    inverse: CurveWords,
    forward: [CurveWords; 3],
}

impl MixWords {
    fn read(bank: usize, regs: &[u32], matrix_programmed: bool) -> Self {
        let layout = &LAYOUT[bank];
        Self {
            matrix: regs[layout.matrix / 4..][..6].try_into().unwrap(),
            matrix_programmed,
            inverse: CurveWords::read(regs, layout.inverse, layout.inverse + 8),
            forward: std::array::from_fn(|n| {
                CurveWords::read(
                    regs,
                    layout.forward_widths + 8 * n,
                    layout.forward_samples + 64 * n,
                )
            }),
        }
    }

    fn matrix(&self) -> [[i32; 3]; 3] {
        let matrix = std::array::from_fn(|row| {
            let a = self.matrix[2 * row];
            let b = self.matrix[2 * row + 1];
            [a, a >> 16, b].map(|field| ((field << 20) as i32) >> 20)
        });
        if !self.matrix_programmed && matrix == [[0; 3]; 3] {
            IDENTITY
        } else {
            matrix
        }
    }
}

struct Transform {
    matrix: [[i32; 3]; 3],
    inverse: Option<Box<[u16; 1024]>>,
    forward: [Option<Box<[u16; 1024]>>; 3],
}

impl Transform {
    fn matrix(&self, pixel: [i32; 3]) -> [i32; 3] {
        self.matrix.map(|[r, g, b]| {
            ((r * pixel[0] + g * pixel[1] + b * pixel[2] + ONE / 2) >> 10).clamp(0, MAX)
        })
    }

    fn curves(&self, mut pixel: [i32; 3]) -> [i32; 3] {
        if let Some(inverse) = &self.inverse {
            pixel = pixel.map(|code| i32::from(inverse[code as usize]));
        }
        for (code, curve) in pixel.iter_mut().zip(&self.forward) {
            if let Some(curve) = curve {
                *code = i32::from(curve[*code as usize]);
            }
        }
        pixel
    }

    fn apply(&self, order: MixOrder, rgba: &mut [u8]) {
        for [r, g, b, _] in rgba.as_chunks_mut::<4>().0 {
            let input = [*r, *g, *b].map(|channel| (i32::from(channel) * MAX + 127) / 255);
            let output = if self.matrix == IDENTITY {
                self.curves(input)
            } else {
                match order {
                    MixOrder::MatrixBeforeCurve => self.curves(self.matrix(input)),
                    MixOrder::CurveBeforeMatrix => self.matrix(self.curves(input)),
                }
            };
            [*r, *g, *b] = output.map(|code| ((code * 255 + MAX / 2) / MAX) as u8);
        }
    }
}

pub(super) struct Mix {
    order: MixOrder,
    words: Option<MixWords>,
    transform: Option<Transform>,
}

impl Mix {
    pub(super) fn new(order: MixOrder) -> Self {
        Self {
            order,
            words: None,
            transform: None,
        }
    }

    /// Return whether the frame inputs need to be recomposited.
    pub(super) fn update(&mut self, bank: usize, regs: &[u32], matrix_programmed: bool) -> bool {
        let words = MixWords::read(bank, regs, matrix_programmed);
        if self.words.as_ref() == Some(&words) {
            return false;
        }
        let matrix = words.matrix();
        let inverse = words.inverse.table();
        let forward = words.forward.each_ref().map(CurveWords::table);
        self.transform =
            (matrix != IDENTITY || inverse.is_some() || forward.iter().any(Option::is_some))
                .then_some(Transform {
                    matrix,
                    inverse,
                    forward,
                });
        self.words = Some(words);
        true
    }

    pub(super) fn apply(&self, rgba: &mut [u8]) {
        if let Some(transform) = &self.transform {
            transform.apply(self.order, rgba);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_decodes_cubic_controls_and_clamps_last_endpoint() {
        let words = CurveWords {
            widths: [0x4455_6677, 0x44],
            samples: {
                let mut samples = [0; 16];
                // First region [0, 0, 1023, 1023]. The next starts at 1023.
                samples[1] = 0xffff_ffff;
                samples[15] = 0xffff_0320;
                samples
            },
        };
        let table = words.table().unwrap();
        assert_eq!(
            [0, 64, 128, 192, 256, 512, 1023].map(|code| table[code]),
            [0, 160, 512, 863, 1023, 0, 800]
        );
        let invalid = CurveWords {
            widths: [0xff; 2],
            ..words
        };
        assert!(invalid.table().is_none());
    }

    #[test]
    fn matrix_sign_extends_and_clips_q10_channels() {
        let matrix = [[1024, -1024, 0], [2047, 1024, 0], [0, 0, 512]];
        let mut registers = [0; 0x7d4 / 4];
        // Fill both coefficient lanes while leaving the reserved upper nibble set.
        for (row, [a, b, c]) in matrix.into_iter().enumerate() {
            registers[0x638 / 4 + 2 * row] =
                0xf000_f000 | (a as u32 & 0xfff) | ((b as u32 & 0xfff) << 16);
            registers[0x638 / 4 + 2 * row + 1] = 0xffff_f000 | (c as u32 & 0xfff);
        }
        let matrix = MixWords::read(0, &registers, true).matrix();
        let transform = Transform {
            matrix,
            inverse: None,
            forward: [None, None, None],
        };
        assert_eq!(transform.matrix([280, 350, 999]), [0, 910, 500]);
        assert_eq!(transform.matrix([750, 250, 0]), [500, 1023, 0]);
    }
}
