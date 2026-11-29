//! LCDC bank 1 hardware rectangle layer, independent of the bitmap OSD.

const ENABLE: usize = 0x490 / 4;
const COLORS: usize = 0x494 / 4;
const COLOR_SELECT: usize = 0x4b4 / 4;
const ALPHAS: usize = 0x4c0 / 4;
const ALPHA_SELECT: usize = 0x4c4 / 4;
const BOUNDS: usize = 0x4cc / 4;
const WIDTHS: usize = 0x5a8 / 4;
const WIDTH_SELECT: usize = 0x5b4 / 4;
const CAPACITY: usize = 20;

#[derive(PartialEq)]
pub(super) struct Outline {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
    width: usize,
    rgb: [u8; 3],
    alpha: u32,
}

pub(super) fn decode(bank: usize, regs: &[u32]) -> Vec<Outline> {
    if bank != 1 {
        return Vec::new();
    }
    let mut outlines = Vec::new();
    for index in 0..CAPACITY {
        if regs[ENABLE] & (1 << index) == 0 {
            continue;
        }
        let xy = |word: u32| ((word & 0x1fff) as usize, (word >> 16 & 0x1fff) as usize);
        let (left, top) = xy(regs[BOUNDS + index * 2]);
        let (right, bottom) = xy(regs[BOUNDS + index * 2 + 1]);
        let select = |base: usize| ((regs[base + index / 8] >> (index % 8 * 4)) & 3) as usize;
        let pen = select(WIDTH_SELECT);
        let width = (regs[WIDTHS + pen / 2] >> (pen % 2 * 16) & 0x7ff) as usize;
        let alpha_index = regs[ALPHA_SELECT + index / 16] >> (index % 16 * 2) & 1;
        let alpha = regs[ALPHAS] >> (alpha_index * 8) & 0xff;
        if left <= right && top <= bottom && width != 0 && alpha != 0 {
            outlines.push(Outline {
                left,
                top,
                right,
                bottom,
                width,
                rgb: color(regs[COLORS + select(COLOR_SELECT)]),
                alpha,
            });
        }
    }
    outlines
}

fn color(word: u32) -> [u8; 3] {
    // The programmed palette packs 10-bit Y, Cb and Cr. Use the same
    // limited-range conversion as the scanout's 8-bit picture planes.
    let [y, cb, cr] = [0, 10, 20].map(|shift| ((word >> shift & 0x3ff) >> 2) as u8);
    fujimod_framebuffer::raster::limited_ycbcr_to_rgb([y, cb, cr])
}

impl Outline {
    pub(super) fn composite(&self, width: usize, height: usize, rgba: &mut [u8]) {
        for y in self.top..(self.bottom + 1).min(height) {
            let full_row = (y - self.top).min(self.bottom - y) < self.width;
            for x in self.left..(self.right + 1).min(width) {
                if full_row || (x - self.left).min(self.right - x) < self.width {
                    let out = &mut rgba[(y * width + x) * 4..][..4];
                    for (channel, source) in out.iter_mut().zip(self.rgb) {
                        *channel = ((u32::from(source) * self.alpha
                            + u32::from(*channel) * (255 - self.alpha)
                            + 127)
                            / 255) as u8;
                    }
                    out[3] = 255;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bank_one_draws_only_the_enabled_clipped_stroke() {
        let mut regs = vec![0; 0x7d4 / 4];
        regs[ENABLE] = 1 << 9;
        regs[COLORS + 1] = 0x2008_03f8;
        regs[COLOR_SELECT + 1] = 1 << 4;
        regs[WIDTHS] = 2 << 16;
        regs[WIDTH_SELECT + 1] = 1 << 4;
        regs[ALPHAS] = 128 << 8;
        regs[ALPHA_SELECT] = 1 << 18;
        regs[BOUNDS + 18] = 1 << 16 | 1;
        regs[BOUNDS + 19] = 6 << 16 | 9;
        let mut rgba = [20; 8 * 8 * 4];
        assert!(decode(0, &regs).is_empty());
        let outlines = decode(1, &regs);
        assert_eq!(outlines.len(), 1);
        outlines[0].composite(8, 8, &mut rgba);
        let pixel = |x: usize, y: usize| &rgba[(y * 8 + x) * 4..][..4];
        assert_eq!(pixel(1, 1), [138, 138, 138, 255]);
        assert_eq!(pixel(2, 2), [138, 138, 138, 255]);
        assert_eq!(pixel(7, 6), [138, 138, 138, 255]);
        assert_eq!(pixel(4, 3), [20; 4]);
        assert_eq!(pixel(7, 4), [20; 4]);
        assert_eq!(pixel(0, 0), [20; 4]);
        regs[ENABLE] = 0;
        assert!(decode(1, &regs).is_empty());
    }
}
