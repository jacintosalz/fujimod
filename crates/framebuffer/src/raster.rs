//! DMA planes, Q12 sampling and pixel composition.
//! A register model must explicitly select a transport and its geometry.
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PixelOrder {
    Rgba,
    Bgra,
    Argb,
    Abgr,
    /// Packed 4:2:2 transport, two luma then Cb/Cr.
    YyCbCr,
    /// 8-bit 4:2:0 luma with an interleaved Cb/Cr plane of the same byte stride.
    Nv12 {
        chroma_address: u64,
    },
    /// BGRA runs stored by row, with little-endian u16 byte counts in a second plane.
    BgraRuns {
        lengths_address: u64,
        width: u32,
    },
}
impl PixelOrder {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "rgba" => Ok(Self::Rgba),
            "bgra" => Ok(Self::Bgra),
            "argb" => Ok(Self::Argb),
            "abgr" => Ok(Self::Abgr),
            _ => Err(format!("unsupported raw pixel order {s:?}")),
        }
    }
    fn rgba(self, b: &[u8]) -> [u8; 4] {
        match self {
            Self::Rgba => [b[0], b[1], b[2], b[3]],
            Self::Bgra | Self::BgraRuns { .. } => [b[2], b[1], b[0], b[3]],
            Self::Argb => [b[1], b[2], b[3], b[0]],
            Self::Abgr => [b[3], b[2], b[1], b[0]],
            Self::YyCbCr | Self::Nv12 { .. } => {
                let [r, g, b] = limited_ycbcr_to_rgb([b[0], b[1], b[2]]);
                [r, g, b, 255]
            }
        }
    }
}
/// Convert an 8-bit limited-range BT.601 Y, Cb, Cr sample to RGB.
pub fn limited_ycbcr_to_rgb([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let y = (i32::from(y) - 16).max(0) * 298;
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    let c = |v: i32| ((v + 128) >> 8).clamp(0, 255) as u8;
    [c(y + 409 * cr), c(y - 100 * cb - 208 * cr), c(y + 516 * cb)]
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Alpha {
    #[default]
    Straight,
    Premultiplied,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub address: u64,
    pub stride: u32,
    pub source_x: u32,
    pub source_y: u32,
    pub source_width: u32,
    pub source_height: u32,
    /// Stock Q12 sampling increments; raw diagnostic fixtures use extents.
    pub sampling: Option<[u32; 2]>,
    pub work_x: u32,
    pub work_y: u32,
    pub work_width: u32,
    pub work_height: u32,
    pub order: PixelOrder,
    pub alpha: Alpha,
}
/// Rows captured at the existing scanout phase, before any host composition.
#[derive(PartialEq)]
pub struct Snapshot {
    plane: Plane,
    row_bytes: usize,
    pixels: Vec<u8>,
}
impl Snapshot {
    fn rows(&self) -> impl Iterator<Item = &[u8]> {
        self.pixels.chunks_exact(self.row_bytes.max(1))
    }
}

fn capture_bgra_runs(
    mut read: impl FnMut(u64, usize) -> Result<Vec<u8>, String>,
    primary: u64,
    lengths: u64,
    stride: u32,
    width: u32,
    columns: std::ops::Range<u32>,
) -> Result<Vec<u8>, String> {
    let length = read(lengths, 2)?;
    let length = u16::from_le_bytes(length.try_into().map_err(|_| "short OSD line table read")?);
    let length = u32::from(length);
    if length == 0 || length > stride || length > width * 5 || !length.is_multiple_of(5) {
        return Err("invalid OSD run row length".into());
    }
    let encoded = read(primary, length as usize)?;
    if encoded.len() != length as usize {
        return Err("short OSD run row read".into());
    }
    let mut row = Vec::with_capacity((columns.end - columns.start) as usize * 4);
    let mut start = 0;
    for &[b, g, r, a, count_minus_one] in encoded.as_chunks::<5>().0 {
        let end = start + u32::from(count_minus_one) + 1;
        if end > width {
            return Err("OSD run row exceeds source width".into());
        }
        let visible = end
            .min(columns.end)
            .saturating_sub(start.max(columns.start));
        row.extend(std::iter::repeat_n([b, g, r, a], visible as usize).flatten());
        start = end;
    }
    if start != width {
        return Err("OSD run row does not fill source width".into());
    }
    Ok(row)
}

pub fn capture(
    mut read: impl FnMut(u64, usize) -> Result<Vec<u8>, String>,
    p: Plane,
    width: u32,
    height: u32,
) -> Result<Snapshot, String> {
    capture_into(
        |address, out| {
            let bytes = read(address, out.len())?;
            if bytes.len() != out.len() {
                return Err("short scanout DMA row".into());
            }
            out.copy_from_slice(&bytes);
            Ok(())
        },
        p,
        width,
        height,
    )
}

/// Capture sampled rows into one owned buffer, reading directly into each row.
pub fn capture_into(
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    p: Plane,
    width: u32,
    height: u32,
) -> Result<Snapshot, String> {
    if p.source_width == 0 || p.source_height == 0 || p.work_width == 0 || p.work_height == 0 {
        return Ok(Snapshot {
            plane: p,
            row_bytes: 0,
            pixels: Vec::new(),
        });
    }
    if p.source_width > 8192
        || p.source_height > 8192
        || p.work_width > 8192
        || p.work_height > 8192
    {
        return Err("OSD extent exceeds8192".into());
    }
    let yuv = matches!(p.order, PixelOrder::YyCbCr | PixelOrder::Nv12 { .. });
    let row_start = if yuv { p.source_x & !1 } else { p.source_x };
    let row_end = if yuv {
        (p.source_x + p.source_width + 1) & !1
    } else {
        p.source_x + p.source_width
    };
    let bpp = match p.order {
        PixelOrder::Nv12 { .. } => 1,
        PixelOrder::YyCbCr => 2,
        _ => 4,
    };
    if let PixelOrder::BgraRuns { width, .. } = p.order {
        if row_end > width || width > 8192 {
            return Err("OSD run row exceeds source width".into());
        }
    } else if row_end as usize * bpp > p.stride as usize {
        return Err("OSD row exceeds programmed stride".into());
    }
    let rows = if width == 0 {
        p.work_y..p.work_y
    } else {
        p.work_y..p.work_y.saturating_add(p.work_height).min(height)
    };
    let columns = (row_end - row_start) as usize;
    let nv12 = matches!(p.order, PixelOrder::Nv12 { .. });
    let row_bytes = columns * if nv12 { 2 } else { bpp };
    let mut pixels = vec![0; rows.len() * row_bytes];
    if !pixels.is_empty()
        && !nv12
        && !matches!(p.order, PixelOrder::BgraRuns { .. })
        && row_start == 0
        && row_bytes == p.stride as usize
        && p.sampling
            .map_or(p.source_height == p.work_height, |q| q[1] == 4096)
    {
        let start = p
            .address
            .checked_add(u64::from(p.source_y) * u64::from(p.stride));
        // A host may support each row but refuse a transfer across a bank boundary.
        if let Some(start) = start
            && read(start, &mut pixels).is_ok()
        {
            return Ok(Snapshot {
                plane: p,
                row_bytes,
                pixels,
            });
        }
    }
    let mut luma = vec![0; if nv12 { columns } else { 0 }];
    let mut chroma = vec![0; luma.len()];
    for (y, row) in rows.zip(pixels.chunks_exact_mut(row_bytes)) {
        let sy = p.source_y
            + p.sampling.map_or_else(
                || (y - p.work_y) * p.source_height / p.work_height,
                |q| (y - p.work_y) * q[1] / 4096,
            );
        if let PixelOrder::BgraRuns {
            lengths_address,
            width,
        } = p.order
        {
            let address = p
                .address
                .checked_add(u64::from(sy) * u64::from(p.stride))
                .ok_or("OSD DMA overflow")?;
            let lengths = lengths_address
                .checked_add(u64::from(sy) * 2)
                .ok_or("OSD line table DMA overflow")?;
            let decoded = capture_bgra_runs(
                |a, n| {
                    let mut bytes = vec![0; n];
                    read(a, &mut bytes)?;
                    Ok(bytes)
                },
                address,
                lengths,
                p.stride,
                width,
                row_start..row_end,
            )?;
            row.copy_from_slice(&decoded);
            continue;
        }
        let address = p
            .address
            .checked_add(sy as u64 * p.stride as u64)
            .and_then(|a| a.checked_add(row_start as u64 * bpp as u64))
            .ok_or("OSD DMA overflow")?;
        if let PixelOrder::Nv12 { chroma_address } = p.order {
            read(address, &mut luma)?;
            let chroma_at = chroma_address
                .checked_add(u64::from(sy / 2) * u64::from(p.stride))
                .and_then(|a| a.checked_add(u64::from(row_start)))
                .ok_or("chroma DMA overflow")?;
            read(chroma_at, &mut chroma)?;
            // The compositor consumes a packed 4:2:2 row. Every pair in
            // this row uses the chroma pair from its 2x2 source block.
            let pairs = luma
                .as_chunks::<2>()
                .0
                .iter()
                .zip(chroma.as_chunks::<2>().0);
            for ((y, c), packed) in pairs.zip(row.as_chunks_mut::<4>().0) {
                *packed = [y[0], y[1], c[0], c[1]];
            }
        } else {
            read(address, row)?;
        }
    }
    Ok(Snapshot {
        plane: p,
        row_bytes,
        pixels,
    })
}
/// Same nearest-neighbor pixels, alpha law and row order as live scanout.
pub fn composite_snapshot(
    s: &Snapshot,
    width: u32,
    height: u32,
    rgba: &mut [u8],
) -> Result<(), String> {
    if rgba.len() != width as usize * height as usize * 4 {
        return Err("OSD canvas extent mismatch".into());
    }
    let p = s.plane;
    let yuv = matches!(p.order, PixelOrder::YyCbCr | PixelOrder::Nv12 { .. });
    let shown_width = p.work_width.min(width) as usize;
    if yuv
        && p.sampling.is_none_or(|q| q[0] == 4096)
        && p.source_x == 0
        && p.work_x == 0
        && p.work_y == 0
        && p.source_width == p.work_width
        && shown_width != 0
        && shown_width.is_multiple_of(2)
    {
        // Packed 4:2:2 pairs share chroma and replace both pixels at full
        // opacity. Unscaled scanout needs neither coordinate nor blend math.
        let mut previous: Option<(&[u8], &[u8])> = None;
        for (row, output) in s.rows().zip(rgba.chunks_exact_mut(width as usize * 4)) {
            let row = &row[..shown_width * 2];
            let output = &mut output[..shown_width * 4];
            if let Some((previous_row, pixels)) = previous
                && previous_row == row
            {
                output.copy_from_slice(pixels);
            } else {
                for (pair, pixels) in row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(output.as_chunks_mut::<8>().0)
                {
                    let [left, right, cb, cr] = *pair;
                    pixels[..4].copy_from_slice(&p.order.rgba(&[left, cb, cr, 0]));
                    pixels[4..].copy_from_slice(&p.order.rgba(&[right, cb, cr, 0]));
                }
            }
            previous = Some((row, output));
        }
        return Ok(());
    }
    let row_start = if yuv { p.source_x & !1 } else { p.source_x };
    for (n, row) in s.rows().enumerate() {
        let y = p.work_y + n as u32;
        for x in p.work_x..(p.work_x + p.work_width).min(width) {
            let sx = p.sampling.map_or_else(
                || (x - p.work_x) * p.source_width / p.work_width,
                |q| (x - p.work_x) * q[0] / 4096,
            );
            let c = if yuv {
                let pixel = sx + p.source_x - row_start;
                let i = (pixel & !1) as usize * 2;
                p.order
                    .rgba(&[row[i + (pixel & 1) as usize], row[i + 2], row[i + 3], 0])
            } else {
                p.order.rgba(&row[sx as usize * 4..sx as usize * 4 + 4])
            };
            let out = &mut rgba[(y as usize * width as usize + x as usize) * 4..][..4];
            match p.alpha {
                Alpha::Straight => match c[3] {
                    0 => out[3] = 255,
                    255 => out.copy_from_slice(&c),
                    a => {
                        let a = u32::from(a);
                        for n in 0..3 {
                            out[n] = ((c[n] as u32 * a + out[n] as u32 * (255 - a) + 127) / 255) as u8;
                        }
                        out[3] = 255;
                    }
                },
                Alpha::Premultiplied => {
                    let a = u32::from(c[3]);
                    if a == 0 {
                        continue;
                    }
                    for n in 0..3 {
                        let background = out[n] as u32 * (255 - a) / 255;
                        out[n] = (c[n] as u32 + background).min(255) as u8;
                    }
                    out[3] = 255;
                }
            }
        }
    }
    Ok(())
}
pub fn composite(
    read: impl FnMut(u64, usize) -> Result<Vec<u8>, String>,
    plane: Plane,
    width: u32,
    height: u32,
    rgba: &mut [u8],
) -> Result<(), String> {
    composite_snapshot(&capture(read, plane, width, height)?, width, height, rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn premultiplied_osd_is_transparent_at_zero_alpha_and_blends_once() {
        let plane = Plane {
            address: 0,
            stride: 4,
            source_x: 0,
            source_y: 0,
            source_width: 1,
            source_height: 1,
            sampling: None,
            work_x: 0,
            work_y: 0,
            work_width: 1,
            work_height: 1,
            order: PixelOrder::Abgr,
            alpha: Alpha::Premultiplied,
        };
        for (source, background, expected) in [
            ([0, 3, 2, 1], [20, 100, 200, 10], [20, 100, 200, 10]),
            ([0x80, 64, 64, 64], [20, 100, 200, 255], [73, 113, 163, 255]),
            ([255, 3, 2, 1], [20, 100, 200, 255], [1, 2, 3, 255]),
            ([32, 3, 2, 255], [20, 100, 200, 255], [255, 89, 177, 255]),
        ] {
            let mut pixel = background;
            composite(|_, _| Ok(source.to_vec()), plane, 1, 1, &mut pixel).unwrap();
            assert_eq!(pixel, expected, "source ABGR: {source:?}");
        }
    }

    #[test]
    fn unscaled_opaque_yuv_matches_identity_sampling_with_clipping() {
        let rows = [
            [8, 235, 190, 64, 82, 120, 15, 218],
            [15, 16, 30, 211, 39, 70, 221, 29],
            [15, 16, 30, 211, 39, 70, 221, 29],
        ];
        let unscaled = Plane {
            address: 0,
            stride: 8,
            source_x: 0,
            source_y: 0,
            source_width: 4,
            source_height: 3,
            sampling: None,
            work_x: 0,
            work_y: 0,
            work_width: 4,
            work_height: 3,
            order: PixelOrder::YyCbCr,
            alpha: Alpha::Straight,
        };
        let read = |at: u64, bytes: usize| Ok(rows.as_flattened()[at as usize..][..bytes].to_vec());
        for (width, height) in [(2, 2), (3, 2), (4, 3), (6, 4)] {
            let mut fast = vec![64; (width * height * 4) as usize];
            let mut reference = fast.clone();
            composite(read, unscaled, width, height, &mut fast).unwrap();
            let sampled = Plane {
                // These steps select the same pixels at the fixture's size
                // while exercising the resampling path.
                sampling: Some([4097, 4096]),
                ..unscaled
            };
            composite(read, sampled, width, height, &mut reference).unwrap();
            assert_eq!(fast, reference);
        }
    }

    #[test]
    fn dense_capture_can_fall_back_to_individual_dma_rows() {
        let plane = Plane {
            address: 0,
            stride: 4,
            source_x: 0,
            source_y: 1,
            source_width: 1,
            source_height: 2,
            sampling: Some([4096, 4096]),
            work_x: 0,
            work_y: 0,
            work_width: 1,
            work_height: 2,
            order: PixelOrder::Bgra,
            alpha: Alpha::Straight,
        };
        let pixels = [0, 0, 0, 0, 15, 30, 90, 255, 45, 120, 60, 128];
        let read = |at: u64, out: &mut [u8]| {
            out.copy_from_slice(&pixels[at as usize..][..out.len()]);
            Ok(())
        };
        let mut reads = Vec::new();
        let captured = capture_into(
            |at, out| {
                reads.push((at, out.len()));
                read(at, out)
            },
            plane,
            1,
            2,
        )
        .unwrap();
        assert_eq!(reads, [(4, 8)]);
        let split = capture_into(
            |at, out| {
                if out.len() != 4 {
                    return Err("transfer crosses memory bank".into());
                }
                read(at, out)
            },
            plane,
            1,
            2,
        )
        .unwrap();
        assert!(captured == split);
        let mut rgba = [10, 20, 30, 0, 30, 40, 50, 0];
        composite_snapshot(&captured, 1, 2, &mut rgba).unwrap();
        assert_eq!(rgba, [90, 30, 15, 255, 45, 80, 47, 255]);
    }
}
