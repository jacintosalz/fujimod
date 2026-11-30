//! XP5 display DMA geometry, including native format-0 and emulator converter output.
pub mod emulator_codec;
use fujimod_framebuffer::raster::{Alpha, PixelOrder, Plane};
use serde::Deserialize;

/// Pixel interpretation of a linear publication from the emulator converter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvertedOsd {
    #[default]
    Bgra8888Straight,
    Abgr8888Premultiplied,
}
impl ConvertedOsd {
    fn pixel_format(self) -> (PixelOrder, Alpha) {
        match self {
            Self::Bgra8888Straight => (PixelOrder::Bgra, Alpha::Straight),
            Self::Abgr8888Premultiplied => (PixelOrder::Abgr, Alpha::Premultiplied),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Encoding {
    Unresolved,
    Linear(PixelOrder),
    EmulatorConverted,
}
pub const BASES: [u64; 2] = [0xff990000, 0xff9a0000];
pub const REGISTER_BYTES: usize = 0x490;

/// Address, packing and phase words of one picture group, as the stock
/// commit (4.31: 0x1430824 builds the bank1-layout image, 0x1433724 and
/// 0x1434c6c copy it; image +10/+14 swap into registers +14/+10) programs
/// them from a layer set through 0x141c6e0 (addresses), 0x141c5c0 (work
/// rectangle) and 0x141c854 (descriptor).
#[derive(Clone, Copy, Debug, PartialEq)]
struct PictureWords {
    /// +00 bits 0..2 and +04: first plane (luma or packed pixels).
    address_high: u32,
    address: u64,
    /// +08 bits 0..2 and +0c: second plane (chroma for split layouts).
    chroma_high: u32,
    chroma: u64,
    /// +10: bits 0..1 descriptor format (+0x20 of the 0x141c854 input),
    /// bit 8 the 3-samples-per-32-bit packing flag (+0x1c), bits 16..17
    /// the descriptor word +0x14.
    control: u32,
    /// +14 bits 0..19, bytes per line.
    stride_word: u32,
    stride: u32,
    /// +28 crop origin (half pixels) and +2c start phase.
    crop: u32,
    phase: u32,
}
/// Bit 8 of the control word: 10-bit samples packed three per 32-bit word,
/// pitch (width / 6) * 8 (0x14312d8), luma then chroma plane.
const PICTURE_PACKED_10BIT: u32 = 1 << 8;
impl PictureWords {
    fn read(r: impl Fn(u64) -> u32) -> Self {
        let address_high = r(0);
        let chroma_high = r(8);
        let stride_word = r(0x14);
        Self {
            address_high,
            address: ((address_high & 7) as u64) << 32 | r(4) as u64,
            chroma_high,
            chroma: ((chroma_high & 7) as u64) << 32 | r(0xc) as u64,
            control: r(0x10),
            stride_word,
            stride: stride_word & 0xfffff,
            crop: r(0x28),
            phase: r(0x2c),
        }
    }
    /// The sample layout the descriptor programs. Control 0 is 8-bit packed 4:2:2 (pitch = 2 *
    /// width), one plane. Control 1 is 8-bit two-plane 4:2:0: a luma plane and an interleaved
    /// Cb/Cr plane of the same byte stride at the second address (the HDMI scanout of the X-H2S
    /// UHD Movie preview programs it; the Cb-before-Cr order is assumed). The 10-bit packing
    /// stays refused until its sample order is decoded.
    fn pixel_order(&self) -> Result<PixelOrder, &'static str> {
        if self.address_high & !7 != 0 || self.chroma_high & !7 != 0 {
            return Err("address-high control bits");
        }
        if self.stride_word & !0xfffff != 0 {
            return Err("stride control bits");
        }
        if self.control & PICTURE_PACKED_10BIT != 0 {
            return Err("10-bit three-per-word packing (split luma/chroma planes)");
        }
        if self.control == 1 {
            if self.chroma == 0 || self.chroma == self.address || self.stride & 1 != 0 {
                return Err("NV12 requires a separate chroma plane and an even stride");
            }
            return Ok(PixelOrder::Nv12 {
                chroma_address: self.chroma,
            });
        }
        if self.control & 3 != 0 {
            return Err("descriptor format other than packed 4:2:2");
        }
        if self.control != 0 {
            return Err("undecoded control bits");
        }
        // Packed 4:2:2 reads one plane. Playback (playcont 0x56e5d20 ->
        // 0x56e5d84) programs the packed buffer as both planes; live view
        // programs zero. Any other second plane is not a packed layer.
        if self.chroma != 0 && self.chroma != self.address {
            return Err("second plane differs from the packed 4:2:2 plane");
        }
        Ok(PixelOrder::YyCbCr)
    }
}
impl std::fmt::Display for PictureWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "+00={:#x} +04={:#x} +08={:#x} +0c={:#x} +10(control)={:#x} \
             +14(stride)={:#x} +28(crop)={:#x} +2c(phase)={:#x}",
            self.address_high,
            self.address as u32,
            self.chroma_high,
            self.chroma as u32,
            self.control,
            self.stride_word,
            self.crop,
            self.phase,
        )
    }
}
pub struct Decoder<'a> {
    pub bank: usize,
    pub regs: &'a [u32],
    pub formats: [Encoding; 4],
    pub converted_osd: ConvertedOsd,
    /// Experimental separate 2x output stage for converted OSD bit 8.
    pub osd_double_size: bool,
}
impl Decoder<'_> {
    fn r(&self, o: u64) -> u32 {
        self.regs[o as usize / 4]
    }
    pub fn planes(
        &self,
        mut read: impl FnMut(u64, usize) -> Result<Vec<u8>, String>,
    ) -> Result<(Vec<Plane>, Vec<String>), String> {
        if self.bank > 1 || self.regs.len() < REGISTER_BYTES / 4 {
            return Err("XP5 display register snapshot is truncated".into());
        }
        let enables = self.r(8);
        // Bit24 through context+95b is output control,
        // separate from the six plane-enable bits below.
        if enables & !0x01111111 != 0 {
            return Err("unresolved display plane-enable bits".into());
        }
        // Commit packs OSD0/1 into bits20/16; picture groups use12/8/4/0.
        let mut planes = Vec::new();
        let mut messages = Vec::new();
        // The output publishes four picture groups from the three source
        // descriptors (some output modes split a source into two groups).
        // Read picture payload only through the programmed DMA addresses.
        for (n, a) in if self.bank == 0 {
            [0x370, 0x3c0, 0x410, 0x460]
        } else {
            [0x370, 0x3b8, 0x3fc, 0x440]
        }
        .into_iter()
        .enumerate()
        {
            if enables & (1 << [12, 8, 4, 0][n]) == 0 {
                continue;
            }
            let words = PictureWords::read(|o| self.r(a + o));
            let order = words.pixel_order().map_err(|reason| {
                format!(
                    "unsupported picture address/packing/fractional phase: bank{} group{n} \
                     (registers {:#x}+{a:#x}): {reason}; {words}",
                    self.bank, BASES[self.bank],
                )
            })?;
            for (offset, mask) in [
                (0x18, 0x3fff),
                (0x1c, 0x1fff),
                (0x20, 0x1fff),
                (0x24, 0x7fff),
                (0x28, 0x7fff),
                (0x2c, 0x7fff),
            ] {
                if self.r(a + offset) & !(mask | mask << 16) != 0 {
                    return Err(format!(
                        "unresolved picture geometry control bits: bank{} group{n} \
                         +{offset:#x}={:#x}; {words}",
                        self.bank,
                        self.r(a + offset),
                    ));
                }
            }
            let xy = |v: u32, m: u32| (v & m, (v >> 16) & m);
            let (source_width, source_height) = xy(self.r(a + 0x18), 0x3fff);
            let (wx, wy) = xy(self.r(a + 0x1c), 0x1fff);
            let (ww, wh) = xy(self.r(a + 0x20), 0x1fff);
            let (qx, qy) = xy(self.r(a + 0x24), 0x7fff);
            if ww == 0 || wh == 0 {
                continue;
            }
            // Picture groups use the same dimensions/work/Q12 layout as OSD.
            // +28 crop origins are in half-pixel units (0x1421384 doubles
            // the clipped pixel offset). +2c start phases are written as
            // zero by the stock commit (0x14213a0); a non-zero phase is
            // treated as a Q12 start offset whose integer part moves the
            // source origin. Its fraction is dropped by nearest sampling.
            let (crop_x, crop_y) = xy(self.r(a + 0x28), 0x7fff);
            let (phase_x, phase_y) = xy(self.r(a + 0x2c), 0x7fff);
            if qx == 0 || qy == 0 || (crop_x | crop_y) & 1 != 0 {
                return Err(format!(
                    "picture sampling/crop origin invalid: bank{} group{n} ratio={:#x} crop={:#x}",
                    self.bank,
                    self.r(a + 0x24),
                    self.r(a + 0x28),
                ));
            }
            let (sx, sy) = (crop_x / 2 + phase_x / 4096, crop_y / 2 + phase_y / 4096);
            if matches!(order, PixelOrder::Nv12 { .. })
                && ((phase_x | phase_y) != 0 || (source_width | source_height | sx | sy) & 1 != 0)
            {
                return Err(format!(
                    "NV12 geometry or phase is unsupported: bank{} group{n}; {words}",
                    self.bank
                ));
            }
            let sw = ((ww - 1) * qx / 4096) + 1;
            let sh = ((wh - 1) * qy / 4096) + 1;
            if sx + sw > source_width || sy + sh > source_height {
                return Err(format!(
                    "picture source rectangle exceeds programmed dimensions: bank{} group{n} \
                     source {sx},{sy}+{sw}x{sh} > {source_width}x{source_height}",
                    self.bank,
                ));
            }
            planes.push(Plane {
                address: words.address,
                stride: words.stride,
                source_x: sx,
                source_y: sy,
                source_width: sw,
                source_height: sh,
                sampling: Some([qx, qy]),
                work_x: wx,
                work_y: wy,
                work_width: ww,
                work_height: wh,
                order,
                alpha: Alpha::Straight,
            });
        }
        for n in 0..2 {
            if enables & (1 << [20, 16][n]) == 0 {
                continue;
            }
            let a = if n == 0 {
                if self.bank == 0 { 0x50 } else { 0x58 }
            } else if self.bank == 0 {
                0x1e0
            } else {
                0x1e4
            };
            let ctrl = self.r(a + 0x10);
            let format = ((ctrl >> 16) & 3) as usize;
            let encoding = self.formats[format];
            if encoding == Encoding::Unresolved {
                return Err("XP5 native converted plane encoding is unresolved".into());
            }
            let raw_order = match encoding {
                Encoding::Linear(p) => Some(p),
                _ => None,
            };
            let allowed = if raw_order.is_some() {
                0x30000
            } else {
                0x30101
            };
            if ctrl & !allowed != 0 {
                return Err(format!("OSD control bits unresolved: {ctrl:#x}"));
            }
            if self.r(a) > 7 || self.r(a + 8) > 7 || self.r(a + 0x14) > 0xfffff {
                return Err("OSD address-high/stride control bits unresolved".into());
            }
            for (offset, mask) in [
                (0x18, 0x3fff),
                (0x1c, 0x1fff),
                (0x20, 0x1fff),
                (0x24, 0x7fff),
            ] {
                if self.r(a + offset) & !(mask | mask << 16) != 0 {
                    return Err(format!(
                        "OSD geometry control bits unresolved at {:#x}",
                        a + offset
                    ));
                }
            }
            let xy = |v: u32, mask: u32| (v & mask, (v >> 16) & mask);
            let (mut sx, mut sy) = xy(self.r(a + 0x18), 0x3fff);
            let (wx, wy) = xy(self.r(a + 0x1c), 0x1fff);
            let (mut ww, mut wh) = xy(self.r(a + 0x20), 0x1fff);
            let (mut sw, mut sh) = xy(self.r(a + 0x24), 0x7fff);
            if ww == 0 || wh == 0 {
                continue;
            }
            let address = ((self.r(a) & 7) as u64) << 32 | self.r(a + 4) as u64;
            let mut sampling = None;
            let mut alpha = Alpha::Straight;
            let (order, stride) = if let Some(order) = raw_order {
                (order, self.r(a + 0x14) & 0xfffff)
            } else {
                if !matches!(format, 0 | 3) {
                    return Err(format!(
                        "unsupported OSD private transport control {ctrl:#x}"
                    ));
                }
                let secondary = ((self.r(a + 8) & 7) as u64) << 32 | self.r(a + 12) as u64;
                let header = read(secondary, emulator_codec::HEADER_BYTES)?;
                // Newly allocated planes can be enabled before the first
                // converter completion. They have no published image yet.
                if header.iter().all(|b| *b == 0) {
                    continue;
                }
                if ctrl & 1 == 0 {
                    return Err("OSD private plane requires converter control bit0".into());
                }
                let (order, stride, backing_width, backing_height) = if format == 0
                    && !emulator_codec::has_magic(&header)
                {
                    (
                        PixelOrder::BgraRuns {
                            lengths_address: secondary,
                            width: sx,
                        },
                        self.r(a + 0x14) & 0xfffff,
                        sx,
                        sy,
                    )
                } else {
                    let publication = emulator_codec::decode(&header)?;
                    if publication.primary != address {
                        // A register update can select a new primary before its secondary.
                        messages.push(format!("display bank{} unpublished OSD pair primary={address:#x} secondary={secondary:#x} published_primary={:#x}",self.bank,publication.primary));
                        continue;
                    }
                    let h = publication.geometry;
                    let (order, converted_alpha) = self.converted_osd.pixel_format();
                    alpha = converted_alpha;
                    (order, h.stride, h.width, h.height)
                };
                // A descriptor publishes its dimensions at+18,
                // Q12 sampling ratios at+24. Work dimensions can
                // crop the padded pixmap (LCD900 versus source912).
                let (source_width, source_height) = (sx, sy);
                let (qx, qy) = (sw, sh);
                if qx == 0
                    || qy == 0
                    || source_width > backing_width
                    || source_height > backing_height
                {
                    return Err("OSD source dimensions/sampling ratios invalid".into());
                }
                // Match the picture-plane origin model: crop uses half-pixels,
                // while phase is a Q12 start offset. These units are inferred;
                // fractional phase needs a compositor that carries the fraction.
                let (crop_x, crop_y) = xy(self.r(a + 0x28), 0x7fff);
                let (phase_x, phase_y) = xy(self.r(a + 0x2c), 0x7fff);
                if (self.r(a + 0x28) | self.r(a + 0x2c)) & 0x80008000 != 0
                    || (crop_x | crop_y) & 1 != 0
                {
                    return Err("OSD crop/phase control bits or half-pixel crop unresolved".into());
                }
                sx = crop_x / 2 + phase_x / 4096;
                sy = crop_y / 2 + phase_y / 4096;
                if (phase_x | phase_y) & 0xfff != 0 {
                    return Err("OSD fractional start phase is unresolved".into());
                }
                if sx >= source_width || sy >= source_height {
                    return Err("OSD crop origin exceeds source dimensions".into());
                }
                // A mirrored plane may extend past the output and the end of
                // its source. Clip its work rectangle to the backed pixmap.
                if sx != 0 || sy != 0 {
                    ww = ww.min(((source_width - sx) * 4096 - 1) / qx + 1);
                    wh = wh.min(((source_height - sy) * 4096 - 1) / qy + 1);
                }
                sw = ((ww - 1) * qx / 4096) + 1;
                sh = ((wh - 1) * qy / 4096) + 1;
                sampling = Some([qx, qy]);
                if sx + sw > backing_width || sy + sh > backing_height {
                    return Err("OSD source rectangle exceeds converted pixmap".into());
                }
                (order, stride)
            };
            let (mut wx, mut wy) = (wx, wy);
            if ctrl & 0x100 != 0 && self.osd_double_size && raw_order.is_none() {
                let [qx, qy] = sampling.ok_or("OSD double-size sampling missing")?;
                if (qx | qy) & 1 != 0 {
                    return Err("OSD double-size fractional Q12 ratio unresolved".into());
                }
                wx *= 2;
                wy *= 2;
                ww *= 2;
                wh *= 2;
                sampling = Some([qx / 2, qy / 2]);
            }
            planes.push(Plane {
                address,
                stride,
                source_x: sx,
                source_y: sy,
                source_width: sw,
                source_height: sh,
                sampling,
                work_x: wx,
                work_y: wy,
                work_width: ww,
                work_height: wh,
                order,
                alpha,
            });
        }
        Ok((planes, messages))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experimental_bit8_doubles_work_and_preserves_sampling() {
        let pixels = vec![255; 4 * 4 * 4];
        let header = emulator_codec::encode(0x1000, 4, 4, &pixels).unwrap();
        let mut regs = vec![0; REGISTER_BYTES / 4];
        regs[2] = 1 << 20;
        let a = 0x50 / 4;
        regs[a + 1] = 0x1000;
        regs[a + 3] = 0x2000;
        regs[a + 4] = 0x101;
        regs[a + 6] = 4 | 4 << 16;
        regs[a + 7] = 1 | 1 << 16;
        regs[a + 8] = 4 | 4 << 16;
        regs[a + 9] = 0x1000 | 0x1000 << 16;
        let get = |regs: &[u32], enabled| {
            Decoder {
                bank: 0,
                regs,
                formats: [Encoding::EmulatorConverted; 4],
                converted_osd: ConvertedOsd::default(),
                osd_double_size: enabled,
            }
            .planes(|_, _| Ok(header.to_vec()))
            .unwrap()
            .0[0]
        };
        let old = get(&regs, false);
        let new = get(&regs, true);
        assert_eq!(
            (old.work_x, old.work_y, old.work_width, old.work_height),
            (1, 1, 4, 4)
        );
        assert_eq!(
            (new.work_x, new.work_y, new.work_width, new.work_height),
            (2, 2, 8, 8)
        );
        assert_eq!(new.sampling, Some([2048, 2048]));
        assert_eq!((new.source_width, new.source_height), (4, 4));
        regs[a + 4] = 0x30101;
        assert_eq!(get(&regs, true), new);
    }

    #[test]
    fn converted_bgra_rows_follow_the_programmed_pitch() {
        use fujimod_framebuffer::raster::composite;

        const PRIMARY: usize = 0x1000;
        const SECONDARY: usize = 0x9000;
        let mut ram = vec![0; SECONDARY + 32];
        let opaque_red = [0, 0, 255, 255, 7];
        let half_green = [0, 255, 0, 128, 7];
        let transparent_blue = [255, 0, 0, 0, 7];
        ram[PRIMARY..PRIMARY + 5].copy_from_slice(&opaque_red);
        ram[PRIMARY + 16..PRIMARY + 21].copy_from_slice(&half_green);
        ram[PRIMARY + 32..PRIMARY + 37].copy_from_slice(&transparent_blue);
        ram[SECONDARY..SECONDARY + 4].copy_from_slice(&[5, 0, 5, 0]);
        let mut regs = vec![0; REGISTER_BYTES / 4];
        regs[8 / 4] = 1 << 20;
        let osd = 0x50 / 4;
        regs[osd + 1] = PRIMARY as u32;
        regs[osd + 3] = SECONDARY as u32;
        regs[osd + 4] = 1;
        regs[osd + 6] = 8 | 2 << 16;
        regs[osd + 8] = 4 | 4 << 16;
        regs[osd + 9] = 8192 | 2048 << 16;

        for (pitch, expected) in [(16, [5, 133, 5, 255]), (32, [10, 10, 10, 255])] {
            regs[osd + 5] = pitch;
            let decoder = Decoder {
                bank: 0,
                regs: &regs,
                formats: [Encoding::EmulatorConverted; 4],
                converted_osd: ConvertedOsd::default(),
                osd_double_size: false,
            };
            let read = |at: u64, bytes: usize| Ok(ram[at as usize..at as usize + bytes].to_vec());
            let (planes, messages) = decoder.planes(read).unwrap();
            let mut image = [10; 4 * 4 * 4];
            composite(read, planes[0], 4, 4, &mut image).unwrap();
            assert!(messages.is_empty());
            assert_eq!(&image[..32], &[255, 0, 0, 255].repeat(8));
            assert_eq!(&image[32..], &expected.repeat(8));
        }

        for (length, count, error) in [
            (35, 7, "invalid OSD run row length"),
            (5, 6, "OSD run row does not fill source width"),
            (5, 8, "OSD run row exceeds source width"),
        ] {
            ram[SECONDARY] = length;
            ram[PRIMARY + 4] = count;
            let decoder = Decoder {
                bank: 0,
                regs: &regs,
                formats: [Encoding::EmulatorConverted; 4],
                converted_osd: ConvertedOsd::default(),
                osd_double_size: false,
            };
            let read = |at: u64, bytes: usize| Ok(ram[at as usize..at as usize + bytes].to_vec());
            let (planes, _) = decoder.planes(read).unwrap();
            let mut image = [10; 64];
            assert_eq!(
                composite(read, planes[0], 4, 4, &mut image).unwrap_err(),
                error
            );
            assert_eq!(image, [10; 64]);
        }
    }
    #[test]
    fn private_transport_uses_the_configured_osd_format() {
        const PRIMARY: u64 = 0x1000;
        const SECONDARY: u64 = 0x2000;
        let pixels = [128, 10, 20, 30];
        let header = emulator_codec::encode(PRIMARY, 1, 1, &pixels).unwrap();
        let mut regs = vec![0; REGISTER_BYTES / 4];
        regs[8 / 4] = 1 << 20;
        let osd = 0x58 / 4;
        regs[osd + 1] = PRIMARY as u32;
        regs[osd + 3] = SECONDARY as u32;
        regs[osd + 4] = 1;
        regs[osd + 6] = 1 | 1 << 16;
        regs[osd + 8] = 1 | 1 << 16;
        regs[osd + 9] = 4096 | 4096 << 16;
        let read = |address, size| match (address, size) {
            (PRIMARY, 4) => Ok(pixels.to_vec()),
            (SECONDARY, emulator_codec::HEADER_BYTES) => Ok(header.to_vec()),
            _ => panic!("unexpected read {address:#x} + {size}"),
        };

        for (converted_osd, order, alpha, expected) in [
            (
                ConvertedOsd::default(),
                PixelOrder::Bgra,
                Alpha::Straight,
                [20, 19, 33, 255],
            ),
            (
                ConvertedOsd::Abgr8888Premultiplied,
                PixelOrder::Abgr,
                Alpha::Premultiplied,
                [39, 29, 19, 255],
            ),
        ] {
            let decoder = Decoder {
                bank: 1,
                regs: &regs,
                formats: [Encoding::EmulatorConverted; 4],
                converted_osd,
                osd_double_size: false,
            };
            let (planes, messages) = decoder.planes(read).unwrap();
            assert!(messages.is_empty());
            assert_eq!(planes.len(), 1);
            let plane = planes[0];
            assert_eq!((plane.order, plane.alpha), (order, alpha));
            let mut output = [20, 20, 20, 255];
            fujimod_framebuffer::raster::composite(read, plane, 1, 1, &mut output).unwrap();
            assert_eq!(output, expected);
        }
    }

    #[test]
    fn physical_decoder_never_accepts_the_emulator_header() {
        let mut regs = vec![0; REGISTER_BYTES / 4];
        regs[2] = 1 << 20;
        let d = Decoder {
            bank: 0,
            regs: &regs,
            formats: [Encoding::Unresolved; 4],
            converted_osd: ConvertedOsd::default(),
            osd_double_size: false,
        };
        let error = d
            .planes(|_, _| panic!("Unresolved encoding must fail before any memory read"))
            .unwrap_err();
        assert!(error.contains("native converted plane encoding is unresolved"));
    }

    #[test]
    fn converted_osd_crop_and_phase_move_the_sampled_pixels() {
        let pixels: Vec<u8> = (0..24).flat_map(|i| [i, 0, 0, 255]).collect();
        let header = emulator_codec::encode(0x1000, 4, 6, &pixels).unwrap();
        let mut regs = vec![0; REGISTER_BYTES / 4];
        let a = 0x50 / 4;
        regs[2] = 1 << 20;
        regs[a + 1] = 0x1000;
        regs[a + 3] = 0x2000;
        regs[a + 4] = 1;
        regs[a + 6] = 6 << 16 | 4;
        regs[a + 8] = 6 << 16 | 4;
        regs[a + 9] = 0x10001000;
        let render = |regs: &[u32]| {
            let plane = Decoder {
                bank: 0,
                regs,
                formats: [Encoding::EmulatorConverted; 4],
                converted_osd: ConvertedOsd::default(),
                osd_double_size: false,
            }
            .planes(|address, _| {
                assert_eq!(address, 0x2000);
                Ok(header.to_vec())
            })
            .unwrap()
            .0[0];
            let mut out = vec![0; 4 * 6 * 4];
            fujimod_framebuffer::raster::composite(
                |address, len| {
                    let start = (address - 0x1000) as usize;
                    Ok(pixels[start..start + len].to_vec())
                },
                plane,
                4,
                6,
                &mut out,
            )
            .unwrap();
            out
        };
        let original = render(&regs);
        assert_eq!(original[2], 0);
        assert_eq!(original[4 * 4 * 5 + 2], 20);
        // One row of crop plus one row of phase; the remaining work is clipped.
        regs[a + 10] = 2 << 16;
        regs[a + 11] = 0x1000 << 16;
        let shifted = render(&regs);
        assert_eq!(shifted[2], 8);
        assert_eq!(shifted[4 * 4 * 3 + 2], 20);
        assert_eq!(shifted[4 * 4 * 4 + 2], 0);
        regs[a + 10] = 0;
        regs[a + 11] = 0;
        assert_eq!(render(&regs), original);
        regs[a + 11] = 1;
        let error = Decoder {
            bank: 0,
            regs: &regs,
            formats: [Encoding::EmulatorConverted; 4],
            converted_osd: ConvertedOsd::default(),
            osd_double_size: false,
        }
        .planes(|_, _| Ok(header.to_vec()))
        .unwrap_err();
        assert!(error.contains("fractional start phase"));
    }

    #[test]
    fn mirror_crop_starts_at_row_47_and_reaches_row_552() {
        let pixels: Vec<u8> = (0..600u32)
            .flat_map(|y| [[y as u8, (y >> 8) as u8, 0, 255]; 4].concat())
            .collect();
        let header = emulator_codec::encode(0x1000, 4, 600, &pixels).unwrap();
        let mut regs = vec![0; REGISTER_BYTES / 4];
        let a = 0x50 / 4;
        regs[2] = 1 << 20;
        regs[a + 1] = 0x1000;
        regs[a + 3] = 0x2000;
        regs[a + 4] = 1;
        regs[a + 6] = 600 << 16 | 4;
        regs[a + 8] = 1280 << 16 | 4;
        regs[a + 9] = 0x077f1000;
        regs[a + 10] = 94 << 16;
        let plane = Decoder {
            bank: 0,
            regs: &regs,
            formats: [Encoding::EmulatorConverted; 4],
            converted_osd: ConvertedOsd::default(),
            osd_double_size: false,
        }
        .planes(|_, _| Ok(header.to_vec()))
        .unwrap()
        .0[0];
        let mut out = vec![0; 4 * 1080 * 4];
        fujimod_framebuffer::raster::composite(
            |address, len| {
                let start = (address - 0x1000) as usize;
                Ok(pixels[start..start + len].to_vec())
            },
            plane,
            4,
            1080,
            &mut out,
        )
        .unwrap();
        assert_eq!(&out[..4], &[0, 0, 47, 255]);
        assert_eq!(&out[1079 * 16..1079 * 16 + 4], &[0, 2, 40, 255]);
    }

    /// Picture group words as the stock commit writes them for a packed
    /// 4:2:2 layer: address, second plane, control, stride, source size,
    /// work origin/size, Q12 ratio, crop and phase.
    struct Group {
        address: u64,
        chroma: u64,
        control: u32,
        stride: u32,
        source: (u32, u32),
        work: (u32, u32, u32, u32),
        ratio: (u32, u32),
        crop: u32,
        phase: u32,
    }
    fn regs_with(bank: usize, group: usize, g: &Group) -> Vec<u32> {
        let mut regs = vec![0; REGISTER_BYTES / 4];
        let a = if bank == 0 {
            [0x370, 0x3c0, 0x410, 0x460]
        } else {
            [0x370, 0x3b8, 0x3fc, 0x440]
        }[group]
            / 4;
        regs[2] = 1 << [12, 8, 4, 0][group];
        regs[a] = (g.address >> 32) as u32;
        regs[a + 1] = g.address as u32;
        regs[a + 2] = (g.chroma >> 32) as u32;
        regs[a + 3] = g.chroma as u32;
        regs[a + 4] = g.control;
        regs[a + 5] = g.stride;
        regs[a + 6] = g.source.1 << 16 | g.source.0;
        regs[a + 7] = g.work.1 << 16 | g.work.0;
        regs[a + 8] = g.work.3 << 16 | g.work.2;
        regs[a + 9] = g.ratio.1 << 16 | g.ratio.0;
        regs[a + 10] = g.crop;
        regs[a + 11] = g.phase;
        regs
    }
    fn playback_preview() -> Group {
        // playcont 0x56e5c68: layer 1, 640x480 packed 4:2:2 at the decoder
        // output, the same buffer as second plane, pitch 2 * 640.
        Group {
            address: 0x12c74000,
            chroma: 0x12c74000,
            control: 0,
            stride: 0x500,
            source: (640, 480),
            work: (0, 0, 1280, 960),
            ratio: (0x800, 0x800),
            crop: 0,
            phase: 0,
        }
    }
    fn decode(bank: usize, regs: &[u32]) -> Result<Vec<Plane>, String> {
        Decoder {
            bank,
            regs,
            formats: [Encoding::Unresolved; 4],
            converted_osd: ConvertedOsd::default(),
            osd_double_size: false,
        }
        .planes(|_, _| panic!("picture groups need no header read"))
        .map(|(planes, _)| planes)
    }
    #[test]
    fn two_plane_control_reads_a_shared_chroma_row() {
        let mut group = playback_preview();
        group.address = 0x1000;
        group.chroma = 0x2000;
        group.control = 1;
        group.stride = 4;
        group.source = (4, 2);
        group.work = (0, 0, 4, 2);
        group.ratio = (0x1000, 0x1000);
        let decode = |bank, regs: &[u32]| {
            Decoder {
                bank,
                regs,
                formats: [Encoding::Unresolved; 4],
                converted_osd: ConvertedOsd::default(),
                osd_double_size: false,
            }
            .planes(|_, _| unreachable!())
            .map(|(planes, _)| planes[0])
        };

        // The layout is the descriptor's: the same group decodes alike on either bank.
        let regs = regs_with(0, 2, &group);
        let plane = decode(0, &regs).unwrap();
        assert_eq!(decode(0, &regs_with(0, 3, &group)).unwrap(), plane);
        assert_eq!(
            decode(1, &regs_with(1, 2, &group)).unwrap().order,
            plane.order
        );
        // Two planes need a separate chroma plane.
        group.chroma = group.address;
        assert!(decode(0, &regs_with(0, 2, &group)).is_err());
        group.chroma = 0x2000;

        let y = [16, 235, 81, 145, 235, 16, 81, 145];
        let uv = [128, 128, 90, 240];
        let mut rgba = [0; 4 * 2 * 4];
        fujimod_framebuffer::raster::composite(
            |address, len| {
                assert_eq!(len, 4);
                Ok(match address {
                    0x1000 => y[..4].to_vec(),
                    0x1004 => y[4..].to_vec(),
                    0x2000 => uv.to_vec(),
                    _ => panic!("unexpected plane or row address {address:#x}"),
                })
            },
            plane,
            4,
            2,
            &mut rgba,
        )
        .unwrap();
        assert_eq!(&rgba[..8], &[0, 0, 0, 255, 255, 255, 255, 255]);
        assert_eq!(&rgba[16..24], &[255, 255, 255, 255, 0, 0, 0, 255]);
        assert!(rgba[8] > rgba[9] && rgba[8] > rgba[10]);
        assert_eq!(&rgba[8..16], &rgba[24..32]);

        group.control |= PICTURE_PACKED_10BIT;
        assert!(decode(0, &regs_with(0, 2, &group)).is_err());
    }

    #[test]
    fn playback_preview_scales_to_the_panel() {
        let regs = regs_with(0, 1, &playback_preview());
        let planes = decode(0, &regs).unwrap();
        assert_eq!(planes.len(), 1);
        let p = planes[0];
        assert_eq!(p.address, 0x12c74000);
        assert_eq!(p.stride, 0x500);
        assert_eq!((p.source_x, p.source_y), (0, 0));
        assert_eq!((p.source_width, p.source_height), (640, 480));
        assert_eq!((p.work_width, p.work_height), (1280, 960));
        assert_eq!(p.sampling, Some([0x800, 0x800]));
        assert_eq!(p.order, PixelOrder::YyCbCr);
        // Live view programs no second plane; that stays accepted.
        let mut live = playback_preview();
        live.chroma = 0;
        assert_eq!(decode(1, &regs_with(1, 0, &live)).unwrap()[0], p);
    }
    #[test]
    fn start_phase_moves_the_source_origin() {
        let mut g = playback_preview();
        g.work = (0, 0, 600, 400);
        g.ratio = (0x1000, 0x1000);
        // Crop 2 pixels (half-pixel units), phase 1.5 and 3.0 pixels (Q12).
        g.crop = 8 << 16 | 4;
        g.phase = 0x3000 << 16 | 0x1800;
        let p = decode(1, &regs_with(1, 1, &g)).unwrap()[0];
        assert_eq!((p.source_x, p.source_y), (3, 7));
        assert_eq!((p.source_width, p.source_height), (600, 400));
        // The offset still has to fit inside the programmed source.
        g.work = (0, 0, 640, 480);
        let error = decode(1, &regs_with(1, 1, &g)).unwrap_err();
        assert!(error.contains("exceeds programmed dimensions"), "{error}");
        // Bit 15 of a phase half is not decoded.
        g.work = (0, 0, 600, 400);
        g.phase = 0x8000;
        let error = decode(1, &regs_with(1, 1, &g)).unwrap_err();
        assert!(error.contains("+0x2c=0x8000"), "{error}");
    }
    #[test]
    fn refusals_name_the_group_and_its_words() {
        // 10-bit split layout (playcont 0x56e5d28): chroma after the luma.
        let mut g = playback_preview();
        g.control = PICTURE_PACKED_10BIT;
        g.chroma = 0x12c74000 + 0x64000;
        g.stride = 640 / 6 * 8;
        let error = decode(0, &regs_with(0, 1, &g)).unwrap_err();
        for part in [
            "unsupported picture address/packing/fractional phase",
            "bank0 group1",
            "0xff990000+0x3c0",
            "10-bit",
            "+04=0x12c74000",
            "+0c=0x12cd8000",
            "+10(control)=0x100",
            "+14(stride)=0x350",
        ] {
            assert!(error.contains(part), "{part}: {error}");
        }
        for (control, chroma, reason) in [
            (1, 0, "separate chroma plane"),
            (2, 0, "descriptor format"),
            (1 << 16, 0, "undecoded control bits"),
            (0, 0x1000_0000, "second plane differs"),
        ] {
            let mut g = playback_preview();
            g.control = control;
            g.chroma = chroma;
            let error = decode(1, &regs_with(1, 2, &g)).unwrap_err();
            assert!(error.contains(reason), "{reason}: {error}");
            assert!(error.contains("bank1 group2"), "{error}");
        }
        let mut regs = regs_with(0, 0, &playback_preview());
        regs[0x370 / 4] = 8;
        let error = decode(0, &regs).unwrap_err();
        assert!(error.contains("address-high"), "{error}");
    }
}
