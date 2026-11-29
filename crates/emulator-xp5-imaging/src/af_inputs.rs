//! Time-held face detections supplied as external input to a detector.

use half::f16;
use serde::Deserialize;
use std::collections::HashSet;

pub type Rect = [u32; 4];

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub scene: Scene,
    pub faces: Vec<Frame>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub layers: Vec<Layer>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub rect: LayerRect,
    pub focus: Focus,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum LayerRect {
    Rect(Rect),
    Fill(Fill),
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fill {
    Background,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Focus {
    Fixed(u16),
    Keyframes(Vec<FocusKeyframe>),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FocusKeyframe {
    pub t_ms: u64,
    pub focus: u16,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub t_ms: u64,
    pub boxes: Vec<Detection>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Detection {
    pub rect: Rect,
    pub kind: Kind,
    pub id: u32,
    #[serde(default)]
    pub eyes: Vec<Rect>,
    pub layer: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Face,
}

impl Scenario {
    pub fn from_env() -> Result<Self, String> {
        let Some(path) = std::env::var_os("XT5_AF_SCENARIO").filter(|path| !path.is_empty()) else {
            return Ok(Self::default());
        };
        let bytes =
            std::fs::read(&path).map_err(|error| format!("XT5_AF_SCENARIO {path:?}: {error}"))?;
        Self::parse(&bytes).map_err(|error| format!("XT5_AF_SCENARIO {path:?}: {error}"))
    }

    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        let scenario: Self = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
        let valid_rect = |[x, y, w, h]: Rect| {
            w > 0 && h > 0 && x.checked_add(w).is_some() && y.checked_add(h).is_some()
        };
        if scenario
            .faces
            .windows(2)
            .any(|pair| pair[0].t_ms >= pair[1].t_ms)
        {
            return Err("face entry times must increase strictly".into());
        }
        for layer in &scenario.scene.layers {
            if let LayerRect::Rect(rect) = layer.rect
                && !valid_rect(rect)
            {
                return Err("scene layer rectangle is empty or overflows".into());
            }
            if let Focus::Keyframes(keys) = &layer.focus
                && (keys.is_empty() || keys.windows(2).any(|pair| pair[0].t_ms >= pair[1].t_ms))
            {
                return Err("focus keyframe times must increase strictly".into());
            }
        }
        for frame in &scenario.faces {
            for detection in &frame.boxes {
                if !valid_rect(detection.rect)
                    || detection.eyes.len() > 2
                    || !detection.eyes.iter().copied().all(valid_rect)
                    || detection.layer >= scenario.scene.layers.len()
                {
                    return Err(format!(
                        "invalid rectangle, eyes, or layer for face {}",
                        detection.id
                    ));
                }
            }
        }
        Ok(scenario)
    }

    pub fn boxes_at(&self, t_ms: u64) -> &[Detection] {
        let next = self.faces.partition_point(|frame| frame.t_ms <= t_ms);
        next.checked_sub(1)
            .map_or(&[], |index| self.faces[index].boxes.as_slice())
    }
}

const CLASS_COUNT: usize = 32;
const ANCHORS: usize = 3;
const LANES: usize = 8;
const CHANNELS_PER_ANCHOR: usize = 40;
const BACKGROUND_LOGIT: f32 = -16.0;
const DETECTION_LOGIT: f32 = 8.0;

/// Detector heads have separate DMA destinations. All dimensions use the
/// scenario's [left, top, width, height] order.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    pub network_size: u16,
    pub source_crop: Rect,
    pub heads: Vec<Head>,
    pub face_class: usize,
    pub eye_classes: [usize; 2],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Head {
    pub grid: u16,
    pub anchors: [[u16; 2]; ANCHORS],
}

impl Head {
    pub fn bytes(&self) -> usize {
        usize::from(self.grid).pow(2) * ANCHORS * CHANNELS_PER_ANCHOR * 2
    }

    fn offset(&self, row: usize, column: usize, anchor: usize, field: usize) -> usize {
        let grid = usize::from(self.grid);
        let channel = anchor * CHANNELS_PER_ANCHOR + field;
        let plane = channel / LANES;
        let lane = channel % LANES;
        (((plane * grid + row) * grid + column) * LANES + lane) * 2
    }
}

impl Layout {
    pub fn validate(&self) -> Result<(), String> {
        let [x, y, w, h] = self.source_crop;
        if self.network_size == 0
            || w == 0
            || h == 0
            || x.checked_add(w).is_none()
            || y.checked_add(h).is_none()
            || self.heads.is_empty()
            || self.heads.len() > 8
            || self
                .heads
                .iter()
                .map(|head| head.grid)
                .collect::<HashSet<_>>()
                .len()
                != self.heads.len()
            || self.heads.iter().any(|head| {
                head.grid == 0
                    || head.grid > 128
                    || head.anchors.iter().flatten().any(|size| *size == 0)
            })
            || [self.face_class, self.eye_classes[0], self.eye_classes[1]]
                .iter()
                .any(|class| *class >= CLASS_COUNT)
        {
            return Err("invalid AF detector tensor layout".into());
        }
        Ok(())
    }

    pub fn tensor(&self, head: &Head, boxes: &[Detection]) -> Vec<u8> {
        let grid = usize::from(head.grid);
        let mut tensor = vec![0; head.bytes()];
        let mut occupied = HashSet::new();
        for row in 0..grid {
            for column in 0..grid {
                for anchor in 0..ANCHORS {
                    put(
                        &mut tensor,
                        head.offset(row, column, anchor, 4),
                        BACKGROUND_LOGIT,
                    );
                }
            }
        }
        let [crop_x, crop_y, crop_w, crop_h] = self.source_crop;
        let parts = boxes.iter().flat_map(|face| {
            std::iter::once((face.rect, self.face_class))
                .chain(face.eyes.iter().copied().zip(self.eye_classes))
        });
        for ([x, y, w, h], class) in parts {
            let left = x.max(crop_x);
            let top = y.max(crop_y);
            let right = (x + w).min(crop_x + crop_w);
            let bottom = (y + h).min(crop_y + crop_h);
            if left >= right || top >= bottom {
                continue;
            }
            // Sample the centre of each integer output bin so FP16 rounding
            // does not push the stock decoder's truncation into the prior bin.
            let width = ((right - left) as f32 + 0.5) / crop_w as f32;
            let height = ((bottom - top) as f32 + 0.5) / crop_h as f32;
            let cx = ((left - crop_x) as f32 + 0.5) / crop_w as f32 + width * 0.5;
            let cy = ((top - crop_y) as f32 + 0.5) / crop_h as f32 + height * 0.5;
            let network = f32::from(self.network_size);
            let slot = self
                .heads
                .iter()
                .flat_map(|candidate| {
                    let size = f32::from(candidate.grid);
                    let column = ((cx * size) as usize).min(usize::from(candidate.grid) - 1);
                    let row = ((cy * size) as usize).min(usize::from(candidate.grid) - 1);
                    candidate
                        .anchors
                        .iter()
                        .enumerate()
                        .map(move |(anchor, &[aw, ah])| {
                            let tw = (width * network / f32::from(aw)).ln();
                            let th = (height * network / f32::from(ah)).ln();
                            ((candidate.grid, row, column, anchor), tw, th)
                        })
                })
                .filter(|(slot, _, _)| !occupied.contains(slot))
                .min_by(|(_, aw, ah), (_, bw, bh)| {
                    (aw.abs() + ah.abs()).total_cmp(&(bw.abs() + bh.abs()))
                });
            let Some(((scale, row, column, anchor), tw, th)) = slot else {
                continue;
            };
            occupied.insert((scale, row, column, anchor));
            if scale != head.grid {
                continue;
            }
            let grid_scale = f32::from(scale);
            let logit = |p: f32| {
                let p = p.clamp(0.000_1, 0.999_9);
                (p / (1.0 - p)).ln()
            };
            for (field, value) in [
                logit(cx * grid_scale - column as f32),
                logit(cy * grid_scale - row as f32),
                tw,
                th,
                DETECTION_LOGIT,
            ]
            .into_iter()
            .enumerate()
            {
                put(&mut tensor, head.offset(row, column, anchor, field), value);
            }
            for index in 0..CLASS_COUNT {
                let value = if index == class {
                    DETECTION_LOGIT
                } else {
                    BACKGROUND_LOGIT
                };
                put(
                    &mut tensor,
                    head.offset(row, column, anchor, 5 + index),
                    value,
                );
            }
        }
        tensor
    }
}

fn put(tensor: &mut [u8], offset: usize, value: f32) {
    tensor[offset..offset + 2].copy_from_slice(&f16::from_f32(value).to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = br#"{
        "scene":{"layers":[
            {"rect":[100,100,80,100],"focus":[{"t_ms":0,"focus":2000},{"t_ms":800,"focus":2100}]},
            {"rect":"background","focus":3500}
        ]},
        "faces":[
            {"t_ms":0,"boxes":[]},
            {"t_ms":1000,"boxes":[{"rect":[100,100,80,100],"kind":"face","id":1,
                       "eyes":[[112,122,12,9],[154,122,12,9]],"layer":0}]},
            {"t_ms":1500,"boxes":[]}
        ]
    }"#;

    fn layout() -> Layout {
        Layout {
            network_size: 416,
            source_crop: [20, 10, 640, 360],
            heads: vec![Head {
                grid: 52,
                anchors: [[10, 13], [16, 30], [33, 23]],
            }],
            face_class: 1,
            eye_classes: [3, 4],
        }
    }

    #[test]
    fn holds_boxes_on_guest_time_and_retains_focus_keyframes() {
        let scenario = Scenario::parse(FIXTURE).unwrap();
        assert!(scenario.boxes_at(999).is_empty());
        assert_eq!(scenario.boxes_at(1000)[0].id, 1);
        assert_eq!(scenario.boxes_at(1499)[0].layer, 0);
        assert!(scenario.boxes_at(1500).is_empty());
        let Focus::Keyframes(keys) = &scenario.scene.layers[0].focus else {
            panic!()
        };
        assert_eq!(keys[1].focus, 2100);
    }

    #[test]
    fn no_scenario_and_empty_frames_produce_identical_tensor_bytes() {
        let scenario = Scenario::parse(FIXTURE).unwrap();
        let layout = layout();
        let head = &layout.heads[0];
        let default = layout.tensor(head, Scenario::default().boxes_at(0));
        assert_eq!(default, layout.tensor(head, scenario.boxes_at(999)));
        assert_eq!(default, layout.tensor(head, scenario.boxes_at(1500)));
        assert!(decode(&layout, head, &default).is_empty());
    }

    #[test]
    fn decoder_recovers_face_and_eye_rectangles_with_crop_offsets() {
        let scenario = Scenario::parse(FIXTURE).unwrap();
        let layout = layout();
        let head = &layout.heads[0];
        let tensor = layout.tensor(head, scenario.boxes_at(1000));
        let mut actual = decode(&layout, head, &tensor);
        actual.sort_unstable();
        assert_eq!(
            actual,
            [
                (1, [100, 100, 80, 100]),
                (3, [112, 122, 12, 9]),
                (4, [154, 122, 12, 9]),
            ]
        );
    }

    /// Independent scalar reference for the firmware's packed FP16 reader,
    /// score admission, box transform, crop and integer truncation.
    fn decode(layout: &Layout, head: &Head, bytes: &[u8]) -> Vec<(usize, Rect)> {
        let mut decoded = Vec::new();
        let n = usize::from(head.grid);
        let [ox, oy, cw, ch] = layout.source_crop;
        let (cw, ch) = (cw as f32, ch as f32);
        let sigmoid = |v: f32| (v * 0.5).tanh() * 0.5 + 0.5;
        for y in 0..n {
            for x in 0..n {
                for (a, [aw, ah]) in head.anchors.iter().copied().enumerate() {
                    let get = |f| {
                        let c: usize = 40 * a + f;
                        let at = 2 * (c % 8 + 8 * (x + n * (y + n * (c / 8))));
                        f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
                    };
                    if get(4) <= (0.6_f32 / 0.4).ln() {
                        continue;
                    }
                    let class = (0..32).find(|&c| {
                        let score = sigmoid(get(4)) * sigmoid(get(5 + c));
                        (0.5..1.0).contains(&score)
                    });
                    let Some(class) = class else { continue };
                    let net = f32::from(layout.network_size);
                    let w = f32::from(aw) * get(2).exp() / net;
                    let h = f32::from(ah) * get(3).exp() / net;
                    let left =
                        (((x as f32 + sigmoid(get(0))) / n as f32 - w / 2.0) * cw).clamp(0.0, cw);
                    let top =
                        (((y as f32 + sigmoid(get(1))) / n as f32 - h / 2.0) * ch).clamp(0.0, ch);
                    let width = (left + w * cw).min(cw) - left;
                    let height = (top + h * ch).min(ch) - top;
                    decoded.push((
                        class,
                        [
                            ox + left as u32,
                            oy + top as u32,
                            width as u32,
                            height as u32,
                        ],
                    ));
                }
            }
        }
        decoded
    }
}
