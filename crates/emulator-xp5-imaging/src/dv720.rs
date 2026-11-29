//! DV720 command-list completion with an external detector output source.
//!
//! The accelerator boots from a programmed address, then takes each job from
//! its shared DMA mailbox. A job is a chain of register packets. Match the
//! configured detector heads by the dimensions and operation in their DMA
//! packets, and write to the output address carried by each packet.

use crate::af_inputs::{Layout, Scenario};
use fujimod_emulator_devices::{Cx, Device};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

const DSP_CONTROL: u64 = 0x800;
const START: u64 = 0x804;
const DONE: u64 = 0x808;
const BOOT_ADDRESS: u64 = 0x810;
const CONV_CONFIGURATION: u32 = 0x0021_f004;
const PACKET_LENGTH_BITS: u32 = 0x0000_0ff8;
const MAX_LIST_BYTES: usize = 0x1_0000;
const MAX_LISTS: usize = 32;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub irq: u32,
    pub delay_ticks: u64,
    pub ticks_per_ms: u64,
    pub mailbox_from_boot: u32,
    pub af_inputs: Layout,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct State {
    words: BTreeMap<u64, u32>,
    due: Option<u64>,
}

pub struct Dv720 {
    base: u64,
    size: u64,
    options: Options,
    scenario: Scenario,
    state: State,
}

impl Dv720 {
    pub fn new(base: u64, size: u64, options: Options, scenario: Scenario) -> Result<Self, String> {
        options.af_inputs.validate()?;
        if base & 3 != 0
            || size <= BOOT_ADDRESS
            || size & 3 != 0
            || base.checked_add(size).is_none()
            || !(32..1020).contains(&options.irq)
            || options.ticks_per_ms == 0
            || options.delay_ticks == 0
            || options.mailbox_from_boot & 3 != 0
        {
            return Err("invalid DV720 options".into());
        }
        Ok(Self {
            base,
            size,
            options,
            scenario,
            state: State::default(),
        })
    }

    fn offset(&self, address: u64, bytes: u8) -> Option<u64> {
        address
            .checked_sub(self.base)
            .filter(|offset| bytes == 4 && offset & 3 == 0 && *offset < self.size)
    }

    fn word(&self, offset: u64) -> u32 {
        self.state.words.get(&offset).copied().unwrap_or(0)
    }

    fn check(&self, state: &State) -> Result<(), String> {
        if state
            .words
            .keys()
            .any(|&offset| offset >= self.size || offset & 3 != 0)
        {
            return Err("DV720 checkpoint has a register outside the window".into());
        }
        Ok(())
    }

    fn complete(&self, cx: &mut Cx<'_>, due: u64) -> Result<(), String> {
        let mailbox =
            u64::from(self.word(BOOT_ADDRESS)) + u64::from(self.options.mailbox_from_boot);
        let request = cx.ram_bytes(mailbox, 12)?;
        let mut address = word(&request, 0);
        let mut count = word(&request, 4);
        if word(&request, 8) != 1 {
            return Err("DV720 command mailbox is not submitted".into());
        }
        let layout = &self.options.af_inputs;
        let boxes = self.scenario.boxes_at(due / self.options.ticks_per_ms);
        let mut writes = Vec::new();
        for _ in 0..MAX_LISTS {
            let size = usize::try_from(count)
                .unwrap_or(usize::MAX)
                .saturating_mul(8);
            if address == 0 || address & 7 != 0 || !(8..=MAX_LIST_BYTES).contains(&size) {
                return Err("invalid DV720 command-list address or size".into());
            }
            let list = cx.ram_bytes(u64::from(address), size)?;
            let mut cursor = 0;
            let mut next = None;
            while cursor + 8 <= list.len() {
                let header = word(&list, cursor);
                if header & 1 != 0 {
                    next = Some((word(&list, cursor + 4), (header & !7) / 8));
                    break;
                }
                let payload = (((header & PACKET_LENGTH_BITS) >> 3) as usize + 1) * 4;
                let end = cursor + 4 + payload;
                let packet = list
                    .get(cursor..end)
                    .ok_or("truncated DV720 command packet")?;
                if header & !PACKET_LENGTH_BITS == CONV_CONFIGURATION
                    && let Some((output, head)) = detector_output(packet, layout)
                {
                    writes.push((output, head));
                }
                cursor = end;
            }
            let Some((address_next, count_next)) = next else {
                for (output, head) in writes {
                    cx.ram_write(u64::from(output), &layout.tensor(head, boxes))?;
                }
                return Ok(());
            };
            address = address_next;
            count = count_next;
        }
        Err("DV720 command-list chain exceeds its bound".into())
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn detector_output<'a>(
    packet: &[u8],
    layout: &'a Layout,
) -> Option<(u32, &'a crate::af_inputs::Head)> {
    // This packet configures a single channel-preserving 1×1 output stage.
    // The shape distinguishes the three scales. Intermediate convolutions may
    // also have 120 output channels, but use different input channels and ops.
    if packet.len() < 0x50
        || word(packet, 4) != 1
        || word(packet, 0xc) != 120 << 16 | 1
        || word(packet, 0x20) & 0xffff != 1
        || word(packet, 0x24) & 0xffff != 120
        || word(packet, 0x24) >> 16 != 0
        || word(packet, 0x28) & 0xffff != 1
    {
        return None;
    }
    let shape = word(packet, 8);
    let head = layout
        .heads
        .iter()
        .find(|head| shape == u32::from(head.grid) * 0x1_0001)?;
    let output = word(packet, 0x18);
    (output != 0 && output & 0xf == 0).then_some((output, head))
}

impl Device for Dv720 {
    fn name(&self) -> &'static str {
        "dv720"
    }

    fn read(&mut self, cx: &mut Cx<'_>, address: u64, bytes: u8) -> u64 {
        let Some(offset) = self.offset(address, bytes) else {
            cx.unmodeled();
            return 0;
        };
        u64::from(self.word(offset))
    }

    fn write(&mut self, cx: &mut Cx<'_>, address: u64, bytes: u8, value: u64) {
        let Some(offset) = self.offset(address, bytes) else {
            cx.unmodeled();
            return;
        };
        self.state.words.insert(offset, value as u32);
        if offset == DSP_CONTROL && value & 1 == 0 {
            self.state.due = None;
            self.state.words.insert(DONE, 0);
        } else if offset == START
            && value & 1 != 0
            && self.state.due.is_none()
            && self.word(DSP_CONTROL) & 1 != 0
        {
            let Some(due) = cx.now().checked_add(self.options.delay_ticks) else {
                cx.fail("DV720 deadline overflow");
                return;
            };
            self.state.words.insert(DONE, 0);
            self.state.due = Some(due);
        }
    }

    fn advance(&mut self, cx: &mut Cx<'_>) {
        let Some(due) = self.state.due.filter(|due| *due <= cx.now()) else {
            return;
        };
        if let Err(error) = self.complete(cx, due) {
            cx.fail(&error);
            return;
        }
        self.state.due = None;
        self.state.words.insert(DONE, 1);
        cx.pulse_irq(self.options.irq);
    }

    fn next_deadline(&self, _now: u64) -> Option<u64> {
        self.state.due
    }

    fn save(&self) -> Value {
        serde_json::to_value(&self.state).expect("DV720 state is serializable")
    }

    fn restore(&mut self, value: &Value) -> Result<(), String> {
        let state: State =
            serde_json::from_value(value.clone()).map_err(|error| error.to_string())?;
        self.check(&state)?;
        self.state = state;
        Ok(())
    }

    fujimod_emulator_devices::checkpoint_state!(state: State, Self::check);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::af_inputs::Head;
    use fujimod_emulator_devices::test_host::recording::RecordingHost;

    const BASE: u64 = 0xffe0_0000;
    const IRQ: u32 = 224;
    const START_TICK: u64 = 1_000_000_000;
    const OUTPUT: usize = 0x6000;

    #[test]
    fn due_dma_uses_the_live_scenario_after_restoring_pending_device_state() {
        let options = || Options {
            irq: IRQ,
            delay_ticks: 200_000,
            ticks_per_ms: 1_000_000,
            mailbox_from_boot: 0x4f00,
            af_inputs: Layout {
                source_crop: [0, 60, 640, 360],
                network_size: 416,
                heads: vec![Head {
                    grid: 13,
                    anchors: [[91, 162], [158, 205], [250, 332]],
                }],
                face_class: 1,
                eye_classes: [3, 4],
            },
        };
        let mut default = Dv720::new(BASE, 0x1000, options(), Scenario::default()).unwrap();
        let scenario = Scenario::parse(
            br#"{
            "scene":{"layers":[{"rect":"background","focus":3000}]},
            "faces":[{"t_ms":1000,"boxes":[{"rect":[199,150,160,118],"kind":"face","id":42,
                       "eyes":[],"layer":0}]}]
        }"#,
        )
        .unwrap();
        let mut configured = Dv720::new(BASE, 0x1000, options(), scenario).unwrap();
        assert_eq!(
            default.checkpoint().unwrap(),
            configured.checkpoint().unwrap()
        );

        let mut host = RecordingHost {
            now: START_TICK,
            ram: vec![0; 0x16000],
            ..Default::default()
        };
        let put = |bytes: &mut [u8], at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        let list = 0x1000;
        let mailbox = 0x5000;
        put(&mut host.ram, mailbox, list as u32);
        put(&mut host.ram, mailbox + 4, 11); // One 80-byte packet and the 8-byte done packet.
        put(&mut host.ram, mailbox + 8, 1);
        put(&mut host.ram, list, CONV_CONFIGURATION | (18 << 3));
        put(&mut host.ram, list + 4, 1);
        put(&mut host.ram, list + 8, 13 * 0x1_0001);
        put(&mut host.ram, list + 0xc, 120 << 16 | 1);
        put(&mut host.ram, list + 0x18, OUTPUT as u32);
        put(&mut host.ram, list + 0x20, 1);
        put(&mut host.ram, list + 0x24, 120);
        put(&mut host.ram, list + 0x28, 1);
        put(&mut host.ram, list + 0x50, 0x0108_f004);
        put(&mut host.ram, list + 0x54, 1);
        {
            let mut cx = Cx::new(&mut host, 0, 0, 0);
            default.write(&mut cx, BASE + BOOT_ADDRESS, 4, 0x100);
            default.write(&mut cx, BASE + DSP_CONTROL, 4, 1);
            default.write(&mut cx, BASE + START, 4, 1);
            assert!(cx.refusal().is_none());
        }
        let saved = default.checkpoint().unwrap();
        configured.restore_checkpoint(&saved).unwrap();
        assert_eq!(saved, configured.checkpoint().unwrap());
        {
            let mut cx = Cx::new(&mut host, 0, 0, 0);
            configured.advance(&mut cx);
            assert_eq!(configured.read(&mut cx, BASE + DONE, 4), 0);
        }
        host.now = START_TICK + 200_000;
        let len = configured.options.af_inputs.heads[0].bytes();
        let fire = |device: &mut Dv720, host: &mut RecordingHost| {
            let mut cx = Cx::new(host, 0, 0, 0);
            device.advance(&mut cx);
            assert!(cx.refusal().is_none(), "{:?}", cx.refusal());
            assert_eq!(device.read(&mut cx, BASE + DONE, 4), 1);
        };
        fire(&mut default, &mut host);
        let empty_bytes = host.ram[OUTPUT..OUTPUT + len].to_vec();
        fire(&mut configured, &mut host);
        assert_ne!(&host.ram[OUTPUT..OUTPUT + len], &empty_bytes);
        assert_eq!(
            configured.checkpoint().unwrap(),
            default.checkpoint().unwrap()
        );
        assert_eq!(
            host.irqs,
            [(IRQ, true), (IRQ, false), (IRQ, true), (IRQ, false)]
        );
    }
}
