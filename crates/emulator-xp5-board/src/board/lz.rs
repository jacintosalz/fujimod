//! Connect the selected XP5 LZ window to the register engine.
use fujimod_emulator_devices::graph::{ClockGate, DeviceGraph, DeviceWindow, Mapping};
use fujimod_emulator_devices::lz_osd::Decompressor;
use fujimod_emulator_xp5_display::lz::{AddressHigh, PlaneCodec};
use fujimod_emulator_xp5_io::gates::Gates;
use std::any::Any;
use std::sync::{Arc, Mutex};

const CLOCK_REGISTER: u64 = 0xff90c310;
const CLOCK_ENABLE: u32 = 1 << 14;

pub fn register(bus: &mut DeviceGraph, base: u64, size: u64) -> Result<(), String> {
    let high = Arc::new(Mutex::new([0; 2]));
    bus.register(0xff90e708, 8, Box::new(AddressHigh(high.clone())))?;
    bus.register(
        base,
        size,
        Box::new(Decompressor::new(
            base,
            201,
            high,
            Some(Box::new(PlaneCodec)),
        )),
    )?;
    Ok(())
}

pub(super) fn wire_clock(bus: &mut DeviceGraph, window: &DeviceWindow) -> Result<(), String> {
    let (block, stall) = match (
        window.options.get("clock_block"),
        window.options.get("clock_stall"),
    ) {
        (None, None) => return Ok(()),
        (Some(toml::Value::String(block)), Some(toml::Value::Boolean(stall))) => (block, *stall),
        _ => return Err("invalid LZ clock gate".into()),
    };
    let source = bus.at(CLOCK_REGISTER)?;
    let source: &dyn Any = &*bus.nodes[source].device;
    let register = source
        .downcast_ref::<Gates>()
        .and_then(|gates| gates.register_mirror(CLOCK_REGISTER))
        .ok_or("LZ requires its clock-controller latch")?;
    let target = bus.at(window.base)?;
    let engine: &mut dyn Any = &mut *bus.nodes[target].device;
    engine
        .downcast_mut::<Decompressor>()
        .ok_or("LZ clock gate requires an LZ engine")?
        .wire_clock(register, CLOCK_ENABLE);
    bus.gate_mmio(
        target,
        ClockGate {
            block: block.clone(),
            mapping: Mapping {
                base: window.base,
                size: window.size,
            },
            stall,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use fujimod_catalog_resolution::ResolvedConfiguration;
    use fujimod_emulator::board::bus::{Bus, Mode};
    use fujimod_emulator_devices::Device;
    use fujimod_emulator_devices::test_host::recording::RecordingHost;

    #[test]
    fn xh2s_lz_stalls_when_the_clock_controller_disables_it() {
        let resolved = ResolvedConfiguration::bundled("xh2s-730").unwrap();
        let windows =
            crate::boot::device_windows(&resolved, &crate::boot::catalog_dram(&resolved)).unwrap();
        let window = windows.iter().find(|w| w.kind == "lz").unwrap();

        let mut graph = DeviceGraph::new();
        register(&mut graph, window.base, window.size).unwrap();
        let source = graph
            .register(0xff90c000, 0x1000, Box::new(Gates::new(false)))
            .unwrap();
        wire_clock(&mut graph, window).unwrap();

        let mut bus = Bus::from_graph(Mode::Strict, graph).unwrap();
        let mut host = RecordingHost::default();
        let status = window.base + 0x64;
        let read =
            |bus: &mut Bus, host: &mut RecordingHost| bus.access(host, 0, 0x1000, status, 4, None);
        assert!(
            read(&mut bus, &mut host)
                .unwrap_err()
                .contains("lz is unclocked")
        );

        bus.access(&mut host, 0, 0x1004, CLOCK_REGISTER, 4, Some(0x4000))
            .unwrap();
        assert_eq!(read(&mut bus, &mut host).unwrap(), 0x1010001);
        bus.access(&mut host, 0, 0x1008, window.base + 0x40, 4, Some(1))
            .unwrap();
        let enabled = bus.device::<Gates>(source).unwrap().checkpoint().unwrap();

        bus.access(&mut host, 0, 0x100c, CLOCK_REGISTER, 4, Some(0x2000))
            .unwrap();
        assert!(
            read(&mut bus, &mut host)
                .unwrap_err()
                .contains("lz is unclocked")
        );
        bus.device_mut::<Gates>(source)
            .unwrap()
            .restore_checkpoint(&enabled)
            .unwrap();
        assert_eq!(read(&mut bus, &mut host).unwrap(), 0x1010001);
    }
}
