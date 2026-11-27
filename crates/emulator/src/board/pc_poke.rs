//! Explicit debugger writes. Device models never consume these specifications.
use super::{Board, RunCode, State};
use fujimod_emulator_cpu::{Cpu, Hook, HookRange};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    ffi::c_void,
    rc::{Rc, Weak},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcPoke {
    pub pc: u64,
    pub address: u64,
    pub value: u64,
    pub size: u8,
    pub hit: Option<u64>,
}

impl PcPoke {
    pub fn validate(&self) -> Result<(), String> {
        let size = self.size;
        if self.pc & 1 != 0
            || !matches!(size, 1 | 2 | 4 | 8)
            || (size < 8 && self.value >= (1u64 << (8 * size)))
            || self.hit == Some(0)
        {
            return Err("invalid PC poke address, size, value or hit count".into());
        }
        Ok(())
    }
}

struct Trigger {
    count: u64,
    writes: Vec<PcPoke>,
}

pub(super) struct Watch {
    state: Weak<RefCell<State>>,
    cpus: Weak<Vec<Rc<dyn Cpu>>>,
    triggers: Rc<RefCell<BTreeMap<u64, Trigger>>>,
    core: usize,
    ticks_per_second: u64,
}

unsafe fn entered(pc: u64, _: u32, data: *mut c_void) {
    let watch = unsafe { &*data.cast::<Watch>() };
    let (Some(state), Some(cpus)) = (watch.state.upgrade(), watch.cpus.upgrade()) else {
        return;
    };
    let mut triggers = watch.triggers.borrow_mut();
    let Some(trigger) = triggers.get_mut(&pc) else {
        return;
    };
    trigger.count = trigger.count.saturating_add(1);
    let hit = trigger.count;
    let mut state = state.borrow_mut();
    let extra = cpus[watch.core]
        .instruction_progress()
        .unwrap_or(state.accounted[watch.core])
        .saturating_sub(state.accounted[watch.core]);
    let elapsed = state
        .timeline
        .ratio()
        .advance_phase(state.timeline.phase(), extra)
        .map(|v| v.0)
        .unwrap_or(0)
        .min(u64::MAX as u128) as u64;
    let tick = state.timeline.now().saturating_add(elapsed);
    for poke in trigger
        .writes
        .iter()
        .filter(|poke| poke.hit.is_none_or(|n| n == hit))
    {
        let bytes = poke.value.to_le_bytes();
        let bytes = &bytes[..usize::from(poke.size)];
        state.code_run = RunCode::Unknown;
        state.memory.watch_transfer(
            super::write_watch::WriteSource::Host,
            poke.address,
            bytes,
            tick,
        );
        let result = state
            .memory
            .write_host(&cpus, &state.exclusive, poke.address, bytes)
            .or_else(|_| {
                cpus[0].write_memory(poke.address, bytes)?;
                super::notify_memory(
                    &cpus,
                    &state.mprofile,
                    &state.exclusive,
                    0,
                    poke.address,
                    bytes.len(),
                )
            });
        if let Err(error) = result {
            state.error = Some(format!(
                "poke-at-pc {pc:#x} address {:#x}: {error}",
                poke.address
            ));
            let _ = cpus[watch.core].stop();
            return;
        }
        eprintln!(
            "FUJIMOD XP5 poke-at-pc: pc={pc:#x} addr={:#x} value={:#x} hit={hit} core={} at {:.6} s",
            poke.address,
            poke.value,
            watch.core,
            tick as f64 / watch.ticks_per_second as f64
        );
    }
}

impl Board {
    /// Install session-local host writes before the selected instructions run.
    /// Counts start on installation and are shared across processors.
    pub fn poke_at_pcs(&mut self, pokes: &[PcPoke], ticks_per_second: u64) -> Result<(), String> {
        if pokes.is_empty() {
            return Ok(());
        }
        if ticks_per_second == 0 || pokes.len() > 4096 || !self.poke_watches.is_empty() {
            return Err("invalid or repeated PC poke installation".into());
        }
        let mut triggers = BTreeMap::new();
        for poke in pokes {
            poke.validate()?;
            triggers
                .entry(poke.pc)
                .or_insert_with(|| Trigger {
                    count: 0,
                    writes: vec![],
                })
                .writes
                .push(*poke);
        }
        let addresses: Vec<_> = triggers.keys().copied().collect();
        let triggers = Rc::new(RefCell::new(triggers));
        for core in 0..self.cpus.len() {
            let mut watch = Box::new(Watch {
                state: Rc::downgrade(&self.state),
                cpus: Rc::downgrade(&self.cpus),
                triggers: triggers.clone(),
                core,
                ticks_per_second,
            });
            let data = (&mut *watch as *mut Watch).cast();
            self.poke_watches.push(watch);
            for &pc in &addresses {
                let hook = unsafe {
                    self.cpus[core].install_hook(Hook::Instruction {
                        callback: entered,
                        data,
                        range: HookRange::Inclusive { begin: pc, end: pc },
                    })?
                };
                self.hooks.push((core, hook));
            }
        }
        Ok(())
    }
}
