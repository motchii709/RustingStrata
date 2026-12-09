//! CPU side of the expert split, without per-layer stream syncs. For each MoE layer the GPU writes routing ids,
//! weights, cache slots and (when some expert missed) the normed activation into host-mapped pinned memory, then
//! raises the layer's request flag (on CUDA a layer with no miss raises only its skip flag). This worker spins on the
//! flag, computes the missed experts with `cpu_moe`, writes their weighted sum back and raises the done flag, which the
//! GPU combine kernel waits on only if the layer missed.

use crate::model::Model;
use crate::backend::{Backend, Buf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Word offsets inside one layer's mailbox. Flags sit on separate cache lines.
pub const REQ: usize = 0;
/// Tokens in the request (1 for decode, up to `TMAX` for a multi-token verify).
pub const NTOK: usize = 1;
/// Raised instead of REQ, with no data, when no expert of the layer missed (CUDA only; Vulkan raises REQ).
pub const SKIP: usize = 2;
/// Vulkan: the combine's verdict on its wait (0 open, 1 the worker answered, 2 gave up; see mb_wait.glsl).
pub const VERDICT: usize = 8;
pub const DONE: usize = 16;
pub const IDS: usize = 32;

/// Most tokens one request may carry (1 current + up to 16 speculative draft tokens).
pub const TMAX: usize = 17;

/// `--tail-skip R`, 0 = off: a CPU expert that every token of a request ranks at R or lower is neither read nor
/// computed, and its weight is dropped (the other weights are not rescaled), as PolyStrata's route tail skip. Experts
/// in VRAM always run. Process-wide, like `crate::ctx_limit`: set before the model loads.
static TAIL_SKIP: AtomicUsize = AtomicUsize::new(0);
/// CPU expert picks the workers saw while `--tail-skip` was on, and how many of them they dropped.
static TAIL_PICKS: AtomicU64 = AtomicU64::new(0);
static TAIL_DROPPED: AtomicU64 = AtomicU64::new(0);

pub fn set_tail_skip(rank: usize) { TAIL_SKIP.store(rank, Ordering::Relaxed); }

/// Which picks of a request run. `v` is a mailbox's ids, weight bits and slots, `kt` words each, for tokens of `k`
/// picks (token t at t * k); slot -1 is an expert on the CPU (-2: the GPU reads it from host memory). A CPU pick is
/// dropped when its expert's best rank over the request's tokens is `rank` or lower (0-based within the token, by
/// weight, ties by position): in a verify window an expert one token needs runs for all of them. GPU picks, and every
/// pick at `rank` 0, are kept.
static CED_THETA_ONCE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
fn ced_theta() -> f32 {
    *CED_THETA_ONCE.get_or_init(|| {
        let th = std::env::var("STRATA_CED_THETA").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        if th > 0.0 {
            crate::say!("STRATA_CED_THETA: enabled (theta={:.4}, native-weight CED-MoE prefix-relative skipping)", th);
        }
        th
    })
}

static CED_UNPINNED_THETA_ONCE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
fn ced_unpinned_theta() -> f32 {
    *CED_UNPINNED_THETA_ONCE.get_or_init(|| {
        let th = std::env::var("STRATA_CED_UNPINNED_THETA").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        if th > 0.0 {
            crate::say!("STRATA_CED_UNPINNED_THETA: enabled (unpinned_theta={:.4}, 2-tier Pinned/Unpinned CED-MoE)", th);
        }
        th
    })
}

pub fn tail_keep_into(v: &[u32], kt: usize, k: usize, rank: usize, keep: &mut Vec<bool>) {
    tail_keep_into_2tier(v, kt, k, rank, keep, |_| true);
}

pub fn tail_keep_into_2tier<F: Fn(usize) -> bool>(v: &[u32], kt: usize, k: usize, rank: usize, keep: &mut Vec<bool>, is_pinned: F) {
    keep.clear();
    keep.resize(kt, true);
    let theta_pin = ced_theta();
    let theta_unpin = ced_unpinned_theta().max(theta_pin);
    if rank == 0 && theta_pin <= 0.0 && theta_unpin <= 0.0 { return; }
    let use_2tier = theta_unpin > theta_pin;
    let w = |j: usize| f32::from_bits(v[kt + j]);
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let nt = kt / k;

    // Step 1: per-token rank + optional 2-tier CED-MoE prefix-relative threshold (w_sorted[r] / sum_{i<=r} w_sorted[i] > theta)
    // Always keeps rank 0 and all GPU hits; preserves native top-k weights without renormalization.
    let mut tok_keep = [true; 128];
    let mut order = [0usize; 32];
    for t in 0..nt {
        let t0 = t * k;
        let kk = k.min(32);
        for i in 0..kk { order[i] = t0 + i; }
        // Insertion sort descending by weight (ties by index)
        for i in 1..kk {
            let cur = order[i];
            let wc = w(cur);
            let mut p = i;
            while p > 0 {
                let prev = order[p - 1];
                let wp = w(prev);
                if wp < wc || (wp == wc && prev > cur) {
                    order[p] = prev;
                    p -= 1;
                } else {
                    break;
                }
            }
            order[p] = cur;
        }
        let mut prefix_sum = 0.0f32;
        for r in 0..kk {
            let j = order[r];
            let wj = w(j);
            prefix_sum += wj;
            if cpu(j) && j < 128 {
                let rank_ok = rank == 0 || r < rank;
                let th = if use_2tier && !is_pinned(v[j] as usize) { theta_unpin } else { theta_pin };
                let ced_ok = th <= 0.0 || r == 0 || (prefix_sum > 0.0 && (wj / prefix_sum) > th);
                tok_keep[j] = rank_ok && ced_ok;
            }
        }
    }
    // If an expert is kept by ANY token in a multi-token verify window, keep it for all tokens (zero extra DRAM read).
    for j in (0..kt).filter(|&j| cpu(j)) {
        if j < 128 && !tok_keep[j] {
            let eid = v[j];
            let kept_elsewhere = (0..kt).any(|m| m < 128 && cpu(m) && v[m] == eid && tok_keep[m]);
            keep[j] = kept_elsewhere;
        }
    }
}

pub fn tail_keep(v: &[u32], kt: usize, k: usize, rank: usize) -> Vec<bool> {
    let mut keep = Vec::with_capacity(kt);
    tail_keep_into(v, kt, k, rank, &mut keep);
    keep
}

pub(crate) fn tail_select_into_2tier<F: Fn(usize) -> bool>(v: &[u32], kt: usize, k: usize, keep: &mut Vec<bool>, is_pinned: F) {
    let rank = TAIL_SKIP.load(Ordering::Relaxed);
    tail_keep_into_2tier(v, kt, k, rank, keep, is_pinned);
    if rank > 0 || ced_theta() > 0.0 || ced_unpinned_theta() > 0.0 {
        let cpu = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1);
        let (picks, dropped) = cpu.fold((0, 0), |(p, d), j| (p + 1, d + u64::from(!keep[j])));
        TAIL_PICKS.fetch_add(picks, Ordering::Relaxed);
        TAIL_DROPPED.fetch_add(dropped, Ordering::Relaxed);
    }
}

pub(crate) fn tail_select_into(v: &[u32], kt: usize, k: usize, keep: &mut Vec<bool>) {
    tail_select_into_2tier(v, kt, k, keep, |_| true);
}

pub(crate) fn tail_select(v: &[u32], kt: usize, k: usize) -> Vec<bool> {
    let mut keep = Vec::with_capacity(kt);
    tail_select_into(v, kt, k, &mut keep);
    keep
}

fn cpu_picks_into(v: &[u32], kt: usize, k: usize, t: usize, keep: &[bool], out: &mut Vec<(usize, f32)>) -> bool {
    out.clear();
    let mut any = false;
    for j in t * k..(t + 1) * k {
        if v[2 * kt + j] as i32 == -1 {
            any = true;
            if keep[j] {
                out.push((v[j] as usize, f32::from_bits(v[kt + j])));
            }
        }
    }
    any
}


fn rt_sched_enabled() -> bool {
    std::env::var_os("STRATA_NO_RT_SCHED").is_none()
}

fn boost_rt_process() {
    #[cfg(windows)]
    if rt_sched_enabled() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetPriorityClass(h_process: isize, dw_priority_class: u32) -> i32;
        }
        #[link(name = "winmm")]
        unsafe extern "system" {
            fn timeBeginPeriod(u_period: u32) -> u32;
        }
        unsafe {
            // ABOVE_NORMAL_PRIORITY_CLASS (0x8000): preserves decode wake-up speed without starving OS/MCP during long prefills.
            let ok = SetPriorityClass(GetCurrentProcess(), 0x0000_8000);
            let tr = timeBeginPeriod(1);
            crate::say!("STRATA_RT_SCHED: ABOVE_NORMAL_PRIORITY_CLASS={} timeBeginPeriod(1)={}", ok != 0, tr == 0);
        }
    }
}

fn boost_rt_thread() {
    #[cfg(windows)]
    if rt_sched_enabled() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(h_thread: isize, n_priority: i32) -> i32;
            fn LoadLibraryA(name: *const u8) -> isize;
            fn GetProcAddress(module: isize, name: *const u8) -> *const std::ffi::c_void;
        }
        unsafe {
            let _ = SetThreadPriority(GetCurrentThread(), 2);
            let avrt = LoadLibraryA(b"avrt.dll\0".as_ptr());
            if avrt != 0 {
                let p = GetProcAddress(avrt, b"AvSetMmThreadCharacteristicsW\0".as_ptr());
                if !p.is_null() {
                    let f: extern "system" fn(*const u16, *mut u32) -> isize = std::mem::transmute(p);
                    let task_name: [u16; 6] = [b'G' as u16, b'a' as u16, b'm' as u16, b'e' as u16, b's' as u16, 0];
                    let mut idx: u32 = 0;
                    let _ = f(task_name.as_ptr(), &mut idx);
                }
            }
        }
    }
}

/// R3-06 OMTP-172K: Zero-VRAM Online Markov 1-Layer-Ahead Expert Prefetcher (~160 KB RAM).
struct Omtp172k {
    n_layer: usize,
    n_expert: usize,
    top_k: usize,
    table: Vec<(u16, u16)>,
    prev_il: Option<usize>,
    prev_experts: Vec<usize>,
    scores: Vec<(u16, u32)>,
}

impl Omtp172k {
    fn new(n_layer: usize, n_expert: usize) -> Self {
        let top_k = std::env::var("STRATA_OMTP_TOPK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(6);
        let len = if top_k > 0 { n_layer.saturating_mul(n_expert).saturating_mul(4) } else { 0 };
        if top_k > 0 {
            crate::say!("STRATA_OMTP_172K: enabled (top_k={}, table={} KB)", top_k, (len * 4) / 1024);
        }
        Self {
            n_layer,
            n_expert,
            top_k,
            table: vec![(u16::MAX, 0); len],
            prev_il: None,
            prev_experts: Vec::with_capacity(32),
            scores: Vec::with_capacity(64),
        }
    }

    fn observe_and_predict(&mut self, il: usize, curr: &[usize], out: &mut Vec<usize>) {
        out.clear();
        if self.top_k == 0 || self.table.is_empty() || il >= self.n_layer {
            return;
        }
        if let Some(pil) = self.prev_il {
            if il == pil + 1 && pil < self.n_layer {
                for &pe in &self.prev_experts {
                    if pe >= self.n_expert { continue; }
                    let base = (pil * self.n_expert + pe) * 4;
                    for &ce in curr {
                        if ce >= self.n_expert { continue; }
                        let ce16 = ce as u16;
                        let slots = &mut self.table[base..base + 4];
                        if let Some(s) = slots.iter_mut().find(|s| s.0 == ce16) {
                            s.1 = s.1.saturating_add(1);
                            if s.1 > 4096 {
                                for x in slots.iter_mut() { x.1 >>= 1; }
                            }
                        } else if let Some(s) = slots.iter_mut().find(|s| s.0 == u16::MAX) {
                            *s = (ce16, 1);
                        } else {
                            let mut min_i = 0usize;
                            for k in 1..4 {
                                if slots[k].1 < slots[min_i].1 { min_i = k; }
                            }
                            slots[min_i] = (ce16, slots[min_i].1.saturating_add(1));
                        }
                    }
                }
            }
        }
        self.prev_il = Some(il);
        self.prev_experts.clear();
        self.prev_experts.extend_from_slice(curr);

        if il + 1 >= self.n_layer { return; }
        self.scores.clear();
        for &ce in curr {
            if ce >= self.n_expert { continue; }
            let base = (il * self.n_expert + ce) * 4;
            for &(ne, cnt) in &self.table[base..base + 4] {
                if ne == u16::MAX || cnt == 0 { continue; }
                if let Some(entry) = self.scores.iter_mut().find(|x| x.0 == ne) {
                    entry.1 += cnt as u32;
                } else {
                    self.scores.push((ne, cnt as u32));
                }
            }
        }
        if self.scores.is_empty() { return; }
        self.scores.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        for &(ne, _) in self.scores.iter().take(self.top_k) {
            out.push(ne as usize);
        }
    }
}

#[cfg(test)]
fn cpu_picks(v: &[u32], kt: usize, k: usize, t: usize, keep: &[bool]) -> (Vec<(usize, f32)>, bool) {
    let mut sel = Vec::new();
    let any = cpu_picks_into(v, kt, k, t, keep, &mut sel);
    (sel, any)
}

/// The end-of-run line for `--tail-skip`, when it was on and the CPU had experts to run.
pub fn tail_skip_report() -> Option<String> {
    let (picks, dropped) = (TAIL_PICKS.load(Ordering::Relaxed), TAIL_DROPPED.load(Ordering::Relaxed));
    (picks > 0).then(|| format!("tail skip: {dropped} of {picks} CPU expert picks dropped ({:.1}%)", 100.0 * dropped as f64 / picks as f64))
}

/// Per layer: ids, weights and slots for up to TMAX tokens of `k` entries (token t at t * k; the three arrays are
/// each NTOK * k long), then TMAX activations of `n` floats at `h` and TMAX results at `y`.
pub struct Mailbox { pub k: usize, pub n: usize, pub h: usize, pub y: usize, pub stride: usize }

impl Mailbox {
    pub fn new(k: usize, n: usize) -> Mailbox {
        let h = (IDS + 3 * TMAX * k).next_multiple_of(16);
        Mailbox { k, n, h, y: h + TMAX * n, stride: (h + 2 * TMAX * n).next_multiple_of(16) }
    }
}


#[cfg(windows)]
fn pin_zen3_physical_core(idx: usize) {
    if std::env::var_os("STRATA_NO_AFFINITY").is_some() { return; }
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadAffinityMask(hThread: *mut c_void, dwThreadAffinityMask: usize) -> usize;
    }
    // Spread threads across physical cores first (even logical IDs 0,2,4,6,8,10 on 6C/12T Zen 3),
    // then odd SMT siblings only if threads > 6.
    let n_phys = (std::thread::available_parallelism().map(|n| n.get()).unwrap_or(12) / 2).max(1);
    let logical = if idx < n_phys { idx * 2 } else { ((idx - n_phys) % n_phys) * 2 + 1 };
    if logical < usize::BITS as usize {
        unsafe { let _ = SetThreadAffinityMask(GetCurrentThread(), 1usize << logical); }
    }
}

#[cfg(not(windows))]
fn pin_zen3_physical_core(_idx: usize) {}

pub struct CpuWorker {
    _mem: Buf,
    host: usize,
    /// Device address of the mailboxes (layer `il` at `dev + 4 * il * layout.stride`).
    pub dev: u64,
    pub layout: Mailbox,
    is_cuda_wb: bool,
    seq: u32,
    layers: Vec<usize>,
    tx: Option<mpsc::Sender<u32>>,
    stop: Arc<AtomicBool>,
    busy_ns: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl CpuWorker {
    /// Mailboxes cover layers up to the largest of `moe_layers`. Safety: `m` must outlive the worker (it is joined on drop).
    pub fn new(m: &Model, gpu: &dyn Backend, moe_layers: Vec<usize>) -> anyhow::Result<CpuWorker> {
        let c = &m.cfg;
        let layout = Mailbox::new(c.n_expert_used, c.n_embd);
        let len = layout.stride * moe_layers.iter().max().map_or(0, |&il| il + 1);
        let (mem, host) = gpu.host_mailbox(len)?;
        let (host, dev) = (host as usize, mem.addr());
        let is_cuda_wb = gpu.name() == "cuda";

        let (tx, rx) = mpsc::channel::<u32>();
        let (stop, busy_ns) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (st, bn) = (stop.clone(), busy_ns.clone());
        let mp = m as *const Model as usize;
        let lay = Mailbox::new(c.n_expert_used, c.n_embd);
        let layers = moe_layers.clone();
        // STRATA_TEST_WORKER_DELAY=ms: answer some requests (layer and seq picked by a hash) that much later, as a
        // worker reading experts from a cold drive would (tests the combines that give up).
        let delay = std::env::var("STRATA_TEST_WORKER_DELAY").ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_millis);
        // The loop runs on a thread of its own pool, so the expert passes start on it at once and it takes part
        // in them instead of sleeping until a woken pool finishes (~12 us less per layer).
        // --pin: one pool thread a physical core but the first, which the thread driving the GPU takes.
        let mut threads = rayon::current_num_threads();
        let cores = if m.w.g.moe.pin { pin_cores(threads.min(n_cores().saturating_sub(1)).max(1)) } else { None };
        if let Some(c) = &cores { threads = c.len(); pin_host(); }
        boost_rt_process();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
            .thread_name(|i| format!("strata-experts-{i}"))
            .start_handler(move |i| {
                if let Some(c) = cores.as_ref().and_then(|c| c.get(i)) { pin_to(*c) }
                boost_rt_thread();
            })
            .start_handler(|idx| pin_zen3_physical_core(idx)).start_handler(|idx| pin_zen3_physical_core(idx)).build()?;
        let pre_outer = (!crate::weights::fits_ram()).then(crate::weights::Prefetch::start);
        let thread = std::thread::Builder::new().name("strata-cpu-experts".into()).spawn(move || pool.install(move || {
            let m = unsafe { &*(mp as *const Model) };
            let pre = pre_outer;
            let fused_enabled = !m.w.g.moe.no_fused;
            let fused: Vec<bool> = (0..=moe_layers.iter().copied().max().unwrap_or(0))
                .map(|il| fused_enabled && crate::cpu_moe::fused_experts_supported(m, il)).collect();
            let mut decode_scratch = crate::cpu_moe::DecodeExpertScratch::new();
            let mut route_words = if is_cuda_wb { Vec::new() } else { Vec::with_capacity((3 * TMAX * lay.k).next_multiple_of(4)) };
            let mut keep_buf = Vec::with_capacity(TMAX * lay.k);
            let mut missed_buf = Vec::with_capacity(TMAX * lay.k);
            let mut omtp = Omtp172k::new(m.cfg.n_layer, m.cfg.n_expert);
            let mut omtp_pred: Vec<usize> = Vec::with_capacity(16);
            let mut curr_routed: Vec<usize> = Vec::with_capacity(TMAX * lay.k);
            let mut selected = Vec::with_capacity(lay.k);
            let mut hidden_words = if is_cuda_wb { Vec::new() } else { vec![0u32; m.cfg.n_embd] };
            let mut hidden = if is_cuda_wb { Vec::new() } else { vec![0.0f32; m.cfg.n_embd] };
            let mut hs_pool: Vec<Vec<f32>> = (0..TMAX).map(|_| vec![0.0f32; m.cfg.n_embd]).collect();
            let mut sels_pool: Vec<Vec<(usize, f32)>> = (0..TMAX).map(|_| Vec::with_capacity(lay.k)).collect();
            let mut rows_buf: Vec<usize> = Vec::with_capacity(TMAX);
            let w = |i: usize| host as *mut u32 as usize + 4 * i;
            while let Ok(seq) = rx.recv() {
                for &il in &moe_layers {
                    let b = il * lay.stride;
                    let at = |o: usize| (w(b + o)) as *mut u32;
                    // Skip the layer on its skip flag, or on a newer seq anywhere (the GPU already moved on to the
                    // next token, so it did not wait for this one). Waiting for the old seq would hang.
                    let req = || unsafe { at(REQ).read_volatile() };
                    let skip = || unsafe { at(SKIP).read_volatile() };
                    let Some(r) = wait_req_hot(seq, req, skip, &st) else { return };
                    if r != seq { continue; }
                    if is_cuda_wb {
                        // CUDA host_mailbox is cacheable WB pinned memory: Acquire orders subsequent
                        // mailbox loads after REQ without an mfence on x86 TSO.
                        fence(Ordering::Acquire);
                    } else {
                        // mfence: loads of write-combining memory (the Vulkan BAR mailbox) are weakly ordered, so an
                        // acquire fence (no instruction on x86) would not keep them after the REQ load.
                        fence(Ordering::SeqCst);
                    }
                    let t0 = Instant::now();
                    let rd = |o: usize| unsafe { at(o).read_volatile() };
                    let nt = (rd(NTOK) as usize).clamp(1, TMAX);
                    let (k, kt, n) = (lay.k, lay.k * nt, lay.n);
                    let v: &[u32] = if is_cuda_wb {
                        // Direct slice read from cacheable WB pinned memory preserves L1/L2 locality.
                        unsafe { std::slice::from_raw_parts(at(IDS) as *const u32, 3 * kt) }
                    } else {
                        // Bulk streaming reads, as in `routing`: plain loads of the Vulkan BAR mailbox are each an
                        // uncached read (~130 us for one activation).
                        route_words.resize((3 * kt).next_multiple_of(4), 0);
                        unsafe { read_wc(at(IDS), &mut route_words) };
                        &route_words
                    };
                    let gate_ref = if ced_unpinned_theta() > ced_theta() { m.w.layer(il, "ffn_gate_exps.weight").ok() } else { None };
                    tail_select_into_2tier(v, kt, k, &mut keep_buf, |eid| {
                        gate_ref.as_ref().is_some_and(|t| {
                            let d = t.expert(eid, m.cfg.n_expert).data;
                            crate::weights::is_ram_pinned(d.as_ptr() as usize, d.len())
                        })
                    });
                    if let Some(pre) = &pre {
                        missed_buf.clear();
                        missed_buf.extend((0..kt).filter(|&j| v[2 * kt + j] as i32 == -1 && keep_buf[j]).map(|j| v[j] as usize));
                        curr_routed.clear();
                        curr_routed.extend((0..kt).filter(|&j| keep_buf[j]).map(|j| v[j] as usize));
                        curr_routed.sort_unstable();
                        curr_routed.dedup();
                        omtp.observe_and_predict(il, &curr_routed, &mut omtp_pred);
                        let mut slices: Vec<(usize, usize)> = Vec::new();
                        if !missed_buf.is_empty() {
                            missed_buf.sort_unstable();
                            missed_buf.dedup();
                            for s in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                                if let Ok(t) = m.w.layer(il, s) {
                                    for &e in &missed_buf {
                                        let d = t.expert(e, m.cfg.n_expert).data;
                                        slices.push((d.as_ptr() as usize, d.len()));
                                    }
                                }
                            }
                        }
                        if !omtp_pred.is_empty() && il + 1 < m.cfg.n_layer {
                            let next_il = il + 1;
                            for s in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                                if let Ok(t) = m.w.layer(next_il, s) {
                                    for &e in &omtp_pred {
                                        let d = t.expert(e, m.cfg.n_expert).data;
                                        slices.push((d.as_ptr() as usize, d.len()));
                                    }
                                }
                            }
                        }
                        if !slices.is_empty() {
                            pre.send(slices);
                        }
                    }
                    let zero = |t: usize| unsafe { std::ptr::write_bytes(at(lay.y + t * n) as *mut f32, 0, n) };
                    if nt > 1 {
                        let mut n_active = 0usize;
                        rows_buf.clear();
                        for t in 0..nt {
                            let any = cpu_picks_into(v, kt, k, t, &keep_buf, &mut sels_pool[n_active]);
                            if sels_pool[n_active].is_empty() { if any { zero(t) } continue; }
                            if is_cuda_wb {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(at(lay.h + t * n) as *const f32, hs_pool[n_active].as_mut_ptr(), n);
                                }
                            } else {
                                unsafe { read_wc(at(lay.h + t * n), &mut hidden_words) };
                                for (h, &word) in hs_pool[n_active].iter_mut().zip(&hidden_words) {
                                    *h = f32::from_bits(word);
                                }
                            }
                            rows_buf.push(t);
                            n_active += 1;
                        }
                        if n_active > 0 {
                            let ys = crate::cpu_moe::experts_multi(m, il, &hs_pool[..n_active], &sels_pool[..n_active]);
                            for (y, &t) in ys.iter().zip(&rows_buf) {
                                unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y + t * n) as *mut f32, n) };
                            }
                        }
                    } else {
                        selected.clear();
                        selected.extend((0..k).filter(|&j| v[2 * kt + j] as i32 == -1 && keep_buf[j])
                            .map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))));
                        if selected.is_empty() {
                            // Every CPU pick dropped: the combine still adds the result.
                            if (0..k).any(|j| v[2 * kt + j] as i32 == -1) { zero(0) }
                        } else {
                            let h_slice: &[f32] = if is_cuda_wb {
                                unsafe { std::slice::from_raw_parts(at(lay.h) as *const f32, n) }
                            } else {
                                unsafe { read_wc(at(lay.h), &mut hidden_words) };
                                for (h, &word) in hidden.iter_mut().zip(&hidden_words) { *h = f32::from_bits(word); }
                                &hidden
                            };
                            let owned;
                            let y = if fused[il] {
                                decode_scratch.run(m, il, h_slice, &selected)
                            } else {
                                owned = crate::cpu_moe::experts(m, il, h_slice, &selected);
                                &owned
                            };
                            unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y) as *mut f32, n) };
                        }
                    }
                    if let Some(d) = delay { if (seq as usize * 31 + il) % 17 == 0 { std::thread::sleep(d) } }
                    if is_cuda_wb {
                        // CUDA WB pinned memory: Release orders y writes before DONE; PCIe snoops CPU
                        // caches on x86, so no post-DONE mfence is required.
                        fence(Ordering::Release);
                        unsafe { at(DONE).write_volatile(seq) };
                    } else {
                        // SeqCst fences (mfence on x86) also order and flush write-combining stores (Vulkan maps the
                        // mailbox through the BAR): y before DONE, and DONE out now.
                        fence(Ordering::SeqCst);
                        unsafe { at(DONE).write_volatile(seq) };
                        fence(Ordering::SeqCst);
                    }
                    bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);

                }
            }
        }))?;
        Ok(CpuWorker { _mem: mem, host, dev, layout, is_cuda_wb, seq: 0, layers, tx: Some(tx), stop, busy_ns, thread: Some(thread) })
    }

    /// Start a new token: returns the sequence number the GPU must publish with.
    pub fn begin(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        let _ = self.tx.as_ref().unwrap().send(self.seq);
        self.seq
    }

    /// Routing of layer `il` from the last finished request, all its tokens: (expert id, routed weight, slot or -1).
    pub fn routing(&self, il: usize) -> Vec<(i32, f32, i32)> {
        let b = il * self.layout.stride;
        let rd = |o: usize| unsafe { (self.host as *const u32).add(b + o).read_volatile() };
        let k = self.layout.k * (rd(NTOK) as usize).clamp(1, TMAX);
        if self.is_cuda_wb {
            let v = unsafe { std::slice::from_raw_parts((self.host as *const u32).add(b + IDS), 3 * k) };
            (0..k).map(|j| (v[j] as i32, f32::from_bits(v[k + j]), v[2 * k + j] as i32)).collect()
        } else {
            // One bulk read: on Vulkan the mailbox is BAR memory, where each host read is a slow uncached access.
            let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
            unsafe { read_wc((self.host as *const u32).add(b + IDS), &mut v) };
            (0..k).map(|j| (v[j] as i32, f32::from_bits(v[k + j]), v[2 * k + j] as i32)).collect()
        }
    }

    /// The first layer whose combine gave up waiting (verdict 2) in the last request: the layers before it ran.
    pub fn stalled_layer(&self) -> Option<usize> {
        self.layers.iter().copied().find(|&il| unsafe { (self.host as *const u32).add(il * self.layout.stride + VERDICT).read_volatile() } == 2)
    }

    /// Wait until the worker has answered layer `il` of the current request, then reopen the layer's verdict so its
    /// combine can run again.
    pub fn wait_done(&self, il: usize) -> anyhow::Result<()> {
        let at = |o: usize| unsafe { (self.host as *mut u32).add(il * self.layout.stride + o) };
        while unsafe { at(DONE).read_volatile() } != self.seq {
            anyhow::ensure!(!self.thread.as_ref().is_some_and(|t| t.is_finished()), "the CPU expert worker stopped");
            std::thread::sleep(Duration::from_micros(50));
        }
        unsafe { at(VERDICT).write_volatile(0) };
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Total time the worker spent computing experts.
    pub fn busy(&self) -> Duration { Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed)) }
}

/// Wait for the GPU to raise `seq` in a layer's request word: returns the word then, or as soon as it or the skip
/// word holds a newer seq (the GPU moved on without asking); None on `stop`. Spins for 2 ms, then naps 50 us a
/// check, so a request the GPU never sends costs no core (#141).
#[cfg(windows)]
fn win_core_masks() -> Vec<usize> {
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct SysLogicalProcInfo {
        processor_mask: usize,
        relationship: u32,
        _data: [u64; 2],
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformation(buf: *mut SysLogicalProcInfo, len: *mut u32) -> i32;
        fn GetLastError() -> u32;
    }
    let mut bytes = 0u32;
    let ok = unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
    if ok != 0 || unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER || bytes == 0 {
        return Vec::new();
    }
    let count = (bytes as usize) / size_of::<SysLogicalProcInfo>();
    let mut buf = vec![SysLogicalProcInfo::default(); count];
    if unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr(), &mut bytes) } == 0 {
        return Vec::new();
    }
    let count = (bytes as usize) / size_of::<SysLogicalProcInfo>();
    let mut masks: Vec<usize> = buf[..count]
        .iter()
        .filter(|e| e.relationship == RELATION_PROCESSOR_CORE && e.processor_mask != 0)
        .map(|e| e.processor_mask)
        .collect();
    masks.sort_by_key(|m| m.trailing_zeros());
    masks
}

fn n_cores() -> usize {
    #[cfg(target_os = "linux")]
    {
        return pin_cores(1).map_or(0, |_| {
            (0..1024)
                .take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists())
                .filter(|&c| first_sibling(c) == Some(c))
                .count()
        });
    }
    #[cfg(windows)]
    {
        return win_core_masks().len();
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    0
}

#[cfg(target_os = "linux")]
fn first_sibling(cpu: usize) -> Option<usize> {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")).ok()?
        .trim().split([',', '-']).next()?.parse().ok()
}

fn pin_cores(n: usize) -> Option<Vec<usize>> {
    #[cfg(target_os = "linux")]
    {
        let cores: Vec<usize> = (0..1024)
            .take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists())
            .filter(|&c| first_sibling(c) == Some(c))
            .collect();
        return (cores.len() > n).then(|| cores[1..=n].to_vec());
    }
    #[cfg(windows)]
    {
        let cores: Vec<usize> = win_core_masks().into_iter().map(|m| m.trailing_zeros() as usize).collect();
        return (cores.len() > n).then(|| cores[1..=n].to_vec());
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = n;
        None
    }
}

fn set_affinity(cpus: &[usize]) {
    #[cfg(target_os = "linux")]
    unsafe {
        unsafe extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32; }
        let mut set = [0u64; 16];
        for &c in cpus { if c < 1024 { set[c / 64] |= 1 << (c % 64); } }
        sched_setaffinity(0, 128, set.as_ptr());
    }
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
        }
        let mut mask: usize = 0;
        for &c in cpus {
            if c < usize::BITS as usize {
                mask |= 1usize << c;
            }
        }
        if mask != 0 {
            SetThreadAffinityMask(GetCurrentThread(), mask);
        }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = cpus;
}

fn pin_to(cpu: usize) { set_affinity(&[cpu]); }

fn pin_host() {
    #[cfg(target_os = "linux")]
    {
        let sib = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").unwrap_or_default();
        let cpus: Vec<usize> = sib.trim().split(',').filter_map(|x| x.split('-').next()?.parse().ok()).collect();
        if !cpus.is_empty() { set_affinity(&cpus); }
    }
    #[cfg(windows)]
    if let Some(&mask) = win_core_masks().first() {
        let cpus: Vec<usize> = (0..usize::BITS as usize).filter(|&c| (mask & (1usize << c)) != 0).collect();
        if !cpus.is_empty() { set_affinity(&cpus); }
    }
}

fn wait_req(seq: u32, req: impl Fn() -> u32, skip: impl Fn() -> u32, stop: &AtomicBool) -> Option<u32> {
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let t0 = Instant::now();
    let mut spins = 0u32;
    let mut spinning = true;
    loop {
        let r = req();
        if r == seq || ahead(r) || ahead(skip()) { return Some(r); }
        if stop.load(Ordering::Relaxed) { return None; }
        if spinning {
            spins = spins.wrapping_add(1);
            if (spins & 255) == 0 && t0.elapsed() >= Duration::from_millis(2) { spinning = false; }
            else { std::hint::spin_loop(); }
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
}

/// `wait_req` on one thread of the current pool while the others spin until it returns (2 ms at most each), so the
/// expert passes that follow start on awake threads instead of waking a sleeping pool on the critical path. On the
/// Qwen3.8-Flash-Next Gyro file (RTX 3060, 6 threads) worker time went from ~10.4 to ~9.1 ms a token. A request
/// already there skips the broadcast: the threads are still awake from the last layer.
fn wait_req_hot(seq: u32, req: impl Fn() -> u32 + Sync, skip: impl Fn() -> u32 + Sync, stop: &AtomicBool) -> Option<u32> {
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let r = req();
    if r == seq || ahead(r) || ahead(skip()) || rayon::current_num_threads() < 2 { return wait_req(seq, req, skip, stop); }
    let (done, out) = (AtomicBool::new(false), AtomicU64::new(u64::MAX));
    rayon::broadcast(|ctx| {
        if ctx.index() == 0 {
            if let Some(v) = wait_req(seq, &req, &skip, stop) { out.store(v as u64, Ordering::Relaxed); }
            done.store(true, Ordering::Release);
        } else {
            let t0 = Instant::now();
            let mut spins = 0u32;
            while !done.load(Ordering::Acquire) {
                spins = spins.wrapping_add(1);
                static SPIN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let ms = *SPIN_MS.get_or_init(|| std::env::var("STRATA_SPIN_MS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(4));
                if (spins & 255) == 0 && t0.elapsed() >= Duration::from_millis(ms) { break; }
                std::hint::spin_loop();
            }
        }
    });
    let v = out.load(Ordering::Relaxed);
    if v == u64::MAX { None } else { Some(v as u32) }
}

/// Copies `out.len()` (a multiple of 4) words from 16-byte aligned `p`. On write-combining memory (the Vulkan BAR
/// mailbox) streaming loads fetch a whole 64-byte line per read instead of one uncached read per load.
pub(crate) unsafe fn read_wc(p: *const u32, out: &mut [u32]) {
    #[cfg(target_feature = "sse4.1")]
    for (i, c) in out.chunks_exact_mut(4).enumerate() {
        use std::arch::x86_64::*;
        unsafe { _mm_storeu_si128(c.as_mut_ptr() as *mut __m128i, _mm_stream_load_si128(p.add(4 * i) as *const __m128i)) };
    }
    #[cfg(not(target_feature = "sse4.1"))]
    unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    /// A request that never comes (#141): after 2 ms of spinning the wait naps, so it checks the word a few
    /// thousand times a second instead of millions.
    #[test]
    fn a_wait_for_a_request_that_never_comes_naps() {
        let (stop, checks) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (st, ch) = (stop.clone(), checks.clone());
        let t = std::thread::spawn(move || wait_req(5, || { ch.fetch_add(1, Ordering::Relaxed); 4 }, || 0, &st));
        std::thread::sleep(Duration::from_millis(30));
        let a = checks.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(100));
        let b = checks.load(Ordering::Relaxed);
        stop.store(true, Ordering::Relaxed);
        assert_eq!(t.join().unwrap(), None, "stop ends the wait");
        assert!(b - a < 10_000, "{} checks in 100 ms: still spinning", b - a);
    }

    /// The hot wait sees a request that comes while the pool spins, one that comes after the spin, and a skip.
    #[test]
    fn a_hot_wait_sees_its_request() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let stop = AtomicBool::new(false);
        pool.install(|| {
            assert_eq!(wait_req_hot(5, || 5, || 0, &stop), Some(5));
            assert_eq!(wait_req_hot(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
            for ms in [1, 10] {
                let req = AtomicU32::new(4);
                std::thread::scope(|s| {
                    s.spawn(|| { std::thread::sleep(Duration::from_millis(ms)); req.store(5, Ordering::Relaxed); });
                    assert_eq!(wait_req_hot(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "request after {ms} ms");
                });
            }
        });
    }

    #[test]
    fn a_wait_ends_on_its_seq_or_a_newer_one() {
        let stop = AtomicBool::new(false);
        assert_eq!(wait_req(5, || 5, || 0, &stop), Some(5));
        assert_eq!(wait_req(5, || 6, || 0, &stop), Some(6), "the GPU moved on");
        assert_eq!(wait_req(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
        let req = AtomicU32::new(4);
        std::thread::scope(|s| {
            s.spawn(|| { std::thread::sleep(Duration::from_millis(10)); req.store(5, Ordering::Relaxed); });
            assert_eq!(wait_req(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "a request after the spin is still seen");
        });
    }

    /// Mailbox words for a request's (expert, weight, slot) picks.
    fn words(picks: &[(u32, f32, i32)]) -> Vec<u32> {
        let kt = picks.len();
        let mut v = vec![0u32; 3 * kt];
        for (j, &(e, w, s)) in picks.iter().enumerate() { (v[j], v[kt + j], v[2 * kt + j]) = (e, w.to_bits(), s as u32); }
        v
    }

    #[test]
    fn tail_keep_drops_low_ranked_cpu_picks_only() {
        // One token of 4 picks, out of weight order: ranks 2, 0, 3, 1; expert 11 is in VRAM.
        let v = words(&[(10, 0.2, -1), (11, 0.4, 3), (12, 0.1, -1), (13, 0.3, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 0), [true; 4]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [false, true, false, true]);
        assert_eq!(tail_keep(&v, 4, 4, 1), [false, true, false, false]);
        assert_eq!(tail_keep(&v, 4, 4, 4), [true; 4]);
    }

    #[test]
    fn tail_keep_runs_an_expert_any_token_of_a_window_ranks_high() {
        // Expert 7 is rank 2 in token 0 and rank 0 in token 1; expert 8 is rank 2 in token 1 only.
        let v = words(&[(5, 0.5, 0), (6, 0.3, -1), (7, 0.2, -1), (7, 0.6, -1), (9, 0.3, 2), (8, 0.1, -1)]);
        assert_eq!(tail_keep(&v, 6, 3, 2), [true, true, true, true, true, false]);
    }

    #[test]
    fn tail_keep_breaks_weight_ties_by_position() {
        let v = words(&[(1, 0.25, -1), (2, 0.25, -1), (3, 0.25, -1), (4, 0.25, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [true, true, false, false]);
    }

    #[test]
    fn a_token_whose_cpu_picks_were_all_dropped_is_still_answered() {
        // Token 0: its one CPU pick is dropped; token 1: GPU picks only; token 2: its CPU pick runs.
        let v = words(&[(1, 0.9, 0), (2, 0.1, -1), (3, 0.6, 1), (4, 0.4, 2), (5, 0.7, -1), (6, 0.3, 4)]);
        let keep = tail_keep(&v, 6, 2, 1);
        assert_eq!(cpu_picks(&v, 6, 2, 0, &keep), (vec![], true));
        assert_eq!(cpu_picks(&v, 6, 2, 1, &keep), (vec![], false));
        assert_eq!(cpu_picks(&v, 6, 2, 2, &keep), (vec![(5, 0.7)], true));
    }
}
