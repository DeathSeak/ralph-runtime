//! Hardware-aware hybrid CPU topology detection, thread pinning, BW probing & thermal control.
//!
//! Zero extra crates:
//! - Windows: `GetLogicalProcessorInformationEx(RelationProcessorCore)` reading `EfficiencyClass`
//!   so hybrid P-cores (`eff == max_eff`) are strictly isolated from E-cores (`eff < max_eff`),
//!   picking the lowest logical CPU bit per core (no HT sibling collisions).
//! - Linux: `/sys/devices/cpu_core/cpus` (Intel Hybrid) -> fallback `cpu*/cpu_capacity` (ARM/AMD)
//!   -> online CPUs, deduplicated via `thread_siblings_list`, pinned via `sched_setaffinity`.
//! - macOS: `sysctlbyname("hw.perflevel0.physicalcpu")` + `QOS_CLASS_USER_INTERACTIVE`.
//! - Auto-BW probe: fast ~15 ms 32 MiB non-zero read sweep selecting the smallest P-core count
//!   reaching >= 97% of peak DRAM bandwidth (prevents single-channel thrash).

use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Detected physical CPU topology separating performance (P) and efficiency (E) cores.
#[derive(Debug, Clone)]
pub struct CpuTopology {
    pub p_core_masks: Vec<usize>,
    pub e_core_masks: Vec<usize>,
    pub total_physical_cores: usize,
    pub is_hybrid: bool,
    pub recommended_decode_threads: usize,
}

#[cfg(windows)]
mod win_affinity {
    use std::ffi::c_void;

    const RELATION_PROCESSOR_CORE: u32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetLastError() -> u32;
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadAffinityMask(h_thread: *mut c_void, dw_thread_affinity_mask: usize) -> usize;
    }

    /// Return `(p_core_masks, e_core_masks)` for distinct physical cores in processor group 0.
    pub fn detect_hybrid_core_masks() -> (Vec<usize>, Vec<usize>) {
        let mut needed: u32 = 0;
        // SAFETY: Query required buffer size with null pointer per Win32 API contract.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                std::ptr::null_mut(),
                &mut needed,
            )
        };
        if ok != 0 || needed == 0 {
            return (Vec::new(), Vec::new());
        }
        // SAFETY: Read thread-local Win32 last error.
        if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
            return (Vec::new(), Vec::new());
        }

        let mut buf = vec![0u8; needed as usize];
        let mut len = needed;
        // SAFETY: `buf` is valid for `len` writable bytes.
        let ok2 = unsafe {
            GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len)
        };
        if ok2 == 0 {
            return (Vec::new(), Vec::new());
        }

        // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX header:
        //   offset 0: Relationship (u32)
        //   offset 4: Size (u32)
        //   offset 8: PROCESSOR_RELATIONSHIP:
        //     offset 8:  Flags (u8)
        //     offset 9:  EfficiencyClass (u8) — higher value = higher performance (P-cores)
        //     offset 10..30: Reserved ([u8; 20])
        //     offset 30: GroupCount (u16)
        //     offset 32: GroupMask[0] = GROUP_AFFINITY { Mask: usize, Group: u16, Reserved: [u16; 3] }
        let mut cores: Vec<(u8, usize)> = Vec::new();
        let mut max_eff: u8 = 0;
        let mut off = 0usize;
        let total = (len as usize).min(buf.len());
        let mask_off = 32usize;
        let mask_sz = std::mem::size_of::<usize>();

        while off + 8 <= total {
            let rel = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
            let size = u32::from_le_bytes([
                buf[off + 4],
                buf[off + 5],
                buf[off + 6],
                buf[off + 7],
            ]) as usize;
            if size < 8 || off + size > total {
                break;
            }
            if rel == RELATION_PROCESSOR_CORE && size >= mask_off + mask_sz + 2 {
                let eff = buf[off + 9];
                let group = u16::from_le_bytes([
                    buf[off + mask_off + mask_sz],
                    buf[off + mask_off + mask_sz + 1],
                ]);
                let mut m_bytes = [0u8; std::mem::size_of::<usize>()];
                m_bytes.copy_from_slice(&buf[off + mask_off..off + mask_off + mask_sz]);
                let core_mask = usize::from_le_bytes(m_bytes);
                if group == 0 && core_mask != 0 {
                    // Pick the lowest set logical CPU bit in this physical core (avoids HT sibling collision).
                    let lowest_bit = core_mask & core_mask.wrapping_neg();
                    if eff > max_eff {
                        max_eff = eff;
                    }
                    cores.push((eff, lowest_bit));
                }
            }
            off += size;
        }

        let mut p_masks = Vec::new();
        let mut e_masks = Vec::new();
        for (eff, bit) in cores {
            if eff == max_eff {
                p_masks.push(bit);
            } else {
                e_masks.push(bit);
            }
        }
        (p_masks, e_masks)
    }

    pub fn pin_current_thread(mask: usize) {
        if mask != 0 {
            // SAFETY: GetCurrentThread returns pseudo-handle valid for SetThreadAffinityMask.
            unsafe {
                let h = GetCurrentThread();
                let _ = SetThreadAffinityMask(h, mask);
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod linux_affinity {
    use std::collections::BTreeSet;
    use std::fs;

    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    }

    fn parse_cpulist(s: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for part in s.trim().split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if let Some((a, b)) = p.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                    if lo <= hi {
                        for id in lo..=hi {
                            out.push(id);
                        }
                    }
                }
            } else if let Ok(id) = p.parse::<usize>() {
                out.push(id);
            }
        }
        out
    }

    fn dedup_physical(ids: &[usize]) -> Vec<usize> {
        let mut seen_rep = BTreeSet::new();
        let mut masks = Vec::new();
        for &id in ids {
            let rep = fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{id}/topology/thread_siblings_list"
            ))
            .ok()
            .and_then(|s| parse_cpulist(&s).into_iter().min())
            .unwrap_or(id);
            if seen_rep.insert(rep) && rep < usize::BITS as usize {
                masks.push(1usize << rep);
            }
        }
        masks
    }

    pub fn detect_hybrid_core_masks() -> (Vec<usize>, Vec<usize>) {
        let online = fs::read_to_string("/sys/devices/system/cpu/online")
            .ok()
            .map(|s| parse_cpulist(&s))
            .unwrap_or_default();

        if let Ok(core_s) = fs::read_to_string("/sys/devices/cpu_core/cpus") {
            let p_ids = parse_cpulist(&core_s);
            if !p_ids.is_empty() {
                let e_ids = fs::read_to_string("/sys/devices/cpu_atom/cpus")
                    .ok()
                    .map(|s| parse_cpulist(&s))
                    .unwrap_or_else(|| {
                        let p_set: BTreeSet<usize> = p_ids.iter().copied().collect();
                        online.iter().copied().filter(|id| !p_set.contains(id)).collect()
                    });
                return (dedup_physical(&p_ids), dedup_physical(&e_ids));
            }
        }

        if !online.is_empty() {
            let mut caps: Vec<(usize, u64)> = Vec::new();
            let mut max_cap = 0u64;
            let mut min_cap = u64::MAX;
            for &id in &online {
                if let Ok(c_str) =
                    fs::read_to_string(format!("/sys/devices/system/cpu/cpu{id}/cpu_capacity"))
                {
                    if let Ok(c) = c_str.trim().parse::<u64>() {
                        max_cap = max_cap.max(c);
                        min_cap = min_cap.min(c);
                        caps.push((id, c));
                    }
                }
            }
            if caps.len() == online.len() && max_cap > min_cap {
                let p_ids: Vec<usize> = caps
                    .iter()
                    .filter(|(_, c)| *c == max_cap)
                    .map(|(id, _)| *id)
                    .collect();
                let e_ids: Vec<usize> = caps
                    .iter()
                    .filter(|(_, c)| *c < max_cap)
                    .map(|(id, _)| *id)
                    .collect();
                return (dedup_physical(&p_ids), dedup_physical(&e_ids));
            }
            return (dedup_physical(&online), Vec::new());
        }
        (Vec::new(), Vec::new())
    }

    pub fn pin_current_thread(mask: usize) {
        if mask != 0 {
            let mut set = [0usize; 16];
            set[0] = mask;
            // SAFETY: Valid cpu_set_t-sized buffer passed to sched_setaffinity for calling thread (pid 0).
            unsafe {
                let _ = sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr());
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_affinity {
    use std::ffi::{c_char, c_void, CStr};

    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }

    fn sysctl_u32(name: &CStr) -> Option<usize> {
        let mut val: u32 = 0;
        let mut len = std::mem::size_of::<u32>();
        // SAFETY: Valid null-terminated name and writable u32 buffer.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut val as *mut u32).cast::<c_void>(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 && len == std::mem::size_of::<u32>() && val > 0 {
            Some(val as usize)
        } else {
            None
        }
    }

    pub fn detect_hybrid_core_masks() -> (Vec<usize>, Vec<usize>) {
        let p_n = sysctl_u32(c"hw.perflevel0.physicalcpu")
            .or_else(|| sysctl_u32(c"hw.physicalcpu"))
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(1)
            });
        let e_n = sysctl_u32(c"hw.perflevel1.physicalcpu").unwrap_or(0);
        let p_cap = p_n.min(usize::BITS as usize);
        let e_cap = e_n.min((usize::BITS as usize).saturating_sub(p_cap));
        let p_masks = (0..p_cap).map(|i| 1usize << i).collect();
        let e_masks = (0..e_cap).map(|i| 1usize << (p_cap + i)).collect();
        (p_masks, e_masks)
    }

    pub fn prefer_p_cores_qos() {
        // SAFETY: Calling thread QoS hint per Darwin pthread API contract.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum_bytes_avx2(slice: &[u8]) -> u64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let p = slice.as_ptr();
    let n = slice.len() & !127;
    let mut i = 0usize;
    while i < n {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(p.add(i) as *const __m256i));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(p.add(i + 32) as *const __m256i));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256(p.add(i + 64) as *const __m256i));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256(p.add(i + 96) as *const __m256i));
        i += 128;
    }
    let s = _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3));
    let arr: [u64; 4] = std::mem::transmute(s);
    arr[0].wrapping_add(arr[1]).wrapping_add(arr[2]).wrapping_add(arr[3])
}

/// Fast 64 MiB AVX2 read sweep selecting the smallest P-core count hitting >= 94.5% peak DRAM BW (median-of-3).
fn probe_memory_bw_threads(p_masks: &[usize]) -> usize {
    let p_max = p_masks.len();
    if p_max <= 2 {
        return p_max.max(1);
    }

    let mut candidates = Vec::new();
    if p_max <= 8 {
        let mut k = 2usize;
        while k < p_max {
            candidates.push(k);
            k += 2;
        }
        candidates.push(p_max);
    } else {
        for k in [2usize, 4, p_max / 2, p_max] {
            if k >= 1 && k <= p_max {
                candidates.push(k);
            }
        }
    }
    candidates.sort_unstable();
    candidates.dedup();

    // 64 MiB buffer (> 3x L3 cache); touch every 4 KB page so Windows commits real DRAM pages.
    const LEN_U64: usize = (64 * 1024 * 1024) / std::mem::size_of::<u64>();
    let mut buf = vec![0u64; LEN_U64];
    for i in (0..LEN_U64).step_by(512) {
        buf[i] = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    }
    let total_bytes = (LEN_U64 * std::mem::size_of::<u64>()) as f64;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let use_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let use_avx2 = false;

    let Ok(pool) = build_pinned_pool_with_masks(p_max, p_masks) else {
        return p_max;
    };

    // Untimed 1-pass warmup so worker threads & CPU frequency settle before measuring k=2/4.
    pool.install(|| {
        let mut warm = 0u64;
        for i in (0..LEN_U64).step_by(64) {
            warm = warm.wrapping_add(buf[i]);
        }
        std::hint::black_box(warm);
    });

    let mut results: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    let mut max_bw = 0.0f64;

    for &k in &candidates {
        let stripe_len = LEN_U64.div_ceil(k);
        let mut passes = [0.0f64; 3];
        for pass_slot in &mut passes {
            let t0 = Instant::now();
            let mut sums = vec![0u64; k];
            pool.install(|| {
                rayon::scope(|s| {
                    for (ci, slot) in sums.iter_mut().enumerate() {
                        let start = ci * stripe_len;
                        if start >= LEN_U64 {
                            break;
                        }
                        let end = (start + stripe_len).min(LEN_U64);
                        let slice = &buf[start..end];
                        s.spawn(move |_| {
                            if use_avx2 {
                                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                                {
                                    // SAFETY: `use_avx2` verified via CPUID; aligned byte view over live `u64` slice.
                                    let bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            slice.as_ptr().cast::<u8>(),
                                            std::mem::size_of_val(slice),
                                        )
                                    };
                                    *slot = std::hint::black_box(unsafe { sum_bytes_avx2(bytes) });
                                    return;
                                }
                            }
                            let mut a0 = 0u64;
                            let mut a1 = 0u64;
                            let mut a2 = 0u64;
                            let mut a3 = 0u64;
                            let mut i = 0usize;
                            let n = slice.len();
                            while i + 4 <= n {
                                a0 = a0.wrapping_add(slice[i]);
                                a1 = a1.wrapping_add(slice[i + 1]);
                                a2 = a2.wrapping_add(slice[i + 2]);
                                a3 = a3.wrapping_add(slice[i + 3]);
                                i += 4;
                            }
                            let mut acc = a0.wrapping_add(a1).wrapping_add(a2).wrapping_add(a3);
                            while i < n {
                                acc = acc.wrapping_add(slice[i]);
                                i += 1;
                            }
                            *slot = std::hint::black_box(acc);
                        });
                    }
                });
            });
            let dt = t0.elapsed().as_secs_f64().max(1e-9);
            let combined: u64 = sums.iter().fold(0u64, |a, &b| a.wrapping_add(b));
            std::hint::black_box(combined);
            *pass_slot = total_bytes / dt;
        }
        passes.sort_by(|a, b| a.total_cmp(b));
        let med_bw = passes[1];
        if med_bw > max_bw {
            max_bw = med_bw;
        }
        results.push((k, med_bw));
    }

    let threshold = max_bw * 0.945;
    for (k, bw) in results {
        if bw >= threshold {
            return k;
        }
    }
    p_max
}

impl CpuTopology {
    /// Detect P-core vs E-core topology without running the memory-bandwidth probe.
    pub fn detect_fast() -> Self {
        #[cfg(windows)]
        let (p_core_masks, e_core_masks) = win_affinity::detect_hybrid_core_masks();
        #[cfg(target_os = "linux")]
        let (p_core_masks, e_core_masks) = linux_affinity::detect_hybrid_core_masks();
        #[cfg(target_os = "macos")]
        let (p_core_masks, e_core_masks) = macos_affinity::detect_hybrid_core_masks();
        #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
        let (p_core_masks, e_core_masks): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());

        let (p_core_masks, e_core_masks) = if p_core_masks.is_empty() {
            let n = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1);
            (
                (0..n.min(usize::BITS as usize)).map(|i| 1usize << i).collect(),
                Vec::new(),
            )
        } else {
            (p_core_masks, e_core_masks)
        };

        let is_hybrid = !e_core_masks.is_empty();
        let total_physical_cores = p_core_masks.len() + e_core_masks.len();
        let recommended_decode_threads = p_core_masks.len().max(1);
        Self {
            p_core_masks,
            e_core_masks,
            total_physical_cores,
            is_hybrid,
            recommended_decode_threads,
        }
    }

    /// Cached topology including the ~15 ms startup memory-BW saturation probe on P-cores.
    pub fn detect() -> &'static CpuTopology {
        static TOPO: OnceLock<CpuTopology> = OnceLock::new();
        TOPO.get_or_init(|| {
            let mut t = Self::detect_fast();
            if t.p_core_masks.len() >= 3 {
                t.recommended_decode_threads = probe_memory_bw_threads(&t.p_core_masks)
                    .clamp(1, t.p_core_masks.len());
            }
            t
        })
    }

    /// Return all distinct physical core masks (`p_core_masks` followed by `e_core_masks`).
    pub fn all_core_masks(&self) -> Vec<usize> {
        let mut all = Vec::with_capacity(self.total_physical_cores);
        all.extend_from_slice(&self.p_core_masks);
        all.extend_from_slice(&self.e_core_masks);
        all
    }
}

/// Returns one affinity bitmask per distinct physical P-core (strictly excludes E-cores on hybrid CPUs).
pub fn physical_core_masks() -> Vec<usize> {
    CpuTopology::detect_fast().p_core_masks
}

/// Number of distinct physical P-cores detected (e.g. 6 on a 6P+8E hybrid desktop CPU, 2 on a 2-core part).
pub fn physical_core_count() -> usize {
    CpuTopology::detect_fast().p_core_masks.len().max(1)
}

/// Build a Rayon thread pool pinning worker `idx` to `masks[idx % masks.len()]`.
pub fn build_pinned_pool_with_masks(
    threads: usize,
    masks: &[usize],
) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    let owned = masks.to_vec();
    let n = threads.max(1);
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .start_handler(move |idx| {
            #[cfg(windows)]
            {
                if !owned.is_empty() {
                    win_affinity::pin_current_thread(owned[idx % owned.len()]);
                }
            }
            #[cfg(target_os = "linux")]
            {
                if !owned.is_empty() {
                    linux_affinity::pin_current_thread(owned[idx % owned.len()]);
                }
            }
            #[cfg(target_os = "macos")]
            {
                let _ = (idx, &owned);
                macos_affinity::prefer_p_cores_qos();
            }
            #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
            {
                let _ = (idx, &owned);
            }
        })
        .build()
}

/// Build a Rayon thread pool pinning workers strictly to distinct physical P-cores.
pub fn build_pinned_pool(threads: usize) -> Result<rayon::ThreadPool, rayon::ThreadPoolBuildError> {
    let masks = physical_core_masks();
    build_pinned_pool_with_masks(threads, &masks)
}

/// C6/C7-friendly inter-token pacer & thermal throttle detector for 15W TDP mobile CPUs.
pub struct ThermalController {
    max_tok_s: Option<f64>,
    baseline_ms: Option<f64>,
    warmup_samples: usize,
    ema_ms: f64,
    last_token_start: Instant,
}

impl ThermalController {
    pub fn new(max_tok_s: Option<f64>) -> Self {
        Self {
            max_tok_s: max_tok_s
                .filter(|&v| v.is_finite() && v > 0.0)
                .map(|v| v.clamp(0.01, 10_000.0)),
            baseline_ms: None,
            warmup_samples: 0,
            ema_ms: 0.0,
            last_token_start: Instant::now(),
        }
    }

    pub fn begin_token(&mut self) {
        self.last_token_start = Instant::now();
    }

    /// Record completed token latency (`tok_ms`), sleep if `--max-tok-s` pacing is active
    /// (allowing C6/C7 sleep & dropping AVX2 power license), and return `Some(drift_pct)` if
    /// rolling latency degraded >20% above warm baseline (thermal throttling signal).
    pub fn end_token(&mut self, tok_ms: f64) -> Option<f64> {
        if let Some(cap) = self.max_tok_s {
            let target = Duration::from_secs_f64(1.0 / cap);
            let elapsed = self.last_token_start.elapsed();
            if elapsed < target {
                std::thread::sleep(target - elapsed);
            }
        }
        if self.warmup_samples < 5 {
            self.warmup_samples += 1;
            self.ema_ms = if self.warmup_samples == 1 {
                tok_ms
            } else {
                0.5 * self.ema_ms + 0.5 * tok_ms
            };
            if self.warmup_samples == 5 {
                self.baseline_ms = Some(self.ema_ms.max(1e-3));
            }
            return None;
        }
        self.ema_ms = 0.85 * self.ema_ms + 0.15 * tok_ms;
        if let Some(base) = self.baseline_ms {
            let drift = (self.ema_ms - base) / base;
            if drift > 0.20 {
                return Some(drift * 100.0);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thermal_controller_edge_caps() {
        // Tiny sub-hertz / non-finite / negative caps must NEVER panic in Duration::from_secs_f64
        let t_tiny = ThermalController::new(Some(1e-20));
        assert_eq!(t_tiny.max_tok_s, Some(0.01));

        let mut t_huge = ThermalController::new(Some(1e9));
        assert_eq!(t_huge.max_tok_s, Some(10_000.0));
        t_huge.begin_token();
        let _ = t_huge.end_token(1.0);

        let mut t_nan = ThermalController::new(Some(f64::NAN));
        assert_eq!(t_nan.max_tok_s, None);
        t_nan.begin_token();
        assert!(t_nan.end_token(5.0).is_none());

        let t_neg = ThermalController::new(Some(-5.0));
        assert_eq!(t_neg.max_tok_s, None);
    }

    #[test]
    fn test_cpu_topology_detect_fast() {
        let topo = CpuTopology::detect_fast();
        println!(
            "[topology] P={} E={} total={} hybrid={}",
            topo.p_core_masks.len(),
            topo.e_core_masks.len(),
            topo.total_physical_cores,
            topo.is_hybrid
        );
        assert!(!topo.p_core_masks.is_empty());
        assert_eq!(
            topo.total_physical_cores,
            topo.p_core_masks.len() + topo.e_core_masks.len()
        );
        assert_eq!(topo.is_hybrid, !topo.e_core_masks.is_empty());
        for &m in topo.p_core_masks.iter().chain(topo.e_core_masks.iter()) {
            assert!(m.is_power_of_two(), "mask {m:#x} must have exactly 1 CPU bit");
        }
        for &pm in &topo.p_core_masks {
            assert!(
                !topo.e_core_masks.contains(&pm),
                "P-core mask {pm:#x} overlaps E-core masks"
            );
        }
    }

    #[test]
    fn test_cpu_topology_bw_probe_bounds() {
        let topo = CpuTopology::detect();
        println!(
            "[topology-bw] P={} E={} recommended_decode_threads={}",
            topo.p_core_masks.len(),
            topo.e_core_masks.len(),
            topo.recommended_decode_threads
        );
        assert!(topo.recommended_decode_threads >= 1);
        assert!(topo.recommended_decode_threads <= topo.p_core_masks.len());
    }
}
