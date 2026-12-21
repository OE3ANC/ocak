//! Populate GPU expert slots only after routing a resumed project request.
use super::GLayer;
use super::{be, EngineError, GExp, GgufFile, Mat, VkContext};
use crate::qwen4_exec::Layer;
use ocak_gguf::TensorInfo;
use rayon::prelude::*;
#[cfg(unix)]
use std::cell::RefCell;
use std::sync::{mpsc, Arc};
use std::time::Instant;

pub(super) struct Loader(rayon::ThreadPool);

impl Loader {
    pub(super) fn configured() -> Result<Option<Self>, EngineError> {
        if !std::env::var("OCAK_QWEN4_LAZY_EXPERTS").is_ok_and(|v| v == "1")
            || !std::env::var_os("OCAK_QWEN4_PROJECT_DIR").is_some_and(|p| std::path::Path::new(&p).join("project.q4").is_file())
        {
            return Ok(None);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(6)
            .build()
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(Some(Self(pool)))
    }

    // Keep predictor bookkeeping and the optional packed-weight source out of the Vulkan recorder.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fill_routed(
        &self,
        ctx: &VkContext,
        g: &GgufFile,
        exp: &mut GExp,
        weights: &[Layer],
        il: usize,
        ids: &[u32],
        #[cfg(unix)] predictor: &mut Option<super::project::predict::Predictor>,
    ) -> Result<u64, EngineError> {
        let f = &weights[il].ffn;
        #[cfg(unix)]
        if let Some(pred) = predictor {
            pred.record(il, ids);
        }

        self.fill(
            ctx,
            g,
            exp,
            [&f.gate_exps, &f.up_exps, &f.down_exps],
            #[cfg(unix)]
            match predictor.as_ref().and_then(|p| p.hot.as_ref()) {
                Some(h) => Source::Hot(ids, il, h),
                None => Source::Demand(ids),
            },
            #[cfg(not(unix))]
            Source::Demand(ids),
        )
    }

    pub(super) fn fill(&self, ctx: &VkContext, g: &GgufFile, e: &mut GExp, w: [&Mat; 3], source: Source<'_>) -> Result<u64, EngineError> {
        let ids = source.ids();
        let missing = e.missing.as_mut().unwrap();
        let mut need = Vec::new();
        if ids.is_empty() {
            need.extend(missing.iter().enumerate().filter_map(|(i, &absent)| absent.then_some(i)));
        } else {
            for &id in ids {
                let i = id as usize;
                if i >= missing.len() {
                    return Err(EngineError::Backend("expert index out of bounds".into()));
                }
                if missing[i] && !need.contains(&i) {
                    need.push(i);
                }
            }
        }
        if need.is_empty() {
            return Ok(0);
        }
        let sizes = [e.g_slice, e.u_slice, e.d_slice];
        for (mat, len) in w.iter().zip(sizes) {
            if len == 0 || len.checked_mul(missing.len() as u64) != Some(mat.info.n_bytes) {
                return Err(EngineError::Backend("invalid expert stride".into()));
            }
        }
        let dst = [&mut e.gate.buf, &mut e.up.buf, &mut e.down.buf];
        if e.in_gtt {
            // SAFETY: deferred host slots use create_gtt_buffer (host coherent). The
            // recorder has finished and the exclusive executor cannot submit until we return.
            let mut maps = dst
                .into_iter()
                .map(|b| unsafe { b.map_host() }.map_err(be))
                .collect::<Result<Vec<_>, _>>()?;
            let mut jobs = Vec::with_capacity(need.len() * 3);
            need.sort_unstable();
            for (k, map) in maps.iter_mut().enumerate() {
                let len = sizes[k] as usize;
                let mut chunks = map.bytes().chunks_exact_mut(len);
                let mut next = 0;
                for &id in &need {
                    let chunk = chunks.nth(id - next).unwrap();
                    jobs.push((k, id, chunk));
                    next = id + 1;
                }
            }
            self.0.install(|| {
                jobs.into_par_iter().try_for_each(|(k, id, chunk)| {
                    source.consume(g, w[k], k, id, chunk.len(), |data| {
                        chunk.write_copy_of_slice(data);
                        Ok(())
                    })
                })
            })?;
        } else {
            // Parallel disk reads feed the context's double-buffered DMA queue.
            let result = self.0.install(|| {
                (0..need.len() * 3).into_par_iter().try_for_each(|job| {
                    let k = job % 3;
                    let off = need[job / 3] as u64 * sizes[k];
                    source.consume(g, w[k], k, need[job / 3], sizes[k] as usize, |data| {
                        ctx.upload_async(dst[k], off, data).map_err(be)
                    })
                })
            });
            ctx.upload_flush();
            result?;
        }
        for &i in &need {
            missing[i] = false;
        }
        if !missing.contains(&true) {
            e.missing = None;
        }
        Ok(need.len() as u64 * (e.g_slice + e.u_slice + e.d_slice))
    }
}

#[cfg(unix)]
fn read(g: &GgufFile, w: &Mat, off: u64, len: usize, consume: impl FnOnce(&[u8]) -> Result<(), EngineError>) -> Result<(), EngineError> {
    use std::os::unix::fs::FileExt;
    let (file, base) = g.tensor_file(&w.info);
    thread_local! {static TMP:RefCell<Vec<u8>>=const{RefCell::new(Vec::new())};}
    TMP.with(|tmp| {
        let mut data = tmp.borrow_mut();
        if data.len() < len {
            data.resize(len, 0);
        }
        file.read_exact_at(&mut data[..len], base + off)
            .map_err(|err| EngineError::Backend(err.to_string()))?;
        consume(&data[..len])
    })
}

#[cfg(not(unix))]
fn read(g: &GgufFile, w: &Mat, off: u64, len: usize, consume: impl FnOnce(&[u8]) -> Result<(), EngineError>) -> Result<(), EngineError> {
    consume(&g.tensor_data(&w.info)[off as usize..off as usize + len])
}

// Keep the startup read set small. The two embedding tables are gathered by row.
// These reads are hints only. The actual upload still uses the original mapping.
#[cfg(unix)]
pub(super) fn prime_dense(g: &GgufFile) {
    use std::os::unix::fs::FileExt;
    let tensors: Vec<_> = g
        .tensors
        .iter()
        .filter(|t| t.n_bytes >= 128 << 10 && !t.name.ends_with("_exps.weight") && !t.name.ends_with("token_embd.weight"))
        .collect();
    std::thread::scope(|s| {
        for lane in 0..4 {
            let tensors = &tensors;
            s.spawn(move || {
                let mut buf = vec![0; 1 << 20];
                for t in tensors.iter().skip(lane).step_by(4) {
                    let (file, start) = g.tensor_file(t);
                    for i in (0..t.n_bytes).step_by(buf.len()) {
                        let n = buf.len().min((t.n_bytes - i) as usize);
                        if file.read_exact_at(&mut buf[..n], start + i).is_err() {
                            return;
                        }
                    }
                }
            });
        }
    });
}

/// A job owns only CPU bytes. Mapping, uploads and updating the missing mask stay
/// on the executor side of the token boundary, after the previous submission.
pub(super) struct Chunk {
    layer: usize,
    ids: Vec<u32>,
    planes: [Vec<u8>; 3],
}

pub(super) enum Source<'a> {
    Demand(&'a [u32]),
    #[cfg(unix)]
    Hot(&'a [u32], usize, &'a super::project::hot::Hot),
    Ready(&'a Chunk),
}

impl Source<'_> {
    fn ids(&self) -> &[u32] {
        match self {
            Self::Demand(ids) => ids,
            #[cfg(unix)]
            Self::Hot(ids, ..) => ids,
            Self::Ready(c) => &c.ids,
        }
    }

    fn consume(
        &self,
        g: &GgufFile,
        w: &Mat,
        k: usize,
        id: usize,
        len: usize,
        consume: impl FnOnce(&[u8]) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        match self {
            #[cfg(unix)]
            Self::Hot(_, il, h) => match h.get(*il, id, k, len) {
                Some(bytes) => consume(bytes),
                None => read(g, w, id as u64 * len as u64, len, consume),
            },
            Self::Demand(_) => read(g, w, id as u64 * len as u64, len, consume),
            Self::Ready(c) => {
                // A foreground request may have installed some of this chunk
                // since it was queued. Index by original expert ID, not rank in need.
                let at = c.ids.binary_search(&(id as u32)).expect("scheduled expert") * len;
                consume(&c.planes[k][at..at + len])
            }
        }
    }
}

const CHUNK_BYTES: usize = 16 << 20;
const WINDOW: usize = 12;

impl Chunk {
    fn fetch(g: &GgufFile, layer: usize, ids: Vec<u32>, tensors: [TensorInfo; 3], count: usize) -> std::io::Result<Self> {
        let mut planes = [Vec::new(), Vec::new(), Vec::new()];
        for (t, bytes) in tensors.iter().zip(&mut planes) {
            let len = t.n_bytes as usize / count;
            bytes.resize(ids.len() * len, 0);
            #[cfg(unix)]
            let (f, base) = g.tensor_file(t);
            for (&id, slot) in ids.iter().zip(bytes.chunks_exact_mut(len)) {
                let off = id as usize * len;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    f.read_exact_at(slot, base + off as u64)?;
                }
                #[cfg(not(unix))]
                slot.copy_from_slice(&g.tensor_data(t)[off..off + len]);
            }
        }
        Ok(Self { layer, ids, planes })
    }
}

#[derive(Default)]
struct Cursor {
    layer: usize,
    id: usize,
}

impl Cursor {
    fn next(&mut self, layers: &[GLayer]) -> Option<(usize, Vec<u32>, usize)> {
        while let Some(l) = layers.get(self.layer) {
            if let Some(e) = &l.exp {
                if let Some(mask) = &e.missing {
                    let bytes = (e.g_slice + e.u_slice + e.d_slice) as usize;
                    if (1..=CHUNK_BYTES).contains(&bytes) {
                        let mut ids = Vec::new();
                        while self.id < mask.len() && ids.len() < CHUNK_BYTES / bytes {
                            if mask[self.id] {
                                ids.push(self.id as u32);
                            }
                            self.id += 1;
                        }
                        if !ids.is_empty() {
                            return Some((self.layer, ids, mask.len()));
                        }
                    }
                }
            }
            self.layer += 1;
            self.id = 0;
        }
        None
    }
}

/// A soft budget for a single decode step, including foreground work. Never
/// sleep to meet it. Measurements exclude user think time and prompt processing.
struct Adaptive {
    target_ms: f64,
    foreground_ms: f64,
    chunk_ms: f64,
    window: usize,
    after_128: usize,
    skipped: usize,
}

impl Adaptive {
    fn new(target_ms: u32) -> Option<Self> {
        (target_ms > 0).then_some(Self {
            target_ms: target_ms as f64,
            foreground_ms: 0.,
            chunk_ms: 5.,
            window: 0,
            after_128: 0,
            skipped: 0,
        })
    }

    fn with_late_budget(mut self, mb: usize) -> Self {
        self.after_128 = mb.div_ceil(CHUNK_BYTES >> 20).min(WINDOW);
        self
    }

    fn step_cap(&self, step: usize, initial: usize) -> usize {
        // Count decode steps across the lifetime of this load, excluding prefill.
        // Raise only the ceiling. Keep the latency feedback and staging bound.
        if step > 128 {
            initial.max(self.after_128)
        } else {
            initial
        }
    }

    fn begin(&mut self, foreground_ms: f64, cap: usize) {
        // Damp the effect of variable routing and storage latency on read-ahead.
        // Cut the queue promptly under load, then add at most one job per step.
        let sample = foreground_ms.min(self.target_ms * 2.);
        self.foreground_ms = if self.foreground_ms == 0. {
            sample
        } else {
            0.75 * self.foreground_ms + 0.25 * sample
        };
        let slack = (self.target_ms - self.foreground_ms).max(0.);
        let wanted = (slack / self.chunk_ms.max(4.)).ceil() as usize;
        self.window = if foreground_ms >= self.target_ms {
            self.window / 2
        } else {
            (self.window + 1).min(wanted.max(1)).min(cap + 2).min(WINDOW)
        };
    }

    fn allow(&self, elapsed_ms: f64) -> bool {
        // Make slow progress even on hardware that cannot meet the target.
        self.skipped >= 7 || elapsed_ms + self.chunk_ms <= self.target_ms
    }

    fn observe(&mut self, ms: f64) {
        self.chunk_ms = 0.75 * self.chunk_ms + 0.25 * ms.clamp(0.1, 32.);
        self.skipped = 0;
    }

    fn finish(&mut self, chunks: usize) -> usize {
        if chunks == 0 {
            self.skipped = self.skipped.saturating_add(1);
        }
        self.window.max(usize::from(self.skipped >= 7))
    }
}

pub(super) struct Background {
    pool: rayon::ThreadPool,
    tx: mpsc::Sender<std::io::Result<Chunk>>,
    rx: mpsc::Receiver<std::io::Result<Chunk>>,
    in_flight: usize,
    cursor: Cursor,
    per_step: usize,
    adaptive: Option<Adaptive>,
    steps: usize,
    installed: u64,
}

impl Background {
    pub(super) fn configured() -> Option<Self> {
        let mb = std::env::var("OCAK_QWEN4_BACKGROUND_MB").ok()?.parse::<usize>().ok()?.min(192);
        if mb == 0 {
            return None;
        }
        let (tx, rx) = mpsc::channel();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("ocak-read-{i}"))
            .build()
            .ok()?;
        Some(Self {
            pool,
            tx,
            rx,
            in_flight: 0,
            cursor: Cursor::default(),
            per_step: mb.div_ceil(16),
            adaptive: std::env::var("OCAK_QWEN4_TARGET_MS")
                .ok()
                .and_then(|v| v.parse().ok())
                .and_then(Adaptive::new)
                .map(|policy| {
                    let mb = std::env::var("OCAK_QWEN4_AFTER_128_MB")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    policy.with_late_budget(mb)
                }),
            steps: 0,
            installed: 0,
        })
    }

    pub(super) fn adaptive(&self) -> bool {
        self.adaptive.is_some()
    }

    pub(super) fn pump(
        &mut self,
        loader: &Loader,
        ctx: &VkContext,
        g: &Arc<GgufFile>,
        weights: &[Layer],
        layers: &mut [GLayer],
        started: Instant,
    ) -> Result<bool, EngineError> {
        self.steps += 1;
        let elapsed = || started.elapsed().as_secs_f64() * 1000.;
        let foreground = elapsed();
        let cap = if let Some(policy) = &mut self.adaptive {
            let cap = policy.step_cap(self.steps, self.per_step);
            policy.begin(foreground, cap);
            cap
        } else {
            self.per_step
        };
        let mut chunks = 0;
        // Never wait on storage. A failed speculative read leaves the existing
        // on-demand path responsible for this chunk.
        for _ in 0..cap {
            if self.adaptive.as_ref().is_some_and(|p| !p.allow(elapsed())) {
                break;
            }
            let Ok(result) = self.rx.try_recv() else { break };
            self.in_flight -= 1;
            let Ok(chunk) = result else { continue };
            let Some(e) = layers[chunk.layer].exp.as_mut().filter(|e| e.missing.is_some()) else {
                continue;
            };
            let f = &weights[chunk.layer].ffn;
            let before = elapsed();
            self.installed += loader.fill(ctx, g, e, [&f.gate_exps, &f.up_exps, &f.down_exps], Source::Ready(&chunk))?;
            chunks += 1;
            if let Some(policy) = &mut self.adaptive {
                policy.observe(elapsed() - before);
            }
        }
        // Count queued, running and completed jobs together to bound resident
        // staging memory even if generation stops with the queue full.
        let window = self.adaptive.as_mut().map_or(WINDOW, |p| p.finish(chunks));
        while self.in_flight < window {
            let Some((il, ids, n)) = self.cursor.next(layers) else { break };
            let f = &weights[il].ffn;
            let tensors = [&f.gate_exps, &f.up_exps, &f.down_exps].map(|m| m.info.clone());
            if tensors.iter().any(|t| t.n_bytes < n as u64 || !t.n_bytes.is_multiple_of(n as u64)) {
                continue;
            }
            let tx = self.tx.clone();
            let g = g.clone();
            self.pool.spawn(move || {
                let _ = tx.send(Chunk::fetch(&g, il, ids, tensors, n));
            });
            self.in_flight += 1;
        }
        if self.adaptive.is_some() && std::env::var_os("OCAK_QWEN4_TIMINGS").is_some() {
            eprintln!(
                "[q4-adapt] step={} foreground_ms={foreground:.2} transfer_ms={:.2} chunks={chunks} window={window} cap={cap}",
                self.steps,
                elapsed() - foreground
            );
        }
        // A throttled step can intentionally leave the queue empty before
        // all layers have been visited.
        if self.in_flight == 0 && self.cursor.layer >= layers.len() {
            if std::env::var_os("OCAK_QWEN4_TIMINGS").is_some() {
                let left: usize = layers
                    .iter()
                    .filter_map(|l| l.exp.as_ref()?.missing.as_ref())
                    .map(|m| m.iter().filter(|&&b| b).count())
                    .sum();
                eprintln!(
                    "[q4-load] background steps={} installed_bytes={} remaining={left}",
                    self.steps, self.installed
                );
            }
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn late_budget_starts_on_step_129_and_is_bounded() {
        let policy = Adaptive::new(100).unwrap().with_late_budget(192);
        assert_eq!(policy.step_cap(1, 6), 6);
        assert_eq!(policy.step_cap(128, 6), 6);
        assert_eq!(policy.step_cap(129, 6), 12);
        for (mb, expected) in [(0, 6), (64, 6), (97, 7), (128, 8), (usize::MAX, WINDOW)] {
            let policy = Adaptive::new(100).unwrap().with_late_budget(mb);
            assert_eq!(policy.step_cap(500, 6), expected);
        }
    }

    #[test]
    fn late_budget_preserves_feedback_and_backs_off() {
        let mut policy = Adaptive::new(100).unwrap().with_late_budget(192);
        for step in 120..=128 {
            policy.begin(35., policy.step_cap(step, 6));
            policy.finish(1);
        }
        assert_eq!(policy.window, 8);
        for step in 129..=132 {
            policy.begin(35., policy.step_cap(step, 6));
            assert_eq!(policy.finish(1), 8 + (step - 128));
        }
        policy.begin(120., policy.step_cap(133, 6));
        assert!(!policy.allow(120.));
        assert_eq!(policy.finish(0), WINDOW / 2);
    }

    #[test]
    fn adaptive_window_recovers_gradually_and_backs_off() {
        assert!(Adaptive::new(0).is_none());
        let mut a = Adaptive::new(80).unwrap();
        for n in 1..=16 {
            a.begin(25., 6);
            assert_eq!(a.finish(1), n.min(8));
        }
        a.begin(120., 6);
        assert_eq!(a.finish(0), 4);
        assert!(!a.allow(120.));
        a.begin(110., 6);
        assert_eq!(a.finish(0), 2);
        a.begin(40., 6);
        assert!(a.finish(1) <= 3);
    }

    #[test]
    fn adaptive_install_checks_remaining_time_and_transfer_cost() {
        let mut a = Adaptive::new(80).unwrap();
        assert!(a.allow(75.));
        assert!(!a.allow(76.));
        a.observe(17.);
        assert!(!a.allow(75.));
        for _ in 0..12 {
            a.observe(1.);
        }
        assert!(a.allow(78.));
    }

    #[test]
    fn slow_decode_can_still_queue_and_consume_one_chunk() {
        let mut a = Adaptive::new(60).unwrap();
        for _ in 0..6 {
            a.begin(100., 6);
            assert!(!a.allow(100.));
            assert_eq!(a.finish(0), 0);
        }
        a.begin(100., 6);
        assert_eq!(a.finish(0), 1);
        // No ready result yet. Keep the read slot on the next step too.
        a.begin(100., 6);
        assert_eq!(a.finish(0), 1);
        assert!(a.allow(100.));
        a.observe(4.);
        assert!(!a.allow(104.));
        assert_eq!(a.finish(1), 0);
    }

    #[test]
    fn prefetch_respects_expert_ids_after_foreground_hits() {
        // Three F32 stacks with four experts and different row widths.
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(3u64.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        for i in 0..3u64 {
            bytes.extend(1u64.to_le_bytes());
            bytes.push(b'a' + i as u8);
            bytes.extend(3u32.to_le_bytes());
            for n in [i + 1, 1, 4] {
                bytes.extend(n.to_le_bytes());
            }
            bytes.extend(0u32.to_le_bytes());
            bytes.extend((i * 32).to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(0u8..112);
        let path = std::env::temp_dir().join(format!(
            "ocak-{}-prefetch-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = std::fs::File::create_new(&path).unwrap();
        file.write_all(&bytes).unwrap();
        drop(file);
        let g = GgufFile::open(&path).unwrap();
        let tensors = [0, 1, 2].map(|i| g.tensors[i].clone());
        let chunk = Chunk::fetch(&g, 0, vec![0, 2, 3], tensors.clone(), 4).unwrap();
        assert_eq!(Source::Ready(&chunk).ids(), [0, 2, 3]);
        for (k, t) in tensors.into_iter().enumerate() {
            let mat = Mat { info: t };
            let len = 4 * (k + 1);
            // ID 2 was already served on demand, so its packed position must not
            // shift the bytes supplied for the last requested expert.
            for id in [0, 3] {
                Source::Ready(&chunk)
                    .consume(&g, &mat, k, id, len, |data| {
                        assert_eq!(data, &g.tensor_data(&mat.info)[id * len..(id + 1) * len]);
                        Ok(())
                    })
                    .unwrap();
            }
        }
        drop(g);
        std::fs::remove_file(path).unwrap();
    }
}
