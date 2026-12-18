//! Learn first-use steps only for routed experts absent from the prompt.
//! Hints warm the filesystem cache. They never alter routing or slot validity.
use super::{Project, Qwen4VkExec};
use crate::qwen4_exec::Layer;
use crate::qwen4_vk::GLayer;
use ocak_gguf::GgufFile;
use sha2::{Digest, Sha256};
use std::os::unix::fs::FileExt;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

const STEPS: usize = 128;
const PROMPT: u8 = 255;
const MAX_SLICE: usize = 16 << 20;

pub(in crate::qwen4_vk) struct Predictor {
    pub(in crate::qwen4_vk) hot: Option<super::hot::Hot>,
    file: Project,
    prefix: Vec<u32>,
    // Flat layer-major layout, one byte per expert. Zero means unseen.
    observed: Vec<u8>,
    stride: usize,
    step: usize,
    plan: Vec<Vec<(usize, usize)>>,
    next: usize,
    ahead: usize,
    pending: Arc<AtomicUsize>,
    pool: rayon::ThreadPool,
    queued: usize,
    trace: bool,
}

fn plan(data: &[u8], stride: usize) -> Vec<Vec<(usize, usize)>> {
    let mut result = vec![Vec::new(); STEPS + 1];
    for (i, &step) in data.iter().enumerate() {
        if (1..=STEPS).contains(&(step as usize)) {
            result[step as usize].push((i / stride, i % stride));
        }
    }
    result
}

fn observe(row: &mut [u8], ids: &[u32], step: usize) {
    for &id in ids {
        if let Some(slot) = row.get_mut(id as usize) {
            if *slot == 0 {
                *slot = if step == 0 { PROMPT } else { step as u8 };
            }
        }
    }
}

impl Predictor {
    pub(super) fn open(exec: &Qwen4VkExec, tokens: &[u32], n: usize) -> Option<Self> {
        let ahead = std::env::var("OCAK_QWEN4_PREDICT_STEPS").ok()?.parse::<usize>().ok()?.min(16);
        if ahead == 0 || !exec.background.as_ref()?.adaptive() {
            return None;
        }
        let project = exec.project.as_ref()?;
        let stride = exec.cpu.n_expert_used().0;
        let size = exec.layers.len().checked_mul(stride)?;
        if size == 0 || size > 1 << 20 {
            return None;
        }
        let mut h = Sha256::new();
        h.update(b"ocak-route-v1");
        h.update(project.key);
        h.update((stride as u64).to_le_bytes());
        let mut file = Project {
            file: project.file.with_file_name("project-routes.q4"),
            key: h.finalize().into(),
            prepared: None,
        };
        let profile = file.load(0, tokens, |len| (len == n).then_some(size)).ok().flatten();
        let plan = plan(profile.as_ref().map_or(&[], |(_, body)| body.as_slice()), stride);
        let trace = std::env::var_os("OCAK_QWEN4_TIMINGS").is_some();
        if trace {
            eprintln!("[q4-predict] ahead={ahead} hints={}", plan.iter().map(Vec::len).sum::<usize>());
        }
        Some(Self {
            hot: super::hot::Hot::open(&file, tokens, n, size, stride, exec.cpu.weights().0, trace),
            file,
            prefix: tokens[..n].to_vec(),
            observed: vec![0; size],
            stride,
            step: 0,
            plan,
            next: 1,
            ahead,
            pending: Arc::default(),
            pool: rayon::ThreadPoolBuilder::new().num_threads(2).build().ok()?,
            queued: 0,
            trace,
        })
    }

    pub(in crate::qwen4_vk) fn record(&mut self, layer: usize, ids: &[u32]) {
        let start = layer * self.stride;
        if let Some(h) = &mut self.hot {
            h.record(start, ids, self.step);
        }
        observe(&mut self.observed[start..start + self.stride], ids, self.step);
    }

    pub(in crate::qwen4_vk) fn begin_decode(&mut self) {
        self.step += 1;
    }

    pub(in crate::qwen4_vk) fn done(&self) -> bool {
        self.step >= STEPS
    }

    pub(in crate::qwen4_vk) fn save(&self, g: &GgufFile, w: &[Layer]) {
        if let Some(h) = &self.hot {
            h.save(g, w, &self.prefix);
        }
        if let Err(e) = self.file.store(&self.prefix, &self.observed) {
            eprintln!("ocak: unable to save project routing hints: {e}");
        }
        if self.trace {
            eprintln!("[q4-predict] queued_bytes={}", self.queued);
        }
    }

    // At most 512 MiB of reads outstanding. Skip late hints rather than
    // building a queue behind demand I/O. Only worker-local scratch is retained.
    pub(in crate::qwen4_vk) fn prefetch(&mut self, g: &Arc<GgufFile>, weights: &[Layer], layers: &[GLayer]) {
        while self.next <= (self.step + self.ahead).min(STEPS) {
            let at = self.next;
            self.next += 1;
            for &(il, id) in &self.plan[at] {
                if self.hot.as_ref().is_some_and(|h| h.ready(il, id)) {
                    continue;
                }
                let Some(e) = &layers[il].exp else { continue };
                if !e.missing.as_ref().is_some_and(|mask| mask.get(id) == Some(&true)) {
                    continue;
                }
                let sizes = [e.g_slice, e.u_slice, e.d_slice];
                if sizes.iter().any(|&s| s == 0 || s > MAX_SLICE as u64) {
                    continue;
                }
                let bytes = sizes.iter().sum::<u64>() as usize;
                if self.pending.load(Ordering::Relaxed) + bytes > 512 << 20 {
                    break;
                }
                let f = &weights[il].ffn;
                let tensors = [&f.gate_exps, &f.up_exps, &f.down_exps];
                if tensors.iter().zip(sizes).any(|(t, s)| t.info.n_bytes != s * self.stride as u64) {
                    continue;
                }
                let info = tensors.map(|t| t.info.clone());
                let gguf = Arc::clone(g);
                let pending = Arc::clone(&self.pending);
                self.queued += bytes;
                pending.fetch_add(bytes, Ordering::Relaxed);
                self.pool.spawn_fifo(move || {
                    thread_local! {static SCRATCH:std::cell::RefCell<Vec<u8>>=const{std::cell::RefCell::new(Vec::new())};}
                    SCRATCH.with(|buf| {
                        let mut buf = buf.borrow_mut();
                        for (t, s) in info.iter().zip(sizes) {
                            let (file, base) = gguf.tensor_file(t);
                            if buf.len() < s as usize {
                                buf.resize(s as usize, 0);
                            }
                            if file.read_exact_at(&mut buf[..s as usize], base + id as u64 * s).is_err() {
                                break;
                            }
                        }
                    });
                    pending.fetch_sub(bytes, Ordering::Relaxed);
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_ids_and_repeat_routes_never_displace_first_use() {
        let mut row = [0; 5];
        observe(&mut row, &[0, 3], 0);
        observe(&mut row, &[3, 1, 1, 0, u32::MAX], 1);
        observe(&mut row, &[1, 2], 17);
        assert_eq!(row, [PROMPT, 1, 17, PROMPT, 0]);
        let hints = plan(&row, row.len());
        assert_eq!(hints[1], [(0, 1)]);
        assert_eq!(hints[17], [(0, 2)]);
        assert_eq!(hints.iter().flatten().count(), 2);
    }

    #[test]
    fn routing_hints_preserve_layer_and_include_last_step() {
        let data = [1, 0, 128, 1, 129, PROMPT];
        let hints = plan(&data, 3);
        assert_eq!(hints[1], [(0, 0), (1, 0)]);
        assert_eq!(hints[128], [(0, 2)]);
        assert_eq!(hints.iter().flatten().count(), 3);
        assert_eq!(plan(&[], 3).iter().flatten().count(), 0);
    }
}
