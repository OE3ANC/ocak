//! Optional, read-through pack. Only explicit training requests modify it.
use super::{Project, HEADER};
use crate::qwen4_exec::Layer;
use ocak_gguf::GgufFile;
use sha2::{Digest, Sha256};
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, OnceLock,
};

const MAGIC: &[u8; 8] = b"OCAKHOT1";
type Plan = Vec<(usize, [usize; 3])>;

pub(in crate::qwen4_vk) struct Hot {
    heat: Project,
    pack: Project,
    scores: Vec<u8>,
    stride: usize,
    limit: usize,
    train: bool,
    build: bool,
    trace: bool,
    slots: Arc<Vec<OnceLock<[Vec<u8>; 3]>>>,
    hits: AtomicUsize,
}

fn plan(scores: &[u8], stride: usize, w: &[Layer], mut budget: usize) -> Plan {
    let mut ids: Vec<_> = (0..scores.len()).filter(|&i| scores[i] != 0).collect();
    ids.sort_unstable_by_key(|&i| (255 - scores[i], i));
    let mut result = vec![];
    for i in ids {
        let f = &w[i / stride].ffn;
        let sizes = [&f.gate_exps, &f.up_exps, &f.down_exps].map(|m| m.info.n_bytes / stride as u64);
        if sizes.iter().any(|&n| n == 0 || n > 16 << 20)
            || [&f.gate_exps, &f.up_exps, &f.down_exps]
                .iter()
                .zip(sizes)
                .any(|(m, n)| m.info.n_bytes != n * stride as u64)
        {
            continue;
        }
        let sizes = sizes.map(|s| s as usize);
        let Some(left) = budget.checked_sub(32 + sizes.iter().sum::<usize>()) else {
            break;
        };
        budget = left;
        result.push((i, sizes));
    }
    result
}

fn header(key: [u8; 32], prefix: &[u32], scores: &[u8], limit: usize) -> [u8; HEADER] {
    let mut h = [0; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..16].copy_from_slice(&(limit as u64).to_le_bytes());
    h[16..48].copy_from_slice(&key);
    h[48..80].copy_from_slice(&Sha256::digest(bytemuck::cast_slice(prefix)));
    h[80..].copy_from_slice(&Sha256::digest(scores));
    h
}
fn digest(h: &[u8; HEADER], i: usize, data: &[Vec<u8>; 3]) -> [u8; 32] {
    let mut d = Sha256::new();
    d.update(h);
    d.update((i as u64).to_le_bytes());
    for bytes in data {
        d.update(bytes);
    }
    d.finalize().into()
}

impl Hot {
    pub(super) fn open(base: &Project, tokens: &[u32], n: usize, size: usize, stride: usize, w: &[Layer], trace: bool) -> Option<Self> {
        let mode = std::env::var("OCAK_QWEN4_HOT").ok()?;
        if !matches!(mode.as_str(), "learn" | "build" | "read") {
            return None;
        }
        let limit = std::env::var("OCAK_QWEN4_HOT_MB")
            .ok()
            .map_or(Some(1024), |v| v.parse::<usize>().ok())?
            .clamp(1, 2048)
            << 20;
        let side = |name: &str| Project {
            file: base.file.with_file_name(name),
            key: Sha256::new().chain_update(base.key).chain_update(name).finalize().into(),
            prepared: None,
        };
        let mut heat = side("project-heat.q4");
        let pack = side("project-hot.q4");
        let mut scores = heat
            .load(0, tokens, |len| (len == n).then_some(size))
            .ok()
            .flatten()
            .map_or_else(|| vec![0; size], |(_, s)| s);
        let train = mode != "read";
        if train {
            for v in &mut scores {
                *v -= *v / 4;
            }
        }
        let mut this = Self {
            heat,
            pack,
            scores,
            stride,
            limit,
            train,
            build: mode == "build",
            trace,
            slots: Arc::default(),
            hits: AtomicUsize::new(0),
        };
        if !train {
            let (f, len, h) = this.pack.header().ok()??;
            if h != header(this.pack.key, &tokens[..n], &this.scores, limit) {
                return None;
            }
            let items = plan(&this.scores, stride, w, limit - HEADER);
            let mut off = HEADER;
            let jobs: Vec<_> = items
                .into_iter()
                .map(|(i, s)| {
                    let at = off;
                    off += 32 + s.iter().sum::<usize>();
                    (at, i, s)
                })
                .collect();
            if jobs.is_empty() || off as u64 != len {
                return None;
            }
            if trace {
                eprintln!("[q4-hot] experts={} bytes={len}", jobs.len());
            }
            let slots: Arc<Vec<OnceLock<[Vec<u8>; 3]>>> = Arc::new((0..size).map(|_| OnceLock::new()).collect());
            let jobs = Arc::new(jobs);
            let f = Arc::new(f);
            for lane in 0..6 {
                let (slots, jobs, f) = (Arc::downgrade(&slots), jobs.clone(), f.clone());
                std::thread::Builder::new()
                    .spawn(move || {
                        for &(at, i, sizes) in jobs.iter().skip(lane).step_by(6) {
                            if slots.strong_count() == 0 {
                                break;
                            }
                            let mut check = [0; 32];
                            if f.read_exact_at(&mut check, at as u64).is_err() {
                                break;
                            }
                            let mut offset = at + 32;
                            let mut data = sizes.map(|n| vec![0; n]);
                            for bytes in &mut data {
                                if f.read_exact_at(bytes, offset as u64).is_err() {
                                    return;
                                }
                                offset += bytes.len();
                            }
                            if digest(&h, i, &data) == check {
                                let Some(slots) = slots.upgrade() else { break };
                                let _ = slots[i].set(data);
                            }
                        }
                    })
                    .ok()?;
            }
            this.slots = slots;
        }
        Some(this)
    }
    pub(super) fn record(&mut self, start: usize, ids: &[u32], step: usize) {
        if !self.train {
            return;
        }
        for &id in ids {
            if (id as usize) < self.stride {
                let x = &mut self.scores[start + id as usize];
                *x = x.saturating_add(match step {
                    0 => 8,
                    1..=16 => 4,
                    17..=64 => 2,
                    _ => 1,
                });
            }
        }
    }
    pub(super) fn ready(&self, layer: usize, id: usize) -> bool {
        self.slots.get(layer * self.stride + id).and_then(OnceLock::get).is_some()
    }
    pub(in crate::qwen4_vk) fn get(&self, layer: usize, id: usize, k: usize, len: usize) -> Option<&[u8]> {
        let data = self.slots.get(layer * self.stride + id)?.get()?.get(k)?;
        if data.len() != len {
            return None;
        }
        self.hits.fetch_add(len, Ordering::Relaxed);
        Some(data)
    }
    pub(super) fn save(&self, g: &GgufFile, w: &[Layer], prefix: &[u32]) {
        if self.trace {
            eprintln!("[q4-hot] hit_bytes={}", self.hits.load(Ordering::Relaxed));
        }
        if !self.train {
            return;
        }
        if let Err(e) = self.heat.store(prefix, &self.scores).and_then(|_| {
            if !self.build {
                return Ok(());
            }
            let h = header(self.pack.key, prefix, &self.scores, self.limit);
            self.pack.atomic_write(|out| -> io::Result<()> {
                out.write_all(&h)?;
                for (i, sizes) in plan(&self.scores, self.stride, w, self.limit - HEADER) {
                    let f = &w[i / self.stride].ffn;
                    let mut data = sizes.map(|n| vec![0; n]);
                    for (m, bytes) in [&f.gate_exps, &f.up_exps, &f.down_exps].iter().zip(&mut data) {
                        let (file, base) = g.tensor_file(&m.info);
                        let offset = base + (i % self.stride * bytes.len()) as u64;
                        file.read_exact_at(bytes, offset)?;
                    }
                    out.write_all(&digest(&h, i, &data))?;
                    for bytes in data {
                        out.write_all(&bytes)?;
                    }
                }
                Ok(())
            })
        }) {
            eprintln!("ocak: unable to save hot experts: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_binds_model_prefix_ranking_and_budget() {
        let h = header([1; 32], &[2], &[3], 512);
        assert_ne!(h, header([2; 32], &[2], &[3], 512));
        assert_ne!(h, header([1; 32], &[3], &[3], 512));
        assert_ne!(h, header([1; 32], &[2], &[4], 512));
        assert_ne!(h, header([1; 32], &[2], &[3], 513));
    }

    #[test]
    fn reject_swapped_or_corrupted_experts() {
        let h = header([1; 32], &[2], &[3], 512);
        let mut data = [vec![1], vec![2], vec![3]];
        let expected = digest(&h, 2, &data);
        assert_ne!(digest(&h, 3, &data), expected);
        data[1][0] ^= 1;
        assert_ne!(digest(&h, 2, &data), expected);
    }

    #[test]
    fn miss_until_published_and_exact_size_only() {
        let file = || Project {
            file: Default::default(),
            key: [0; 32],
            prepared: None,
        };
        let mut hot = Hot {
            heat: file(),
            pack: file(),
            scores: vec![0; 4],
            stride: 2,
            limit: 1024,
            train: true,
            build: false,
            trace: false,
            slots: Arc::new(vec![OnceLock::new(); 4]),
            hits: AtomicUsize::new(0),
        };
        hot.record(2, &[1, 1, 2], 1);
        assert_eq!(hot.scores, [0, 0, 0, 8]);
        hot.record(2, &[1; 100], 0);
        assert_eq!(hot.scores[3], 255);
        assert!(hot.get(1, 1, 0, 1).is_none());
        hot.slots[3].set([vec![1], vec![2], vec![3]]).unwrap();
        assert_eq!(hot.get(1, 1, 2, 1), Some(&[3][..]));
        assert!(hot.get(1, 1, 2, 2).is_none());
        assert_eq!(hot.hits.load(Ordering::Relaxed), 1);
    }
}
