//! Populate GPU expert slots only after routing a resumed project request.
use super::{be, EngineError, GExp, GgufFile, Mat, VkContext};
use rayon::prelude::*;
use std::cell::RefCell;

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

    pub(super) fn fill(&self, ctx: &VkContext, g: &GgufFile, e: &mut GExp, w: [&Mat; 3], ids: &[u32]) -> Result<u64, EngineError> {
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
                    read(g, w[k], id as u64 * sizes[k], chunk.len(), |data| {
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
                    read(g, w[k], off, sizes[k] as usize, |data| {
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
