//! Qwen4 single-sequence resume policy. Branch checkpoints share the live KV buffer.
use super::{EngineError, Instant, NativeEngine};
impl NativeEngine {
    pub(super) fn uses_branch_checkpoints(&self) -> bool {
        self.cfg.arch == "qwen4exp" && self.checkpoints.enabled()
    }

    pub(super) fn resume_project(&mut self, tokens: &[u32], cache_n: usize, has_images: bool) -> Result<usize, EngineError> {
        // Disk restoration requires the target capacity. Never overwrite an active memory hit.
        let mut cache_n = cache_n;
        if cache_n == 0
            && !has_images
            && !self.rec_ok
            && self.uses_branch_checkpoints()
            && std::env::var_os("OCAK_NO_LINEAR_SNAP").is_none()
        {
            if let Some((n, blob)) = self.exec.restore_project(tokens)? {
                self.checkpoints.insert(&tokens[..n], blob);
                cache_n = n;
                if let Some((end, tail)) = self.exec.restore_project_tail(n, tokens)? {
                    self.checkpoints.insert(&tokens[..end], tail);
                    cache_n = end;
                }
            }
        }

        Ok(cache_n)
    }
    pub(super) fn resume_branch(&mut self, tokens: &[u32], lcp: usize, cached_len: usize) -> Result<(usize, Vec<u32>), EngineError> {
        let checkpoint = self.checkpoints.select(tokens);
        if lcp > 0 && lcp == cached_len {
            return Ok((lcp, Vec::new()));
        }
        if let Some((n, blob)) = checkpoint {
            let started = Instant::now();
            let restored = self.exec.import_linear_state(blob)?;
            if std::env::var_os("OCAK_QWEN4_TIMINGS").is_some() {
                eprintln!(
                    "[q4-ms] restore pos={n} bytes={} ms={:.3}",
                    blob.len(),
                    started.elapsed().as_secs_f64() * 1000.
                );
            }
            if restored {
                return Ok((n, Vec::new()));
            }
        }
        self.checkpoints.clear();
        self.exec.reset_recurrent()?;
        Ok((0, Vec::new()))
    }

    /// Upstream owns ordinary turn snapshots. Our Qwen4 mode stores the same
    /// export in a bounded ancestor list and optionally on disk.
    pub(super) fn capture_turn(
        &mut self,
        tokens: &[u32],
        project_at: Option<usize>,
        turn: Option<usize>,
    ) -> Result<Option<(Vec<u32>, Vec<u8>)>, EngineError> {
        let started = Instant::now();
        let Some(blob) = self.exec.export_linear_state()? else {
            return Ok(None);
        };
        let end = tokens.len();
        if std::env::var_os("OCAK_QWEN4_TIMINGS").is_some() {
            eprintln!("[q4-ms] save pos={end} ms={:.3}", started.elapsed().as_secs_f64() * 1000.);
        }
        if !self.uses_branch_checkpoints() {
            return Ok(Some((tokens.to_vec(), blob)));
        }
        if project_at == Some(end) {
            self.exec.save_project(tokens, &blob)?;
        } else if let Some(base) = project_at.filter(|&b| b < end && turn == Some(end)) {
            self.exec.save_project_tail(base, tokens, &blob)?;
        }
        self.checkpoints.insert(tokens, blob);
        Ok(None)
    }
}
