//! Overlap GGUF host layers and private checkpoint I/O with upstream device layer construction.
//! Workers return complete values. Only the owner writes the final layer vector.
use super::{build_exp, EngineError, GExp, GLayer, GgufFile, Load, Place, VkContext};
#[cfg(unix)]
use super::{deferred, project};
use crate::qwen4_exec::Layer;
use std::sync::Arc;
use std::time::Duration;

pub(super) struct LoadPlan {
    workers: usize,
    jobs: Vec<(usize, bool)>,
    pub(super) initial: Load,
}
pub(super) struct Completed {
    pub(super) wait_time: Duration,
    #[cfg(unix)]
    pub(super) project: Option<project::Project>,
}
impl LoadPlan {
    pub(super) fn new(place: &[Place], lbytes: &[u64], deferred: bool) -> Self {
        let workers = std::env::var("OCAK_QWEN4_LOAD_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            .min(8);
        let initial = if deferred { Load::Deferred } else { Load::Mapped };

        // Keep a bounded subset in the page cache when the machine has headroom.
        let mut keep = std::env::var("OCAK_QWEN4_LOAD_KEEP_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1 << 20);
        let jobs: Vec<_> = place
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                if !matches!(p, Place::Host(_)) {
                    return None;
                }
                let stream = lbytes[i] > keep;
                if !stream {
                    keep -= lbytes[i];
                }
                Some((i, stream))
            })
            .collect();

        Self { workers, jobs, initial }
    }
    pub(super) fn parallel(&self) -> bool {
        self.workers > 0 && !self.jobs.is_empty()
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        self,
        ctx: &Arc<VkContext>,
        g: &Arc<GgufFile>,
        layers_w: &[Layer],
        place: &[Place],
        n_exp_total: usize,
        layers: &mut Vec<GLayer>,
        load_layers: impl FnOnce(&mut Vec<GLayer>) -> Result<(), EngineError>,
    ) -> Result<Completed, EngineError> {
        let parallel = self.parallel();
        let Self { workers, jobs, initial } = self;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut wait_time = Duration::ZERO;
        #[cfg(unix)]
        let mut project = None;
        std::thread::scope(|scope| -> Result<(), EngineError> {
            #[cfg(unix)]
            let snapshot = scope.spawn(|| {
                let mut p = project::Project::configured(&g.path)?;
                if parallel {
                    p.prepare();
                }
                Some(p)
            });
            #[cfg(unix)]
            if initial == Load::Deferred && std::env::var_os("OCAK_QWEN4_PRIME_DENSE").is_some() {
                scope.spawn(|| deferred::prime_dense(g));
            }
            let load_host = || -> Result<Vec<(usize, Option<GExp>)>, EngineError> {
                let mut out = Vec::new();
                while let Some(&(il, stream)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let f = &layers_w[il].ffn;
                    out.push((
                        il,
                        build_exp(
                            ctx,
                            g,
                            [&f.gate_exps, &f.up_exps, &f.down_exps],
                            place[il],
                            n_exp_total,
                            if stream && initial != Load::Deferred {
                                Load::Stream
                            } else {
                                initial
                            },
                        )?,
                    ));
                }
                Ok(out)
            };
            let pool: Vec<_> = (0..workers.min(jobs.len())).map(|_| scope.spawn(load_host)).collect();

            load_layers(layers)?;

            let wait = std::time::Instant::now();
            for handle in pool {
                for (i, exp) in handle
                    .join()
                    .map_err(|_| EngineError::Backend("host expert loader panicked".into()))??
                {
                    layers[i].exp = exp;
                }
            }
            if parallel {
                wait_time = wait.elapsed();
            }
            #[cfg(unix)]
            {
                project = snapshot
                    .join()
                    .map_err(|_| EngineError::Backend("project loader panicked".into()))?;
            }
            Ok(())
        })?;

        Ok(Completed {
            wait_time,
            #[cfg(unix)]
            project,
        })
    }
}
