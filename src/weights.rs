//! Named tensor views over the mmapped GGUF, page cache advice for them, and a reference parallel matvec.

use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::quant::{GgmlType, dequant_row};
use anyhow::Context;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub ty: GgmlType,
    /// Elements per row (GGUF dims[0]).
    pub cols: usize,
    /// Product of the remaining dims; for 3-D expert tensors this is out_rows * n_expert.
    pub rows: usize,
    pub data: &'a [u8],
    /// Optional per-tensor post-dequant multiplier (e.g. NVFP4 `<stem>.scale` F32 scalar, else `1.0`).
    pub scale: f32,
}

impl<'a> Tensor<'a> {
    pub fn row_bytes(&self) -> usize { self.ty.row_bytes(self.cols as u64) }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        self.row_of(&self.data[r * rb..(r + 1) * rb], out);
    }

    /// A row of this tensor from `bytes`, its bytes read elsewhere (`DirectRows`).
    pub fn row_of(&self, bytes: &[u8], out: &mut [f32]) {
        dequant_row(self.ty, bytes, out);
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }

    /// y[r] = row_r · x for all rows.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        self.matvec_with(x, y, |w, x| w.iter().zip(x).map(|(a, b)| a * b).sum());
    }

    fn matvec_with(&self, x: &[f32], y: &mut [f32], dot: fn(&[f32], &[f32]) -> f32) {
        assert_eq!((x.len(), y.len()), (self.cols, self.rows));
        y.par_chunks_mut(16).enumerate().for_each_init(|| vec![0f32; self.cols], |buf, (ci, ys)| {
            for (k, yv) in ys.iter_mut().enumerate() {
                self.row(ci * 16 + k, buf);
                *yv = dot(buf, x);
            }
        });
    }

    /// out[t][r] = row_r · x[t] for all rows and tokens. `x` is `n_tokens * cols`, `out` is `n_tokens * rows`.
    pub fn matmul(&self, x: &[f32], n_tokens: usize, out: &mut [f32]) {
        assert_eq!((x.len(), out.len()), (n_tokens * self.cols, n_tokens * self.rows));
        if n_tokens <= 1 {
            if n_tokens == 1 {
                self.matvec_with(x, out, dot);
            }
            return;
        }
        // Row-outer: each weight row is decoded once, whatever n_tokens is. Blocks of rows that fit the L2 cache stay
        // there while every token passes over them.
        let block = (1 << 16) / self.cols.max(1) + 1;
        let mut by_row = vec![0f32; out.len()];
        by_row.par_chunks_mut(block * n_tokens).enumerate().for_each_init(|| vec![0f32; block * self.cols], |buf, (b, ys)| {
            let nr = ys.len() / n_tokens;
            for (r, w) in buf.chunks_exact_mut(self.cols).take(nr).enumerate() { self.row(b * block + r, w); }
            for (t, xt) in x.chunks_exact(self.cols).enumerate() {
                for (r, w) in buf.chunks_exact(self.cols).take(nr).enumerate() { ys[r * n_tokens + t] = dot(w, xt); }
            }
        });
        out.par_chunks_mut(self.rows).enumerate().for_each(|(t, ys)| {
            for (r, yv) in ys.iter_mut().enumerate() { *yv = by_row[r * n_tokens + t]; }
        });
    }

    /// Rows belonging to expert `e` of an [cols, out, n_expert] tensor.
    pub fn expert(&self, e: usize, n_expert: usize) -> Tensor<'a> {
        let rows = self.rows / n_expert;
        let rb = self.row_bytes();
        Tensor { rows, data: &self.data[e * rows * rb..(e + 1) * rows * rb], ..*self }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for (r, out) in v.chunks_exact_mut(self.cols).enumerate() { self.row(r, out); }
        v
    }
}

pub struct Weights<'a> {
    pub g: &'a Gguf,
    pub aux_g: Option<&'a Gguf>,
    aliases: &'static [(&'static str, &'static str)],
    phys_layer: Vec<usize>,
    /// Loader-owned overrides: synthesized `ssm_beta`/`ssm_alpha` and LoRA-baked tensors.
    pub built: HashMap<String, Tensor<'a>>,
    /// Heap storage the baked tensors in `built` point into. Kept beside `built` so a reload frees it instead of
    /// leaking the F32 copy; `built` is cleared before `baked` so no tensor outlives its bytes.
    baked: HashMap<String, Box<[u8]>>,
    pub lora_baked: std::collections::HashSet<String>,
    /// Heap storage of the PTQ1_0 tensors `repack_ptq1_0` put in `built`. Declared after `built`, so it is dropped
    /// after the tensors that point into it, and `clear_baked` does not touch it.
    repacked: Vec<Box<[u8]>>,
}

impl<'a> Weights<'a> {
    pub fn new(g: &'a Gguf) -> anyhow::Result<Weights<'a>> {
        Self::new_with_aux(g, None)
    }

    pub fn new_with_aux(g: &'a Gguf, aux_g: Option<&'a Gguf>) -> anyhow::Result<Weights<'a>> {
        let c = ModelConfig::from_gguf(g)?;
        let mut w = Weights {
            g,
            aux_g,
            aliases: c.aliases,
            phys_layer: c.phys_layer.clone(),
            built: HashMap::new(),
            baked: HashMap::new(),
            lora_baked: std::collections::HashSet::new(),
            repacked: Vec::new(),
        };
        // llama.cpp src/models/qwen3next.cpp: per key head group, r = nv / nk beta rows, then r alpha rows.
        for il in 0..c.n_layer {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il { continue; }
            let leak = |v: Vec<u8>| -> &'a [u8] { Box::leak(v.into_boxed_slice()) };
            if let Ok(qkvg) = w.layer(il, "attn_qkv_gate.weight") {
                let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
                let rb = qkvg.row_bytes();
                anyhow::ensure!(qkvg.rows == channels + c.ssm_d_inner,
                    "blk.{il}.attn_qkv_gate: {} rows, expected {}", qkvg.rows, channels + c.ssm_d_inner);
                let split_at = channels * rb;
                w.built.insert(format!("blk.{il}.attn_qkv.weight"), Tensor { rows: channels, data: &qkvg.data[..split_at], ..qkvg });
                w.built.insert(format!("blk.{il}.attn_gate.weight"), Tensor { rows: c.ssm_d_inner, data: &qkvg.data[split_at..], ..qkvg });
            }
            if let Ok(ba) = w.layer(il, "ssm_beta_alpha.weight") {
                let (nv, rb) = (c.ssm_dt_rank, ba.row_bytes());
                anyhow::ensure!(nv > 0 && ba.rows == 2 * nv, "blk.{il}.ssm_beta_alpha: {} rows for {nv}", ba.rows);
                let split_at = nv * rb;
                let half = Tensor { rows: nv, ..ba };
                w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: &ba.data[..split_at], ..half });
                w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: &ba.data[split_at..], ..half });
            }
            let Ok(ba) = w.layer(il, "ssm_ba.weight") else { continue };
            let (nk, nv, rb) = (c.ssm_n_group, c.ssm_dt_rank, ba.row_bytes());
            anyhow::ensure!(nk > 0 && nv > 0 && nv % nk == 0 && ba.rows == 2 * nv && ba.data.len() == ba.rows * rb,
                "blk.{il}.ssm_ba: {} rows, {} bytes for group_count {nk}, time_step_rank {nv}", ba.rows, ba.data.len());
            let r = nv / nk;
            let (mut b, mut a) = (Vec::with_capacity(ba.data.len() / 2), Vec::with_capacity(ba.data.len() / 2));
            for grp in ba.data.chunks_exact(2 * r * rb) {
                b.extend_from_slice(&grp[..r * rb]);
                a.extend_from_slice(&grp[r * rb..]);
            }
            // ponytail: leaked, a few KB per layer per load; own the bytes in Weights if one process loads many models.
            let half = Tensor { rows: ba.rows / 2, ..ba };
            w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: leak(b), ..half });
            w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: leak(a), ..half });
        }
        // Qwen4 (qwen4exp) converters merge the hyper-connection down and inject matmuls: hc_rank hc_down rows, then
        // hc_n hc_inject rows (llama.cpp src/models/qwen4exp.cpp `create_merged`). The nextn block has them too.
        // A standalone MTP draft GGUF (`--mtp-model`) holds the block in the companion file: the target then has no
        // `nextn_predict_layers`, n_nextn is 0, and blk.{n_layer} still needs the split.
        for il in 0..c.n_layer + c.n_nextn.max(1) {
            for m in ["attn", "ffn"] {
                // Only an absent tensor is skipped (other architectures); a type or shape error stops the load.
                let di = match w.layer(il, &format!("hc_{m}_down_inject.weight")) {
                    Ok(t) => t,
                    Err(e) if e.to_string().starts_with("missing tensor ") => continue,
                    Err(e) => return Err(e),
                };
                anyhow::ensure!(c.hc_n > 0 && di.rows == c.hc_rank + c.hc_n,
                    "blk.{il}.hc_{m}_down_inject: {} rows, expected {}", di.rows, c.hc_rank + c.hc_n);
                let split_at = c.hc_rank * di.row_bytes();
                w.built.insert(format!("blk.{il}.hc_{m}_down.weight"), Tensor { rows: c.hc_rank, data: &di.data[..split_at], ..di });
                w.built.insert(format!("blk.{il}.hc_{m}_inject.weight"), Tensor { rows: c.hc_n, data: &di.data[split_at..], ..di });
            }
        }
        // Standalone llama.cpp DFlash / DFlash2 GGUF (`general.architecture = "dflash"` with unprefixed tensors).
        if let Some(ag) = aux_g.filter(|ag| {
            !ag.tensors.contains_key("dflash.fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
        }) {
            for (name, t) in &ag.tensors {
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => "dflash.fc.weight".to_string(),
                    "enc.output_norm.weight" => "dflash.hidden_norm.weight".to_string(),
                    "output_norm.weight" => "dflash.norm.weight".to_string(),
                    "selector_hidden.weight" => "dflash.selector.hidden_proj.weight".to_string(),
                    "selector_predecessor.weight" => "dflash.selector.pred_codebook.weight".to_string(),
                    "selector_successor.weight" => "dflash.selector.succ_codebook.weight".to_string(),
                    _ if name.starts_with("blk.") => {
                        if let Some(s) = name.strip_suffix("_base") {
                            format!("dflash.{}_base.weight", s.replace(".ffn_conv", ".mlp_conv"))
                        } else if let Some(rest) = name.strip_prefix("blk.") {
                            format!("dflash.blk.{}", rest.replace(".ffn_conv", ".mlp_conv"))
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                let Some(&cols) = t.dims.first() else { continue };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: cols as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        // Standalone EAGLE3 draft GGUF: remap layer-0 draft weights onto blk.{n_layer}.* so they never shadow layer 0.
        if let Some(ag) = aux_g.filter(|ag| {
            ag.tensors.contains_key("fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) != Some("dflash")
        }) {
            let nl = c.n_layer;
            for (name, t) in &ag.tensors {
                if matches!(name.as_str(), "d2t" | "t2d" | "token_embd.weight") { continue; }
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => format!("blk.{nl}.eagle3.fc.weight"),
                    "output.weight" => format!("blk.{nl}.eagle3.output.weight"),
                    "output_norm.weight" => format!("blk.{nl}.nextn.shared_head_norm.weight"),
                    "blk.0.attn_norm.weight" => format!("blk.{nl}.nextn.enorm.weight"),
                    "blk.0.attn_norm_2.weight" => format!("blk.{nl}.nextn.hnorm.weight"),
                    "blk.0.ffn_norm.weight" => format!("blk.{nl}.post_attention_norm.weight"),
                    _ if name.starts_with("blk.0.") => format!("blk.{nl}.{}", &name["blk.0.".len()..]),
                    _ => continue,
                };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: t.dims[0] as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        Ok(w)
    }

    /// `name` with the architecture's alias for a canonical suffix tried second.
    pub fn get(&self, name: &str) -> anyhow::Result<Tensor<'a>> {
        if let Some(t) = self.built.get(name) { return Ok(*t); }
        let find_t = |g: &'a Gguf| -> Option<(&'a crate::gguf::TensorInfo, &'a Gguf)> {
            if let Some(t) = g.tensors.get(name) {
                return Some((t, g));
            }
            if let Some(t) = self.aliases.iter().find_map(|&(c, a)| g.tensors.get(&format!("{}{a}", name.strip_suffix(c)?))) {
                return Some((t, g));
            }
            None
        };
        let (t, owner_g) = find_t(self.g)
            .or_else(|| self.aux_g.and_then(find_t))
            .with_context(|| format!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty).with_context(|| format!("tensor {name}"))?;
        let scale = t.name.strip_suffix(".weight")
            .and_then(|stem| owner_g.tensors.get(&format!("{stem}.scale")))
            .and_then(|st| {
                if st.ty == 0 && owner_g.bytes(st).len() == 4 {
                    Some(f32::from_le_bytes(owner_g.bytes(st).try_into().unwrap()))
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        Ok(Tensor {
            ty,
            cols: t.dims[0] as usize,
            rows: t.dims[1..].iter().product::<u64>() as usize,
            data: owner_g.bytes(t),
            scale,
        })
    }

    pub fn layer(&self, il: usize, suffix: &str) -> anyhow::Result<Tensor<'a>> {
        let p = self.phys_layer.get(il).copied().unwrap_or(il);
        if p != il
            && let Ok(t) = self.get(&format!("blk.{il}.{suffix}"))
        {
            return Ok(t);
        }
        self.get(&format!("blk.{p}.{suffix}"))
    }

    /// Every PTQ1_0 tensor but the token embedding (a row lookup, never a matvec) as a PTQ1_0R heap copy for the CPU
    /// integer kernels, which unpack its 2-bit codes with a shift and a mask instead of base-3 arithmetic. The copy is
    /// 34/28 of the file's bytes, read in place of them; the file's pages stay in the page cache, where the kernel can
    /// drop them. Returns the bytes copied.
    pub fn repack_ptq1_0(&mut self) -> usize {
        let mut names: Vec<String> = self.g.tensors.keys().chain(self.built.keys()).cloned().collect();
        names.sort();
        names.dedup();
        let mut total = 0;
        for name in names {
            if name == "token_embd.weight" || self.lora_baked.contains(&name) { continue; }
            let Ok(t) = self.get(&name) else { continue };
            if t.ty != GgmlType::PTQ1_0 || t.data.len() % 28 != 0 { continue; }
            let mut bytes = vec![0u8; t.data.len() / 28 * 34].into_boxed_slice();
            const CHUNK: usize = 28 * 512;
            bytes.par_chunks_mut(CHUNK / 28 * 34).zip(t.data.par_chunks(CHUNK))
                .for_each(|(d, s)| crate::quant::repack_ptq1_0(s, d));
            // `bytes` stays in `self.repacked` until `self` drops, after `built`.
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            total += bytes.len();
            self.built.insert(name, Tensor { ty: GgmlType::PTQ1R, data, ..t });
            self.repacked.push(bytes);
        }
        total
    }

    /// Refuse files containing quant types this engine does not implement, except in the MTP (nextn) layers, blocks
    /// `n_layer` on: false if one of those has such a type, so that the model loads without MTP.
    /// Drop the LoRA-baked overrides and the heap copies they point into; synthesized `ssm_*` tensors stay.
    pub fn clear_baked(&mut self) {
        for name in std::mem::take(&mut self.lora_baked) { self.built.remove(&name); }
        self.baked.clear();
    }

    pub fn bake_lora(&mut self, loras: &[crate::model::Lora]) -> anyhow::Result<()> {
        let mut todo = vec![];
        for lora in loras {
            for (name, entry) in &lora.entries {
                if name.ends_with("ffn_down_exps.weight") { continue; }
                if entry.n_expert != 1 {
                    crate::say!("lora: target {name} has {} experts, expected 1; skipping", entry.n_expert);
                    continue;
                }
                let base = match self.get(name) { Ok(t) => t, Err(_) => { crate::say!("lora: target {name} not found, skipping"); continue; } };
                if base.cols != entry.in_dim || base.rows != entry.out_dim {
                    crate::say!("lora: target {name} is {}x{}, adapter is {}x{}; skipping", base.rows, base.cols, entry.out_dim, entry.in_dim);
                    continue;
                }
                todo.push((lora, name, entry));
            }
        }
        let mut names: Vec<&String> = todo.iter().map(|t| t.1).collect();
        names.sort();
        names.dedup();
        if names.is_empty() {
            return Ok(());
        }

        let quant_mode = lora_quant_mode();
        let cache_enabled = std::env::var("STRATA_LORA_CACHE").as_deref() != Ok("0");
        let t0 = std::time::Instant::now();

        let base_meta: Vec<(String, usize, usize, GgmlType)> = names
            .iter()
            .filter_map(|n| self.get(n).ok().map(|t| ((*n).clone(), t.rows, t.cols, t.ty)))
            .collect();
        let need_f32: u64 = base_meta.iter().map(|(_, r, c, _)| (*r as u64) * (*c as u64) * 4).sum();
        let q8_ref_bytes: u64 = base_meta
            .iter()
            .map(|(_, r, c, _)| {
                if c % 32 == 0 {
                    (*r as u64) * ((*c as u64) / 32) * 34
                } else {
                    (*r as u64) * (*c as u64) * 4
                }
            })
            .sum();

        let cache_info = if cache_enabled {
            Some(compute_lora_cache_info(self.g, loras, &base_meta, &quant_mode))
        } else {
            None
        };

        // Try loading pre-merged, pre-quantized tensors from disk cache (.rsml.bin).
        if let Some((ref cache_path, cache_key)) = cache_info {
            if let Some(loaded) = try_load_lora_cache(cache_path, cache_key, &base_meta) {
                for (name, ty, rows, cols, bytes) in loaded {
                    self.built.remove(&name);
                    self.baked.remove(&name);
                    let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
                    let t = Tensor { ty, cols, rows, data, scale: 1.0 };
                    self.baked.insert(name.clone(), bytes);
                    self.built.insert(name.clone(), t);
                    self.lora_baked.insert(name);
                }
                let (summary, total_bytes) = summarize_baked_tensors(&names, &self.built);
                let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
                let saved_f32_mb = need_f32.saturating_sub(total_bytes) as f64 / (1024.0 * 1024.0);
                let saved_q8_mb = (q8_ref_bytes as f64 - total_bytes as f64) / (1024.0 * 1024.0);
                crate::say!(
                    "lora: loaded cached merged tensors ({} tensors: {}, {:.1} MB in {:.2} s; saved {:.1} MB vs F32, {:+.1} MB vs Q8_0) [{}]",
                    names.len(), summary, total_mb, t0.elapsed().as_secs_f64(), saved_f32_mb, saved_q8_mb, cache_path.display()
                );
                return Ok(());
            }
        }

        // Each target temporarily expands to F32 during merge: guard against host RAM exhaustion (issue #142).
        if let Some(avail) = crate::memory::available_ram() {
            anyhow::ensure!(need_f32 < avail, "lora: the adapter targets {} tensors, which take {} MB of host RAM as F32 once \
                applied, and only {} MB is available; use an adapter with fewer targets (for example only attn_output and ffn_down)",
                names.len(), need_f32 >> 20, avail >> 20);
        }

        for (lora, name, entry) in todo {
            let base = self.get(name)?;
            let mut w = base.to_f32();
            let (a, b) = (&entry.a[0], &entry.b[0]);
            let (rank, in_dim) = (entry.rank, entry.in_dim);
            let mult = if lora.alpha > 0.0 { lora.scale * lora.alpha / rank as f32 } else { lora.scale };
            // Row o of W += sum over r of (m * B[o][r]) * row r of A: contiguous rows, one output row per task.
            w.par_chunks_mut(in_dim).enumerate().for_each(|(o, row)| {
                for r in 0..rank {
                    let c = mult * b[o * rank + r];
                    for (wv, av) in row.iter_mut().zip(&a[r * in_dim..(r + 1) * in_dim]) { *wv += c * av; }
                }
            });
            self.built.remove(name);
            self.baked.remove(name);
            let target_ty = select_lora_quant_type(name, base.cols, &quant_mode);
            let bytes: Box<[u8]> = match target_ty {
                GgmlType::F32 => w.iter().flat_map(|f| f.to_le_bytes()).collect(),
                GgmlType::Q5K => quantize_q5_k(&w),
                GgmlType::Q6K => quantize_q6_k(&w),
                _ => quantize_q8_0(&w),
            };
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            let t = Tensor { ty: target_ty, cols: base.cols, rows: base.rows, data, scale: 1.0 };
            self.baked.insert(name.clone(), bytes);
            self.built.insert(name.clone(), t);
            self.lora_baked.insert(name.clone());
        }

        let (summary, total_bytes) = summarize_baked_tensors(&names, &self.built);
        let total_mb = total_bytes as f64 / (1024.0 * 1024.0);
        let saved_f32_mb = need_f32.saturating_sub(total_bytes) as f64 / (1024.0 * 1024.0);
        let saved_q8_mb = (q8_ref_bytes as f64 - total_bytes as f64) / (1024.0 * 1024.0);
        crate::say!(
            "lora: applied to {} tensors [mode={}] ({}) - {:.1} MB (saved {:.1} MB vs F32, {:+.1} MB vs Q8_0) in {:.2} s",
            names.len(), quant_mode, summary, total_mb, saved_f32_mb, saved_q8_mb, t0.elapsed().as_secs_f64()
        );

        if let Some((ref cache_path, cache_key)) = cache_info {
            let ts = std::time::Instant::now();
            match save_lora_cache(cache_path, cache_key, &names, &self.built) {
                Ok(()) => crate::say!(
                    "lora: saved merged tensor cache ({:.1} MB in {:.2} s) -> {}",
                    total_mb, ts.elapsed().as_secs_f64(), cache_path.display()
                ),
                Err(e) => crate::say!("lora: warning: failed to save cache {}: {e}", cache_path.display()),
            }
        }
        Ok(())
    }
    pub fn validate(&self, n_layer: usize) -> anyhow::Result<bool> {
        let mut nextn = true;
        let iter = self.g.tensors.values().chain(self.aux_g.into_iter().flat_map(|ag| ag.tensors.values()));
        for t in iter {
            if matches!(t.name.as_str(), "d2t" | "t2d") { continue; }
            if let Err(e) = GgmlType::from_u32(t.ty) {
                let il = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok());
                if il.is_some_and(|il| il >= n_layer) { nextn = false; continue; }
                return Err(e).with_context(|| format!("tensor {}", t.name));
            }
        }
        Ok(nextn)
    }
}

#[cfg(target_os = "linux")]
fn madvise(p: usize, n: usize, advice: i32) {
    unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
    unsafe { madvise(p as *mut _, n, advice) };
}
#[cfg(not(target_os = "linux"))]
fn madvise(_: usize, _: usize, _: i32) {}

/// Windows counts the file pages a process has touched as its memory, so a model on the card looked loaded twice in
/// Task Manager. Emptying the working set after the upload leaves the pages in the file cache; the ones the CPU still
/// reads come back on use (issue #100).
pub fn trim_working_set() {
    #[cfg(windows)]
    {
        if std::env::var("STRATA_NO_TRIM_WS").ok().as_deref() == Some("1") {
            return;
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetProcessWorkingSetSize(p: isize, min: usize, max: usize) -> i32;
        }
        unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX) };
    }
}

#[cfg(windows)]
#[derive(Copy, Clone)]
#[repr(C)]
struct Win32MemoryRangeEntry {
    virtual_address: *mut std::ffi::c_void,
    number_of_bytes: usize,
}

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn PrefetchVirtualMemory(
        h_process: isize,
        number_of_entries: usize,
        virtual_addresses: *const Win32MemoryRangeEntry,
        flags: u32,
    ) -> i32;
}

/// Starts reading mapped bytes p..p + n into the page cache without waiting (MADV_WILLNEED / PrefetchVirtualMemory).
pub fn will_need(p: usize, n: usize) {
    if n == 0 { return; }
    #[cfg(windows)]
    {
        let a = p & !4095;
        let len = (p + n) - a;
        let entry = Win32MemoryRangeEntry {
            virtual_address: a as *mut std::ffi::c_void,
            number_of_bytes: len,
        };
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0) };
    }
    #[cfg(not(windows))]
    {
        // One call reads at most one readahead window and silently skips the rest of its range (16 MB steps on a 4 MB
        // window read 25% of a file). The window is read_ahead_kb, 128 KB unless the system or the file system raised it.
        let (mut a, end) = (p & !4095, p + n);
        while a < end {
            let l = (end - a).min(128 << 10);
            madvise(a, l, 3);
            a += l;
        }
    }
}

/// Batched prefetch for multiple mapped ranges in a single OS call on Windows.
/// Coalesced page-cache prefetch: page-aligns, sorts, merges ranges within 64 KiB,
/// and skips ranges already pinned in RAM via `PinManager`.
pub fn will_need_batch(ranges: &[(usize, usize)]) {
    if ranges.is_empty() { return; }
    let mut aligned: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(p, n) in ranges {
        if n == 0 { continue; }
        let a = p & !4095;
        let e = (p + n + 4095) & !4095;
        if e > a && !is_ram_pinned(a, e - a) {
            aligned.push((a, e));
        }
    }
    if aligned.is_empty() { return; }
    aligned.sort_unstable_by_key(|r| r.0);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(aligned.len());
    const GAP: usize = 65536;
    for (a, e) in aligned {
        if let Some(last) = merged.last_mut() {
            if a <= last.1.saturating_add(GAP) {
                if e > last.1 { last.1 = e; }
                continue;
            }
        }
        merged.push((a, e));
    }
    #[cfg(windows)]
    {
        let proc = unsafe { GetCurrentProcess() };
        let mut entries = [Win32MemoryRangeEntry {
            virtual_address: std::ptr::null_mut(),
            number_of_bytes: 0,
        }; 64];
        for chunk in merged.chunks(64) {
            for (k, &(a, e)) in chunk.iter().enumerate() {
                entries[k] = Win32MemoryRangeEntry {
                    virtual_address: a as *mut std::ffi::c_void,
                    number_of_bytes: e - a,
                };
            }
            unsafe { PrefetchVirtualMemory(proc, chunk.len(), entries.as_ptr(), 0) };
        }
    }
    #[cfg(not(windows))]
    {
        for (a, e) in merged { will_need(a, e - a); }
    }
}

#[cfg(windows)]
unsafe extern "system" {
    fn SetProcessWorkingSetSizeEx(p: isize, min: usize, max: usize, flags: u32) -> i32;
    fn VirtualLock(addr: *const std::ffi::c_void, size: usize) -> i32;
    fn VirtualUnlock(addr: *const std::ffi::c_void, size: usize) -> i32;
    fn GetCurrentThread() -> isize;
    fn SetThreadInformation(h_thread: isize, info_class: u32, info: *const std::ffi::c_void, info_size: u32) -> i32;
}

struct PinManager {
    budget: usize,
    used: usize,
    ranges: Vec<(usize, usize)>,
}

impl PinManager {
    fn contains(&self, a: usize, e: usize) -> bool {
        if self.ranges.is_empty() { return false; }
        let idx = self.ranges.partition_point(|r| r.0 <= a);
        idx > 0 && self.ranges[idx - 1].1 >= e
    }
    fn insert(&mut self, a: usize, e: usize) {
        self.ranges.push((a, e));
        self.ranges.sort_unstable_by_key(|r| r.0);
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(self.ranges.len());
        for (s, en) in self.ranges.drain(..) {
            if let Some(last) = out.last_mut() {
                if s <= last.1 {
                    if en > last.1 { last.1 = en; }
                    continue;
                }
            }
            out.push((s, en));
        }
        self.ranges = out;
    }
}

static PIN_MGR: std::sync::OnceLock<std::sync::Mutex<PinManager>> = std::sync::OnceLock::new();

fn pin_mgr() -> &'static std::sync::Mutex<PinManager> {
    PIN_MGR.get_or_init(|| std::sync::Mutex::new(PinManager { budget: 0, used: 0, ranges: Vec::new() }))
}

/// Initializes RAM pinning budget and raises Windows process working-set quota.
pub fn pin_ram_init(budget_bytes: usize) -> bool {
    if budget_bytes == 0 { return false; }
    let mut mgr = pin_mgr().lock().unwrap();
    mgr.budget = budget_bytes;
    #[cfg(windows)]
    {
        const QUOTA_LIMITS_HARDWS_MIN_ENABLE: u32 = 0x0000_0001;
        let min_ws = budget_bytes.saturating_add(512 * 1024 * 1024);
        let max_ws = min_ws.saturating_add(2 * 1024 * 1024 * 1024);
        let ok = unsafe {
            SetProcessWorkingSetSizeEx(GetCurrentProcess(), min_ws, max_ws, QUOTA_LIMITS_HARDWS_MIN_ENABLE)
        };
        if ok != 0 { return true; }
        let ok2 = unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), min_ws, max_ws, 0) };
        ok2 != 0
    }
    #[cfg(not(windows))]
    { true }
}

/// Pins mapped bytes `ptr..ptr+len` in physical RAM within the initialized budget.
pub fn pin_ram_range(ptr: usize, len: usize) -> bool {
    if len == 0 { return false; }
    let a = ptr & !4095;
    let e = (ptr + len + 4095) & !4095;
    let bytes = e - a;
    let mut mgr = pin_mgr().lock().unwrap();
    if mgr.budget == 0 || mgr.used.saturating_add(bytes) > mgr.budget {
        return false;
    }
    if mgr.contains(a, e) { return true; }
    #[cfg(windows)]
    {
        let ok = unsafe { VirtualLock(a as *const std::ffi::c_void, bytes) };
        if ok == 0 { return false; }
    }
    mgr.used += bytes;
    mgr.insert(a, e);
    true
}

/// Unpins previously locked range.
pub fn unpin_ram_range(ptr: usize, len: usize) {
    if len == 0 { return; }
    let a = ptr & !4095;
    let e = (ptr + len + 4095) & !4095;
    let bytes = e - a;
    #[cfg(windows)]
    unsafe { VirtualUnlock(a as *const std::ffi::c_void, bytes); }
    let mut mgr = pin_mgr().lock().unwrap();
    mgr.used = mgr.used.saturating_sub(bytes);
    mgr.ranges.retain(|&(s, en)| !(s >= a && en <= e));
}

/// Fast lock-free-friendly check whether `[ptr, ptr+len)` is already pinned in RAM.
pub fn is_ram_pinned(ptr: usize, len: usize) -> bool {
    let Some(m) = PIN_MGR.get() else { return false; };
    let Ok(mgr) = m.try_lock() else { return false; };
    if mgr.ranges.is_empty() { return false; }
    let a = ptr & !4095;
    let e = (ptr + len + 4095) & !4095;
    mgr.contains(a, e)
}

/// Returns `(pinned_bytes, budget_bytes)`.
pub fn pin_ram_stats() -> (usize, usize) {
    let mgr = pin_mgr().lock().unwrap();
    (mgr.used, mgr.budget)
}

/// RAII guard lowering current thread memory priority to VERY_LOW (1) on Windows so cold
/// file-mapped reads land in Standby Priority 1 instead of evicting Priority 5 warm experts.
pub struct LowMemPriorityGuard {
    active: bool,
}

impl LowMemPriorityGuard {
    pub fn enter() -> Self {
        #[cfg(windows)]
        {
            let prio: u32 = 1;
            let ok = unsafe {
                SetThreadInformation(
                    GetCurrentThread(),
                    0,
                    &prio as *const u32 as *const std::ffi::c_void,
                    std::mem::size_of::<u32>() as u32,
                )
            };
            Self { active: ok != 0 }
        }
        #[cfg(not(windows))]
        { Self { active: false } }
    }
}

impl Drop for LowMemPriorityGuard {
    fn drop(&mut self) {
        if self.active {
            #[cfg(windows)]
            {
                let prio: u32 = 5;
                unsafe {
                    SetThreadInformation(
                        GetCurrentThread(),
                        0,
                        &prio as *const u32 as *const std::ffi::c_void,
                        std::mem::size_of::<u32>() as u32,
                    );
                }
            }
        }
    }
}

/// Bytes of the GGUF files this process has mapped now.
static MAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the mapped model files fit in RAM with 4 GiB to spare: then their pages stay in the page cache (`cold` is
/// a no-op) and `preload` reads them. RAM is the total, or less what other programs hold when that is known (read
/// once: a 22 GB file on a 30 GB desktop with 20 GB available thrashed the page cache when it was preloaded).
/// `STRATA_PRELOAD=0`/`1` overrides.
pub fn fits_ram() -> bool {
    match std::env::var("STRATA_PRELOAD").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => {
            static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
            let ram = *RAM.get_or_init(|| crate::memory::total_ram().map(|t| crate::memory::available_ram().map_or(t, |a| a.min(t))));
            ram.is_some_and(|t| MAPPED.load(std::sync::atomic::Ordering::Relaxed) + (4 << 30) <= t)
        }
    }
}

/// Whether `path` is on a network file system (SMB, NFS, 9p, Ceph, Gluster or a FUSE mount), from
/// `/proc/self/mountinfo`. `preload` asks for the whole file at once: a server on the network then gets every read
/// together, and they take the link from all other programs (issue #94). So such a file is read when its pages are
/// touched. `STRATA_PRELOAD=1` reads it ahead all the same.
pub fn net_fs(path: &std::path::Path) -> bool {
    if std::env::var_os("STRATA_PRELOAD").is_some() { return false; }
    let (Ok(p), Ok(mounts)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return false };
    net_fs_in(&p, &mounts)
}

/// `net_fs` for the text of a mountinfo file.
fn net_fs_in(p: &std::path::Path, mounts: &str) -> bool {
    fs_type_in(p, mounts).is_some_and(|t| ["cifs", "smb3", "smbfs", "nfs", "nfs4", "9p", "ceph", "glusterfs"].contains(&t) || t.starts_with("fuse."))
}

/// The mountinfo line of `p`'s mount: the longest mount point that is a prefix of `p` decides.
// ponytail: a mount point with a space is written with \040 and does not match, so the mount above it decides.
fn mount_line<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mounts.lines().filter_map(|l| Some((l.split_once(" - ")?.0.split(' ').nth(4)?, l)))
        .filter(|(m, _)| p.starts_with(m)).max_by_key(|(m, _)| m.len()).map(|(_, l)| l)
}

/// The file system type of `p` in the text of a mountinfo file.
fn fs_type_in<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mount_line(p, mounts)?.split_once(" - ")?.1.split(' ').next()
}

/// `p` is on a btrfs mount with `compress` or `compress-force` (the CachyOS default). A model that does not fit in RAM
/// re-reads expert pages from the drive, and each re-read decompresses: on a 7900 XTX + 9800X3D the CPU worker took
/// 11.6-12.3 ms a token instead of 5.4 on XFS, decode 48-78 tok/s instead of 76-86 (issue #168).
fn btrfs_compressed_in(p: &std::path::Path, mounts: &str) -> bool {
    mount_line(p, mounts).and_then(|l| l.split_once(" - ")).is_some_and(|(_, b)| {
        let mut f = b.split(' ');
        f.next() == Some("btrfs") && f.nth(1).is_some_and(|o| o.split(',').any(|o| o.starts_with("compress")))
    })
}

/// The file has `chattr +m` (no compression) or `+C` (no copy-on-write, which btrfs never compresses) set (issue #177).
#[cfg(target_os = "linux")]
fn uncompressed_file(p: &std::path::Path) -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" { fn ioctl(fd: i32, req: u64, ...) -> i32; }
    const FS_IOC_GETFLAGS: u64 = 0x8008_6601;
    const FS_NOCOMP_FL: u32 = 0x400;
    const FS_NOCOW_FL: u32 = 0x80_0000;
    let Ok(f) = std::fs::File::open(p) else { return false };
    let mut flags = 0u64; // the kernel writes an int; a long-sized buffer is safe either way
    unsafe { ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut flags) == 0 && flags as u32 & (FS_NOCOMP_FL | FS_NOCOW_FL) != 0 }
}
#[cfg(not(target_os = "linux"))]
fn uncompressed_file(_: &std::path::Path) -> bool { false }

/// Says once when a model that does not fit in RAM is on a compressed btrfs mount (`btrfs_compressed_in`).
pub fn warn_compressed_fs(path: &std::path::Path) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if fits_ram() || ONCE.is_completed() { return; }
    let (Ok(p), Ok(m)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return };
    if btrfs_compressed_in(&p, &m) && !uncompressed_file(&p) {
        ONCE.call_once(|| crate::say!("note: {} is on a btrfs mount with compression and the model does not fit in RAM, so \
            every page read again from the drive is decompressed first (about 2x the CPU expert time in issue #168). Copy it into a \
            folder with `chattr +m` (no compression) or `chattr +C` (no copy-on-write), or onto another file system.", path.display()));
    }
}

/// Rows of a mapped table read from its file with `pread` and `O_DIRECT`, past the page cache and the file system's
/// own readahead. On ZFS a page fault in the mapped Flash-Next n-gram table starts ZFS's prefetch (up to 64 MB by
/// default), which no madvise reaches: a few scattered rows a token then read about 40 times the bytes they need
/// (issue #132). `STRATA_DIRECT_ROWS=1` reads this way on any file system, `0` never; by default on ZFS when the model
/// does not fit in RAM (when it fits, the preload keeps the table in the page cache).
// Only Linux opens one (O_DIRECT); elsewhere `open` returns `None`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub struct DirectRows { f: std::fs::File, at: u64, row: usize }

impl DirectRows {
    /// For the table at byte `at` of `path`, `row` bytes a row.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn open(path: &std::path::Path, at: u64, row: usize) -> Option<DirectRows> {
        let on = match std::env::var("STRATA_DIRECT_ROWS").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => !fits_ram() && path.canonicalize().ok().zip(std::fs::read_to_string("/proc/self/mountinfo").ok())
                .is_some_and(|(p, m)| fs_type_in(&p, &m) == Some("zfs")),
        };
        if !on { return None; }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // O_DIRECT differs between architectures.
            const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200000 }
                else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) { 0o400000 } else { 0o40000 };
            match std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
                Ok(f) => {
                    crate::say!("reading rows of {} with O_DIRECT (STRATA_DIRECT_ROWS=0 maps them)", path.display());
                    return Some(DirectRows { f, at, row });
                }
                Err(e) => crate::say!("O_DIRECT open of {}: {e}; its rows are read through the map", path.display()),
            }
        }
        None
    }

    /// The bytes of row `r`, read into `buf` (whole 4 KiB pages, as O_DIRECT needs).
    pub fn read<'b>(&self, r: usize, buf: &'b mut Vec<u8>) -> std::io::Result<&'b [u8]> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            const P: u64 = 4096;
            let o = self.at + (r * self.row) as u64;
            let a = o & !(P - 1);
            let (len, start) = ((((o + self.row as u64) + P - 1) & !(P - 1)) - a, (o - a) as usize);
            buf.resize(len as usize + P as usize, 0);
            let s = buf.as_ptr().align_offset(P as usize);
            let w = &mut buf[s..s + len as usize];
            let mut n = 0;
            // The last page of the file reads short; the row is in it.
            while n < start + self.row {
                let k = self.f.read_at(&mut w[n..], a + n as u64)?;
                if k == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
                n += k;
            }
            Ok(&buf[s + start..s + start + self.row])
        }
        #[cfg(not(unix))]
        { let _ = (r, buf); Err(std::io::ErrorKind::Unsupported.into()) }
    }
}

#[test]
fn net_fs_reads_mountinfo() {
    let m = "22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n\
             40 22 0:35 / /mnt/nas rw,relatime shared:20 - cifs //nas/models rw,vers=3.1.1\n\
             41 40 8:17 / /mnt/nas/local rw - xfs /dev/sdb1 rw\n\
             42 22 0:40 / /home/u/remote rw,nosuid - fuse.sshfs u@host:/ rw\n\
             43 22 8:33 / /mnt/win rw - fuseblk /dev/sdc1 rw\n";
    let on = |p: &str| net_fs_in(std::path::Path::new(p), m);
    assert!(on("/mnt/nas/a.gguf") && on("/home/u/remote/a.gguf"));
    assert!(!on("/mnt/nas/local/a.gguf") && !on("/mnt/nasty/a.gguf") && !on("/home/u/a.gguf") && !on("/mnt/win/a.gguf"));
}

#[test]
fn btrfs_compression_reads_super_options() {
    let m = "22 1 0:30 /@ / rw,noatime - btrfs /dev/nvme0n1p2 rw,compress=zstd:1,ssd,subvol=/@\n\
             23 22 0:31 /@m /mnt/m rw - btrfs /dev/nvme1n1p1 rw,ssd,subvol=/@m\n\
             24 22 0:32 / /mnt/x rw - xfs /dev/sdb1 rw,compress\n\
             25 22 0:33 /@f /mnt/f rw - btrfs /dev/sdc1 rw,compress-force=zstd\n";
    let on = |p: &str| btrfs_compressed_in(std::path::Path::new(p), m);
    assert!(on("/home/u/a.gguf") && on("/mnt/f/a.gguf"));
    assert!(!on("/mnt/m/a.gguf") && !on("/mnt/x/a.gguf"));
}

#[cfg(target_os = "linux")]
#[test]
fn direct_rows_read_what_the_file_holds() {
    let path = std::env::temp_dir().join(format!("strata-direct-{}", std::process::id()));
    let bytes: Vec<u8> = (0..19_017u32).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    // SAFETY: tests that read this variable run in no other thread of this binary.
    unsafe { std::env::set_var("STRATA_DIRECT_ROWS", "1") };
    // A table at an odd offset with rows that cross pages; the last row ends 4 bytes before EOF.
    let (at, row) = (13u64, 1000usize);
    let d = DirectRows::open(&path, at, row);
    unsafe { std::env::remove_var("STRATA_DIRECT_ROWS") };
    // tmpfs has no O_DIRECT before Linux 6.6; then there is nothing to check.
    if let Some(d) = d {
        let mut buf = Vec::new();
        for r in [0, 3, 4, 18] {
            let o = at as usize + r * row;
            assert_eq!(d.read(r, &mut buf).unwrap(), &bytes[o..o + row], "row {r}");
        }
    }
    std::fs::remove_file(&path).ok();
}

/// Counts a newly mapped model file; with `read`, when the files fit in RAM (`fits_ram`), a background thread starts
/// reading it into the page cache, so experts that run on the CPU do not wait for the drive on their first use
/// (issue #49).
pub fn preload(b: &[u8], read: bool) {
    MAPPED.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let (p, n) = (b.as_ptr() as usize, b.len());
    // The thread holds no borrow: MADV_WILLNEED on a range unmapped in the meantime fails without a fault.
    if read && fits_ram() {
        PRELOADING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::thread::spawn(move || {
            // One reader per CPU, taking 2 MB pieces in file order. A page cache page lands on the NUMA node of the
            // thread that reads it, so on a two-socket host the model spreads over both nodes instead of filling the
            // first. Not measured on two nodes; `numactl --interleave=all` is the sure way (docs/DEEPSEEK_L40S.md).
            let next = std::sync::atomic::AtomicUsize::new(0);
            let k = std::thread::available_parallelism().map_or(1, |k| k.get());
            std::thread::scope(|s| for _ in 0..k { s.spawn(|| loop {
                let a = next.fetch_add(2 << 20, std::sync::atomic::Ordering::Relaxed);
                if a >= n { break; }
                will_need(p + a, (2 << 20).min(n - a));
            }); });
            PRELOADING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        });
    }
}

/// Takes the bytes of an unmapped model file off the count.
pub fn unmapped(n: usize) {
    MAPPED.fetch_sub(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// `preload` threads still queueing reads.
static PRELOADING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether every read `preload` asked for is queued: from then on a readahead request for a part of the model adds
/// nothing. False until then, and always when the model does not fit in RAM.
pub fn preloaded() -> bool {
    static FITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    PRELOADING.load(std::sync::atomic::Ordering::Relaxed) == 0 && *FITS.get_or_init(fits_ram)
}

/// Drops the whole pages of `b` (MADV_DONTNEED): bytes now on the GPU, whose host copy competes with the experts that
/// missed VRAM for page cache. Expert files exceed the page cache, so pages read once at load would otherwise outlive
/// the experts a prompt reads from it. `STRATA_COLD_KEEP` only marks them reclaimable (MADV_COLD) instead. Nothing is
/// dropped when the model fits in RAM (`fits_ram`).
pub fn cold(b: &[u8]) {
    if fits_ram() { return; }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, if std::env::var_os("STRATA_COLD_KEEP").is_some() { 20 } else { 4 }); }
}

/// `cold` for weights a VRAM copy now serves: MADV_PAGEOUT drops the pages from the page cache too, so a model
/// larger than RAM keeps room there for the experts it still reads from the host. STRATA_NO_PAGEOUT turns it off.
pub fn drop_cached(b: &[u8]) {
    if fits_ram() || std::env::var_os("STRATA_NO_PAGEOUT").is_some() { return cold(b); }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, 21); }
}

/// Reads ranges of mapped weights into the page cache from a background thread (`will_need`), in the order sent, so
/// a cold read keeps many drive reads in flight instead of one page fault at a time. Dropping it joins the thread.
pub struct Prefetch { tx: Option<std::sync::mpsc::Sender<Vec<(usize, usize)>>>, th: Option<std::thread::JoinHandle<()>> }

impl Prefetch {
    pub fn start() -> Prefetch {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<(usize, usize)>>();
        let th = std::thread::spawn(move || {
            while let Ok(mut rs) = rx.recv() {
                // Latest-wins drain: skip stale layers if compute moved ahead.
                while let Ok(newer) = rx.try_recv() { rs = newer; }
                will_need_batch(&rs);
            }
        });
        Prefetch { tx: Some(tx), th: Some(th) }
    }
    /// (address, bytes) ranges of mapped weights.
    pub fn send(&self, rs: Vec<(usize, usize)>) { let _ = self.tx.as_ref().unwrap().send(rs); }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.th.take() { let _ = t.join(); }
    }
}

/// Dot product with 16 independent partial sums, so the compiler vectorizes it (a single running f32 sum cannot
/// be). 32 and 64 sums measured slower.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) { for i in 0..16 { acc[i] += x[i] * y[i]; } }
    acc.iter().sum::<f32>() + tail
}

#[cfg(target_os = "linux")]
#[test]
fn nocow_file_counts_as_uncompressed() {
    let d = std::env::temp_dir().join(format!("strata-nocow-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let f = d.join("m");
    std::fs::write(&f, b"").unwrap();
    let plain = uncompressed_file(&f);
    // Only btrfs (and a few others) take +C; elsewhere there is nothing to check.
    let set = std::process::Command::new("chattr").arg("+C").arg(&f).status().is_ok_and(|s| s.success());
    let after = uncompressed_file(&f);
    std::fs::remove_dir_all(&d).ok();
    assert!(!plain);
    if set { assert!(after) }
}

// --- Wave 1: Mixed quantization (Q5_K / Q6_K / Q8_0) & disk cache (.rsml.bin) for LoRA-baked tensors ---

const RSML_MAGIC: &[u8; 8] = b"RSMLBIN1";
const RSML_END: &[u8; 8] = b"RSMLEND1";

fn lora_quant_mode() -> String {
    if std::env::var("STRATA_LORA_F32").as_deref() == Ok("1") {
        return "f32".to_string();
    }
    match std::env::var("STRATA_LORA_QUANT") {
        Ok(v) if !v.trim().is_empty() => v.trim().to_ascii_lowercase(),
        _ => "mixed".to_string(),
    }
}

/// Choose the GGUF storage type for a merged LoRA tensor.
/// Rows must align to the quant type's block size (`256` for K-quants, `32` for `Q8_0`).
fn select_lora_quant_type(name: &str, cols: usize, mode: &str) -> GgmlType {
    if mode == "f32" || cols % 32 != 0 {
        return GgmlType::F32;
    }
    let desired = match mode {
        "q8_0" | "q8" => GgmlType::Q8_0,
        "q5_k" | "q5k" => GgmlType::Q5K,
        "q6_k" | "q6k" => GgmlType::Q6K,
        _ => {
            // Default "mixed" policy:
            //   ssm_out -> Q5_K
            //   attn_output, ffn_down_shexp, and other projections -> Q6_K
            if name.contains("ssm_out") {
                GgmlType::Q5K
            } else if name.contains("attn_output") || name.contains("ffn_down_shexp") {
                GgmlType::Q6K
            } else {
                GgmlType::Q6K
            }
        }
    };
    if matches!(desired, GgmlType::Q5K | GgmlType::Q6K) && cols % 256 != 0 {
        GgmlType::Q8_0
    } else {
        desired
    }
}

fn ggml_type_to_u32(ty: GgmlType) -> u32 {
    match ty {
        GgmlType::F32 => 0,
        GgmlType::Q8_0 => 8,
        GgmlType::Q5K => 13,
        GgmlType::Q6K => 14,
        _ => 0,
    }
}

fn summarize_baked_tensors<'a>(names: &[&String], built: &HashMap<String, Tensor<'a>>) -> (String, u64) {
    let (mut n_q5k, mut n_q6k, mut n_q8, mut n_f32, mut n_other) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut total_bytes: u64 = 0;
    for name in names {
        if let Some(t) = built.get(*name) {
            total_bytes += t.data.len() as u64;
            match t.ty {
                GgmlType::Q5K => n_q5k += 1,
                GgmlType::Q6K => n_q6k += 1,
                GgmlType::Q8_0 => n_q8 += 1,
                GgmlType::F32 => n_f32 += 1,
                _ => n_other += 1,
            }
        }
    }
    let mut parts = Vec::new();
    if n_q5k > 0 { parts.push(format!("Q5_K: {n_q5k}")); }
    if n_q6k > 0 { parts.push(format!("Q6_K: {n_q6k}")); }
    if n_q8 > 0 { parts.push(format!("Q8_0: {n_q8}")); }
    if n_f32 > 0 { parts.push(format!("F32: {n_f32}")); }
    if n_other > 0 { parts.push(format!("other: {n_other}")); }
    (parts.join(", "), total_bytes)
}

/// Quantize f32 weights to GGML `Q8_0` (34 bytes per 32 elements: f16 scale `d` + 32 x i8).
fn quantize_q8_0(w: &[f32]) -> Box<[u8]> {
    debug_assert_eq!(w.len() % 32, 0);
    let n_blocks = w.len() / 32;
    let mut qbytes = vec![0u8; n_blocks * 34];
    qbytes.par_chunks_mut(34).enumerate().for_each(|(bi, blk)| {
        let slice = &w[bi * 32..(bi + 1) * 32];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax { amax = a; }
        }
        let d_f16 = half::f16::from_f32(amax / 127.0f32);
        let d = d_f16.to_f32();
        let id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
        let h = d_f16.to_le_bytes();
        blk[0] = h[0];
        blk[1] = h[1];
        for i in 0..32 {
            let q = (slice[i] * id).round().clamp(-127.0, 127.0) as i8;
            blk[2 + i] = q as u8;
        }
    });
    qbytes.into_boxed_slice()
}

/// Quantize f32 weights to GGML `Q5_K` (176 bytes per 256 elements).
/// Layout matches `crate::quant::unpack_q5k` and `src/cuda/kernels.cu` (`deq8<13>` / `QI<13>`):
/// - `[0..2]`:   f16 `d` (super-block scale for 6-bit sub-block scales)
/// - `[2..4]`:   f16 `dmin` (super-block scale for 6-bit sub-block mins)
/// - `[4..16]`:  12 bytes packed 6-bit scales & mins (`scale_min_k4`)
/// - `[16..48]`: 32 bytes `qh` (bit `2*j` / `2*j+1` holds MSB bit 4 of each 5-bit code)
/// - `[48..176]`: 128 bytes `qs` (low 4 bits, pairs of 32-element sub-blocks in lo/hi nibbles)
fn quantize_q5_k(w: &[f32]) -> Box<[u8]> {
    debug_assert_eq!(w.len() % 256, 0);
    let n_blocks = w.len() / 256;
    let mut qbytes = vec![0u8; n_blocks * 176];
    qbytes.par_chunks_mut(176).enumerate().for_each(|(bi, blk)| {
        let slice = &w[bi * 256..(bi + 1) * 256];
        let mut sub_scales = [0.0f32; 8];
        let mut sub_mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for sb in 0..8 {
            let x = &slice[sb * 32..(sb + 1) * 32];
            let mut xmin = 0.0f32;
            let mut xmax = x[0];
            for &v in x {
                if v < xmin { xmin = v; }
                if v > xmax { xmax = v; }
            }
            let s = (xmax - xmin).max(0.0) / 31.0f32;
            let m = -xmin; // >= 0.0
            sub_scales[sb] = s;
            sub_mins[sb] = m;
            if s > max_scale { max_scale = s; }
            if m > max_min { max_min = m; }
        }

        let d_f16 = half::f16::from_f32(max_scale / 63.0f32);
        let dmin_f16 = half::f16::from_f32(max_min / 63.0f32);
        let d_eff = d_f16.to_f32();
        let dmin_eff = dmin_f16.to_f32();
        blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_f16.to_le_bytes());

        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        for sb in 0..8 {
            sc[sb] = if d_eff > 0.0 {
                (sub_scales[sb] / d_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            mn[sb] = if dmin_eff > 0.0 {
                (sub_mins[sb] / dmin_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        // Pack 6-bit scales and mins into blk[4..16] (inverse of `quant::scale_min_k4`).
        let scales = &mut blk[4..16];
        for j in 0..4 {
            scales[j] = sc[j] & 63;
            scales[j + 4] = mn[j] & 63;
        }
        for j in 4..8 {
            scales[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
            scales[j - 4] |= ((sc[j] >> 4) & 0x03) << 6;
            scales[j] |= ((mn[j] >> 4) & 0x03) << 6;
        }

        let mut qh = [0u8; 32];
        for j in 0..4 {
            let sb1 = 2 * j;
            let sb2 = 2 * j + 1;
            let d1 = d_eff * sc[sb1] as f32;
            let m1 = dmin_eff * mn[sb1] as f32;
            let id1 = if d1 > 0.0 { 1.0f32 / d1 } else { 0.0f32 };
            let d2 = d_eff * sc[sb2] as f32;
            let m2 = dmin_eff * mn[sb2] as f32;
            let id2 = if d2 > 0.0 { 1.0f32 / d2 } else { 0.0f32 };
            let u1 = 1u8 << sb1;
            let u2 = 1u8 << sb2;
            let o1 = sb1 * 32;
            let o2 = sb2 * 32;
            let qs_off = 48 + 32 * j;
            for l in 0..32 {
                let q1 = ((slice[o1 + l] + m1) * id1).round().clamp(0.0, 31.0) as u8;
                let q2 = ((slice[o2 + l] + m2) * id2).round().clamp(0.0, 31.0) as u8;
                blk[qs_off + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
                if (q1 & 16) != 0 { qh[l] |= u1; }
                if (q2 & 16) != 0 { qh[l] |= u2; }
            }
        }
        blk[16..48].copy_from_slice(&qh);
    });
    qbytes.into_boxed_slice()
}

/// Quantize f32 weights to GGML `Q6_K` (210 bytes per 256 elements).
/// Layout matches `crate::quant::unpack_q6k` and `src/cuda/kernels.cu` (`deq8<14>` / `QI<14>`):
/// - `[0..128]`:   `ql` (low 4 bits)
/// - `[128..192]`: `qh` (high 2 bits)
/// - `[192..208]`: 16 x i8 sub-block scales (16 elements per sub-block)
/// - `[208..210]`: f16 `d` (super-block scale)
fn quantize_q6_k(w: &[f32]) -> Box<[u8]> {
    debug_assert_eq!(w.len() % 256, 0);
    let n_blocks = w.len() / 256;
    let mut qbytes = vec![0u8; n_blocks * 210];
    qbytes.par_chunks_mut(210).enumerate().for_each(|(bi, blk)| {
        let slice = &w[bi * 256..(bi + 1) * 256];
        let mut sub_scales = [0.0f32; 16];
        let mut max_scale = 0.0f32;
        for ib in 0..16 {
            let x = &slice[ib * 16..(ib + 1) * 16];
            let mut amax = 0.0f32;
            for &v in x {
                let a = v.abs();
                if a > amax { amax = a; }
            }
            let s = amax / 31.0f32;
            sub_scales[ib] = s;
            if s > max_scale { max_scale = s; }
        }

        let d_f16 = half::f16::from_f32(max_scale / 127.0f32);
        let d_eff = d_f16.to_f32();
        blk[208..210].copy_from_slice(&d_f16.to_le_bytes());

        let mut q = [32u8; 256];
        for ib in 0..16 {
            let sc_i8 = if d_eff > 0.0 {
                (sub_scales[ib] / d_eff).round().clamp(-127.0, 127.0) as i8
            } else {
                0i8
            };
            blk[192 + ib] = sc_i8 as u8;
            let dl = d_eff * sc_i8 as f32;
            let idl = if dl != 0.0 { 1.0f32 / dl } else { 0.0f32 };
            let x = &slice[ib * 16..(ib + 1) * 16];
            for i in 0..16 {
                let qi = (x[i] * idl).round().clamp(-32.0, 31.0) as i32 + 32;
                q[ib * 16 + i] = qi as u8;
            }
        }

        for n in 0..2 {
            let yo = 128 * n;
            let ql_off = 64 * n;
            let qh_off = 128 + 32 * n;
            for l in 0..32 {
                let q1 = q[yo + l];
                let q2 = q[yo + l + 32];
                let q3 = q[yo + l + 64];
                let q4 = q[yo + l + 96];
                blk[ql_off + l] = (q1 & 0x0F) | ((q3 & 0x0F) << 4);
                blk[ql_off + l + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4);
                blk[qh_off + l] = ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6);
            }
        }
    });
    qbytes.into_boxed_slice()
}

struct Fnv128(u128);

impl Fnv128 {
    fn new() -> Self {
        Self(0x6c62272e07bb0142_62b821756295c58d_u128)
    }
    fn write(&mut self, bytes: &[u8]) {
        const PRIME: u128 = 0x0000000001000000_000000000000013b_u128;
        for &b in bytes {
            self.0 ^= b as u128;
            self.0 = self.0.wrapping_mul(PRIME);
        }
    }
    fn write_u64(&mut self, v: u64) { self.write(&v.to_le_bytes()); }
    fn write_u32(&mut self, v: u32) { self.write(&v.to_le_bytes()); }
    fn write_file_meta(&mut self, p: &std::path::Path) {
        self.write(p.to_string_lossy().as_bytes());
        self.write(&[0xFF]);
        if let Ok(md) = std::fs::metadata(p) {
            self.write_u64(md.len());
            if let Ok(mt) = md.modified() {
                if let Ok(dur) = mt.duration_since(std::time::UNIX_EPOCH) {
                    self.write_u64(dur.as_secs());
                    self.write_u32(dur.subsec_nanos());
                }
            }
        }
    }
    fn finish(self) -> [u8; 16] { self.0.to_le_bytes() }
}

/// Extract `--lora <path[:scale]>` file paths from CLI args (mirroring `main.rs::lora_specs`).
fn cli_lora_paths() -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let raw = if arg == "--lora" {
            args.next()
        } else if let Some(rest) = arg.strip_prefix("--lora=") {
            Some(rest.to_string())
        } else {
            None
        };
        if let Some(s) = raw {
            let p = if let Some(idx) = s.rfind(':') {
                if s[idx + 1..].parse::<f32>().is_ok() { &s[..idx] } else { s.as_str() }
            } else {
                s.as_str()
            };
            out.push(std::path::PathBuf::from(p));
        }
    }
    out
}

fn compute_lora_cache_info(
    g: &Gguf,
    loras: &[crate::model::Lora],
    base_meta: &[(String, usize, usize, GgmlType)],
    quant_mode: &str,
) -> (std::path::PathBuf, [u8; 16]) {
    let mut h = Fnv128::new();
    h.write(b"rsml_v1:");
    h.write(quant_mode.as_bytes());
    h.write(&[0]);

    // Base model first shard path, size, mtime.
    if let Some(first_t) = g.tensors.values().find(|t| t.file == 0).or_else(|| g.tensors.values().next()) {
        let (base_path, _) = g.file_of(first_t);
        h.write_file_meta(base_path);
    }

    // LoRA CLI paths, sizes, mtimes (if invoked via CLI).
    let lora_paths = cli_lora_paths();
    h.write_u32(lora_paths.len() as u32);
    for p in &lora_paths {
        h.write_file_meta(p);
    }

    // In-memory LoRA scales, alphas, shapes, and sampled weights (covers non-CLI callers too).
    h.write_u32(loras.len() as u32);
    for lora in loras {
        h.write_u32(lora.scale.to_bits());
        h.write_u32(lora.alpha.to_bits());
        let mut keys: Vec<&String> = lora.entries.keys().collect();
        keys.sort();
        h.write_u32(keys.len() as u32);
        for k in keys {
            let e = &lora.entries[k];
            h.write(k.as_bytes());
            h.write_u64(e.rank as u64);
            h.write_u64(e.in_dim as u64);
            h.write_u64(e.out_dim as u64);
            h.write_u64(e.n_expert as u64);
            if let Some(a0) = e.a.first() {
                h.write_u64(a0.len() as u64);
                for &idx in &[0, a0.len() / 2, a0.len().saturating_sub(1)] {
                    if let Some(&v) = a0.get(idx) { h.write_u32(v.to_bits()); }
                }
            }
            if let Some(b0) = e.b.first() {
                h.write_u64(b0.len() as u64);
                for &idx in &[0, b0.len() / 2, b0.len().saturating_sub(1)] {
                    if let Some(&v) = b0.get(idx) { h.write_u32(v.to_bits()); }
                }
            }
        }
    }

    // Target tensor shapes & base types.
    h.write_u32(base_meta.len() as u32);
    for (name, rows, cols, ty) in base_meta {
        h.write(name.as_bytes());
        h.write_u64(*rows as u64);
        h.write_u64(*cols as u64);
        h.write(ty.name().as_bytes());
    }

    let key = h.finish();
    let hex_prefix: String = key[..8].iter().map(|b| format!("{b:02x}")).collect();

    let cache_dir = match std::env::var("STRATA_LORA_CACHE_DIR") {
        Ok(d) if !d.trim().is_empty() => std::path::PathBuf::from(d.trim()),
        _ => lora_paths
            .first()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| std::env::temp_dir().join("strata_lora_cache")),
    };

    let stem = lora_paths
        .first()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .map(|s| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect::<String>())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "lora_merged".to_string());

    let file_name = format!("{stem}_{hex_prefix}.rsml.bin");
    (cache_dir.join(file_name), key)
}

fn try_load_lora_cache(
    path: &std::path::Path,
    expected_key: [u8; 16],
    base_meta: &[(String, usize, usize, GgmlType)],
) -> Option<Vec<(String, GgmlType, usize, usize, Box<[u8]>)>> {
    let raw = std::fs::read(path).ok()?;
    if raw.len() < 8 + 16 + 4 + 8 { return None; }
    if &raw[0..8] != RSML_MAGIC || &raw[raw.len() - 8..] != RSML_END { return None; }
    if &raw[8..24] != &expected_key { return None; }

    let body_end = raw.len() - 8;
    let mut pos = 24usize;
    let read_u32 = |pos: &mut usize| -> Option<u32> {
        let end = pos.checked_add(4)?;
        if end > body_end { return None; }
        let v = u32::from_le_bytes(raw[*pos..end].try_into().ok()?);
        *pos = end;
        Some(v)
    };
    let read_u64 = |pos: &mut usize| -> Option<u64> {
        let end = pos.checked_add(8)?;
        if end > body_end { return None; }
        let v = u64::from_le_bytes(raw[*pos..end].try_into().ok()?);
        *pos = end;
        Some(v)
    };

    let count = read_u32(&mut pos)? as usize;
    if count != base_meta.len() { return None; }

    let expected_map: HashMap<&str, (usize, usize)> =
        base_meta.iter().map(|(n, r, c, _)| (n.as_str(), (*r, *c))).collect();
    let mut out = Vec::with_capacity(count);
    let mut seen = std::collections::HashSet::with_capacity(count);

    for _ in 0..count {
        let name_len = read_u32(&mut pos)? as usize;
        let name_end = pos.checked_add(name_len)?;
        if name_end > body_end { return None; }
        let name = std::str::from_utf8(&raw[pos..name_end]).ok()?.to_string();
        pos = name_end;

        let &(exp_rows, exp_cols) = expected_map.get(name.as_str())?;
        if !seen.insert(name.clone()) { return None; }

        let ty = GgmlType::from_u32(read_u32(&mut pos)?).ok()?;
        let rows = usize::try_from(read_u64(&mut pos)?).ok()?;
        let cols = usize::try_from(read_u64(&mut pos)?).ok()?;
        let data_len = usize::try_from(read_u64(&mut pos)?).ok()?;
        if rows != exp_rows || cols != exp_cols { return None; }
        if data_len != rows.checked_mul(ty.row_bytes(cols as u64))? { return None; }

        let data_end = pos.checked_add(data_len)?;
        if data_end > body_end { return None; }
        let bytes = raw[pos..data_end].to_vec().into_boxed_slice();
        pos = data_end;
        out.push((name, ty, rows, cols, bytes));
    }

    if pos != body_end { return None; }
    Some(out)
}

fn save_lora_cache<'a>(
    path: &std::path::Path,
    key: [u8; 16],
    names: &[&String],
    built: &HashMap<String, Tensor<'a>>,
) -> anyhow::Result<()> {
    use std::io::{BufWriter, Write};
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp_name = format!(
        "{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("lora_cache"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);

    let write_res: anyhow::Result<()> = (|| {
        let f = std::fs::File::create(&tmp_path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        w.write_all(RSML_MAGIC)?;
        w.write_all(&key)?;
        w.write_all(&(names.len() as u32).to_le_bytes())?;
        for name in names {
            let t = built.get(*name).with_context(|| format!("missing baked tensor {name}"))?;
            let nb = name.as_bytes();
            w.write_all(&(nb.len() as u32).to_le_bytes())?;
            w.write_all(nb)?;
            w.write_all(&ggml_type_to_u32(t.ty).to_le_bytes())?;
            w.write_all(&(t.rows as u64).to_le_bytes())?;
            w.write_all(&(t.cols as u64).to_le_bytes())?;
            w.write_all(&(t.data.len() as u64).to_le_bytes())?;
            w.write_all(t.data)?;
        }
        w.write_all(RSML_END)?;
        w.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(e);
    }

    if let Err(first_err) = std::fs::rename(&tmp_path, path) {
        // On Windows, rename over an existing file can fail; replace cleanly.
        let _ = std::fs::remove_file(path);
        if let Err(second_err) = std::fs::rename(&tmp_path, path) {
            let _ = std::fs::remove_file(&tmp_path);
            anyhow::bail!("rename cache failed: {first_err} / {second_err}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod lora_quant_tests {
    use super::*;

    #[test]
    fn quantize_q5_k_and_q6_k_roundtrip() {
        let n = 512usize;
        let src: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.137).sin() * 1.5) + ((i as f32 * 0.031).cos() * 0.4))
            .collect();

        let q5 = quantize_q5_k(&src);
        assert_eq!(q5.len(), (n / 256) * 176);
        let mut out5 = vec![0.0f32; n];
        dequant_row(GgmlType::Q5K, &q5, &mut out5);
        let max_err5 = src.iter().zip(&out5).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err5 < 0.15, "Q5_K max abs error too large: {max_err5}");

        let q6 = quantize_q6_k(&src);
        assert_eq!(q6.len(), (n / 256) * 210);
        let mut out6 = vec![0.0f32; n];
        dequant_row(GgmlType::Q6K, &q6, &mut out6);
        let max_err6 = src.iter().zip(&out6).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err6 < 0.08, "Q6_K max abs error too large: {max_err6}");

        let q8 = quantize_q8_0(&src);
        assert_eq!(q8.len(), (n / 32) * 34);
        let mut out8 = vec![0.0f32; n];
        dequant_row(GgmlType::Q8_0, &q8, &mut out8);
        let max_err8 = src.iter().zip(&out8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err8 < 0.03, "Q8_0 max abs error too large: {max_err8}");
    }
}
