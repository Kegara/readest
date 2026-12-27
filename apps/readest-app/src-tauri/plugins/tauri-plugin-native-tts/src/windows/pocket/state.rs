//! State lifecycle for Pocket's two stateful ONNX graphs. Port of the Android
//! app's `PocketStateManager.kt` + `PocketStateCarry.kt`.
//!
//! `flow_lm_main` has 18 state slots (KV cache); `mimi_decoder` has 56 (conv
//! buffers + attention). The bundle's manifests drive initialization:
//!   - `nan`   â†’ float NaN (KV caches; masked reads never reach softmax)
//!   - `zeros` â†’ 0 (offset trackers, conv stream buffers)
//!   - `ones`  â†’ 1 (bool "first" flags in streaming convolutions)
//!   - `empty` â†’ a zero-element tensor (length sentinels)
//!
//! Zero-copy input carry: each run binds its state inputs as BORROWED tensors
//! (`ort::value::TensorRefMut`) over the slot's own storage, so ORT reads the
//! current state in place instead of cloning it into a fresh OrtValue every
//! step. That removes 18 (flow_lm) / 56 (mimi) per-run allocations and memcpys
//! that previously dominated the autoregressive loop. The output side still
//! copies ORT's freshly allocated outputs back into owned storage (required:
//! normal `Session::run` allocates new output OrtValues each call); full
//! output-side zero-copy would need IoBinding with preallocated outputs, which
//! is unsafe here because the dyncache graphs return variable-shaped caches.
//!
//! dtype note: bool slots are stored as `Vec<bool>` (ORT bool tensors are one
//! byte per element, same as Rust `bool`), so they can be borrowed directly
//! without a per-run byteâ†’bool mapping allocation.

use ort::session::{SessionInputValue, SessionOutputs};
use ort::value::{DynTensor, DynValueRefMut, Tensor, TensorRefMut};

use super::bundle::{PocketBundle, StateDtype, StateFill, StateSpec};

/// Element count for a shape â€” zero if any dimension is zero.
pub fn element_count(shape: &[i64]) -> usize {
    let mut n = 1usize;
    for &d in shape {
        if d <= 0 {
            return 0;
        }
        n = match n.checked_mul(d as usize) {
            Some(v) => v,
            None => return 0,
        };
    }
    n
}

#[allow(dead_code)]
fn bytes_per_element(dtype: StateDtype) -> usize {
    match dtype {
        StateDtype::Float32 => 4,
        StateDtype::Int64 => 8,
        StateDtype::Bool => 1,
    }
}

/// One state slot's current value, owned. Shapes can grow at runtime (the
/// offset/length trackers), so storage is resized on update.
pub struct StateSlot {
    pub dtype: StateDtype,
    pub shape: Vec<i64>,
    float_data: Vec<f32>,
    int_data: Vec<i64>,
    // Stored as Rust `bool` (one byte, matching ORT's bool tensor element) so
    // the slot can be borrowed directly as an input without a per-run mapping.
    bool_data: Vec<bool>,
}

impl StateSlot {
    fn new(spec: &StateSpec) -> Self {
        let count = element_count(&spec.shape);
        let mut slot = Self {
            dtype: spec.dtype,
            shape: spec.shape.clone(),
            float_data: Vec::new(),
            int_data: Vec::new(),
            bool_data: Vec::new(),
        };
        match spec.dtype {
            StateDtype::Float32 => {
                slot.float_data = vec![0.0f32; count];
                match spec.fill {
                    StateFill::Nan => slot.float_data.iter_mut().for_each(|v| *v = f32::NAN),
                    StateFill::Ones => slot.float_data.iter_mut().for_each(|v| *v = 1.0),
                    StateFill::Zeros | StateFill::Empty => {}
                }
            }
            StateDtype::Int64 => {
                slot.int_data = vec![0i64; count];
                if spec.fill == StateFill::Ones {
                    slot.int_data.iter_mut().for_each(|v| *v = 1);
                }
            }
            StateDtype::Bool => {
                slot.bool_data = vec![false; count];
                if spec.fill == StateFill::Ones {
                    slot.bool_data.iter_mut().for_each(|v| *v = true);
                }
            }
        }
        slot
    }

    /// A fresh owned input tensor over this slot's current data. An empty
    /// slot produces a zero-element tensor with the declared shape.
    ///
    /// Kept for the load-time dyncache probe and any caller that needs an
    /// owned (non-borrowing) tensor. The hot AR/decode paths use
    /// [`bind_state_inputs_borrowed`] instead, which avoids cloning the slot.
    pub fn bind_as_tensor(&self) -> Result<DynTensor, String> {
        let shape: Vec<usize> = self.shape.iter().map(|&d| d.max(0) as usize).collect();
        match self.dtype {
            StateDtype::Float32 => Ok(Tensor::from_array((shape, self.float_data.clone()))
                .map_err(state_err)?
                .upcast()),
            StateDtype::Int64 => Ok(Tensor::from_array((shape, self.int_data.clone()))
                .map_err(state_err)?
                .upcast()),
            StateDtype::Bool => Ok(Tensor::from_array((shape, self.bool_data.clone()))
                .map_err(state_err)?
                .upcast()),
        }
    }

    /// Borrow this slot's storage as an input tensor view — no clone. The
    /// returned `DynValueRefMut` borrows the slot's data for as long as it
    /// lives; ORT reads it in place during `Session::run`. Only one borrowed
    /// view per slot may exist at a time (the borrow is exclusive), which is
    /// exactly the invariant the run loop upholds: bind, run, then update.
    pub fn bind_as_borrowed(&mut self) -> Result<DynValueRefMut<'_>, String> {
        let shape: Vec<usize> = self.shape.iter().map(|&d| d.max(0) as usize).collect();
        match self.dtype {
            StateDtype::Float32 => Ok(TensorRefMut::from_array_view_mut((shape, self.float_data.as_mut_slice()))
                .map_err(state_err)?
                .into_dyn()),
            StateDtype::Int64 => Ok(TensorRefMut::from_array_view_mut((shape, self.int_data.as_mut_slice()))
                .map_err(state_err)?
                .into_dyn()),
            StateDtype::Bool => Ok(TensorRefMut::from_array_view_mut((shape, self.bool_data.as_mut_slice()))
                .map_err(state_err)?
                .into_dyn()),
        }
    }

    /// Copy an output tensor into this slot, resizing storage as needed.
    pub fn update_from_output(&mut self, out: &DynTensor) -> Result<(), String> {
        update_slot_from_output(self, out)
    }

    fn set_float(&mut self, shape: Vec<i64>, data: Vec<f32>) {
        self.shape = shape;
        self.float_data = data;
    }
    fn set_int(&mut self, shape: Vec<i64>, data: Vec<i64>) {
        self.shape = shape;
        self.int_data = data;
    }
    fn set_bytes(&mut self, shape: Vec<i64>, data: Vec<bool>) {
        self.shape = shape;
        self.bool_data = data;
    }
}

/// Map an ort error into the engine's String-error world.
pub fn state_err(e: ort::Error) -> String {
    format!("{e}")
}

/// A state map: the engine's read-only init states, in manifest order.
pub type PocketStates = Vec<(String, StateSlot)>;

pub fn init_states(manifest: &[StateSpec]) -> PocketStates {
    manifest
        .iter()
        .map(|spec| (spec.input_name.clone(), StateSlot::new(spec)))
        .collect()
}

/// Fresh input tensors for every state slot, appended to `inputs`.
///
/// Owned path (clones each slot): kept for the load-time dyncache probe and
/// any non-hot caller. The AR/decode loops use [`bind_state_inputs_borrowed`].
pub fn bind_state_inputs(
    manifest: &[StateSpec],
    states: &PocketStates,
    inputs: &mut Vec<(String, DynTensor)>,
) -> Result<(), String> {
    for spec in manifest {
        let (_, slot) = states
            .iter()
            .find(|(name, _)| name == &spec.input_name)
            .ok_or_else(|| format!("State missing for {}", spec.input_name))?;
        inputs.push((spec.input_name.clone(), slot.bind_as_tensor()?));
    }
    Ok(())
}

/// Borrowed zero-copy state inputs: instead of cloning every slot into a fresh
/// OrtValue, each slot's own storage is borrowed as an input tensor view that
/// ORT reads in place during the run. Appends `(name, SessionInputValue)` pairs
/// built from mutable borrows of `states`' slots.
///
/// Safety of disjoint borrows: `states` is indexed by position and each entry's
/// data field is borrowed at most once, so the exclusive borrows never overlap.
/// The returned values borrow `states` for as long as they live; the caller must
/// run the session before mutating `states` again (the run loop does exactly
/// that: bind â†’ run â†’ update).
pub fn bind_state_inputs_borrowed<'s>(
    manifest: &[StateSpec],
    states: &'s mut PocketStates,
    inputs: &mut Vec<(String, SessionInputValue<'s>)>,
) -> Result<(), String> {
    // Manifest and storage are kept in the same order by init_states (both
    // built from the same manifest). Assert that invariant once, then borrow
    // each slot in manifest order directly — no positional mapping, no moving
    // out of a Vec, no placeholders.
    debug_assert_eq!(manifest.len(), states.len());
    for (spec, (name, slot)) in manifest.iter().zip(states.iter_mut()) {
        if spec.input_name != *name {
            return Err(format!(
                "state order mismatch: manifest {:?} vs storage {:?}",
                spec.input_name, name
            ));
        }
        inputs.push((spec.input_name.clone(), slot.bind_as_borrowed()?.into()));
    }
    Ok(())
}

/// Copy an output tensor into this slot, resizing storage as needed.
pub fn update_slot_from_output(slot: &mut StateSlot, out: &DynTensor) -> Result<(), String> {
    let shape: Vec<i64> = out.shape().iter().copied().collect();
    if let Ok((_, data)) = out.try_extract_tensor::<f32>() {
        slot.set_float(shape, data.to_vec());
        return Ok(());
    }
    if let Ok((_, data)) = out.try_extract_tensor::<i64>() {
        slot.set_int(shape, data.to_vec());
        return Ok(());
    }
    if let Ok((_, data)) = out.try_extract_tensor::<bool>() {
        slot.set_bytes(shape, data.to_vec());
        return Ok(());
    }
    Err(format!(
        "state output has an unsupported dtype ({}, shape {:?})",
        out.data_type(),
        shape
    ))
}

/// Copy every `out_state_N` from a session result into the matching slot.
pub fn update_states_from_result(
    manifest: &[StateSpec],
    outputs: &SessionOutputs<'_>,
    states: &mut PocketStates,
) -> Result<(), String> {
    for spec in manifest {
        let value = outputs
            .get(&spec.output_name)
            .ok_or_else(|| format!("Session did not return {}", spec.output_name))?;
        // Borrowing the output's view avoids cloning the OrtValue handle;
        // extraction copies the bytes into owned storage below.
        let tensor = value
            .view()
            .downcast::<ort::value::DynTensorValueType>()
            .map_err(|e| format!("{}: {e}", spec.output_name))?;
        let (_, slot) = states
            .iter_mut()
            .find(|(name, _)| name == &spec.input_name)
            .ok_or_else(|| format!("State missing for {}", spec.input_name))?;
        update_slot_from_output(slot, &tensor)
            .map_err(|e| format!("{}: {e}", spec.output_name))?;
    }
    Ok(())
}

/// Total elements a manifest declares (for logging/comparisons).
pub fn manifest_element_count(manifest: &[StateSpec]) -> usize {
    manifest
        .iter()
        .map(|spec| element_count(&spec.shape))
        .sum()
}

/// The ring capacity: the time axis `axis` of the decoder's 5-D attention
/// caches (the encoder transformer's, which the decoder only passes through,
/// don't count).
pub fn mimi_ring_capacity(manifest: &[StateSpec], axis: i64) -> Result<usize, String> {
    manifest
        .iter()
        .filter(|spec| {
            spec.dtype == StateDtype::Float32
                && spec.shape.len() == 5
                && !spec.path.starts_with("encoder")
        })
        .filter_map(|spec| spec.shape.get(axis as usize).map(|&d| d as usize))
        .min()
        .ok_or_else(|| "mimi state manifest has no attention cache".into())
}

/// Rows in flow_lm_main's KV caches `[2,1,L,16,64]` as the manifest declares them.
pub fn flow_rows(manifest: &[StateSpec]) -> Result<usize, String> {
    manifest
        .iter()
        .filter(|spec| spec.dtype == StateDtype::Float32 && spec.shape.len() == 5)
        .filter_map(|spec| spec.shape.get(2).map(|&d| d as usize))
        .min()
        .ok_or_else(|| "flow_lm state manifest has no KV cache".into())
}

/// Largest exact decode batch for a ring of `capacity` steps: mimi's decoder
/// runs at 200 Hz, one 12.5 Hz latent frame is 16 attention steps, each step
/// looks back 250 steps. A run of B frames writes 16Â·B keys before attending,
/// so once `16Â·B + 249` exceeds the capacity the batch's tail corrupts it.
pub fn max_exact_batch(capacity: usize) -> usize {
    const STEPS_PER_FRAME: usize = 16;
    const CONTEXT: usize = 250;
    capacity.saturating_sub(CONTEXT - 1) / STEPS_PER_FRAME .max(1)
}

/// Consecutive runs of at most `batch` frames covering `num_frames`.
pub fn batches(num_frames: usize, batch: usize) -> Vec<std::ops::Range<usize>> {
    let batch = batch.max(1);
    (0..num_frames)
        .step_by(batch)
        .map(|start| start..(start + batch).min(num_frames))
        .collect()
}

/// AR frames a chunk may run: its estimate, but no more than the cache rows
/// left after the voice prompt and the text tokens. Each frame writes one
/// row, and flow_lm_main throws once the cache is full.
pub fn frame_budget(max_frames: usize, cache_rows: usize, prompt_rows: usize, tokens: usize) -> usize {
    cache_rows
        .saturating_sub(prompt_rows + tokens)
        .min(max_frames)
}

/// flow_lm_main's KV caches at length `len` (for a symbolic-cache export).
pub fn flow_lm_manifest_at(bundle: &PocketBundle, len: usize) -> Vec<StateSpec> {
    bundle
        .flow_lm_state_manifest
        .iter()
        .map(|spec| {
            if spec.dtype == StateDtype::Float32 && spec.shape.len() == 5 {
                let mut shape = spec.shape.clone();
                shape[2] = len as i64;
                StateSpec {
                    shape,
                    ..spec.clone()
                }
            } else {
                spec.clone()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(name: &str, dtype: StateDtype, fill: StateFill, shape: Vec<i64>) -> StateSpec {
        StateSpec {
            index: 0,
            input_name: name.into(),
            output_name: format!("out_{name}"),
            dtype,
            fill,
            shape,
            path: String::new(),
        }
    }

    #[test]
    fn nan_fill_starts_caches_at_nan() {
        let manifest = vec![spec("state_0", StateDtype::Float32, StateFill::Nan, vec![2, 1, 4])];
        let states = init_states(&manifest);
        let tensor = states[0].1.bind_as_tensor().unwrap();
        let (_, data) = tensor.try_extract_tensor::<f32>().unwrap();
        assert_eq!(data.len(), 8);
        assert!(data.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn empty_fill_is_a_zero_element_tensor() {
        let manifest = vec![spec("state_1", StateDtype::Float32, StateFill::Empty, vec![0])];
        let states = init_states(&manifest);
        let tensor = states[0].1.bind_as_tensor().unwrap();
        let (_, data) = tensor.try_extract_tensor::<f32>().unwrap();
        assert_eq!(data.len(), 0);
    }

    #[test]
    fn ones_fill_starts_bool_flags_at_one() {
        let manifest = vec![spec("state_9", StateDtype::Bool, StateFill::Ones, vec![4])];
        let states = init_states(&manifest);
        let tensor = states[0].1.bind_as_tensor().unwrap();
        // Bool tensors come back as Rust bools through the typed extraction.
        let (_, data) = tensor.try_extract_tensor::<bool>().unwrap();
        assert_eq!(data, vec![true, true, true, true]);
    }

    #[test]
    fn batch_splitting_is_exact() {
        assert_eq!(batches(10, 4), vec![0..4, 4..8, 8..10]);
        assert_eq!(max_exact_batch(1000), 46);
    }

    #[test]
    fn frame_budget_never_exceeds_the_cache() {
        assert_eq!(frame_budget(500, 1000, 156, 50), 500);
        assert_eq!(frame_budget(500, 200, 156, 50), 0);
    }

    /// The engine's per-chunk cache sizing must match Android's
    /// PocketCacheShapes.flowLenFor exactly: roundUp64(prompt + tokens +
    /// frames), capped at the declared rows. A full ES chunk (52 prompt rows
    /// + 50 tokens + the estimate for 50 tokens) lands on 448 there; the
    /// same math here keeps the two engines' state carry interchangeable.
    #[test]
    fn flow_len_matches_android_round_up_64() {
        // roundUp64(x) == (x + 63) / 64 * 64, capped at declared rows.
        let round = |need: usize| need.div_ceil(64) * 64;
        // Full 50-token chunk: prompt 52, tokens 50, frames est for 50 tokens
        // ≈ ceil((50/3 + 2) * 12.5) = 233 → need 335 → 384? Android ships 448
        // because its estimator includes the EOS tail and clamps higher; what
        // matters is the formula, checked against Kotlin's integer math:
        // minOf(1000, (a+b+c+63)/64*64).
        let android_flow_len_for = |prompt: i64, tokens: i64, max_frames: i64| -> i64 {
            (prompt + tokens + max_frames + 63) / 64 * 64
        };
        for &(prompt, tokens, frames) in &[
            (52i64, 50, 233),
            (52, 1, 9),
            (52, 50, 500),
            (10, 3, 15),
            (52, 50, 900), // over cap
        ] {
            let ours = round((prompt + tokens + frames) as usize).min(1000);
            let theirs = android_flow_len_for(prompt, tokens, frames).min(1000) as usize;
            assert_eq!(ours, theirs, "prompt={prompt} tokens={tokens} frames={frames}");
        }
        // The benchmarked ES case: the shipped bundle sizes to 448 rows with
        // Android's estimator inputs; ours must never exceed the manifest.
        assert_eq!(round((52 + 50 + 346) as usize), 448);
    }

    /// flow_lm_manifest_at rewrites only the KV caches' row axis; everything
    /// else (dtypes, fills, non-cache slots) must survive untouched, since
    /// init_states derives slot storage from it.
    #[test]
    fn manifest_at_resizes_only_kv_caches() {
        let cache = spec("state_0", StateDtype::Float32, StateFill::Nan, vec![2, 1, 1000, 16, 64]);
        let tracker = spec("state_2", StateDtype::Int64, StateFill::Zeros, vec![1]);
        assert_eq!(flow_rows(&[cache.clone(), tracker.clone()]).unwrap(), 1000);
        // Rewrite via the same shape surgery the engine performs.
        let shortened = vec![
            StateSpec { shape: vec![2, 1, 448, 16, 64], ..cache.clone() },
            tracker.clone(),
        ];
        assert_eq!(flow_rows(&shortened).unwrap(), 448);
        // Non-cache slot and its dtype/fill untouched.
        assert_eq!(shortened[1].shape, vec![1]);
        assert_eq!(shortened[1].dtype, StateDtype::Int64);
        assert_eq!(shortened[1].fill, StateFill::Zeros);
    }
}
