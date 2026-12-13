use crate::simd::log_softmax_row;
use rayon::prelude::*;
use std::collections::HashMap;

#[inline]
pub fn log_add_exp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + (-(a - b).abs()).exp().ln_1p()
}

/// Exact log-space Forward-Backward Focal-CTC loss & gradient for a single sample `(T, C)`.
/// - Blank index is strictly `0`.
/// - `target` contains non-zero class indices `1..C`.
/// - Normalizes sample loss by `target.len().max(1)` (matching PyTorch `reduction='mean'`).
pub fn focal_ctc_single(
    logits: &[f32],
    t_steps: usize,
    num_classes: usize,
    target: &[usize],
    focal_gamma: f32,
) -> (f32, Vec<f32>) {
    debug_assert_eq!(logits.len(), t_steps * num_classes);
    let mut grad = vec![0.0f32; t_steps * num_classes];

    // Verify CTC minimum path length T >= L + num_adjacent_repeats (zero_infinity = true)
    let mut repeats = 0usize;
    for i in 1..target.len() {
        if target[i] == target[i - 1] {
            repeats += 1;
        }
    }
    if t_steps < target.len() + repeats {
        return (0.0, grad);
    }

    let mut log_probs = vec![0.0f32; t_steps * num_classes];
    for t in 0..t_steps {
        log_softmax_row(
            &logits[t * num_classes..(t + 1) * num_classes],
            None,
            &mut log_probs[t * num_classes..(t + 1) * num_classes],
        );
    }

    // Extended blank-interleaved sequence: [0, l_0, 0, l_1, ..., 0], length S = 2*L + 1
    let s_len = 2 * target.len() + 1;
    let mut ext = vec![0usize; s_len];
    for (i, &lbl) in target.iter().enumerate() {
        ext[2 * i + 1] = lbl;
    }

    // Forward DP in log-space: alpha[t, s] includes emission log_probs[t, ext[s]]
    let mut alpha = vec![f32::NEG_INFINITY; t_steps * s_len];
    alpha[0] = log_probs[ext[0]];
    if s_len > 1 {
        alpha[1] = log_probs[ext[1]];
    }

    for t in 1..t_steps {
        let lp_t = &log_probs[t * num_classes..(t + 1) * num_classes];
        let prev_base = (t - 1) * s_len;
        let curr_base = t * s_len;

        // Prune unreachable states
        let s_min = s_len.saturating_sub(2 * (t_steps - t));
        let s_max = (2 * (t + 1)).min(s_len);

        for s in s_min..s_max {
            let mut acc = alpha[prev_base + s];
            if s >= 1 {
                acc = log_add_exp(acc, alpha[prev_base + s - 1]);
            }
            if s >= 2 && ext[s] != 0 && ext[s] != ext[s - 2] {
                acc = log_add_exp(acc, alpha[prev_base + s - 2]);
            }
            if acc > f32::NEG_INFINITY {
                alpha[curr_base + s] = acc + lp_t[ext[s]];
            }
        }
    }

    let last_base = (t_steps - 1) * s_len;
    let log_p = if s_len == 1 {
        alpha[last_base]
    } else {
        log_add_exp(alpha[last_base + s_len - 1], alpha[last_base + s_len - 2])
    };

    if !log_p.is_finite() {
        return (0.0, grad);
    }

    // Backward DP in log-space: beta[t, s] excludes emission at t so alpha[t,s] + beta[t,s] counts emission once
    let mut beta = vec![f32::NEG_INFINITY; t_steps * s_len];
    beta[last_base + s_len - 1] = 0.0;
    if s_len > 1 {
        beta[last_base + s_len - 2] = 0.0;
    }

    for t in (0..t_steps - 1).rev() {
        let lp_next = &log_probs[(t + 1) * num_classes..(t + 2) * num_classes];
        let next_base = (t + 1) * s_len;
        let curr_base = t * s_len;

        let s_min = s_len.saturating_sub(2 * (t_steps - t));
        let s_max = (2 * (t + 1)).min(s_len);

        for s in s_min..s_max {
            let mut acc = if beta[next_base + s] > f32::NEG_INFINITY {
                beta[next_base + s] + lp_next[ext[s]]
            } else {
                f32::NEG_INFINITY
            };
            if s + 1 < s_len && beta[next_base + s + 1] > f32::NEG_INFINITY {
                acc = log_add_exp(acc, beta[next_base + s + 1] + lp_next[ext[s + 1]]);
            }
            if s + 2 < s_len
                && ext[s] != 0
                && ext[s + 2] != ext[s]
                && beta[next_base + s + 2] > f32::NEG_INFINITY
            {
                acc = log_add_exp(acc, beta[next_base + s + 2] + lp_next[ext[s + 2]]);
            }
            beta[curr_base + s] = acc;
        }
    }

    let raw_nll = (-log_p).max(0.0);
    let inv_len = 1.0 / (target.len().max(1) as f32);

    // Focal-CTC modulation: L_focal = (1 - P)^gamma * L_ctc, where P = exp(-raw_nll)
    let (loss_val, grad_scale) = if focal_gamma > 0.0 {
        let p = (-raw_nll).exp().clamp(0.0, 1.0);
        let q = (1.0 - p).clamp(0.0, 1.0);
        let q_pow = q.powf(focal_gamma);
        let focal_nll = q_pow * raw_nll;
        let d_focal_d_nll = if q <= 1e-7 {
            0.0
        } else {
            q_pow + focal_gamma * raw_nll * p * q.powf(focal_gamma - 1.0)
        };
        (focal_nll * inv_len, d_focal_d_nll * inv_len)
    } else {
        (raw_nll * inv_len, inv_len)
    };

    let mut log_occ = vec![f32::NEG_INFINITY; num_classes];
    for t in 0..t_steps {
        log_occ.fill(f32::NEG_INFINITY);
        let base = t * s_len;
        for s in 0..s_len {
            let a = alpha[base + s];
            let b = beta[base + s];
            if a > f32::NEG_INFINITY && b > f32::NEG_INFINITY {
                let c = ext[s];
                log_occ[c] = log_add_exp(log_occ[c], a + b);
            }
        }
        let lp_t = &log_probs[t * num_classes..(t + 1) * num_classes];
        let g_t = &mut grad[t * num_classes..(t + 1) * num_classes];
        for c in 0..num_classes {
            let prob = lp_t[c].exp();
            let gamma_tc = if log_occ[c] > f32::NEG_INFINITY {
                (log_occ[c] - log_p).exp()
            } else {
                0.0
            };
            g_t[c] = grad_scale * (prob - gamma_tc);
        }
    }

    (loss_val, grad)
}

/// Parallelized mini-batch Focal-CTC loss & gradient over `(B, T, C)`.
pub fn focal_ctc_batch(
    logits: &[f32],
    b: usize,
    t_steps: usize,
    num_classes: usize,
    targets: &[Vec<usize>],
    focal_gamma: f32,
) -> (f32, Vec<f32>) {
    debug_assert_eq!(logits.len(), b * t_steps * num_classes);
    debug_assert_eq!(targets.len(), b);
    let sample_elems = t_steps * num_classes;
    let inv_b = 1.0 / (b.max(1) as f32);

    let results: Vec<(f32, Vec<f32>)> = (0..b)
        .into_par_iter()
        .map(|bi| {
            let s_logits = &logits[bi * sample_elems..(bi + 1) * sample_elems];
            focal_ctc_single(s_logits, t_steps, num_classes, &targets[bi], focal_gamma)
        })
        .collect();

    let mut total_loss = 0.0f32;
    let mut grads = vec![0.0f32; logits.len()];
    for (bi, (l, g)) in results.into_iter().enumerate() {
        total_loss += l * inv_b;
        let dst = &mut grads[bi * sample_elems..(bi + 1) * sample_elems];
        for (d, val) in dst.iter_mut().zip(g.into_iter()) {
            *d = val * inv_b;
        }
    }
    (total_loss, grads)
}

/// GTC Auxiliary Head Label-Smoothed Cross-Entropy loss & gradient over `(B, max_len, C)`.
/// Positions beyond `targets[bi].len()` are supervised with class `0` (`<eos/pad>`).
pub fn gtc_aux_loss_batch(
    logits: &[f32],
    b: usize,
    max_len: usize,
    num_classes: usize,
    targets: &[Vec<usize>],
    label_smoothing: f32,
) -> (f32, Vec<f32>) {
    debug_assert_eq!(logits.len(), b * max_len * num_classes);
    let total_slots = (b * max_len).max(1) as f32;
    let inv_slots = 1.0 / total_slots;
    let smooth = label_smoothing.clamp(0.0, 0.5);
    let uniform = smooth / (num_classes as f32);
    let on_val = (1.0 - smooth) + uniform;

    let mut loss = 0.0f32;
    let mut grads = vec![0.0f32; logits.len()];
    let mut lp = vec![0.0f32; num_classes];

    for bi in 0..b {
        let tgt = &targets[bi];
        for pos in 0..max_len {
            let y = if pos < tgt.len() { tgt[pos] } else { 0 };
            let base = (bi * max_len + pos) * num_classes;
            log_softmax_row(&logits[base..base + num_classes], None, &mut lp);

            for c in 0..num_classes {
                let q = if c == y { on_val } else { uniform };
                loss -= q * lp[c] * inv_slots;
                grads[base + c] = (lp[c].exp() - q) * inv_slots;
            }
        }
    }
    (loss, grads)
}

/// Zero-allocation Greedy CTC decoder writing collapsed non-blank tokens into `out_tokens`.
/// Returns `(decoded_len, confidence_prob)`.
pub fn decode_greedy_into(
    logits: &[f32],
    t_steps: usize,
    num_classes: usize,
    whitelist_mask: Option<&[bool]>,
    lp_scratch: &mut [f32],
    out_tokens: &mut [usize],
) -> (usize, f32) {
    debug_assert_eq!(logits.len(), t_steps * num_classes);
    debug_assert!(lp_scratch.len() >= num_classes);

    let mut prev = usize::MAX;
    let mut out_len = 0usize;
    let mut sum_log_prob = 0.0f32;

    for t in 0..t_steps {
        let row = &logits[t * num_classes..(t + 1) * num_classes];
        let lp = &mut lp_scratch[..num_classes];
        log_softmax_row(row, whitelist_mask, lp);

        let mut best_c = 0usize;
        let mut best_lp = lp[0];
        for (c, &v) in lp.iter().enumerate().skip(1) {
            if v > best_lp {
                best_lp = v;
                best_c = c;
            }
        }
        sum_log_prob += best_lp;

        if best_c != 0 && best_c != prev && out_len < out_tokens.len() {
            out_tokens[out_len] = best_c;
            out_len += 1;
        }
        prev = best_c;
    }

    let conf = (sum_log_prob / (t_steps.max(1) as f32)).exp().clamp(0.0, 1.0);
    (out_len, conf)
}

pub fn decode_greedy(
    logits: &[f32],
    t_steps: usize,
    num_classes: usize,
    whitelist_mask: Option<&[bool]>,
) -> (Vec<usize>, f32) {
    let mut lp = vec![0.0f32; num_classes];
    let mut out = vec![0usize; t_steps];
    let (len, conf) = decode_greedy_into(logits, t_steps, num_classes, whitelist_mask, &mut lp, &mut out);
    out.truncate(len);
    (out, conf)
}

/// True Log-Space CTC Prefix Beam Search Decoder (Hannun et al. 2014).
/// Merges distinct frame alignments sharing the same collapsed prefix online via `(p_blank, p_non_blank)`.
pub fn decode_prefix_beam_search(
    logits: &[f32],
    t_steps: usize,
    num_classes: usize,
    beam_width: usize,
    whitelist_mask: Option<&[bool]>,
) -> (Vec<usize>, f32) {
    let bw = beam_width.max(1);
    let top_k = num_classes.min((bw * 2).max(8));

    // Map: collapsed prefix -> (log_p_blank, log_p_non_blank)
    let mut beams: HashMap<Vec<usize>, (f32, f32)> = HashMap::with_capacity(bw * 4);
    beams.insert(Vec::new(), (0.0, f32::NEG_INFINITY));

    let mut lp = vec![0.0f32; num_classes];
    let mut ranked: Vec<(usize, f32)> = Vec::with_capacity(num_classes);

    for t in 0..t_steps {
        log_softmax_row(
            &logits[t * num_classes..(t + 1) * num_classes],
            whitelist_mask,
            &mut lp,
        );

        ranked.clear();
        for (c, &v) in lp.iter().enumerate() {
            if c > 0 && v > -30.0 {
                ranked.push((c, v));
            }
        }
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(top_k);

        let lp_blank = lp[0];
        let mut next_beams: HashMap<Vec<usize>, (f32, f32)> = HashMap::with_capacity(bw * top_k);

        for (prefix, (p_b, p_nb)) in &beams {
            let p_total = log_add_exp(*p_b, *p_nb);

            // 1. Emit blank -> prefix stays unchanged
            let nb_blank = p_total + lp_blank;
            let entry = next_beams
                .entry(prefix.clone())
                .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
            entry.0 = log_add_exp(entry.0, nb_blank);

            // 2. Emit top-K non-blank tokens
            let end_tok = prefix.last().copied();
            for &(c, lp_c) in &ranked {
                if Some(c) == end_tok {
                    // Staying on the same collapsed prefix requires previous token to be non-blank
                    if *p_nb > f32::NEG_INFINITY {
                        let e_same = next_beams
                            .entry(prefix.clone())
                            .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                        e_same.1 = log_add_exp(e_same.1, *p_nb + lp_c);
                    }
                    // Extending by a repeated character requires previous token to have been blank!
                    if *p_b > f32::NEG_INFINITY {
                        let mut ext_p = Vec::with_capacity(prefix.len() + 1);
                        ext_p.extend_from_slice(prefix);
                        ext_p.push(c);
                        let e_ext = next_beams
                            .entry(ext_p)
                            .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                        e_ext.1 = log_add_exp(e_ext.1, *p_b + lp_c);
                    }
                } else {
                    let mut ext_p = Vec::with_capacity(prefix.len() + 1);
                    ext_p.extend_from_slice(prefix);
                    ext_p.push(c);
                    let e_ext = next_beams
                        .entry(ext_p)
                        .or_insert((f32::NEG_INFINITY, f32::NEG_INFINITY));
                    e_ext.1 = log_add_exp(e_ext.1, p_total + lp_c);
                }
            }
        }

        let mut scored: Vec<(Vec<usize>, f32, f32, f32)> = next_beams
            .into_iter()
            .map(|(k, (pb, pnb))| (k, pb, pnb, log_add_exp(pb, pnb)))
            .collect();
        scored.sort_unstable_by(|a, b| b.3.total_cmp(&a.3));
        scored.truncate(bw);

        beams.clear();
        for (k, pb, pnb, _) in scored {
            beams.insert(k, (pb, pnb));
        }
    }

    let mut best_seq = Vec::new();
    let mut best_score = f32::NEG_INFINITY;
    for (seq, (pb, pnb)) in beams {
        let s = log_add_exp(pb, pnb);
        if s > best_score {
            best_score = s;
            best_seq = seq;
        }
    }
    let conf = best_score.exp().clamp(0.0, 1.0);
    (best_seq, conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_focal_ctc_finite_difference_grad_with_repeats() {
        let t_steps = 8;
        let num_classes = 5; // 0 = blank, 1..=4 chars
        // Target with consecutive repeated character [2, 2, 4] to stress-test blank insertion!
        let target = vec![2usize, 2, 4];
        let mut logits: Vec<f32> = (0..t_steps * num_classes)
            .map(|i| ((i as f32) * 0.37).sin() * 0.8)
            .collect();

        for &gamma in &[0.0f32, 1.5f32] {
            let (loss, grad) = focal_ctc_single(&logits, t_steps, num_classes, &target, gamma);
            assert!(loss > 0.0 && loss.is_finite());

            let eps = 1e-3f32;
            for idx in 0..logits.len() {
                let orig = logits[idx];
                logits[idx] = orig + eps;
                let (lp, _) = focal_ctc_single(&logits, t_steps, num_classes, &target, gamma);
                logits[idx] = orig - eps;
                let (lm, _) = focal_ctc_single(&logits, t_steps, num_classes, &target, gamma);
                logits[idx] = orig;

                let num_g = (lp - lm) / (2.0 * eps);
                assert!(
                    (grad[idx] - num_g).abs() < 1.5e-3,
                    "CTC grad mismatch (gamma={gamma}) at {idx}: analytical={}, numerical={num_g}",
                    grad[idx]
                );
            }
        }
    }

    #[test]
    fn test_prefix_beam_search_merges_paths_better_than_greedy() {
        // Construct a 2-step toy distribution over {0: blank, 1: 'a'} where:
        // Step 0: P(blank)=0.40, P('a')=0.60
        // Step 1: P(blank)=0.60, P('a')=0.40
        // Wait: if Step 0: P(blank)=0.45, P('a')=0.55 vs 3 classes {0:_, 1:a, 2:b}:
        // Suppose P(_) = 0.40, P(a) = 0.35, P(b) = 0.25 at both t=0 and t=1:
        // Greedy picks argmax (_, _) -> "" (prob 0.16),
        // whereas collapsed 'a' sums (_, a) + (a, _) + (a, a) = 0.14 + 0.14 + 0.1225 = 0.4025!
        let probs = [0.40f32.ln(), 0.35f32.ln(), 0.25f32.ln()];
        let logits = [probs[0], probs[1], probs[2], probs[0], probs[1], probs[2]];

        let (g_seq, _) = decode_greedy(&logits, 2, 3, None);
        assert_eq!(g_seq, Vec::<usize>::new()); // Greedy gets trapped by blank argmax!

        let (b_seq, conf) = decode_prefix_beam_search(&logits, 2, 3, 5, None);
        assert_eq!(b_seq, vec![1usize]); // Prefix Beam Search sums equivalent alignments -> 'a'!
        assert!((conf - 0.4025).abs() < 1e-3, "conf={conf}");
    }
}
