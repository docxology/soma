// Temporary diagnostic run. Do not include in the production PR diff.
use soma_runtime::plasticity::TitansFastWeightCortex;
use soma_runtime::steering::FastWeightSnapshot;
use std::arch::x86_64::*;
use std::hint::black_box;
use std::sync::Mutex;
use std::time::Instant;

type Restore = fn(&[f32], &mut [f32], &mut [f32]) -> bool;
type Block = fn(&[f32], &mut [f32], &mut [f32]);
const STRATEGIES: [(&str, Restore); 5] = [
    ("main", original::restore_snapshot_parallel),
    ("two-64KiB", candidate::restore_snapshot_parallel),
    ("fused-cached", fused::restore_snapshot_parallel),
    ("fixed-lanes", fixed::restore_snapshot_parallel),
    ("fixed-fused", fixed_fused::restore_snapshot_parallel),
];
const SAMPLES: usize = 20;
const TRIALS: usize = 21;
const LIMIT: f64 = 200.0;

fn fused_cached(source: &[f32], weights: &mut [f32], momentum: &mut [f32]) {
    assert_eq!(source.len(), weights.len());
    assert_eq!(source.len(), momentum.len());
    if is_x86_feature_detected!("avx2") {
        // The runtime feature check guarantees AVX2 is available.
        unsafe { fused_avx2(source, weights, momentum) };
    } else {
        let end = source.len() / 4 * 4;
        // SSE is baseline on x86_64. The loop accesses complete, disjoint vectors.
        unsafe {
            let zero = _mm_setzero_ps();
            for index in (0..end).step_by(4) {
                let value = _mm_loadu_ps(source.as_ptr().add(index));
                _mm_storeu_ps(weights.as_mut_ptr().add(index), value);
                _mm_storeu_ps(momentum.as_mut_ptr().add(index), zero);
            }
        }
        weights[end..].copy_from_slice(&source[end..]);
        momentum[end..].fill(0.0);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn fused_avx2(source: &[f32], weights: &mut [f32], momentum: &mut [f32]) {
    let end = source.len() / 8 * 8;
    // Lengths were checked by the feature-dispatch wrapper. The loop accesses
    // complete vectors in the three independent slices.
    unsafe {
        let zero = _mm256_setzero_ps();
        for index in (0..end).step_by(8) {
            let value = _mm256_loadu_ps(source.as_ptr().add(index));
            _mm256_storeu_ps(weights.as_mut_ptr().add(index), value);
            _mm256_storeu_ps(momentum.as_mut_ptr().add(index), zero);
        }
    }
    weights[end..].copy_from_slice(&source[end..]);
    momentum[end..].fill(0.0);
}

fn fixed_lanes(
    pool: &rayon::ThreadPool,
    source: &[f32],
    weights: &mut [f32],
    momentum: &mut [f32],
    reverse: bool,
    restore: Block,
) {
    const BLOCK_FLOATS: usize = 64 * 1024 / size_of::<f32>();
    let span = source.len().div_ceil(4).div_ceil(BLOCK_FLOATS) * BLOCK_FLOATS;
    let mut partitions = source
        .chunks(span)
        .zip(weights.chunks_mut(span))
        .zip(momentum.chunks_mut(span));
    let run = |((source, weights), momentum): ((&[f32], &mut [f32]), &mut [f32])| {
        let blocks = source
            .chunks(BLOCK_FLOATS)
            .zip(weights.chunks_mut(BLOCK_FLOATS))
            .zip(momentum.chunks_mut(BLOCK_FLOATS));
        let apply = |((source, weights), momentum)| restore(source, weights, momentum);
        if reverse {
            blocks.rev().for_each(apply);
        } else {
            blocks.for_each(apply);
        }
    };
    let caller = partitions.next().unwrap();
    let workers: [_; 3] = std::array::from_fn(|_| Mutex::new(partitions.next().unwrap()));
    pool.in_place_scope(|scope| {
        scope.spawn_broadcast(move |_, context| {
            let mut lane = workers[context.index()].lock().unwrap();
            let ((source, weights), momentum) = &mut *lane;
            run(((*source, &mut **weights), &mut **momentum));
        });
        run(caller);
    });
}

#[derive(Clone, Copy, Debug)]
enum Dirty {
    Warm,
    Full,
    Sparse,
}

fn build_source() -> FastWeightSnapshot {
    let dim = 1024;
    let mut learned = TitansFastWeightCortex::new(dim);
    learned.surprise_threshold = 0.05;
    let key: Vec<f32> = (0..dim).map(|i| ((i % 29) as f32 - 14.0) * 0.02).collect();
    let value: Vec<f32> = (0..dim).map(|i| ((i % 19) as f32 - 9.0) * 0.03).collect();
    assert!(learned.update_from_surprise(&key, &value, 0.9));
    assert!(learned.update_from_surprise(&key, &value, 0.8));
    learned.fast_weights[0] = -0.0;
    FastWeightSnapshot::new("coder_skill", dim, learned.fast_weights.clone()).unwrap()
}

fn verify(source: &[f32], weights: &[f32], momentum: &[f32]) {
    assert_eq!(source.len(), weights.len());
    assert_eq!(source.len(), momentum.len());
    assert!(
        source
            .iter()
            .zip(weights)
            .all(|(src, dst)| src.to_bits() == dst.to_bits())
    );
    assert!(momentum.iter().all(|value| value.to_bits() == 0));
}

fn correctness(restore: Restore, source: &[f32]) {
    let mut source = source.to_vec();
    source.extend([
        -0.0,
        f32::from_bits(0x7fc0_0042),
        f32::from_bits(1),
        -1.75,
        42.0,
        0.0,
        f32::MAX,
    ]);
    for phase in [0, 1, 8, 15] {
        let mut weights = vec![3.25; source.len() + phase];
        let mut momentum = vec![-1.75; source.len() + phase];
        for _ in 0..2 {
            weights[phase..].fill(1.25);
            momentum[phase..].fill(-0.0);
            assert!(restore(
                &source,
                &mut weights[phase..],
                &mut momentum[phase..]
            ));
            verify(&source, &weights[phase..], &momentum[phase..]);
            assert!(weights[..phase].iter().all(|&value| value == 3.25));
            assert!(momentum[..phase].iter().all(|&value| value == -1.75));
        }
    }
}

fn trial(snapshot: &FastWeightSnapshot, dirty: Dirty, restore: Restore) -> (f64, usize) {
    let mut cortex = TitansFastWeightCortex::new(snapshot.dim);
    cortex.fast_weights.fill(3.25);
    cortex.momentum.fill(-1.75);
    let source = snapshot.state_matrix.as_slice();
    let weights = &mut cortex.fast_weights;
    let momentum = &mut cortex.momentum;
    assert!(restore(source, weights, momentum));
    let mut samples = [0.0; SAMPLES];
    for (idx, elapsed) in samples.iter_mut().enumerate() {
        match dirty {
            Dirty::Warm => {}
            Dirty::Full => {
                weights.fill(2.5 + idx as f32);
                momentum.fill(-1.75 - idx as f32);
            }
            Dirty::Sparse => {
                for index in (idx..source.len()).step_by(997) {
                    weights[index] = 2.5 + idx as f32;
                    momentum[index] = -1.75 - idx as f32;
                }
            }
        }
        black_box((&mut *weights, &mut *momentum));
        let start = Instant::now();
        let rendered = restore(source, weights, momentum);
        *elapsed = start.elapsed().as_secs_f64() * 1e6;
        assert!(rendered);
    }
    verify(source, weights, momentum);
    samples.sort_unstable_by(f64::total_cmp);
    (
        samples[SAMPLES / 2],
        samples.iter().filter(|&&sample| sample < LIMIT).count(),
    )
}

fn main() {
    let cpus = std::thread::available_parallelism().unwrap().get();
    println!(
        "target={}-{} available_cpus={cpus} samples={SAMPLES} trials={TRIALS}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("avx2={}", is_x86_feature_detected!("avx2"));
    assert!(cpus >= 4, "production queue requires at least four CPUs");
    let directory = tempfile::TempDir::new().unwrap();
    let path = directory.path().join("fast_weight_snapshot.safetensors");
    build_source().save_safetensors(&path).unwrap();

    let source = FastWeightSnapshot::load_safetensors_mmap(&path, "coder_skill").unwrap();
    for (_, restore) in STRATEGIES {
        correctness(restore, &source.state_matrix);
    }
    let fixtures = [Dirty::Warm, Dirty::Full, Dirty::Sparse];
    let mut medians = vec![vec![Vec::new(); STRATEGIES.len()]; fixtures.len()];
    let mut sample_passes = vec![vec![0; STRATEGIES.len()]; fixtures.len()];
    for attempt in 0..TRIALS {
        for offset in 0..fixtures.len() {
            let case = (attempt + offset) % fixtures.len();
            for position in 0..STRATEGIES.len() {
                let index = (attempt + offset + position) % STRATEGIES.len();
                let snapshot =
                    FastWeightSnapshot::load_safetensors_mmap(&path, "coder_skill").unwrap();
                let (median, samples_below_limit) =
                    trial(&snapshot, fixtures[case], STRATEGIES[index].1);
                medians[case][index].push(median);
                sample_passes[case][index] += samples_below_limit;
            }
        }
    }
    for (case, dirty) in fixtures.into_iter().enumerate() {
        let baseline = medians[case][0].clone();
        for (index, (name, _)) in STRATEGIES.into_iter().enumerate() {
            let times = &mut medians[case][index];
            let wins = times
                .iter()
                .zip(&baseline)
                .filter(|(time, base)| time < base)
                .count();
            let passes = times.iter().filter(|&&time| time < LIMIT).count();
            times.sort_unstable_by(f64::total_cmp);
            println!(
                "fixture={dirty:?} strategy={name} p50_us={:.2} p90_us={:.2} trial_passes={passes}/{TRIALS} sample_passes={}/{} paired_wins={wins}/{TRIALS}",
                times[TRIALS / 2],
                times[TRIALS * 9 / 10],
                sample_passes[case][index],
                TRIALS * SAMPLES,
            );
        }
    }
}
