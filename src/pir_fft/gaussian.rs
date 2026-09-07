//! Coefficient-wise discrete-Gaussian sampling.

use rand::Rng;

/// Build the cumulative distribution of the absolute value of a centered
/// discrete Gaussian with standard deviation `sigma`. The distribution is
/// truncated beyond twelve standard deviations.
pub fn build_discrete_gaussian_cdf(sigma: f64) -> Vec<f64> {
    assert!(sigma.is_finite() && sigma > 0.0);
    let bound = (12.0 * sigma).ceil() as usize;
    let denominator = 2.0 * sigma * sigma;
    let mut cumulative = Vec::with_capacity(bound + 1);
    let mut total = 0.0;

    for magnitude in 0..=bound {
        let square = (magnitude as f64) * (magnitude as f64);
        let one_sided_weight = (-square / denominator).exp();
        let absolute_weight = if magnitude == 0 {
            one_sided_weight
        } else {
            2.0 * one_sided_weight
        };
        total += absolute_weight;
        cumulative.push(total);
    }

    for probability in &mut cumulative {
        *probability /= total;
    }
    *cumulative.last_mut().unwrap() = 1.0;
    cumulative
}

/// Sample from a centered discrete Gaussian represented by an absolute-value
/// cumulative distribution built by `build_discrete_gaussian_cdf`.
pub fn sample_discrete_gaussian(rng: &mut impl Rng, cdf: &[f64]) -> i64 {
    let sample = rng.gen::<f64>();
    let magnitude = cdf.partition_point(|&probability| probability < sample) as i64;
    if magnitude == 0 || rng.gen::<bool>() {
        magnitude
    } else {
        -magnitude
    }
}
