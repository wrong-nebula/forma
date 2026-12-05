//! Large batched `cut(..., at=[...])` layouts must stay watertight under `--strict`.
//! These targets pass 4096 faces mid-cut, so they exercise the wide batch passes.
use std::io::Write;
use std::process::{Command, Stdio};

/// Plate of size `plate` x `plate` x 0.2 with r=0.1 through-holes at `pts`.
fn plate_script(plate: f64, pts: &[(f64, f64)]) -> String {
    let at: Vec<String> = pts.iter().map(|(x, y)| format!("({x:.4}, {y:.4}, 0)")).collect();
    format!("a = box({plate}, {plate}, 0.2) | cut(cyl(0.1, 1), at=[{}])\n", at.join(", "))
}

fn eval_strict(script: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_forma"))
        .args(["eval", "--strict"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn forma");
    child
        .stdin
        .as_mut()
        .expect("forma stdin")
        .write_all(script.as_bytes())
        .expect("write script");
    let out = child.wait_with_output().expect("wait for forma");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "strict eval failed (exit {:?}): {}{}",
        out.status.code(),
        stdout,
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
}

/// `n` x `n` grid centred on the origin, column by column (x outer, y inner). Point order
/// decides how tools are grouped into batch passes, so keep it stable.
fn grid(n: usize, pitch: f64) -> Vec<(f64, f64)> {
    let o = -pitch * (n as f64 - 1.0) / 2.0;
    (0..n * n).map(|k| (o + pitch * (k / n) as f64, o + pitch * (k % n) as f64)).collect()
}

#[test]
fn batched_cut_clean_grid_stays_watertight() {
    let out = eval_strict(&plate_script(5.0, &grid(16, 0.3)));
    assert!(out.contains("WT=ok NM=0 B=0 g=256 "), "{out}");
}

#[test]
fn batched_cut_closely_paired_holes_stays_watertight() {
    // 121 pairs of holes 0.15 apart (each pair overlaps). Wide batch passes used to leave a
    // non-manifold vertex here that the bad-edge check missed (wrong-nebula/forma#159 review).
    let pts: Vec<(f64, f64)> = grid(11, 0.6).into_iter().flat_map(|(x, y)| [(x, y), (x + 0.15, y)]).collect();
    let out = eval_strict(&plate_script(7.0, &pts));
    assert!(out.contains("WT=ok NM=0 B=0 g=121 "), "{out}");
}
