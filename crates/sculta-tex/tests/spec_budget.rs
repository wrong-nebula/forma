//! SPEC.md is read by authors and models alike: its size is budgeted in model tokens.

#[test]
fn spec_fits_its_token_budget() {
    let bpe = tiktoken_rs::o200k_base().unwrap();
    let n = bpe.encode_with_special_tokens(sculta_tex::SPEC).len();
    eprintln!(
        "SPEC.md: {} bytes, {n} o200k tokens",
        sculta_tex::SPEC.len()
    );
    // 1810: natural materials (creases, pebble, depth, the pointer to `--spec nature`) belong on the page every author reads first
    // 1810: the pointer names metal finishes and worn paint, rust, terrazzo too
    assert!(n <= 1810, "SPEC.md is {n} tokens (budget 1810)");
    let more = bpe.encode_with_special_tokens(sculta_tex::SPEC_MORE).len();
    eprintln!("SPEC_MORE.md: {more} o200k tokens");
    assert!(more <= 1300, "SPEC_MORE.md is {more} tokens (budget 1300)");
    let nature = bpe.encode_with_special_tokens(sculta_tex::SPEC_NATURE).len();
    eprintln!("SPEC_NATURE.md: {nature} o200k tokens");
    // 2400: a recipe page read on demand; the Metal recipes (worn edges, satin, knurl, spiral brush) take ~550, worn paint and terrazzo ~500
    // 2650: roof tiles (~250), measured on held-out photos
    assert!(nature <= 2650, "SPEC_NATURE.md is {nature} tokens (budget 2650)");
    let mesh = bpe.encode_with_special_tokens(sculta_tex::SPEC_MESH).len();
    eprintln!("SPEC_MESH.md: {mesh} o200k tokens");
    assert!(mesh <= 1300, "SPEC_MESH.md is {mesh} tokens (budget 1300)");
}
