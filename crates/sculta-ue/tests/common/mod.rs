use sculta_ue::{CompiledAsset, CompiledCollider, CompiledLod, CompiledMaterial};

pub const FLANGE_SCRIPT: &str = r#"
units("mm")
body = box(120, 80, 20, z0=0)
  | bevel(vertical, 8, segs=3)
  | cut(cyl(14, 40))
  | cut(cyl(6, 40), at=[(-42,-24,0), (-42,24,0), (42,-24,0), (42,24,0)])
  | mat("brushed_steel", color=(0.55, 0.65, 0.78), metallic=0.88, roughness=0.28)
collar = cyl(24, 16, z0=18)
  | cut(cyl(14, 30))
  | mat("brass_trim", color=(0.82, 0.64, 0.25), metallic=0.92, roughness=0.22)
flange = body | add(collar)
"#;

pub fn compiled_fixture(
    name: &str,
    materials: Vec<CompiledMaterial>,
    lods: Vec<CompiledLod>,
    colliders: Vec<CompiledCollider>,
) -> CompiledAsset {
    CompiledAsset {
        name: name.into(),
        materials,
        lods,
        colliders,
        diagnostics: vec![],
    }
}

pub fn rebuild_glb_bytes(gltf: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
    let mut jb = serde_json::to_vec(gltf).expect("serialize GLB test JSON");
    while (jb.len() & 3) != 0 {
        jb.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while (bin_padded.len() & 3) != 0 {
        bin_padded.push(0);
    }
    let total = (12 + 8 + jb.len() + 8 + bin_padded.len()) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin_padded);
    out
}
