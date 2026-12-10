//! OpenUSD ASCII material: UsdPreviewSurface over the baked maps, in the layout of hypbr's
//! exporter (PrimvarReader `st`, one UsdUVTexture per map, wrap repeat, normal map scale
//! (2,2,2,1) bias (-1,-1,-1,0)), plus emission, opacity and displacement when present.
//! One deviation: `inputs:varname` is a `string`, as UsdPrimvarReader declares it (`usdchecker`
//! rejects hypbr's `token`).
//!
//! Scale: a `UsdTransform2d` ("UvTransform") sits between the PrimvarReader and every
//! texture; its `scale` is the number of texture repeats per UV unit, i.e. 1 / the
//! MaterialX `uv_tile` (UsdTransform2d multiplies, MaterialX `place2d` divides).

use super::xml::ident;

/// What the material reads besides the base maps.
pub struct UsdOpts {
    /// Relief: normal map and displacement from `height16.png` with this scale.
    pub height: Option<f32>,
    /// Emission map and its strength (> 1: the map is normalised by it).
    pub emit: Option<f32>,
    pub opacity: bool,
    /// Texture repeats per UV unit (`UsdTransform2d` scale; 0 = 1).
    pub uv_repeat: f32,
}

fn texture(
    out: &mut String,
    root: &str,
    name: &str,
    file: &str,
    srgb: bool,
    output: &str,
    scale_bias: Option<([f32; 4], [f32; 4])>,
) {
    let f = |v: [f32; 4]| format!("({}, {}, {}, {})", v[0], v[1], v[2], v[3]);
    out.push_str(&format!(
        "\n        def Shader \"{name}\"\n        {{\n            uniform token info:id = \"UsdUVTexture\"\n            asset inputs:file = @./{file}@\n            token inputs:sourceColorSpace = \"{}\"\n",
        if srgb { "sRGB" } else { "raw" }
    ));
    if let Some((s, b)) = scale_bias {
        out.push_str(&format!(
            "            float4 inputs:scale = {}\n            float4 inputs:bias = {}\n",
            f(s),
            f(b)
        ));
    }
    out.push_str(&format!(
        "            token inputs:wrapS = \"repeat\"\n            token inputs:wrapT = \"repeat\"\n            float2 inputs:st.connect = <{root}/UvTransform.outputs:result>\n            {output}\n        }}\n"
    ));
}

/// The `material.usda` text of material `name`.
pub fn document(name: &str, o: &UsdOpts) -> String {
    let safe = ident(name);
    let root = format!("/{safe}_Root/{safe}");
    let mut s = format!(
        "#usda 1.0\n(\n    defaultPrim = \"{safe}_Root\"\n    metersPerUnit = 1\n    upAxis = \"Y\"\n)\n\ndef Xform \"{safe}_Root\"\n{{\n    def Material \"{safe}\"\n    {{\n        token outputs:surface.connect = <{root}/PreviewSurface.outputs:surface>\n"
    );
    if o.height.is_some() {
        s.push_str(&format!(
            "        token outputs:displacement.connect = <{root}/PreviewSurface.outputs:displacement>\n"
        ));
    }
    s.push_str(&format!(
        "\n        def Shader \"PreviewSurface\"\n        {{\n            uniform token info:id = \"UsdPreviewSurface\"\n            color3f inputs:diffuseColor.connect = <{root}/TexAlbedo.outputs:rgb>\n            float inputs:metallic.connect = <{root}/TexMetallic.outputs:r>\n            float inputs:roughness.connect = <{root}/TexRoughness.outputs:r>\n            float inputs:occlusion.connect = <{root}/TexAO.outputs:r>\n            normal3f inputs:normal.connect = <{root}/TexNormal.outputs:rgb>\n"
    ));
    if o.emit.is_some() {
        s.push_str(&format!(
            "            color3f inputs:emissiveColor.connect = <{root}/TexEmission.outputs:rgb>\n"
        ));
    }
    if o.opacity {
        s.push_str(&format!(
            "            float inputs:opacity.connect = <{root}/TexOpacity.outputs:r>\n"
        ));
    }
    if o.height.is_some() {
        s.push_str(&format!(
            "            float inputs:displacement.connect = <{root}/TexHeight.outputs:r>\n"
        ));
    }
    s.push_str("            float inputs:ior = 1.5\n            token outputs:surface\n");
    if o.height.is_some() {
        s.push_str("            token outputs:displacement\n");
    }
    s.push_str("        }\n\n        def Shader \"PrimvarReader\"\n        {\n            uniform token info:id = \"UsdPrimvarReader_float2\"\n            string inputs:varname = \"st\"\n            float2 outputs:result\n        }\n");
    let k = if o.uv_repeat > 0.0 { o.uv_repeat } else { 1.0 };
    s.push_str(&format!(
        "\n        def Shader \"UvTransform\"\n        {{\n            uniform token info:id = \"UsdTransform2d\"\n            float2 inputs:in.connect = <{root}/PrimvarReader.outputs:result>\n            float2 inputs:scale = ({k}, {k})\n            float2 outputs:result\n        }}\n"
    ));
    texture(
        &mut s,
        &root,
        "TexAlbedo",
        "albedo_delit.png",
        true,
        "color3f outputs:rgb",
        None,
    );
    texture(
        &mut s,
        &root,
        "TexRoughness",
        "roughness.png",
        false,
        "float outputs:r",
        None,
    );
    texture(
        &mut s,
        &root,
        "TexMetallic",
        "metallic.png",
        false,
        "float outputs:r",
        None,
    );
    texture(
        &mut s,
        &root,
        "TexAO",
        "ao.png",
        false,
        "float outputs:r",
        None,
    );
    texture(
        &mut s,
        &root,
        "TexNormal",
        "normal.png",
        false,
        "normal3f outputs:rgb",
        Some(([2.0, 2.0, 2.0, 1.0], [-1.0, -1.0, -1.0, 0.0])),
    );
    if let Some(k) = o.emit {
        let sb = (k != 1.0).then_some(([k, k, k, 1.0], [0.0; 4]));
        texture(
            &mut s,
            &root,
            "TexEmission",
            "emission.png",
            true,
            "color3f outputs:rgb",
            sb,
        );
    }
    if o.opacity {
        texture(
            &mut s,
            &root,
            "TexOpacity",
            "opacity.png",
            false,
            "float outputs:r",
            None,
        );
    }
    if let Some(k) = o.height {
        // height 0..1, 0.5 = rest: displacement = (h - 0.5) * k
        let sb = ([k, k, k, 1.0], [-0.5 * k, -0.5 * k, -0.5 * k, 0.0]);
        texture(
            &mut s,
            &root,
            "TexHeight",
            "height16.png",
            false,
            "float outputs:r",
            Some(sb),
        );
    }
    s.push_str("    }\n}\n");
    s
}
