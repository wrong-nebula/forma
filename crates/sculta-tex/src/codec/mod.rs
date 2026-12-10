//! Image and compression codecs of the bake and the preview, written here so the crate adds no
//! dependency: deflate/zlib, PNG and baseline JPEG.

pub(crate) mod deflate;
pub(crate) mod jpeg;
pub(crate) mod png;
