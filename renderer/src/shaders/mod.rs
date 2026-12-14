//! Shader sources shared by the render pipelines and WGSL validation tests.

pub const MAP: &str = concat!(include_str!("map.wgsl"), "\n", include_str!("coast.wgsl"));
pub const RT_WATER: &str = concat!(
    include_str!("rt_water.wgsl"),
    "\n",
    include_str!("coast.wgsl")
);
pub const RT_PATHTRACE: &str = include_str!("rt_pathtrace.wgsl");
pub const RT_DENOISE: &str = include_str!("rt_denoise.wgsl");
pub const RT_COMPOSITE: &str = include_str!("rt_composite.wgsl");
