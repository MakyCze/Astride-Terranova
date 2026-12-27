//! `terranova-format` — Map import (Heightmap & Two-Tone with arbitrary aspect-ratio resolvers),
//! selectable-quality Heightmap / Landmask / Normal / Shaded / Biome / Hydrology / Cryosphere exports,
//! GIF export, SVG/GeoJSON vectors, Planetary Almanac JSON & Weather Stations CSV, and the custom
//! `.awx` / `.awxm` weather behavior exchange format + standalone `AwxWeatherRuntime`.

pub mod almanac;
pub mod awx;
pub mod export;
pub mod gif_export;
pub mod import;
pub mod storms;
pub mod vectors;

pub use almanac::{export_planetary_almanac_json, export_weather_stations_csv};
pub use awx::{
    AWX_FLAG_FOOD, AWX_FLAG_GEOLOGY, AWX_FLAG_GZIP, AWX_FLAG_STATIC, AWX_FORMAT_VERSION,
    AWX_MAGIC_EQUIRECT, AWX_MAGIC_MESH, AwxClimateSample, AwxDailyForecast, AwxEquirectResolution,
    AwxExportOptions, AwxFoodSample, AwxGeologySample, AwxGridSpec, AwxLiveSampleFast,
    AwxLiveWeather, AwxManifest, AwxMarkovParams, AwxMineralDistrict, AwxWeatherRuntime,
    export_awx_equirect, export_awxm_geodesic, f16_bits_to_f32, f32_to_f16_bits,
};
pub use storms::{
    ActiveStorm, AwxStormKind, AwxStormSnapshot, STORM_TICK_DAYS, StormEnvSample, StormPlanetEnv,
    StormPointEffect, StormSimCache, build_storm_snapshot, evaluate_storms_at_point,
};
pub use export::{
    ExportResolution, FoodExportLayer, FoodMaskLayer, GeologyMaskLayer, HeightmapExportOptions,
    HeightmapFormat, MapExportStyle, export_biomes_png, export_cryosphere_png,
    export_food_map_png, export_food_mask_png, export_full_world_pack, export_geology_food_pack,
    export_geology_mask_png, export_geology_png, export_heightmap, export_landmask_png,
    export_mineral_districts_csv, export_mineral_districts_geojson, export_normal_map_png,
    export_rainfall_basins_png, export_resources_png, export_rivers_and_lakes_png,
    export_shaded_color_png, export_shoreline_mask_png, hypsometric_rgb,
};
pub use gif_export::{
    GifExportOptions, SunsetGifConfig, SunsetGifMode, SunsetGifProjection, WeatherGifConfig,
    WeatherGifLayer, air_temp_rgb, blend_cryosphere_rgb, cloud_cover_rgb, cryosphere_overlay_rgb,
    export_sunset_gif, export_tectonic_drift_gif, export_weather_gif, precip_rgb, pressure_rgb,
    shade_sunset_pixel, sst_rgb, vertical_w_rgb, weather_composite_rgb, wind_speed_rgb,
    write_animated_gif,
};
pub use import::{
    AspectFitMode, CoastSmoothCurve, CoastSmoothTarget, EARTH_HEIGHTMAP_BYTES, GrayscaleConversion,
    HeightmapAdjustments, ImageInspectInfo, ImportPreviewSource, ImportReport, MapImportKind,
    MapImportOptions, PreviewRenderMode, SourceProjection, earth_heightmap_import_options,
    import_earth_preset_terrain, import_map_bytes_to_terrain, import_map_to_terrain,
    inspect_image_bytes, inspect_image_dimensions, inspect_image_info, map_globe_uv_to_source,
};
pub use vectors::{VectorExportOptions, export_vectors_geojson, export_vectors_svg};
