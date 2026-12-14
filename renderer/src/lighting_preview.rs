//! One persistent renderer per Studio lighting session. Only a single crop is
//! requested at a time. The scene, geometry and texture caches stay warm.
use super::{Cli, MapRenderer, Scene, compute_square_bounds, render_settings};
use anyhow::{Result, ensure};
use std::io::{BufRead, Write};

pub(super) const SIDE: u32 = 512;

fn crop([x0, y0, x1, y1]: [f32; 4], u: f32, v: f32) -> [f32; 4] {
    let span = (x1 - x0).min(y1 - y0).min(45_000.);
    let start =
        |lo: f32, hi: f32, t: f32| (lo + (hi - lo) * t - span * 0.5).clamp(lo, (hi - span).max(lo));
    let x = start(x0, x1, u);
    let y = start(y0, y1, v);
    [x, y, x + span, y + span]
}

pub(super) fn run(mut cli: Cli) -> Result<()> {
    println!("@@LIGHT_STAGE@@ Opening scene");
    let scene = Scene::load_with_progress(&cli.scene, !cli.no_grass, |message| {
        println!("@@LIGHT_STAGE@@ {message}");
    })?;
    let (x0, y0, x1, y1) = compute_square_bounds(&scene, cli.bounds);
    println!("@@LIGHT_STAGE@@ Starting graphics");
    let mut renderer = MapRenderer::new(&scene, &render_settings(&cli))?;
    for line in std::io::stdin().lock().lines() {
        let ([u, v], look): ([f32; 2], crate::Appearance) = serde_json::from_str(&line?)?;
        ensure!(look.valid() && look.style.mode() == cli.style.mode(), "Invalid preview style");
        cli.look = Some(look);
        let [left, top, right, bottom] = crop([x0, y0, x1, y1], u, v);
        println!("@@LIGHT_STAGE@@ Rendering preview");
        let rgb = renderer.render_tile_rgb8(
            &scene,
            &render_settings(&cli),
            left,
            top,
            right,
            bottom,
            SIDE,
            false,
        )?;
        ensure!(
            rgb.len() == (SIDE * SIDE * 3) as usize,
            "Incomplete preview frame"
        );
        // Keep diagnostic lines out of the fixed-size binary frame.
        let mut out = std::io::stdout().lock();
        writeln!(out, "\n@@LIGHT_RGB@@ {SIDE}")?;
        out.write_all(&rgb)?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centered_crops_stay_inside_the_scene() {
        let b = [-60_000., -60_000., 60_000., 60_000.];
        assert_eq!(crop(b, 0.5, 0.5), [-22_500., -22_500., 22_500., 22_500.]);
        assert_eq!(crop(b, -0.1, 1.2), [-60_000., 15_000., -15_000., 60_000.]);
        assert_eq!(crop([0., 0., 128., 128.], 0., 1.), [0., 0., 128., 128.]);
    }
}
