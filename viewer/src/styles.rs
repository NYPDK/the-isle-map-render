//! Small, portable appearance presets. Output paths, scene and device stay local.
use crate::appearance::Appearance;
use anyhow::{Context, Result, ensure};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct StyleLibrary {
    dir: PathBuf,
    pub entries: Vec<(String, Appearance)>,
    pub draft: String,
    pub selected: Option<String>,
    pub message: Option<Result<String, String>>,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= 40
        && name
            .chars()
            .all(|c| c.is_alphanumeric() || " -_".contains(c))
}

impl StyleLibrary {
    pub fn load(root: &Path) -> Self {
        let dir = root.join("styles");
        let mut entries = Vec::new();
        let mut invalid = 0;
        if let Ok(files) = fs::read_dir(&dir) {
            for file in files.flatten() {
                let filename = file.file_name();
                let Some(name) = filename
                    .to_str()
                    .and_then(|n| n.strip_prefix("style-"))
                    .and_then(|n| n.strip_suffix(".json"))
                else {
                    continue;
                };
                if !file.file_type().is_ok_and(|t| t.is_file()) {
                    continue;
                }
                let look = (valid_name(name) && file.metadata().is_ok_and(|m| m.len() <= 16_384))
                    .then(|| fs::read_to_string(file.path()).ok())
                    .flatten()
                    .and_then(|s| Appearance::parse(&s).ok());
                if let Some(look) = look {
                    entries.push((name.to_owned(), look));
                } else {
                    invalid += 1;
                }
            }
        }
        entries.sort_by_key(|(name, _)| name.to_lowercase());
        Self {
            dir,
            entries,
            draft: String::new(),
            selected: None,
            message: (invalid > 0)
                .then(|| Err(format!("Skipped {invalid} unreadable style files."))),
        }
    }

    pub fn save(&mut self, look: Appearance) -> Result<String> {
        let name = self.draft.trim().to_string();
        ensure!(
            valid_name(&name),
            "Use 1 to 40 letters, numbers, spaces, dashes or underscores."
        );
        ensure!(look.valid(), "Check the lighting and color values.");
        let key = name.to_lowercase();
        ensure!(
            !self.entries.iter().any(|(n, _)| n.to_lowercase() == key),
            "That name is taken. Choose a new name."
        );
        fs::create_dir_all(&self.dir).context("Could not create the styles folder")?;
        let path = self.dir.join(format!("style-{name}.json"));
        let json = serde_json::to_vec_pretty(&look)?;
        let mut output = fs::File::create_new(path).context("Could not create a new style file")?;
        output
            .write_all(&json)
            .context("Could not write the style file")?;
        self.entries.push((name.clone(), look));
        self.entries.sort_by_key(|(name, _)| name.to_lowercase());
        self.draft.clear();
        self.selected = Some(name.clone());
        Ok(format!("Saved {name} in the Style menu."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::appearance::{LightingPreset, RenderStyle};

    #[test]
    fn saved_styles_round_trip_and_protect_other_files() -> Result<()> {
        let root = std::env::temp_dir().join(format!("studio-styles-{}", std::process::id()));
        fs::create_dir(&root)?;
        let mut lib = StyleLibrary::load(&root);
        let mut look = Appearance::new(RenderStyle::Poster, LightingPreset::Moonlight);
        look.light.mist = 0.23;
        look.grade.palette[1] = [61, 109, 191];
        for name in ["../test", "bad:name", "   ", "a/b"] {
            lib.draft = name.into();
            assert!(lib.save(look).is_err());
        }
        lib.draft = "Harbor lights".into();
        lib.save(look)?;
        lib.draft = "harbor LIGHTS".into();
        assert!(lib.save(Appearance::default()).is_err());
        fs::write(lib.dir.join("style-unfinished.json"), b"{")?;
        let loaded = StyleLibrary::load(&root);
        assert_eq!(loaded.entries, vec![("Harbor lights".into(), look)]);
        assert!(matches!(loaded.message, Some(Err(_))));
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
