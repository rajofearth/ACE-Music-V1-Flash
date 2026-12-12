//! What a models folder holds, read from the file system only.
use crate::plan::{self, Precision};
use serde::Serialize;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Inspection {
    pub path: String,
    pub exists: bool,
    /// Installed language-model precisions, as folders `lm`, `lm-int8`, ...
    pub precisions: Vec<Precision>,
    /// Precisions with a language model MLX quantized ahead of time: `lm-mlx-4bit`, ...
    pub mlx: Vec<Precision>,
    pub dit: bool,
    pub decoder: bool,
    pub drafter: bool,
    /// Enough to make a song: a language model, the DiT and the audio decoder.
    pub complete: bool,
    /// For a wanted precision: what would be loaded, and why when it is something else.
    pub loads: Option<Precision>,
    pub note: Option<String>,
}

pub fn inspect(folder: &Path, wanted: Option<Precision>) -> Inspection {
    let has = |name: &str| folder.join(name).join("config.json").is_file();
    let precisions: Vec<Precision> = Precision::ALL
        .into_iter()
        .filter(|precision| has(precision.directory()))
        .collect();
    let mlx: Vec<Precision> = Precision::ALL
        .into_iter()
        .filter(|precision| crate::fetch::mlx_folder(*precision).is_some_and(has))
        .collect();
    let decoder = has("decoder");
    let dit = has("dit");
    let (loads, note) = match wanted {
        Some(wanted) => {
            let (_, loads, note) = plan::resolve_target(folder, wanted);
            (loads, note)
        }
        None => (None, None),
    };
    Inspection {
        path: folder.to_string_lossy().into_owned(),
        exists: folder.is_dir(),
        complete: (!precisions.is_empty() || !mlx.is_empty()) && dit && decoder,
        precisions,
        mlx,
        dit,
        decoder,
        drafter: has("drafter"),
        loads,
        note,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_is_complete_with_a_language_model_the_dit_and_the_decoder() {
        let root = std::env::temp_dir().join(format!("acemusic-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let install = |name: &str| {
            std::fs::create_dir_all(root.join(name)).unwrap();
            std::fs::write(root.join(name).join("config.json"), "{}").unwrap();
        };
        assert!(!inspect(&root, None).exists);
        install("lm-int8");
        install("dit");
        let partial = inspect(&root, Some(Precision::Int8));
        assert!(partial.exists && !partial.complete && !partial.decoder);
        assert_eq!(partial.precisions, vec![Precision::Int8]);
        install("decoder");
        let complete = inspect(&root, Some(Precision::Bf16));
        assert!(complete.complete);
        // BF16 was wanted and only INT8 is installed: the substitution is reported.
        assert_eq!(complete.loads, Some(Precision::Int8));
        assert!(complete.note.unwrap().contains("loading int8 instead"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn an_mlx_language_model_completes_a_folder() {
        let root = std::env::temp_dir().join(format!("acemusic-models-mlx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for name in ["lm-mlx-4bit", "dit", "decoder"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
            std::fs::write(root.join(name).join("config.json"), "{}").unwrap();
        }
        let found = inspect(&root, None);
        assert!(found.complete && found.precisions.is_empty());
        assert_eq!(found.mlx, vec![Precision::Int4]);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
