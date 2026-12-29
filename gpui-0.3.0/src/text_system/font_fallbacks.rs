use std::sync::Arc;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The fallback fonts that can be configured for a given font.
/// Fallback fonts family names are stored here.
#[derive(Default, Clone, Eq, PartialEq, Hash, Debug, Deserialize, Serialize, JsonSchema)]
pub struct FontFallbacks(pub Arc<Vec<String>>);

impl FontFallbacks {
    /// Get the fallback fonts family names
    pub fn fallback_list(&self) -> &[String] {
        self.0.as_slice()
    }

    /// Create a font fallback from a list of strings
    pub fn from_fonts(fonts: Vec<String>) -> Self {
        FontFallbacks(Arc::new(fonts))
    }

    /// The explicit families, then the default ones not named yet. `None` when there are none.
    pub fn merge(explicit: Option<&Self>, defaults: Option<&Self>) -> Option<Self> {
        let mut merged = Vec::new();
        for list in [explicit, defaults].into_iter().flatten() {
            for family in list.fallback_list() {
                if !merged.iter().any(|existing| existing == family) {
                    merged.push(family.clone());
                }
            }
        }
        (!merged.is_empty()).then(|| Self::from_fonts(merged))
    }
}
