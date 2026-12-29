use std::{
    ffi::{CStr, CString},
    ptr,
};

use fontconfig_sys::{
    FcCharSet, FcCharSetHasChar, FcConfig, FcConfigSubstitute, FcDefaultSubstitute, FcFontMatch,
    FcFontSetDestroy, FcFontSort, FcLangSetAdd, FcLangSetCreate, FcLangSetDestroy, FcMatchPattern,
    FcPattern, FcPatternAddInteger, FcPatternAddLangSet, FcPatternAddString, FcPatternCreate,
    FcPatternDestroy, FcPatternGetCharSet, FcPatternGetString, FcResultMatch,
    constants::{FC_CHARSET, FC_FAMILY, FC_LANG, FC_SLANT, FC_SLANT_ROMAN},
};
use unicode_script::Script;

const MAX_FAMILIES_PER_SCRIPT: usize = 8;

/// The families fontconfig sorts first for `family` in the language Qt uses for `script`,
/// keeping those that have the script's sample character. This is Qt's fallback order on Linux.
pub(crate) fn fallback_families(family: &str, script: Script) -> Vec<String> {
    let (Some((language, sample)), Ok(family)) =
        (qt_language_and_sample(script), CString::new(family))
    else {
        return Vec::new();
    };
    sorted_families_covering(ptr::null_mut(), &family, language, sample)
}

/// The family fontconfig matches for a `family` that isn't installed, which is the face Qt draws.
pub(crate) fn matched_family(family: &str) -> Option<String> {
    best_match_family(ptr::null_mut(), &CString::new(family).ok()?)
}

fn best_match_family(config: *mut FcConfig, family: &CStr) -> Option<String> {
    // SAFETY: `config` is null (the current configuration) or a live configuration; both
    // patterns are checked for null and destroyed once, and the family string is copied before
    // the matched pattern holding it is destroyed.
    unsafe {
        let pattern = FcPatternCreate();
        if pattern.is_null() {
            return None;
        }
        FcPatternAddString(pattern, FC_FAMILY.as_ptr(), family.as_ptr().cast());
        FcConfigSubstitute(config, pattern, FcMatchPattern);
        FcDefaultSubstitute(pattern);
        let mut result = 0;
        let font = FcFontMatch(config, pattern, &mut result);
        FcPatternDestroy(pattern);
        if font.is_null() {
            return None;
        }
        let mut name = ptr::null_mut();
        let matched = (FcPatternGetString(font, FC_FAMILY.as_ptr(), 0, &mut name) == FcResultMatch)
            .then(|| CStr::from_ptr(name.cast()).to_string_lossy().into_owned());
        FcPatternDestroy(font);
        matched
    }
}

/// Qt's `specialLanguages` in qfontconfigdatabase.cpp; Han takes the user's default language.
fn qt_language_and_sample(script: Script) -> Option<(Option<&'static CStr>, char)> {
    let (language, sample) = match script {
        Script::Greek => (Some(c"el"), 'α'),
        Script::Cyrillic => (Some(c"ru"), 'ж'),
        Script::Armenian => (Some(c"hy"), 'ա'),
        Script::Hebrew => (Some(c"he"), 'א'),
        Script::Arabic => (Some(c"ar"), 'ا'),
        Script::Syriac => (Some(c"syr"), 'ܐ'),
        Script::Thaana => (Some(c"dv"), 'ހ'),
        Script::Devanagari => (Some(c"hi"), 'क'),
        Script::Bengali => (Some(c"bn"), 'ক'),
        Script::Gurmukhi => (Some(c"pa"), 'ਕ'),
        Script::Gujarati => (Some(c"gu"), 'ક'),
        Script::Oriya => (Some(c"or"), 'କ'),
        Script::Tamil => (Some(c"ta"), 'க'),
        Script::Telugu => (Some(c"te"), 'క'),
        Script::Kannada => (Some(c"kn"), 'ಕ'),
        Script::Malayalam => (Some(c"ml"), 'ക'),
        Script::Sinhala => (Some(c"si"), 'ක'),
        Script::Thai => (Some(c"th"), 'ก'),
        Script::Lao => (Some(c"lo"), 'ກ'),
        Script::Tibetan => (Some(c"bo"), 'ཀ'),
        Script::Myanmar => (Some(c"my"), 'က'),
        Script::Georgian => (Some(c"ka"), 'ა'),
        Script::Hangul => (Some(c"ko"), '가'),
        Script::Ethiopic => (Some(c"am"), 'አ'),
        Script::Khmer => (Some(c"km"), 'ក'),
        Script::Mongolian => (Some(c"mn"), 'ᠠ'),
        Script::Hiragana => (Some(c"ja"), 'あ'),
        Script::Katakana => (Some(c"ja"), 'ア'),
        Script::Bopomofo => (Some(c"zh-TW"), 'ㄅ'),
        Script::Han => (None, '一'),
        _ => return None,
    };
    Some((language, sample))
}

fn sorted_families_covering(
    config: *mut FcConfig,
    family: &CStr,
    language: Option<&CStr>,
    sample: char,
) -> Vec<String> {
    let mut families = Vec::new();
    // SAFETY: `config` is null (the current configuration) or a live configuration; every
    // pointer from fontconfig is checked for null and destroyed once, and strings read from a
    // pattern are copied before the font set holding them is destroyed.
    unsafe {
        let pattern = FcPatternCreate();
        if pattern.is_null() {
            return families;
        }
        FcPatternAddString(pattern, FC_FAMILY.as_ptr(), family.as_ptr().cast());
        FcPatternAddInteger(pattern, FC_SLANT.as_ptr(), FC_SLANT_ROMAN);
        if let Some(language) = language {
            let languages = FcLangSetCreate();
            if !languages.is_null() {
                FcLangSetAdd(languages, language.as_ptr().cast());
                FcPatternAddLangSet(pattern, FC_LANG.as_ptr(), languages);
                FcLangSetDestroy(languages);
            }
        }
        FcConfigSubstitute(config, pattern, FcMatchPattern);
        FcDefaultSubstitute(pattern);
        let mut result = 0;
        let fonts = FcFontSort(config, pattern, 0, ptr::null_mut(), &mut result);
        FcPatternDestroy(pattern);
        if fonts.is_null() {
            return families;
        }
        let count = usize::try_from((*fonts).nfont).unwrap_or(0);
        for index in 0..count {
            let font: *mut FcPattern = *(*fonts).fonts.add(index);
            let mut charset: *mut FcCharSet = ptr::null_mut();
            if FcPatternGetCharSet(font, FC_CHARSET.as_ptr(), 0, &mut charset) != FcResultMatch
                || FcCharSetHasChar(charset, u32::from(sample)) == 0
            {
                continue;
            }
            let mut family = ptr::null_mut();
            if FcPatternGetString(font, FC_FAMILY.as_ptr(), 0, &mut family) != FcResultMatch {
                continue;
            }
            let family = CStr::from_ptr(family.cast()).to_string_lossy().into_owned();
            if !families.contains(&family) {
                families.push(family);
                if families.len() == MAX_FAMILIES_PER_SCRIPT {
                    break;
                }
            }
        }
        FcFontSetDestroy(fonts);
    }
    families
}

#[cfg(test)]
mod tests {
    use super::*;
    use fontconfig_sys::{FcConfigAppFontAddDir, FcConfigCreate, FcConfigDestroy};

    #[test]
    fn fallback_families_cover_the_script_in_fontconfig_order() {
        let test_fonts = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../gpui-0.3.0/test_fonts"
        ))
        .unwrap();
        // SAFETY: the configuration is created, filled from a valid directory path and
        // destroyed after its last use.
        let families = unsafe {
            let config = FcConfigCreate();
            assert!(!config.is_null());
            assert_ne!(FcConfigAppFontAddDir(config, test_fonts.as_ptr().cast()), 0);
            let families = [Script::Hebrew, Script::Arabic, Script::Thai].map(|script| {
                let (language, sample) = qt_language_and_sample(script).unwrap();
                sorted_families_covering(config, c"sans-serif", language, sample)
            });
            FcConfigDestroy(config);
            families
        };
        assert_eq!(
            families,
            [
                vec!["Noto Sans Hebrew".to_string(), "GpuiTestHebrew".to_string()],
                vec!["Noto Sans Arabic".to_string()],
                Vec::<String>::new()
            ]
        );
    }

    #[test]
    fn a_missing_family_matches_an_installed_one() {
        let test_fonts = CString::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../gpui-0.3.0/test_fonts"
        ))
        .unwrap();
        // SAFETY: the configuration is created, filled from a valid directory path and
        // destroyed after its last use.
        let (missing, installed) = unsafe {
            let config = FcConfigCreate();
            assert!(!config.is_null());
            assert_ne!(FcConfigAppFontAddDir(config, test_fonts.as_ptr().cast()), 0);
            let matched = (
                best_match_family(config, c"No Such Family"),
                best_match_family(config, c"GpuiTestHebrew"),
            );
            FcConfigDestroy(config);
            matched
        };
        assert!(missing.is_some_and(|family| family != "No Such Family"));
        assert_eq!(installed.as_deref(), Some("GpuiTestHebrew"));
    }
}
