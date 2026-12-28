//! Spanish text preprocessing for Pocket TTS. Port of the Android app's
//! `PocketEngine.preprocessForPocket` + `PocketLanguageText` (es) +
//! `PocketSymbols`. The pipeline is modular: each step can be improved later
//! without touching inference.
//!
//! Steps, in the order the Android engine applies them:
//!  1. Language preparation (`prepare`): number normalization (ICU-free Rust
//!     implementation), bundle character replacements, symbol normalization.
//!  2. Smart-punctuation folding to ASCII (the vocab has only straight pieces).
//!  3. Line breaks â†’ sentence pauses.
//!  4. Whitespace collapse; optional `;`â†’`,`; capitalize first letter;
//!     append terminal `.`; short-input padding.

use std::collections::BTreeMap;

use super::bundle::PocketBundle;

/// Full per-chunk preparation, matching `preprocessForPocket`.
pub fn prepare_chunk(raw: &str, bundle: &PocketBundle) -> String {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return s;
    }
    // Language pass first (numbers, rewrites, symbols), before the fold that
    // would turn the en dash the rewrites map to a comma into a hyphen.
    s = language_prepare(&s, &bundle.replace_characters);
    if s.is_empty() {
        return s;
    }
    // Fold smart punctuation to ASCII BEFORE tokenizing.
    s = normalize_smart_punctuation(&s);
    // Line breaks read as sentence pauses.
    s = apply_line_breaks(&s);
    // Collapse remaining whitespace runs to single spaces.
    s = collapse_whitespace(&s);
    if bundle.remove_semicolons {
        s = s.replace(';', ",");
    }
    if bundle.capitalize_first_letter {
        if let Some(first) = s.chars().next() {
            s = first.to_uppercase().collect::<String>() + &s[first.len_utf8()..];
        }
    }
    if bundle.append_terminal_punctuation {
        if let Some(last) = s.chars().last() {
            if last.is_alphanumeric() {
                s.push('.');
            }
        }
    }
    if bundle.pad_with_spaces_for_short_inputs {
        let word_count = s.split(' ').filter(|w| !w.is_empty()).count();
        if word_count < 5 {
            s = format!("        {s}");
        }
    }
    s
}

/// The language-specific pass before chunking (`PocketLanguageText.prepare`
/// for non-hi/ja languages): numbers to words, then Kyutai's character
/// rewrites, then a word for each symbol the tokenizer has no piece for.
fn language_prepare(text: &str, replace_characters: &BTreeMap<char, String>) -> String {
    let expanded = expand_numbers(text);
    let replaced = apply_character_replacements(&expanded, replace_characters);
    symbol_words(&replaced)
}

/// Upstream `prepare_text_prompt`'s rewrite step: each mapped character
/// becomes its replacement (`""` deletes it), then a sentence mark left next
/// to a comma, colon or semicolon keeps only the mark.
fn apply_character_replacements(text: &str, map: &BTreeMap<char, String>) -> String {
    if map.is_empty() {
        return text.to_string();
    }
    let mut sb = String::with_capacity(text.len());
    for ch in text.chars() {
        match map.get(&ch) {
            Some(replacement) => sb.push_str(replacement),
            None => sb.push(ch),
        }
    }
    // MARK_THEN_WEAK: `([.!?â€¦])\s*[,;:]` â†’ `$1`
    let mut out = String::with_capacity(sb.len());
    let chars: Vec<char> = sb.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if matches!(chars[i], '.' | '!' | '?' | '\u{2026}') {
            // Look ahead past whitespace for a weak mark.
            let mut j = i + 1;
            while j < chars.len() && (chars[j] == ' ' || chars[j] == '\t') {
                j += 1;
            }
            if j < chars.len() && matches!(chars[j], ',' | ';' | ':') {
                out.push(chars[i]);
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Words for the symbols none of the language tokenizers has a piece for
/// (`PocketSymbols.words`, es table). Numbers with a symbol are read by
/// `expand_numbers` first; this catches the rest.
fn symbol_words(text: &str) -> String {
    const WORDS: &[(&str, &str)] = &[
        ("%", "por ciento"),
        ("\u{20AC}", "euros"),
        ("$", "d\u{00F3}lares"),
        ("\u{00A3}", "libras"),
        ("\u{00B0}", "grados"),
        ("+", "m\u{00E1}s"),
        ("&", "y"),
        ("@", "arroba"),
    ];
    const DROPPED: &[char] = &['#', '<', '>'];
    const INDICATORS: &[char] = &['\u{00BA}', '\u{00AA}'];
    if !text
        .chars()
        .any(|c| WORDS.iter().any(|(s, _)| *s == c.to_string()) || DROPPED.contains(&c) || INDICATORS.contains(&c))
    {
        return text.to_string();
    }
    // "Â°C" and "Â°F" after the numbers: the scale letter goes with the word.
    // DEGREE_SCALE: `\s?Â°\s?([CF])(?!\p{L})` â†’ " grados[Fahrenheit ]"
    let chars: Vec<char> = text.chars().collect();
    let mut intermediate = String::with_capacity(text.len() + 16);
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\u{00B0}' {
            // Optional leading space consumed with the degree.
            let mut j = i + 1;
            while j < chars.len() && chars[j] == ' ' {
                j += 1;
            }
            if j < chars.len() && matches!(chars[j], 'C' | 'F') {
                let next = chars.get(j + 1);
                if next.is_none_or(|c| !c.is_alphabetic()) {
                    intermediate.push_str(" grados");
                    if chars[j] == 'F' {
                        intermediate.push_str(" Fahrenheit ");
                    } else {
                        intermediate.push(' ');
                    }
                    i = j + 1;
                    continue;
                }
            }
        }
        let ch = chars[i];
        if INDICATORS.contains(&ch) {
            // dropped (ordinal markers left after ordinals are handled)
        } else if DROPPED.contains(&ch) {
            intermediate.push(' ');
        } else if let Some((_, word)) = WORDS.iter().find(|(s, _)| *s == ch.to_string()) {
            intermediate.push(' ');
            intermediate.push_str(word);
            intermediate.push(' ');
        } else {
            intermediate.push(ch);
        }
        i += 1;
    }
    // SPACES: `[ \t]{2,}` â†’ " "; SPACE_BEFORE_MARK: ` ([.,;:!?â€¦])` â†’ `$1`
    let collapsed = collapse_spaces(&intermediate);
    let trimmed = trim_marks(&collapsed);
    trimmed.trim_matches(' ').to_string()
}

fn collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_run = false;
    for ch in text.chars() {
        if ch == ' ' || ch == '\t' {
            if !in_run {
                out.push(' ');
                in_run = true;
            }
        } else {
            in_run = false;
            out.push(ch);
        }
    }
    out
}

fn trim_marks(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == ' ' && i + 1 < chars.len() && matches!(chars[i + 1], '.' | ',' | ';' | ':' | '!' | '?' | '\u{2026}')
        {
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// Number normalization
// ---------------------------------------------------------------------------

/// ICU-free Spanish number/symbol expansion. Covers the patterns the Android
/// `PocketNumbers.expand` handles for `es`: dates, clock times, ordinals,
/// prices, temperatures, decimals, percent, and plain integers. Decimal
/// digits ("3,14") are spelled digit by digit where CLDR would spell the
/// whole value; that is a known, documented limitation (see README notes).
fn expand_numbers(text: &str) -> String {
    if !text.chars().any(|c| c.is_ascii_digit()) {
        return text.to_string();
    }
    let mut s = text.to_string();
    s = expand_dates(&s);
    s = expand_clocks(&s);
    s = expand_ordinals(&s);
    // Digits against letters split off ("MP3", "A4"): LETTER_DIGIT.
    s = split_letter_digit(&s);
    s = expand_minus(&s);
    s = expand_prices(&s);
    s = expand_degrees(&s);
    s = expand_percent(&s);
    s = expand_plain_numbers(&s);
    s
}

fn expand_dates(text: &str) -> String {
    // DATE: (?<![0-9.,/-])([0-9]{1,2})([./-])([0-9]{1,2})\2([0-9]{4}|[0-9]{2})(?![0-9]|[.,][0-9])
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some(replacement) = try_match_date(&chars, i) {
            out.push_str(&replacement.text);
            i = replacement.end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    // DAY_MONTH: (?<![0-9.,/-])([0-9]{1,2})/([0-9]{2})(?![0-9]|[.,/-][0-9])
    let chars2: Vec<char> = out.chars().collect();
    let mut out2 = String::with_capacity(out.len());
    let mut i = 0;
    while i < chars2.len() {
        if let Some(replacement) = try_match_day_month(&chars2, i) {
            out2.push_str(&replacement.text);
            i = replacement.end;
            continue;
        }
        out2.push(chars2[i]);
        i += 1;
    }
    out2
}

struct Matched {
    text: String,
    end: usize,
}

const MONTHS_ES: [&str; 12] = [
    "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre",
];

fn try_match_date(chars: &[char], start: usize) -> Option<Matched> {
    // Lookbehind: not preceded by digit/.,/-
    if start > 0 && matches!(chars[start - 1], '0'..='9' | '.' | ',' | '/' | '-') {
        return None;
    }
    let mut i = start;
    let day = read_digits(chars, &mut i)?;
    if day.len() > 2 || day.is_empty() {
        return None;
    }
    let sep = *chars.get(i)?;
    if !matches!(sep, '.' | '/' | '-') {
        return None;
    }
    i += 1;
    let month = read_digits(chars, &mut i)?;
    if month.len() > 2 || month.is_empty() {
        return None;
    }
    if chars.get(i) != Some(&sep) {
        return None;
    }
    i += 1;
    let year_start = i;
    let year = read_digits(chars, &mut i)?;
    if !(year.len() == 4 || year.len() == 2) {
        return None;
    }
    let _ = year_start;
    // Lookahead: not followed by digit or .digit / ,digit
    if let Some(&c) = chars.get(i) {
        if c.is_ascii_digit() {
            return None;
        }
        if matches!(c, '.' | ',') && matches!(chars.get(i + 1), Some('0'..='9')) {
            return None;
        }
    }
    let d: u32 = day.parse().ok()?;
    let mo: u32 = month.parse().ok()?;
    if !(1..=31).contains(&d) || !(1..=12).contains(&mo) {
        return None;
    }
    let year_str = &text_slice(chars, year_start, i);
    let words = format!(
        "{} de {} de {}",
        cardinal_es(d as u64),
        MONTHS_ES[(mo - 1) as usize],
        cardinal_es(year_str.parse().ok()?)
    );
    Some(Matched { text: words, end: i })
}

fn try_match_day_month(chars: &[char], start: usize) -> Option<Matched> {
    if start > 0 && matches!(chars[start - 1], '0'..='9' | '.' | ',' | '/' | '-') {
        return None;
    }
    let mut i = start;
    let day = read_digits(chars, &mut i)?;
    if day.len() > 2 || day.is_empty() {
        return None;
    }
    if *chars.get(i)? != '/' {
        return None;
    }
    i += 1;
    let month = read_digits(chars, &mut i)?;
    if month.len() != 2 {
        return None;
    }
    // Lookahead: not followed by digit or .,-/ digit
    if let Some(&c) = chars.get(i) {
        if c.is_ascii_digit() || matches!(c, '.' | ',' | '/' | '-') && matches!(chars.get(i + 1), Some('0'..='9')) {
            return None;
        }
    }
    let d: u32 = day.parse().ok()?;
    let mo: u32 = month.parse().ok()?;
    // A yearless date has a zero-padded part or a day past 12.
    if d < 13 && !day.starts_with('0') && !month.starts_with('0') {
        return None;
    }
    if !(1..=31).contains(&d) || !(1..=12).contains(&mo) {
        return None;
    }
    let words = format!("{} de {}", cardinal_es(d as u64), MONTHS_ES[(mo - 1) as usize]);
    Some(Matched { text: words, end: i })
}

fn expand_clocks(text: &str) -> String {
    // CLOCK_OR_DOT for es: (?<![0-9.,])([0-9]{1,2})(?:[:.]([0-9]{2})|h([0-9]{2}))(?![0-9]|[.,][0-9]|\p{L})
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some(m) = try_match_clock(&chars, i) {
            out.push_str(&m.text);
            i = m.end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn try_match_clock(chars: &[char], start: usize) -> Option<Matched> {
    if start > 0 && matches!(chars[start - 1], '0'..='9' | '.' | ',') {
        return None;
    }
    let mut i = start;
    let hour = read_digits(chars, &mut i)?;
    if hour.len() > 2 || hour.is_empty() {
        return None;
    }
    let h: u32 = hour.parse().ok()?;
    if h > 23 {
        return None;
    }
    let minutes_word = if matches!(chars.get(i), Some(':') | Some('.')) {
        let sep = chars[i];
        i += 1;
        let min = read_digits(chars, &mut i)?;
        if min.len() != 2 {
            return None;
        }
        let m: u32 = min.parse().ok()?;
        if m > 59 {
            return None;
        }
        // Dotted time is a clock only next to a time word; otherwise leave it.
        if sep == '.' && !dot_is_clock(chars, start, i) {
            return None;
        }
        // Lookahead
        if let Some(&c) = chars.get(i) {
            if c.is_ascii_digit() || (matches!(c, '.' | ',') && matches!(chars.get(i + 1), Some('0'..='9'))) || c.is_alphabetic()
            {
                return None;
            }
        }
        if m == 0 {
            String::new()
        } else {
            format!(" y {}", cardinal_es(m as u64))
        }
    } else if matches!(chars.get(i), Some('h') | Some('H')) {
        i += 1;
        let min = read_digits(chars, &mut i)?;
        if min.len() != 2 {
            return None;
        }
        let m: u32 = min.parse().ok()?;
        if m > 59 {
            return None;
        }
        if let Some(&c) = chars.get(i) {
            if c.is_ascii_digit() || c.is_alphabetic() {
                return None;
            }
        }
        if m == 0 {
            String::new()
        } else {
            format!(" y {}", cardinal_es(m as u64))
        }
    } else {
        return None;
    };
    Some(Matched { text: format!("{}{}", cardinal_es(h as u64), minutes_word), end: i })
}

/// es dot-clock context: a dotted "10.30" is a time only next to a time word
/// (dotClockBefore/dotClockAfter) and never as a price or percentage.
fn dot_is_clock(chars: &[char], start: usize, end: usize) -> bool {
    const BEFORE: &[&str] = &["las", "la", "desde", "hasta", "hacia", "sobre"];
    const AFTER: &[&str] = &["h", "hs", "hrs", "horas"];
    let before: String = chars[..start]
        .iter()
        .rev()
        .take_while(|c| !c.is_whitespace())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    let before_lower = before.to_lowercase();
    if before_lower.ends_with('\u{20AC}') || before_lower.ends_with('$') || before_lower.ends_with('\u{00A3}') {
        return false;
    }
    // Not a time when % Â° â‚¬ $ Â£ follows immediately.
    let after_chars: Vec<char> = chars[end..].iter().copied().take_while(|c| *c != ' ').collect();
    if after_chars.first().is_some_and(|c| matches!(c, '%' | '\u{00B0}' | '\u{20AC}' | '$' | '\u{00A3}')) {
        return false;
    }
    let after_word: String = chars[end..]
        .iter()
        .skip_while(|c| **c == ' ')
        .take_while(|c| c.is_alphabetic())
        .collect();
    let after_lower = after_word.to_lowercase();
    BEFORE.contains(&before_lower.as_str()) || AFTER.contains(&after_lower.as_str())
}

fn expand_ordinals(text: &str) -> String {
    // INDICATOR: (?<![0-9])([0-9]+)\.?([ÂºÂª])
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if !(i > 0 && chars[i - 1].is_ascii_digit()) {
            let mut j = i;
            if let Some(digits) = read_digits(&chars, &mut j) {
                let mut k = j;
                if chars.get(k) == Some(&'.') {
                    k += 1;
                }
                if matches!(chars.get(k), Some('\u{00BA}') | Some('\u{00AA}')) {
                    if let Ok(n) = digits.parse::<u64>() {
                        let feminine = chars[k] == '\u{00AA}';
                        out.push_str(&ordinal_es(n, feminine));
                        i = k + 1;
                        continue;
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn split_letter_digit(text: &str) -> String {
    // (?<=\p{L})(?=[0-9])|(?<=[0-9])(?=\p{L}) â†’ " "
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 4);
    for i in 0..chars.len() {
        let prev_alpha = i > 0 && chars[i - 1].is_alphabetic();
        let cur_digit = chars[i].is_ascii_digit();
        let next_alpha = i + 1 < chars.len() && chars[i + 1].is_alphabetic();
        let cur_alpha = chars[i].is_alphabetic();
        let next_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
        if (prev_alpha && cur_digit) || (cur_alpha && next_digit) {
            out.push(' ');
        }
        out.push(chars[i]);
        let _ = next_alpha;
        let _ = cur_digit;
    }
    collapse_spaces(&out)
}

fn expand_minus(text: &str) -> String {
    // MINUS: (?<![\p{L}0-9.,])[-âˆ’](?=[0-9]) â†’ "menos "
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let prev_ok = i == 0
            || !(chars[i - 1].is_alphabetic()
                || chars[i - 1].is_ascii_digit()
                || matches!(chars[i - 1], '.' | ','));
        if prev_ok && matches!(chars[i], '-' | '\u{2212}') && matches!(chars.get(i + 1), Some('0'..='9')) {
            out.push_str("menos ");
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn expand_prices(text: &str) -> String {
    // moneyAfter: (?<![0-9.,])(num)(?![0-9]|[.,][0-9])\s?(â‚¬|$|Â£)
    // moneyBefore: (â‚¬|$|Â£)\s?(num)(?![0-9]|[.,][0-9])
    let mut s = money_after(text);
    s = money_before(&s);
    s
}

fn num_pattern_at(chars: &[char], start: usize) -> Option<(usize, String)> {
    // Matches [0-9]{1,3}(?:[. \u{00A0}\u{202F}][0-9]{3})+(?:,[0-9]+)?|[0-9]+(?:[.,][0-9]+)?
    // with lookarounds (?<![0-9.,]) ... (?![0-9]|[.,][0-9]). Returns end index and raw text.
    if start > 0 && matches!(chars[start - 1], '0'..='9' | '.' | ',') {
        return None;
    }
    let mut i = start;
    // Try grouped thousands first.
    let mut j = i;
    let mut first_group = String::new();
    while j < chars.len() && chars[j].is_ascii_digit() && first_group.len() < 3 {
        first_group.push(chars[j]);
        j += 1;
    }
    if first_group.is_empty() || first_group.len() > 3 {
        return None;
    }
    let mut matched_grouped = false;
    let mut end = j;
    while end < chars.len() {
        let sep = chars[end];
        if !matches!(sep, '.' | ' ' | '\u{00A0}' | '\u{202F}') {
            break;
        }
        let mut k = end + 1;
        let mut group = String::new();
        while k < chars.len() && chars[k].is_ascii_digit() && group.len() < 3 {
            group.push(chars[k]);
            k += 1;
        }
        if group.len() != 3 {
            break;
        }
        matched_grouped = true;
        end = k;
    }
    if matched_grouped {
        // Optional decimal part.
        if end < chars.len() && chars[end] == ',' {
            let mut k = end + 1;
            let mut frac = String::new();
            while k < chars.len() && chars[k].is_ascii_digit() {
                frac.push(chars[k]);
                k += 1;
            }
            if !frac.is_empty() {
                end = k;
            }
        }
        // Lookahead.
        if end < chars.len() {
            if chars[end].is_ascii_digit() {
                return None;
            }
            if matches!(chars[end], '.' | ',') && matches!(chars.get(end + 1), Some('0'..='9')) {
                return None;
            }
        }
        let raw: String = chars[start..end].iter().collect();
        return Some((end, raw));
    }
    // Plain number: [0-9]+(?:[.,][0-9]+)?
    i = start;
    let mut int_part = String::new();
    while i < chars.len() && chars[i].is_ascii_digit() {
        int_part.push(chars[i]);
        i += 1;
    }
    if int_part.is_empty() {
        return None;
    }
    let mut end = i;
    if i < chars.len() && matches!(chars[i], '.' | ',') {
        let mut k = i + 1;
        let mut frac = String::new();
        while k < chars.len() && chars[k].is_ascii_digit() {
            frac.push(chars[k]);
            k += 1;
        }
        if !frac.is_empty() {
            end = k;
        }
    }
    if end < chars.len() {
        if chars[end].is_ascii_digit() {
            return None;
        }
        if matches!(chars[end], '.' | ',') && matches!(chars.get(end + 1), Some('0'..='9')) {
            return None;
        }
    }
    let raw: String = chars[start..end].iter().collect();
    Some((end, raw))
}

fn money_after(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some((end, raw)) = num_pattern_at(&chars, i) {
            // Look for an optional space then a currency symbol.
            let mut j = end;
            while j < chars.len() && chars[j] == ' ' {
                j += 1;
            }
            if let Some(&symbol) = chars.get(j) {
                if matches!(symbol, '\u{20AC}' | '$' | '\u{00A3}') {
                    out.push_str(&money_words(&raw, symbol));
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn money_before(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if matches!(chars[i], '\u{20AC}' | '$' | '\u{00A3}') {
            let mut j = i + 1;
            while j < chars.len() && chars[j] == ' ' {
                j += 1;
            }
            if let Some((end, raw)) = num_pattern_at(&chars, j) {
                let glued = i > 0 && chars[i - 1].is_alphabetic();
                if glued {
                    out.push(' ');
                }
                out.push_str(&money_words(&raw, chars[i]));
                i = end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// "12,50" + â‚¬ â†’ "doce euros con cincuenta"; "1" + â‚¬ â†’ "un euro".
fn money_words(raw: &str, symbol: char) -> String {
    let (whole, frac) = split_number(raw);
    let unit_one = match symbol {
        '\u{20AC}' => "un euro",
        '$' => "un d\u{00F3}lar",
        _ => "una libra",
    };
    let unit_many = match symbol {
        '\u{20AC}' => "euros",
        '$' => "d\u{00F3}lares",
        _ => "libras",
    };
    let cents = frac.and_then(|f| {
        let padded = format!("{f}0");
        padded[..2].parse::<u32>().ok()
    }).filter(|c| *c > 0);
    let amount = if whole == "1" {
        unit_one.to_string()
    } else {
        format!("{} {}", spell_digits(&whole), unit_many)
    };
    match cents {
        Some(c) => format!("{amount} con {}", cardinal_es(c as u64)),
        None => amount,
    }
}

fn expand_degrees(text: &str) -> String {
    // degree: (?<![0-9.,\p{L}-])(num)(?![0-9]|[.,][0-9])\s?Â°\s?([CF](?!\p{L}))?
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let prev_ok = i == 0
            || !(chars[i - 1].is_ascii_digit()
                || matches!(chars[i - 1], '.' | ',' | '-')
                || chars[i - 1].is_alphabetic());
        if prev_ok {
            if let Some((end, raw)) = num_pattern_at(&chars, i) {
                let mut j = end;
                while j < chars.len() && chars[j] == ' ' {
                    j += 1;
                }
                if chars.get(j) == Some(&'\u{00B0}') {
                    let mut k = j + 1;
                    while k < chars.len() && chars[k] == ' ' {
                        k += 1;
                    }
                    let scale = if matches!(chars.get(k), Some('C') | Some('F')) {
                        let next = chars.get(k + 1);
                        if next.is_none_or(|c| !c.is_alphabetic()) {
                            Some(chars[k])
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(scale_char) = scale {
                        let amount = if raw == "1" {
                            "un grado".to_string()
                        } else {
                            format!("{} grados", number_words(&raw))
                        };
                        let mut replacement = amount;
                        if scale_char == 'F' {
                            replacement.push_str(" Fahrenheit");
                        }
                        out.push_str(&replacement);
                        i = k + 1;
                        continue;
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn expand_percent(text: &str) -> String {
    // percent: (?<![0-9.,])(num)(?![0-9]|[.,][0-9])\s?%
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some((end, raw)) = num_pattern_at(&chars, i) {
            let mut j = end;
            while j < chars.len() && chars[j] == ' ' {
                j += 1;
            }
            if chars.get(j) == Some(&'%') {
                out.push_str(&format!("{} por ciento", number_words(&raw)));
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn expand_plain_numbers(text: &str) -> String {
    // INTEGER: [0-9]+ â†’ spellDigits (long/zero-led read digit by digit).
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let mut j = i;
            let digits = read_digits(&chars, &mut j).unwrap_or_default();
            out.push_str(&spell_digits(&digits));
            i = j;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Whole digits and decimal digits as written: "1.234,56" → grouping dropped.
fn split_number(raw: &str) -> (String, Option<String>) {
    let grouped = raw.split(',').next().is_some_and(has_group_tail);
    let mark = if grouped { raw.find(',') } else { raw.find([',', '.']) };
    let whole: String = match mark {
        Some(m) => raw[..m].chars().filter(|c| c.is_ascii_digit()).collect(),
        None => raw.chars().filter(|c| c.is_ascii_digit()).collect(),
    };
    let frac = mark.and_then(|m| {
        let f: String = raw[m + 1..].chars().filter(|c| c.is_ascii_digit()).collect();
        (!f.is_empty()).then_some(f)
    });
    (whole, frac)
}

/// `[0-9][. \u{00A0}\u{202F}][0-9]{3}$` — thousands-grouped tail.
fn has_group_tail(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    chars.len() >= 5
        && chars[chars.len() - 5].is_ascii_digit()
        && matches!(chars[chars.len() - 4], '.' | ' ' | '\u{00A0}' | '\u{202F}')
        && chars[chars.len() - 3..].iter().all(|c| c.is_ascii_digit())
}

/// A whole number as words; a long or zero-led string digit by digit.
fn spell_digits(digits: &str) -> String {
    const MAX_CARDINAL_DIGITS: usize = 9;
    if digits.len() > MAX_CARDINAL_DIGITS || (digits.len() > 1 && digits.starts_with('0')) {
        digits
            .chars()
            .map(|c| cardinal_es(c.to_digit(10).unwrap_or(0) as u64))
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        match digits.parse::<u64>() {
            Ok(n) => cardinal_es(n),
            Err(_) => digits.to_string(),
        }
    }
}

/// A number as written (possibly decimal) as words.
fn number_words(raw: &str) -> String {
    let (whole, frac) = split_number(raw);
    let whole_words = spell_digits(&whole);
    match frac {
        None => whole_words,
        Some(frac) => {
            if frac.starts_with('0') {
                let parts: Vec<String> = frac
                    .chars()
                    .map(|c| cardinal_es(c.to_digit(10).unwrap_or(0) as u64))
                    .collect();
                format!("{whole_words} coma {}", parts.join(" "))
            } else {
                format!("{whole_words} coma {}", spell_digits(&frac))
            }
        }
    }
}

fn read_digits(chars: &[char], i: &mut usize) -> Option<String> {
    let start = *i;
    while *i < chars.len() && chars[*i].is_ascii_digit() {
        *i += 1;
    }
    if *i == start {
        None
    } else {
        Some(chars[start..*i].iter().collect())
    }
}

fn text_slice(chars: &[char], start: usize, end: usize) -> String {
    chars[start..end].iter().collect()
}

/// Cardinal numbers 0..999_999_999 in Spanish (CLDR cardinal-masculine
/// spelling, the rule set ICU uses for es). Beyond that, digits.
pub fn cardinal_es(n: u64) -> String {
    if n >= 1_000_000_000 {
        return n.to_string();
    }
    thousand_group_es(n)
}

fn thousand_group_es(n: u64) -> String {
    if n == 0 {
        return "cero".into();
    }
    if n < 100 {
        return units_es(n as u32);
    }
    if n < 1_000 {
        return hundreds_es(n as u32);
    }
    if n < 1_000_000 {
        let thousands = n / 1_000;
        let rest = n % 1_000;
        let head = if thousands == 1 {
            "mil".into()
        } else {
            format!("{} mil", units_es(thousands as u32))
        };
        if rest == 0 {
            head
        } else {
            format!("{head} {}", thousand_group_es(rest))
        }
    } else {
        let millions = n / 1_000_000;
        let rest = n % 1_000_000;
        let head = if millions == 1 {
            "un mill\u{00F3}n".into()
        } else {
            format!("{} millones", units_es(millions as u32))
        };
        if rest == 0 {
            head
        } else {
            format!("{head} {}", thousand_group_es(rest))
        }
    }
}

fn units_es(n: u32) -> String {
    // CLDR Spanish cardinals, masculine form (the rule set ICU uses for es).
    const UNITS: [&str; 20] = [
        "", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince",
        "diecis\u{00E9}is", "diecis\u{00E9}te", "dieciocho", "diecinueve",
    ];
    // 20..29 are one word each ("veinte" … "veintINUEVE"); 21 contracts to
    // "veintiuno" (not "veinte y uno").
    const TWENTIES: [&str; 10] = [
        "veinte", "veintiuno", "veintid\u{00F3}s", "veintitr\u{00E9}s", "veinticuatro", "veinticinco",
        "veintis\u{00E9}is", "veintisiete", "veintiocho", "veintinueve",
    ];
    const TENS_LONG: [&str; 7] = [
        "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa",
    ];
    if n < 20 {
        UNITS[n as usize].to_string()
    } else if n < 30 {
        TWENTIES[(n - 20) as usize].to_string()
    } else if n < 100 {
        let ten = (n / 10) as usize;
        let unit = n % 10;
        if unit == 0 {
            TENS_LONG[ten - 3].to_string()
        } else {
            format!("{} y {}", TENS_LONG[ten - 3], UNITS[unit as usize])
        }
    } else {
        // Should not happen; hundreds handled elsewhere.
        n.to_string()
    }
}

fn hundreds_es(n: u32) -> String {
    // CLDR Spanish: exactly 100 is "cien"; 101..199 use "ciento ...".
    const HUNDREDS: [&str; 10] = [
        "", "cien", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos",
    ];
    if n == 100 {
        return "cien".into();
    }
    let hundred = (n / 100) as usize;
    let rest = n % 100;
    if rest == 0 {
        HUNDREDS[hundred].to_string()
    } else if hundred == 1 {
        format!("ciento {}", units_es(rest))
    } else {
        format!("{} {}", HUNDREDS[hundred], units_es(rest))
    }
}

/// Ordinal es: masculine/feminine through 100+, using the CLDR ordinal rules
/// for the common cases (tercer/tercera, etc.) and "n\u{00FA}mero" fallback.
fn ordinal_es(n: u64, feminine: bool) -> String {
    // Special forms below 100-ish per CLDR es ordinals.
    let base = ordinal_small_es(n as u32, feminine);
    if let Some(word) = base {
        return word;
    }
    // Compound: spell the cardinal and suffix "e"s (approximation for >100).
    format!("{}{}", cardinal_es(n), if feminine { "a" } else { "o" })
}

fn ordinal_small_es(n: u32, feminine: bool) -> Option<String> {
    let f = feminine;
    match n {
        1 => Some(if f { "primera" } else { "primero" }.into()),
        2 => Some(if f { "segunda" } else { "segundo" }.into()),
        3 => Some(if f { "tercera" } else { "tercero" }.into()),
        4 => Some(if f { "cuarta" } else { "cuarto" }.into()),
        5 => Some(if f { "quinta" } else { "quinto" }.into()),
        6 => Some(if f { "sexta" } else { "sexto" }.into()),
        7 => Some(if f { "s\u{00E9}ptima" } else { "s\u{00E9}ptimo" }.into()),
        8 => Some(if f { "octava" } else { "octavo" }.into()),
        9 => Some(if f { "novena" } else { "noveno" }.into()),
        10 => Some(if f { "d\u{00E9}cima" } else { "d\u{00E9}cimo" }.into()),
        11 => Some(if f { "und\u{00E9}cima" } else { "und\u{00E9}cimo" }.into()),
        12 => Some(if f { "duod\u{00E9}cima" } else { "duod\u{00E9}cimo" }.into()),
        13 => Some(if f { "decimotercera" } else { "decimotercero" }.into()),
        14 => Some(if f { "decimocuarta" } else { "decimocuarto" }.into()),
        15 => Some(if f { "decimoquinta" } else { "decimoquinto" }.into()),
        16 => Some(if f { "decimosexta" } else { "decimosexto" }.into()),
        17 => Some(if f { "decimos\u{00E9}ptima" } else { "decimos\u{00E9}ptimo" }.into()),
        18 => Some(if f { "decimoctava" } else { "decimoctavo" }.into()),
        19 => Some(if f { "decimonovena" } else { "decimonoveno" }.into()),
        20 => Some(if f { "vigs\u{00E9}sima" } else { "vigs\u{00E9}simo" }.into()),
        21 => Some(if f { "vig\u{00E9}simo primera" } else { "vig\u{00E9}simo primero" }.into()),
        22 => Some(if f { "vig\u{00E9}simo segunda" } else { "vig\u{00E9}simo segundo" }.into()),
        23 => Some(if f { "vig\u{00E9}simo tercera" } else { "vig\u{00E9}simo tercero" }.into()),
        24 => Some(if f { "vig\u{00E9}simo cuarta" } else { "vig\u{00E9}simo cuarto" }.into()),
        25 => Some(if f { "vig\u{00E9}simo quinta" } else { "vig\u{00E9}simo quinto" }.into()),
        26 => Some(if f { "vig\u{00E9}simo sexta" } else { "vig\u{00E9}simo sexto" }.into()),
        27 => Some(if f { "vig\u{00E9}simo s\u{00E9}ptima" } else { "vig\u{00E9}simo s\u{00E9}ptimo" }.into()),
        28 => Some(if f { "vig\u{00E9}simo octava" } else { "vig\u{00E9}simo octavo" }.into()),
        29 => Some(if f { "vig\u{00E9}simo novena" } else { "vig\u{00E9}simo noveno" }.into()),
        30 => Some(if f { "trigs\u{00E9}sima" } else { "trigs\u{00E9}simo" }.into()),
        31 => Some(if f { "trigs\u{00E9}simo primera" } else { "trigs\u{00E9}simo primero" }.into()),
        32 => Some(if f { "trigs\u{00E9}simo segunda" } else { "trigs\u{00E9}simo segundo" }.into()),
        33 => Some(if f { "trigs\u{00E9}simo tercera" } else { "trigs\u{00E9}simo tercero" }.into()),
        34 => Some(if f { "trigs\u{00E9}simo cuarta" } else { "trigs\u{00E9}simo cuarto" }.into()),
        35 => Some(if f { "trigs\u{00E9}simo quinta" } else { "trigs\u{00E9}simo quinto" }.into()),
        36 => Some(if f { "trigs\u{00E9}simo sexta" } else { "trigs\u{00E9}simo sexto" }.into()),
        37 => Some(if f { "trigs\u{00E9}simo s\u{00E9}ptima" } else { "trigs\u{00E9}simo s\u{00E9}ptimo" }.into()),
        38 => Some(if f { "trigs\u{00E9}simo octava" } else { "trigs\u{00E9}simo octavo" }.into()),
        39 => Some(if f { "trigs\u{00E9}simo novena" } else { "trigs\u{00E9}simo noveno" }.into()),
        40 => Some(if f { "quadrag\u{00E9}sima" } else { "quadrag\u{00E9}simo" }.into()),
        100 => Some(if f { "cens\u{00E9}sima" } else { "cens\u{00E9}simo" }.into()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Smart punctuation + line breaks (shared Pocket preprocessing)
// ---------------------------------------------------------------------------

/// Fold the common smart-punctuation characters to their ASCII equivalents.
/// The bundle's SentencePiece vocab only has straight ASCII punctuation
/// pieces; un-normalised smart characters byte-fall-back and the model
/// renders them as stumbles/pauses.
pub fn normalize_smart_punctuation(input: &str) -> String {
    let mut sb = String::with_capacity(input.len());
    for ch in input.chars() {
        sb.push(match ch {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{2032}' | '\u{02BC}' => '\'',
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{2033}' => '"',
            '\u{2013}' | '\u{2014}' | '\u{2012}' | '\u{2015}' => '-',
            '\u{00A0}' | '\u{2000}' | '\u{202F}' => ' ',
            other => other,
        });
    }
    // Ellipsis â†’ single sentence-terminating dot.
    sb.replace('\u{2026}', ".")
}

/// A line break reads as a sentence pause (`PocketLineBreaks`). A line that
/// already ends in punctuation keeps it and gets a space; any other line end
/// gets ". ".
pub fn apply_line_breaks(text: &str) -> String {
    // LINE_BREAK = ([.!?,;:。！？、，।॥]['")\]』」]*)?[ \t\r]*\n\s*
    // A run ending in a line break is replaced by: the punctuation group kept
    // plus a space when there was one, otherwise ". ". Everything before the
    // run stays as it is.
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some(replacement) = try_line_break(&chars, i) {
            out.push_str(&replacement);
            i = line_break_end(&chars, i);
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// The replacement for a line-break run starting at `start`, or None when no
/// match starts there. Mirrors the Android regex
/// `([.!?,;:。！？、，।॥]['")\]」』]*)?[ \t\r]*\n\s*`:
///   - group 1 is one punctuation mark followed by zero or more closing
///     quotes/brackets; the replacement re-emits it plus a space when present,
///     otherwise ". ".
///   - between `start` and the newline only group 1 and `[ \t\r]*` may appear;
///     a letter anywhere there means no match starts at this position.
fn try_line_break(chars: &[char], start: usize) -> Option<String> {
    // Find the newline that ends the run.
    let mut nl = start;
    while nl < chars.len() && chars[nl] != '\n' {
        nl += 1;
    }
    if nl >= chars.len() {
        return None;
    }
    let mut p = start;
    // group 1: one punctuation mark, then zero or more closing brackets.
    let mut group1 = String::new();
    if p < nl && is_line_break_mark(chars[p]) {
        group1.push(chars[p]);
        p += 1;
        while p < nl && is_closing_bracket(chars[p]) {
            group1.push(chars[p]);
            p += 1;
        }
    }
    // [ \t\r]* before the newline.
    while p < nl && matches!(chars[p], ' ' | '\t' | '\r') {
        p += 1;
    }
    // Anything else between start and the newline blocks a match here.
    if p != nl {
        return None;
    }
    if group1.is_empty() {
        Some(". ".to_string())
    } else {
        Some(format!("{group1} "))
    }
}

/// A sentence/clause mark that opens group 1 of the line-break regex.
fn is_line_break_mark(c: char) -> bool {
    matches!(
        c,
        '.' | '!' | '?' | ',' | ';' | ':' | '\u{3002}' | '\u{FF01}' | '\u{FF1F}' | '\u{3001}' | '\u{FF0C}' | '\u{0964}' | '\u{0965}'
    )
}

/// A closing quote or bracket that may follow the mark in group 1.
fn is_closing_bracket(c: char) -> bool {
    matches!(c, '\'' | '"' | ')' | ']' | '\u{300D}' | '\u{300F}')
}

/// Index just past the run started at `start`: the newline plus any
/// whitespace that follows it (the regex's trailing `\s*`).
fn line_break_end(chars: &[char], start: usize) -> usize {
    let mut nl = start;
    while nl < chars.len() && chars[nl] != '\n' {
        nl += 1;
    }
    let mut end = nl + 1;
    while end < chars.len() && matches!(chars[end], ' ' | '\t' | '\r' | '\n') {
        end += 1;
    }
    end
}
pub fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_punctuation_folds_to_ascii() {
        assert_eq!(normalize_smart_punctuation("\u{201C}hola\u{201D} \u{2026}"), "\"hola\" .");
        assert_eq!(normalize_smart_punctuation("a\u{2013}b"), "a-b");
    }

    #[test]
    fn cardinals_match_the_spanish_spelling() {
        assert_eq!(cardinal_es(0), "cero");
        assert_eq!(cardinal_es(16), "diecis\u{00E9}is");
        assert_eq!(cardinal_es(21), "veintiuno");
        assert_eq!(cardinal_es(100), "cien");
        assert_eq!(cardinal_es(101), "ciento uno");
        assert_eq!(cardinal_es(1000), "mil");
        assert_eq!(cardinal_es(2026), "dos mil veintiséis");
    }

    #[test]
    fn prices_and_percent_expand() {
        assert_eq!(money_words("12,50", '\u{20AC}'), "doce euros con cincuenta");
        assert_eq!(money_words("1", '\u{20AC}'), "un euro");
    }

    #[test]
    fn line_break_becomes_sentence_pause() {
        assert_eq!(apply_line_breaks("hola\nmundo"), "hola. mundo");
        assert_eq!(apply_line_breaks("hola.\nmundo"), "hola. mundo");
    }

    #[test]
    fn numbers_in_a_sentence_are_spelled() {
        let out = expand_numbers("Tengo 2 gatos y 100 libros.");
        assert!(out.contains("dos"), "{out}");
        assert!(out.contains("cien"), "{out}");
    }
}
