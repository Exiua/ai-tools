//! Minimal HTML-to-plain-text conversion for Civitai descriptions.

const BLOCK_START: &[&str] = &["p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr"];
const BLOCK_END: &[&str] = &["p", "div", "li", "tr"];
const HIDDEN: &[&str] = &["script", "style"];

pub fn html_to_text(html: Option<&str>) -> String {
    let mut out = String::new();
    let mut hidden = 0usize;
    let mut rest = html.unwrap_or_default();

    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            push_data(&mut out, rest, hidden);
            break;
        };
        push_data(&mut out, &rest[..lt], hidden);
        rest = &rest[lt..];

        if let Some(comment) = rest.strip_prefix("<!--") {
            rest = comment.find("-->").map_or("", |end| &comment[end + 3..]);
            continue;
        }
        let after = &rest[1..];
        let is_end = after.starts_with('/');
        let name_part = if is_end { &after[1..] } else { after };
        let is_tag = name_part.starts_with(|c: char| c.is_ascii_alphabetic());
        let is_decl = after.starts_with(['!', '?']);

        if !is_tag && !is_decl {
            // A stray '<' is literal text.
            push_data(&mut out, "<", hidden);
            rest = after;
            continue;
        }
        let Some(gt) = find_tag_end(rest) else {
            break;
        };
        rest = &rest[gt + 1..];
        if is_decl {
            continue;
        }

        let name = name_part
            .chars()
            .take_while(char::is_ascii_alphanumeric)
            .collect::<String>()
            .to_ascii_lowercase();
        let name = name.as_str();
        if is_end {
            if HIDDEN.contains(&name) {
                hidden = hidden.saturating_sub(1);
            }
            if BLOCK_END.contains(&name) {
                out.push('\n');
            }
        } else {
            if HIDDEN.contains(&name) {
                hidden += 1;
                // Script/style content is raw text: skip straight to the closing tag.
                match find_ascii_case_insensitive(rest, &format!("</{name}")) {
                    Some(pos) => rest = &rest[pos..],
                    None => break,
                }
            }
            if BLOCK_START.contains(&name) {
                out.push('\n');
                if name == "li" {
                    out.push_str("- ");
                }
            }
        }
    }

    collapse_blank_lines(&out).trim().to_owned()
}

fn push_data(out: &mut String, data: &str, hidden: usize) {
    if hidden == 0 && !data.is_empty() {
        out.push_str(&html_escape::decode_html_entities(data));
    }
}

/// Index of the `>` closing the tag at the start of `s`, honouring quoted attribute values.
fn find_tag_end(s: &str) -> Option<usize> {
    let mut quote = None;
    for (i, c) in s.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == '>' => return Some(i),
            None => {}
        }
    }
    None
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    haystack
        .as_bytes()
        .windows(needle.len())
        .position(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

/// Replace runs of three or more newlines with exactly two.
fn collapse_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut newlines = 0;
    for c in text.chars() {
        if c == '\n' {
            newlines += 1;
            if newlines > 2 {
                continue;
            }
        } else {
            newlines = 0;
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_blocks_and_entities() {
        let html = "<p>Hello &amp; <b>welcome</b></p><ul><li>one</li><li>two</li></ul><script>x<y</script>";
        assert_eq!(
            html_to_text(Some(html)),
            "Hello & welcome\n\n- one\n\n- two"
        );
    }

    #[test]
    fn handles_empty_and_stray_brackets() {
        assert_eq!(html_to_text(None), "");
        assert_eq!(html_to_text(Some("a < b<br/>c")), "a < b\nc");
    }
}
