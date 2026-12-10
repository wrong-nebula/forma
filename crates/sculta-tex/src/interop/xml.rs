//! Minimal XML writer: escaped attributes, every opened element closed, indentation.

/// `s` with the five XML special characters escaped (attribute values and text).
pub fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&apos;"),
            _ => o.push(c),
        }
    }
    o
}

/// A valid MaterialX / USD element name from any text: ASCII letters, digits and `_`, not
/// starting with a digit (`M_` prefix then), never empty.
pub fn ident(s: &str) -> String {
    let mut o: String = s
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if o.is_empty() || o.starts_with(|c: char| c.is_ascii_digit()) {
        o.insert_str(0, "M_");
    }
    o
}

/// Indented element writer: [`Xml::open`] / [`Xml::close`] pair up, [`Xml::finish`] checks it.
pub struct Xml {
    out: String,
    stack: Vec<String>,
}

impl Default for Xml {
    fn default() -> Self {
        Self::new()
    }
}

impl Xml {
    pub fn new() -> Self {
        Xml {
            out: "<?xml version=\"1.0\"?>\n".to_string(),
            stack: vec![],
        }
    }

    fn start(&mut self, tag: &str, attrs: &[(&str, &str)]) {
        self.out.push_str(&"  ".repeat(self.stack.len()));
        self.out.push('<');
        self.out.push_str(tag);
        for (k, v) in attrs {
            self.out.push_str(&format!(" {k}=\"{}\"", esc(v)));
        }
    }

    /// `<tag a="v">`, closed by the matching [`Xml::close`].
    pub fn open(&mut self, tag: &str, attrs: &[(&str, &str)]) {
        self.start(tag, attrs);
        self.out.push_str(">\n");
        self.stack.push(tag.to_string());
    }

    /// `<tag a="v" />`.
    pub fn empty(&mut self, tag: &str, attrs: &[(&str, &str)]) {
        self.start(tag, attrs);
        self.out.push_str(" />\n");
    }

    pub fn comment(&mut self, text: &str) {
        self.out.push_str(&"  ".repeat(self.stack.len()));
        // `--` is not allowed inside a comment
        self.out
            .push_str(&format!("<!-- {} -->\n", text.replace("--", "- -")));
    }

    pub fn close(&mut self) {
        if let Some(tag) = self.stack.pop() {
            self.out.push_str(&"  ".repeat(self.stack.len()));
            self.out.push_str(&format!("</{tag}>\n"));
        }
    }

    /// The document; closes what is still open.
    pub fn finish(mut self) -> String {
        while !self.stack.is_empty() {
            self.close();
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_and_names() {
        assert_eq!(esc(r#"a<b & "c'>"#), "a&lt;b &amp; &quot;c&apos;&gt;");
        assert_eq!(ident("tin can-2"), "tin_can_2");
        assert_eq!(ident("2x"), "M_2x");
        assert_eq!(ident(""), "M_");
        let mut x = Xml::new();
        x.open("a", &[("n", "<1>")]);
        x.empty("b", &[]);
        x.comment("x -- y");
        let s = x.finish();
        assert!(
            s.contains("<a n=\"&lt;1&gt;\">") && s.ends_with("</a>\n"),
            "{s}"
        );
        assert!(s.contains("<!-- x - - y -->"));
    }
}
