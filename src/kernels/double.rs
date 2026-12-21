/// ZSL buffer element type for dtypes the kernels compute in `f32` or, for `f64`, in `f64`.
pub(crate) fn compute_buffer(dtype: numina::DType) -> Option<&'static str> {
    match dtype {
        numina::DType::F64 => Some("f64"),
        other => super::walk::float_buffer(other),
    }
}

/// `source` as written for `f32` compute, rewritten to compute in `f64` when `ty` is `"f64"`.
pub(crate) fn kernel_text(ty: &str, source: String) -> String {
    if ty == "f64" { widen(&source) } else { source }
}

const REDUCE_ROUNDS: u32 = 8;

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn widen(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + source.len() / 4);
    let mut scalars: Vec<String> = Vec::new();
    let mut needs_scratch = false;
    for line in source.lines() {
        if line.starts_with("push ") {
            out.push_str(&push_line(line, &mut scalars));
        } else if let Some(reduce) = collective(line) {
            needs_scratch = true;
            out.push_str(&reduce);
        } else {
            out.push_str(&tokens(line, &scalars));
        }
        out.push('\n');
    }
    if needs_scratch && let Some(at) = out.find("global_id) {\n") {
        let end = at + "global_id) {\n".len();
        out.insert_str(end, "shared zsl_wr: array<f64, 256>\n");
    }
    out
}

fn push_line(line: &str, scalars: &mut Vec<String>) -> String {
    let (Some(open), Some(close)) = (line.find('{'), line.rfind('}')) else {
        return line.to_owned();
    };
    let fields: Vec<String> = line[open + 1..close]
        .split(',')
        .map(|field| {
            let field = field.trim();
            match field.split_once(':') {
                Some(("denom", _)) => "denom: u32".to_owned(),
                Some((name, ty)) if ty.trim() == "f32" => {
                    scalars.push(name.trim().to_owned());
                    field.to_owned()
                }
                _ => field.to_owned(),
            }
        })
        .collect();
    format!("{}{{ {} }}", &line[..open], fields.join(", "))
}

fn collective(line: &str) -> Option<String> {
    let rest = line.strip_prefix("let ")?;
    let (name, call) = rest.split_once(" = workgroup_reduce_")?;
    let (op, arg) = call.split_once('(')?;
    let arg = arg.strip_suffix(')')?;
    let (lo, hi) = ("zsl_wr[local_id().x]", "zsl_wr[local_id().x + zsl_off]");
    let combine = match op {
        "add" => format!("{lo} + {hi}"),
        "max" => format!("select({lo} > {hi}, {lo}, {hi})"),
        "min" => format!("select({lo} < {hi}, {lo}, {hi})"),
        _ => return None,
    };
    let start = 1u32 << (REDUCE_ROUNDS - 1);
    let arg = tokens(arg, &[]);
    Some(format!(
        "barrier()\nzsl_wr[local_id().x] = {arg}\nbarrier()\nfor zsl_k in 0..{REDUCE_ROUNDS}u32 {{\nlet zsl_off = {start}u32 >> zsl_k\nif local_id().x < zsl_off {{\nzsl_wr[local_id().x] = {combine}\n}}\nbarrier()\n}}\nlet {name} = zsl_wr[0u32]"
    ))
}

fn tokens(line: &str, scalars: &[String]) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len() + 8);
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            let mut float = false;
            if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                float = true;
                i += 1;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let suffixed = i < chars.len() && is_ident(chars[i]);
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            out.extend(&chars[start..i]);
            if float && !suffixed {
                out.push_str("f64");
            }
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            if word == "f32" {
                out.push_str("f64");
            } else if word == "bitcast_f32" {
                let mut depth = 0;
                let mut end = i;
                while end < chars.len() {
                    match chars[end] {
                        '(' => depth += 1,
                        ')' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    end += 1;
                }
                let end = (end + 1).min(chars.len());
                out.push_str("f64(bitcast_f32");
                out.extend(&chars[i..end]);
                out.push(')');
                i = end;
            } else if word == "p"
                && chars.get(i) == Some(&'.')
                && let Some(field) = scalars.iter().find(|name| {
                    let tail: String = chars[i + 1..].iter().take(name.len()).collect();
                    tail == **name && !chars.get(i + 1 + name.len()).copied().is_some_and(is_ident)
                })
            {
                out.push_str(&format!("f64(p.{field})"));
                i += 1 + field.len();
            } else if word == "p"
                && chars[i..].starts_with(&['.', 'd', 'e', 'n', 'o', 'm'])
                && !chars.get(i + 6).copied().is_some_and(is_ident)
            {
                out.push_str("f64(p.denom)");
                i += 6;
            } else {
                out.push_str(&word);
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widening_rewrites_literals_types_and_scalars() {
        let text = "push P { n: u32, s: f32, denom: f32 }\nkernel k(x: device buffer<f64>, id: global_id) {\nlet a: f32 = 0.5\nfor c in 0..4u32 {\nlet b = a * p.s / p.denom + bitcast_f32(2143289344u32)\n}\nlet t = workgroup_reduce_add(a)\n}\n";
        let wide = widen(text);
        assert!(wide.contains("push P { n: u32, s: f32, denom: u32 }"));
        assert!(wide.contains("let a: f64 = 0.5f64"));
        assert!(wide.contains("0..4u32"));
        assert!(wide.contains("a * f64(p.s) / f64(p.denom) + f64(bitcast_f32(2143289344u32))"));
        assert!(wide.contains("shared zsl_wr: array<f64, 256>"));
        assert!(!wide.contains("workgroup_reduce_add"));
    }
}
