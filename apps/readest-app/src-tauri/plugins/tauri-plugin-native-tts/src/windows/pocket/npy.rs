//! Minimal NumPy `.npy` v1/v2 reader for float32 little-endian arrays.
//! Port of the Android app's `NpyReader.kt`. Used for `bos_before_voice.npy`
//! (`[1, 1, 1024]`) and `speaker_proj.npy` (`[32, conditioningDim]`).

/// A parsed `.npy` file: row-major flat data plus its shape.
pub struct NpyFloat32 {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

/// Read a float32 `.npy` file from disk. Only little-endian `<f4`, C order.
pub fn read_float32(path: &std::path::Path) -> Result<NpyFloat32, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_npy(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_npy(bytes: &[u8]) -> Result<NpyFloat32, String> {
    if bytes.len() < 10 {
        return Err("file is too small to be a valid .npy file".into());
    }
    if bytes[..6] != [0x93, b'N', b'U', b'M', b'P', b'Y'] {
        return Err("file does not start with the NUMPY magic".into());
    }
    let major = bytes[6];
    if !(1..=3).contains(&major) {
        return Err(format!("unsupported npy version {major}.{}", bytes[7]));
    }
    // v1 has a 2-byte header length; v2/v3 have 4 bytes.
    let (header_start, header_len) = if major >= 2 {
        let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (12, len)
    } else {
        let len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (10, len)
    };
    let header_end = header_start + header_len;
    if header_end > bytes.len() {
        return Err("npy header runs past end of file".into());
    }
    let header = std::str::from_utf8(&bytes[header_start..header_end])
        .map_err(|_| "npy header is not valid ASCII")?;
    if !(header.contains("'descr': '<f4'") || header.contains("\"descr\": \"<f4\"")) {
        return Err(format!("only little-endian float32 supported, header was: {header}"));
    }
    if !(header.contains("'fortran_order': False") || header.contains("\"fortran_order\": false")) {
        return Err(format!("Fortran order arrays not supported, header was: {header}"));
    }
    let shape_str = extract_shape_from_header(header)
        .ok_or_else(|| format!("no shape in header: {header}"))?;
    let mut shape = Vec::new();
    for part in shape_str.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            shape.push(
                trimmed
                    .parse::<usize>()
                    .map_err(|_| format!("bad shape dimension '{trimmed}'"))?,
            );
        }
    }
    let data = &bytes[header_end..];
    let count = data.len() / 4;
    let mut values = Vec::with_capacity(count);
    for chunk in data[..count * 4].chunks(4) {
        values.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(NpyFloat32 { data: values, shape })
}

/// Extract the shape tuple's contents from a numpy header string. Handles
/// both `'shape': (...)` and `"shape": (...)` quoting.
fn extract_shape_from_header(header: &str) -> Option<&str> {
    // Find the shape key with either quote style.
    let after_key = header
        .split_once("'shape'")
        .or_else(|| header.split_once("\"shape\""))
        .map(|(_, rest)| rest)?;
    let open = after_key.find('(')?;
    let close = after_key.find(')')?;
    Some(&after_key[open + 1..close])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_v1_f4_array() {
        // Build a minimal v1 .npy in memory: magic + 2-byte header len + header + data.
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }";
        let pad = (16 - (header.len() + 10) % 16) % 16;
        let padded = format!("{header}{}\n", " ".repeat(pad));
        let mut bytes = vec![0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0];
        bytes.extend_from_slice(&(padded.len() as u16).to_le_bytes());
        bytes.extend_from_slice(padded.as_bytes());
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let parsed = parse_npy(&bytes).unwrap();
        assert_eq!(parsed.shape, vec![2, 2]);
        assert_eq!(parsed.data, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn rejects_big_endian() {
        let header = "{'descr': '>f4', 'fortran_order': False, 'shape': (1,), }";
        let mut bytes = vec![0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0];
        bytes.extend_from_slice(&(header.len() as u16 + 2).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        assert!(parse_npy(&bytes).is_err());
    }
}
