#![forbid(unsafe_code)]
//! R6a: cryptographic primitive only, NOT a signed evidence verifier.
//! The caller must independently establish key trust, canonical schema,
//! proposal/audience/time binding and replay protection.
use ed25519_dalek::{Signature, VerifyingKey};

pub const MAX_BODY: usize = 16_384;
const DOMAIN: &[u8] = b"phi369.anc.economic.signed.v1\x00";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignatureError { InvalidBody, InvalidKey, InvalidSignature }

/// Checks exactly DOMAIN || body against a caller-supplied public key.
/// No JSON interpretation, key lookup, policy grant or replay state.
/// Success means ONLY that the strict signature check passed.
pub fn check_body_signature(body: &[u8], public_key: &[u8], signature: &[u8])
    -> Result<(), SignatureError>
{
    if body.is_empty() || body.len() > MAX_BODY || !body.is_ascii() {
        return Err(SignatureError::InvalidBody);
    }
    let key_bytes: &[u8;32] = public_key.try_into().map_err(|_|SignatureError::InvalidKey)?;
    let key = VerifyingKey::from_bytes(key_bytes).map_err(|_|SignatureError::InvalidKey)?;
    if key.is_weak() { return Err(SignatureError::InvalidKey); }
    let sig = Signature::from_slice(signature).map_err(|_|SignatureError::InvalidSignature)?;
    let mut message = Vec::with_capacity(DOMAIN.len()+body.len());
    message.extend_from_slice(DOMAIN);
    message.extend_from_slice(body);
    key.verify_strict(&message,&sig).map_err(|_|SignatureError::InvalidSignature)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_before_crypto() {
        for body in [&b""[..], &[255u8][..], &vec![b'x';MAX_BODY+1][..]] {
            assert_eq!(check_body_signature(body,&[0;32],&[0;64]),Err(SignatureError::InvalidBody));
        }
    }
    #[test]
    fn wrong_key_length_and_weak_key() {
        assert_eq!(check_body_signature(b"{}", &[0;31], &[0;64]),Err(SignatureError::InvalidKey));
        let mut identity=[0;32];identity[0]=1;
        assert_eq!(check_body_signature(b"{}", &identity, &[0;64]),Err(SignatureError::InvalidKey));
    }
}
