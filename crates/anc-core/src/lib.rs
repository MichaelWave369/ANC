#![forbid(unsafe_code)]
//! Bounded logical addresses and exact synthetic arithmetic, no authority.
use std::fmt;

pub const MAX_EVENTS: usize = 4096;
pub const MAX_LEAVES: usize = 729;
pub const MAX_TIME: u64 = 253402300799;
const BASE: u64 = 1_000_000_000;
const UINT256_MAX: &str =
    "115792089237316195423570985008687907853269984665640564039457584007913129639935";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Leaf([u8; 3]);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Prefix(Vec<u8>);

impl Leaf {
    pub fn new(digits: [u8; 3]) -> Result<Self, &'static str> {
        if digits.iter().all(|d| (1..=9).contains(d)) {
            Ok(Self(digits))
        } else {
            Err("invalid leaf digits")
        }
    }

    pub fn ancestors(self) -> [Prefix; 4] {
        std::array::from_fn(|depth| Prefix(self.0[..depth].to_vec()))
    }
}

impl Prefix {
    pub fn new(digits: &[u8]) -> Result<Self, &'static str> {
        if digits.len() <= 3 && digits.iter().all(|d| (1..=9).contains(d)) {
            Ok(Self(digits.to_vec()))
        } else {
            Err("invalid prefix")
        }
    }

    pub fn capacity(&self) -> usize {
        9usize.pow((3 - self.0.len()) as u32)
    }

    pub fn contains(&self, leaf: Leaf) -> bool {
        leaf.0.starts_with(&self.0)
    }
}

impl fmt::Display for Prefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "root")?;
        for d in &self.0 {
            write!(f, "/{d}")?;
        }
        Ok(())
    }
}

/// Fixed, little-endian base-10^9 limbs. 90 decimal digits, enough for
/// 4096 uint256 inputs (at most 81 decimal digits). No floating point.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Total([u32; 10]);

impl Total {
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        let mut out = [0; 10];
        let mut carry = 0u64;
        for (i, slot) in out.iter_mut().enumerate() {
            let value = self.0[i] as u64 + rhs.0[i] as u64 + carry;
            *slot = (value % BASE) as u32;
            carry = value / BASE;
        }
        (carry == 0).then_some(Self(out))
    }

    pub fn signed_difference(self, rhs: Self) -> String {
        let order = self.0.iter().rev().cmp(rhs.0.iter().rev());
        if order == std::cmp::Ordering::Equal {
            return "0".into();
        }
        let (larger, smaller, sign) = if order == std::cmp::Ordering::Less {
            (rhs, self, "-")
        } else {
            (self, rhs, "")
        };
        let mut out = [0; 10];
        let mut borrow = 0i64;
        for (i, slot) in out.iter_mut().enumerate() {
            let mut value = larger.0[i] as i64 - smaller.0[i] as i64 - borrow;
            borrow = if value < 0 {
                value += BASE as i64;
                1
            } else {
                0
            };
            *slot = value as u32;
        }
        format!("{sign}{}", Self(out))
    }
}

impl fmt::Display for Total {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(top) = self.0.iter().rposition(|&d| d != 0) else {
            return write!(f, "0");
        };
        write!(f, "{}", self.0[top])?;
        for d in self.0[..top].iter().rev() {
            write!(f, "{d:09}")?;
        }
        Ok(())
    }
}

/// Positive canonical uint256 decimal. Keep single amounts separate
/// from totals that can exceed the individual uint256 bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Amount(Total);

impl Amount {
    pub fn parse(s: &str) -> Result<Self, &'static str> {
        if s.is_empty()
            || s.starts_with('0')
            || !s.bytes().all(|b| b.is_ascii_digit())
            || s.len() > UINT256_MAX.len()
            || (s.len() == UINT256_MAX.len() && s > UINT256_MAX)
        {
            return Err("invalid positive uint256 decimal");
        }
        let mut out = [0; 10];
        let mut end = s.len();
        let mut i = 0;
        while end > 0 {
            let start = end.saturating_sub(9);
            out[i] = s[start..end].parse().map_err(|_| "invalid decimal limb")?;
            end = start;
            i += 1;
        }
        Ok(Self(Total(out)))
    }

    pub fn total(self) -> Total {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_space() {
        let mut leaves = std::collections::BTreeSet::new();
        for a in 1..=9 {
            for b in 1..=9 {
                for c in 1..=9 {
                    let leaf = Leaf::new([a,b,c]).unwrap();
                    assert!(leaves.insert(leaf));
                    assert_eq!(leaf.ancestors().map(|p| p.capacity()), [729,81,9,1]);
                }
            }
        }
        assert_eq!(leaves.len(),729);
        assert!(Leaf::new([0,1,1]).is_err());
        assert!(Prefix::new(&[1,1,1,1]).is_err());
    }

    #[test]
    fn exact_uint256_and_large_totals() {
        let x = Amount::parse(UINT256_MAX).unwrap().total();
        assert_eq!(x.to_string(),UINT256_MAX);
        let double = x.checked_add(x).unwrap();
        assert_eq!(double.to_string(),
            "231584178474632390847141970017375815706539969331281128078915168015826259279870");
        let mut sum = Total::default();
        for _ in 0..MAX_EVENTS {
            sum = sum.checked_add(x).unwrap();
        }
        assert_eq!(sum.to_string(),
            "474284397516047136454946754595585670566993857190463750305618264096412179005173760");
        assert_eq!(x.signed_difference(double),format!("-{UINT256_MAX}"));
        assert_eq!(double.signed_difference(x),UINT256_MAX);
        assert_eq!(x.signed_difference(x),"0");
        assert!(Total([999_999_999;10]).checked_add(Amount::parse("1").unwrap().total()).is_none());
    }

    #[test]
    fn malformed_amounts() {
        for s in ["", "0", "01", "+1", "1.0", " 1", "１",
            "115792089237316195423570985008687907853269984665640564039457584007913129639936"] {
            assert!(Amount::parse(s).is_err());
        }
        assert_eq!(Amount::parse("1000000000").unwrap().total().to_string(),"1000000000");
    }
}
