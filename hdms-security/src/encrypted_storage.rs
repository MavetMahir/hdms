//! EncryptedStorageBackend — wraps all LanceDB I/O behind platform-native
//! hardware-bound encryption.
//!
//! Security model:
//! - All Lance columnar data (fact_atomic text + vectors) is encrypted at rest.
//! - Encryption key is derived from the platform's secure hardware enclave —
//!   never stored in plaintext on the filesystem.
//! - `zeroize` is used to wipe key material from the heap after use.
//!
//! Platform backends:
//! - Windows: DPAPI (Data Protection API) via `windows` crate.
//! - macOS / iOS: Apple Keychain (stub — Phase 3).
//! - Android: Android Keystore (stub — Phase 3).

use anyhow::Result;
use thiserror::Error;
use tracing::{debug, error, instrument};
use zeroize::Zeroizing;

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum StorageError {
    #[error("key derivation failed: {0}")]
    KeyDerivation(String),

    #[error("encryption failed: {0}")]
    Encryption(String),

    #[error("decryption failed: {0}")]
    Decryption(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

// ---------------------------------------------------------------------------
// Trait definition
// ---------------------------------------------------------------------------

/// Abstracts encrypted read/write operations over a byte-oriented storage backend.
///
/// All LanceDB I/O must pass through an implementation of this trait.
/// This ensures encryption is never bypassed — it cannot be retrofitted after data
/// is written as plaintext (which would constitute a security incident).
pub trait EncryptedStorageBackend: Send + Sync {
    /// Encrypt `plaintext` using the platform key and write to `path`.
    fn write_encrypted(&self, path: &std::path::Path, plaintext: &[u8]) -> Result<(), StorageError>;

    /// Read from `path` and decrypt using the platform key.
    /// Returns `Zeroizing<Vec<u8>>` so the plaintext buffer is wiped on drop.
    fn read_decrypted(&self, path: &std::path::Path) -> Result<Zeroizing<Vec<u8>>, StorageError>;

    /// Returns a human-readable identifier for the active backend.
    fn backend_name(&self) -> &'static str;
}

// ---------------------------------------------------------------------------
// Windows DPAPI backend
// ---------------------------------------------------------------------------

/// Windows DPAPI (Data Protection API) backend.
///
/// DPAPI binds the encryption key to the current Windows user account.
/// The key is never stored on disk — it is derived on demand from the
/// Windows Credential Store and is non-exportable.
///
/// Threat model scope:
/// - Protects against: another OS user account reading LanceDB files,
///   backup agents without the user's credential context, stolen disk images.
/// - Out of scope: malware running as the same user, physical DRAM attacks,
///   OS kernel compromise.
#[cfg(target_os = "windows")]
pub struct DpapiBackend;

#[cfg(target_os = "windows")]
impl DpapiBackend {
    pub fn new() -> Self {
        DpapiBackend
    }

    /// Encrypt `data` using DPAPI with user-scope protection.
    /// Returns the encrypted blob (DPAPI envelope).
    fn dpapi_encrypt(&self, data: &[u8]) -> Result<Vec<u8>, StorageError> {
        use windows::Win32::Security::Cryptography::{
            CryptProtectData, CRYPT_INTEGER_BLOB,
        };
        use windows::Win32::System::Memory::{HeapFree, GetProcessHeap, HEAP_FLAGS};

        let mut input_blob = CRYPT_INTEGER_BLOB {
            cbData: data.len() as u32,
            pbData: data.as_ptr() as *mut u8,
        };
        let mut output_blob = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };

        // SAFETY: DPAPI requires raw pointers. Input data is valid for the call duration.
        // In windows 0.58, CryptProtectData returns Result<(), windows::core::Error>.
        unsafe {
            CryptProtectData(
                &mut input_blob,
                None,             // no description
                None,             // no optional entropy
                None,             // reserved
                None,             // no prompt struct
                0,                // flags: 0 = user-scope (not machine-scope)
                &mut output_blob,
            )
        }
        .map_err(|e| {
            error!("DPAPI CryptProtectData failed: {}", e);
            StorageError::Encryption(e.to_string())
        })?;

        // Copy encrypted bytes out of the DPAPI-allocated buffer
        let encrypted = unsafe {
            std::slice::from_raw_parts(output_blob.pbData, output_blob.cbData as usize)
                .to_vec()
        };
        // Free the DPAPI-allocated buffer via the process heap
        unsafe {
            let heap = GetProcessHeap().map_err(|e| StorageError::Encryption(e.to_string()))?;
            let _ = HeapFree(heap, HEAP_FLAGS(0), Some(output_blob.pbData as *mut _));
        }
        Ok(encrypted)
    }

    /// Decrypt a DPAPI blob. Returns plaintext in a `Zeroizing` buffer.
    fn dpapi_decrypt(&self, ciphertext: &[u8]) -> Result<Zeroizing<Vec<u8>>, StorageError> {
        use windows::Win32::Security::Cryptography::{
            CryptUnprotectData, CRYPT_INTEGER_BLOB,
        };
        use windows::Win32::System::Memory::{HeapFree, GetProcessHeap, HEAP_FLAGS};

        let mut input_blob = CRYPT_INTEGER_BLOB {
            cbData: ciphertext.len() as u32,
            pbData: ciphertext.as_ptr() as *mut u8,
        };
        let mut output_blob = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };

        unsafe {
            CryptUnprotectData(
                &mut input_blob,
                None,
                None,
                None,
                None,
                0,
                &mut output_blob,
            )
        }
        .map_err(|e| {
            error!("DPAPI CryptUnprotectData failed: {}", e);
            StorageError::Decryption(e.to_string())
        })?;

        let plaintext = Zeroizing::new(unsafe {
            std::slice::from_raw_parts(output_blob.pbData, output_blob.cbData as usize)
                .to_vec()
        });
        unsafe {
            let heap = GetProcessHeap().map_err(|e| StorageError::Decryption(e.to_string()))?;
            let _ = HeapFree(heap, HEAP_FLAGS(0), Some(output_blob.pbData as *mut _));
        }
        Ok(plaintext)
    }
}

#[cfg(target_os = "windows")]
impl EncryptedStorageBackend for DpapiBackend {
    #[instrument(skip(self, plaintext), fields(path = %path.display()))]
    fn write_encrypted(&self, path: &std::path::Path, plaintext: &[u8]) -> Result<(), StorageError> {
        debug!("encrypting {} bytes to {:?}", plaintext.len(), path);
        let encrypted = self.dpapi_encrypt(plaintext)?;
        std::fs::write(path, &encrypted)?;
        debug!("wrote {} encrypted bytes", encrypted.len());
        Ok(())
    }

    #[instrument(skip(self), fields(path = %path.display()))]
    fn read_decrypted(&self, path: &std::path::Path) -> Result<Zeroizing<Vec<u8>>, StorageError> {
        debug!("reading encrypted file {:?}", path);
        let ciphertext = std::fs::read(path)?;
        let plaintext = self.dpapi_decrypt(&ciphertext)?;
        debug!("decrypted {} bytes", plaintext.len());
        Ok(plaintext)
    }

    fn backend_name(&self) -> &'static str {
        "windows-dpapi"
    }
}

// ---------------------------------------------------------------------------
// macOS / iOS Keychain backend (stub — Phase 3)
// ---------------------------------------------------------------------------

#[cfg(target_os = "macos")]
pub struct KeychainBackend;

#[cfg(target_os = "macos")]
impl EncryptedStorageBackend for KeychainBackend {
    fn write_encrypted(&self, _path: &std::path::Path, _plaintext: &[u8]) -> Result<(), StorageError> {
        Err(StorageError::Encryption(
            "macOS Keychain backend is not yet implemented (Phase 3)".into(),
        ))
    }

    fn read_decrypted(&self, _path: &std::path::Path) -> Result<Zeroizing<Vec<u8>>, StorageError> {
        Err(StorageError::Decryption(
            "macOS Keychain backend is not yet implemented (Phase 3)".into(),
        ))
    }

    fn backend_name(&self) -> &'static str {
        "macos-keychain"
    }
}

// ---------------------------------------------------------------------------
// Linux Dev backend (Mock — for Docker/Development)
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
pub struct LinuxDevBackend;

#[cfg(target_os = "linux")]
impl LinuxDevBackend {
    pub fn new() -> Self {
        LinuxDevBackend
    }

    /// Mock XOR "encryption" for development.
    /// WARNING: This is NOT SECURE and is only for enabling Docker/Linux development.
    fn mock_xor(&self, data: &[u8]) -> Vec<u8> {
        data.iter().map(|b| b ^ 0xFF).collect()
    }
}

#[cfg(target_os = "linux")]
impl EncryptedStorageBackend for LinuxDevBackend {
    #[instrument(skip(self, plaintext), fields(path = %path.display()))]
    fn write_encrypted(&self, path: &std::path::Path, plaintext: &[u8]) -> Result<(), StorageError> {
        debug!("(MOCK) encrypting {} bytes to {:?}", plaintext.len(), path);
        let encrypted = self.mock_xor(plaintext);
        std::fs::write(path, &encrypted)?;
        Ok(())
    }

    #[instrument(skip(self), fields(path = %path.display()))]
    fn read_decrypted(&self, path: &std::path::Path) -> Result<Zeroizing<Vec<u8>>, StorageError> {
        debug!("(MOCK) reading encrypted file {:?}", path);
        let ciphertext = std::fs::read(path)?;
        let plaintext = Zeroizing::new(self.mock_xor(&ciphertext));
        Ok(plaintext)
    }

    fn backend_name(&self) -> &'static str {
        "linux-mock-dev"
    }
}

// ---------------------------------------------------------------------------
// Platform factory
// ---------------------------------------------------------------------------

/// Returns the appropriate backend for the current platform.
/// Panics at startup on unsupported platforms — this is intentional: a memory
/// system that cannot encrypt data must not silently proceed.
pub fn platform_backend() -> Box<dyn EncryptedStorageBackend> {
    #[cfg(target_os = "windows")]
    {
        Box::new(DpapiBackend::new())
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(KeychainBackend)
    }
    #[cfg(target_os = "linux")]
    {
        tracing::warn!("HDMS: Using insecure LinuxDevBackend (Mock XOR). DO NOT USE IN PRODUCTION.");
        Box::new(LinuxDevBackend::new())
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
    {
        panic!(
            "HDMS: no EncryptedStorageBackend implemented for this platform. \
             Data cannot be stored securely. Refusing to start."
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(all(test, target_os = "windows"))]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn dpapi_round_trip() {
        let backend = DpapiBackend::new();
        let plaintext = b"I live in Tel Aviv";

        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        backend
            .write_encrypted(tmp.path(), plaintext)
            .expect("write_encrypted failed");

        let decrypted = backend
            .read_decrypted(tmp.path())
            .expect("read_decrypted failed");

        assert_eq!(decrypted.as_slice(), plaintext);
    }

    #[test]
    fn encrypted_file_is_not_plaintext() {
        let backend = DpapiBackend::new();
        let plaintext = b"sensitive memory fact";

        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        backend
            .write_encrypted(tmp.path(), plaintext)
            .expect("write failed");

        let raw = std::fs::read(tmp.path()).expect("read failed");
        // The raw file must NOT contain the plaintext substring.
        assert!(
            !raw.windows(plaintext.len()).any(|w| w == plaintext),
            "plaintext found in encrypted file — DPAPI encryption did not work"
        );
    }
}
