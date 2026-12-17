/// Errors of the library.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// An argument is not valid.
    Invalid(String),
    /// An internal condition did not hold (for example, no augmenting path exists).
    Logic(String),
    /// There is no GPU that can be used, or it failed.
    Unavailable(String),
    /// The problem does not fit into the memory of the GPU.
    OutOfMemory(String),
}

impl Error {
    pub fn invalid(s: impl Into<String>) -> Self {
        Error::Invalid(s.into())
    }
    pub fn logic(s: impl Into<String>) -> Self {
        Error::Logic(s.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(s) | Error::Logic(s) | Error::Unavailable(s) | Error::OutOfMemory(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
