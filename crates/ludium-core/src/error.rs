use thiserror::Error;

#[derive(Error, Debug)]
pub enum LudiumError {
    #[error("Resource not found: {0}")]
    NotFound(String),
    #[error("Resource already exists: {0}")]
    AlreadyExists(String),
    #[error("Invalid state: {0}")]
    InvalidState(String),
    #[error("Database error: {0}")]
    Database(String),
    #[error("Parse error: {0}")]
    Parse(String),
    #[error("Validation error: {0}")]
    ValidationError(String),
    #[error("Provider error: {0}")]
    Provider(String),
    #[error("IO error: {0}")]
    Io(String),
}

impl From<sqlx::Error> for LudiumError {
    fn from(e: sqlx::Error) -> Self {
        LudiumError::Database(e.to_string())
    }
}

impl From<std::io::Error> for LudiumError {
    fn from(e: std::io::Error) -> Self {
        LudiumError::Io(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, LudiumError>;
