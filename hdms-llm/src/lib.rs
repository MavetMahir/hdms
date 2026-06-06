use anyhow::Result;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("Ollama API error: {0}")]
    ApiError(String),
    #[error("HTTP error: {0}")]
    HttpError(#[from] reqwest::Error),
}

pub struct OllamaClient {
    base_url: String,
    model: String,
    client: reqwest::Client,
}

#[derive(Serialize)]
struct GenerateRequest {
    model: String,
    prompt: String,
    stream: bool,
}

#[derive(Deserialize)]
struct GenerateResponse {
    response: String,
}

impl OllamaClient {
    pub fn new(base_url: String, model: String) -> Self {
        Self {
            base_url,
            model,
            client: reqwest::Client::new(),
        }
    }

    pub async fn generate(&self, prompt: &str) -> Result<String, LlmError> {
        let url = format!("{}/api/generate", self.base_url);
        debug!("Calling Ollama API at {} for model {}", url, self.model);

        let request = GenerateRequest {
            model: self.model.clone(),
            prompt: prompt.to_string(),
            stream: false,
        };

        let response = self.client
            .post(&url)
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());
            return Err(LlmError::ApiError(error_text));
        }

        let gen_response: GenerateResponse = response.json().await?;
        Ok(gen_response.response)
    }

    pub async fn pull_model(&self) -> Result<()> {
        let url = format!("{}/api/pull", self.base_url);
        info!("Pulling model {} from Ollama...", self.model);

        let request = serde_json::json!({
            "name": self.model,
            "stream": false
        });

        let response = self.client
            .post(&url)
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());
            return Err(anyhow::anyhow!("Failed to pull model: {}", error_text));
        }

        info!("Model {} pulled successfully.", self.model);
        Ok(())
    }
}
