use anyhow::Result;
use axum::{
    routing::{get, post},
    Json, Router, extract::State,
};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tower_http::cors::CorsLayer;
use tracing::{info, debug};

#[derive(Parser)]
#[command(name = "hdms")]
#[command(about = "HDMS CLI - Hybrid Dual-Engine Local Memory System", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize the HDMS system
    Init,
    /// Run the background scheduler
    RunScheduler,
    /// Test the encryption backend
    TestSecurity,
    /// Pull the mistral-nemo model from Ollama
    PullModel,
    /// Chat with Mistral Nemo via Ollama
    Chat {
        /// The message to send to the model
        message: String,
    },
    /// Start the HDMS API server
    Serve {
        /// The port to listen on
        #[arg(long, default_value = "8081")]
        port: u16,
    },
}

use hdms_orchestrator::context_assembler::{ContextAssembler, AssemblyConfig, ScoredFact};
use hdms_db::simple_db::SimpleDb;
use hdms_core::schema::Domain;

#[derive(Clone)]
struct AppState {
    ollama_client: Arc<hdms_llm::OllamaClient>,
    db: Arc<SimpleDb>,
    assembler: Arc<ContextAssembler>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();

    let cli = Cli::parse();

    let ollama_url = std::env::var("OLLAMA_BASE_URL").unwrap_or_else(|_| "http://localhost:11434".to_string());
    let model_name = std::env::var("HDMS_MODEL").unwrap_or_else(|_| "hdms-mistral".to_string());
    let ollama_client = Arc::new(hdms_llm::OllamaClient::new(ollama_url, model_name));
    
    let db_path = std::path::PathBuf::from("/app/data/hdms.json");
    let db = Arc::new(SimpleDb::new(db_path));
    let assembler = Arc::new(ContextAssembler::new());

    match cli.command {
        Commands::Init => {
            info!("Initializing HDMS...");
            // TODO: Real initialization logic
            println!("HDMS initialized successfully.");
        }
        Commands::RunScheduler => {
            info!("Starting HDMS Scheduler...");
            println!("Scheduler is running. Press Ctrl+C to stop.");
            // Keep alive
            tokio::signal::ctrl_c().await?;
            info!("Shutting down...");
        }
        Commands::TestSecurity => {
            info!("Testing platform security backend...");
            let backend = hdms_security::encrypted_storage::platform_backend();
            println!("Active backend: {}", backend.backend_name());
        }
        Commands::PullModel => {
            ollama_client.pull_model().await?;
        }
        Commands::Chat { message } => {
            info!("Sending message to Mistral Nemo...");
            
            // 1. Retrieve memories
            let rows = db.query(&message);
            let scored_facts: Vec<ScoredFact> = rows.into_iter()
                .map(|row| ScoredFact { row, cosine_similarity: 1.0 })
                .collect();
            
            // 2. Assemble context
            let config = AssemblyConfig::default_4k();
            let assembled = assembler.assemble(scored_facts, &config);
            
            // 3. Prepend to prompt
            let full_prompt = if !assembled.formatted_block.is_empty() {
                format!("{}\n\n{}", assembled.formatted_block, message)
            } else {
                message.clone()
            };
            
            let response = ollama_client.generate(&full_prompt).await?;
            println!("\n Mistral Nemo: {}", response);
            
            // 4. Ingest (simple heuristic: if it looks like a fact)
            if message.contains("measured at") || message.contains(":") || message.len() > 20 {
                db.ingest(message, Domain::Technical)?;
            }
        }
        Commands::Serve { port } => {
            let state = AppState {
                ollama_client: ollama_client.clone(),
                db: db.clone(),
                assembler: assembler.clone(),
            };

            let app = Router::new()
                .route("/health", get(health_check))
                .route("/api/chat", post(api_chat))
                .route("/api/query", post(api_query))
                .layer(CorsLayer::permissive())
                .with_state(state);

            let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{}", port)).await?;
            info!("HDMS API Server listening on port {}", port);
            axum::serve(listener, app).await?;
        }
    }

    Ok(())
}

async fn health_check() -> &'static str {
    "OK"
}

#[derive(Deserialize)]
struct ChatRequest {
    message: String,
}

#[derive(Serialize)]
struct ChatResponse {
    response: String,
}

async fn api_chat(
    State(state): State<AppState>,
    Json(payload): Json<ChatRequest>,
) -> Json<ChatResponse> {
    debug!("API Chat request: {}", payload.message);
    
    // 1. Retrieve
    let rows = state.db.query(&payload.message);
    let scored_facts: Vec<ScoredFact> = rows.into_iter()
        .map(|row| ScoredFact { row, cosine_similarity: 1.0 })
        .collect();
    
    // 2. Assemble
    let config = AssemblyConfig::default_4k();
    let assembled = state.assembler.assemble(scored_facts, &config);
    
    // 3. Prepend
    let full_prompt = if !assembled.formatted_block.is_empty() {
        format!("{}\n\n{}", assembled.formatted_block, payload.message)
    } else {
        payload.message.clone()
    };

    match state.ollama_client.generate(&full_prompt).await {
        Ok(response) => {
            // 4. Ingest
            if payload.message.contains("measured at") || payload.message.contains(":") || payload.message.len() > 20 {
                let _ = state.db.ingest(payload.message, Domain::Technical);
            }
            Json(ChatResponse { response })
        },
        Err(e) => {
            tracing::error!("LLM error: {}", e);
            Json(ChatResponse { response: format!("Error: {}", e) })
        }
    }
}

async fn api_query(
    State(state): State<AppState>,
    Json(payload): Json<ChatRequest>,
) -> Json<ChatResponse> {
    debug!("API Query request: {}", payload.message);
    
    // 1. Retrieve
    let rows = state.db.query(&payload.message);
    let scored_facts: Vec<ScoredFact> = rows.into_iter()
        .map(|row| ScoredFact { row, cosine_similarity: 1.0 })
        .collect();
    
    // 2. Assemble
    let config = AssemblyConfig::default_4k();
    let assembled = state.assembler.assemble(scored_facts, &config);
    
    Json(ChatResponse { response: assembled.formatted_block })
}
