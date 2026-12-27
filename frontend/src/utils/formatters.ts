const CHUNKING_LABELS: Record<string, string> = {
  fixed: "Fixed-size",
  section_aware: "Section-aware",
  semantic: "Semantic",
};

const RETRIEVAL_LABELS: Record<string, string> = {
  hybrid: "Hybrid RRF",
  bm25: "BM25",
  dense: "Dense FAISS",
};

const EMBEDDING_LABELS: Record<string, string> = {
  "all-MiniLM-L6-v2": "MiniLM-L6-v2",
  "BAAI/bge-small-en-v1.5": "BGE-small-en-v1.5",
};

export function formatChunking(strategy: string): string {
  return CHUNKING_LABELS[strategy] ?? strategy;
}

export function formatRetrieval(method: string): string {
  return RETRIEVAL_LABELS[method] ?? method;
}

export function formatEmbedding(model: string): string {
  return EMBEDDING_LABELS[model] ?? model;
}

export function formatConfigLabel(cfg: {
  chunking_strategy: string;
  retrieval_method: string;
  embedding_model?: string;
  top_k?: number;
}): string {
  const parts = [formatChunking(cfg.chunking_strategy), formatRetrieval(cfg.retrieval_method)];
  if (cfg.embedding_model) parts.push(formatEmbedding(cfg.embedding_model));
  if (cfg.top_k !== undefined) parts.push(`K=${cfg.top_k}`);
  return parts.join(" · ");
}

/**
 * Formats an internal experiment ID (e.g. `exp_ofat_v2_ofat_fixed_hybrid_all_MiniLM_L6_v2_k5_n20`)
 * into a clean readable configuration label when structured fields are unavailable.
 */
export function formatExperimentIdLabel(experimentId: string): string {
  const lower = experimentId.toLowerCase();
  let chunking = "Unknown";
  if (lower.includes("section_aware")) chunking = "Section-aware";
  else if (lower.includes("fixed")) chunking = "Fixed-size";
  else if (lower.includes("semantic")) chunking = "Semantic";

  let retrieval = "Unknown";
  if (lower.includes("hybrid")) retrieval = "Hybrid RRF";
  else if (lower.includes("bm25")) retrieval = "BM25";
  else if (lower.includes("dense")) retrieval = "Dense FAISS";

  let embedding = "MiniLM-L6-v2";
  if (lower.includes("bge")) embedding = "BGE-small-en-v1.5";

  const kMatch = lower.match(/_k(\d+)/);
  const kPart = kMatch ? ` · K=${kMatch[1]}` : "";

  if (chunking === "Unknown" && retrieval === "Unknown") {
    return experimentId;
  }
  return `${chunking} · ${retrieval} · ${embedding}${kPart}`;
}
