export interface TopicDescriptor {
  id: string;
  label: string;
  name: string;
  description: string;
  kind: "vertical" | "pool";
  rubrics_nodes?: number;
  no_rubrics_nodes?: number;
  nodes?: number;
  in_session_noise_items?: number;
  authored_probes: number;
  evaluated_probes: number;
  explicit_probes: number;
  implicit_probes: number;
}

export interface EpochMeta {
  epoch: number;
  version: string;
  status: string;
  title: string;
  focus_short?: string;
  focus: string;
  summary: string;
}

export interface BoardCapabilities {
  topic_matrix: boolean;
  mixed_summary: boolean;
  mix_health: boolean;
  whitebox: boolean;
  qa: boolean;
}

export interface BoardMeta {
  board_id: string;
  version: string;
  label: string;
  topic: string;
  dir_rel: string;
  report_name: string;
  report_prefix: string;
  answer_provider: string;
  answer_model: string;
  max_recall_tokens: number;
  target_epoch: number | null;
  bm25_companion_board_id: string | null;
  adapter_count: number;
  probe_count: number;
  capabilities: BoardCapabilities;
}

export interface Manifest {
  schema_version: string;
  bench_name: string;
  target: string;
  companion_card_note: string;
  rules: Record<string, unknown>;
  epochs: EpochMeta[];
  topics: TopicDescriptor[];
  totals: {
    vertical_topics: number;
    active_rubrics_nodes: number;
    pending_rubrics_nodes: number;
    no_rubrics_nodes: number;
    mixed_nodes: number;
    sessions_in_tree: number;
    total_probes: number;
    explicit_probes: number;
    implicit_probes: number;
  };
  boards: BoardMeta[];
}

export interface ProbeRecord {
  probe_id: string;
  kind: "explicit" | "implicit";
  question: string;
  why_needs_memory: string;
  must: string[];
  must_not: string[];
  retrieval_must_not: string[];
  effective_topic: string;
  source_topic: string;
  source_pool: "rubrics" | "mixed";
  is_routed: boolean;
  node_id: string;
  node_title: string;
  node_path: string;
  epoch: number;
  turns_count: number;
  rubrics_status: string;
  display_rank: number;
}

export interface ProbesDoc {
  schema_version: string;
  count: number;
  probes: ProbeRecord[];
}

export interface NodesIndexItem {
  node_id: string;
  topic: string;
  bucket: "rubrics" | "no-rubrics" | "mixed";
  epoch: number;
  path: string;
  title: string;
  summary: string;
  goal: string;
  tags: string[];
  keywords: string[];
  rubrics_status: string;
  turns_count: number;
  est_tokens: number;
  probe_count: number;
  in_session_noise_count: number;
  history_links: string[];
}

export interface NodesIndexDoc {
  schema_version: string;
  count: number;
  nodes: NodesIndexItem[];
}

export interface ResourceMessage {
  role: "user" | "assistant" | "toolResult" | "custom_message";
  content: string;
  tool_name?: string;
  custom_type?: string;
  tool_calls?: Array<{ name?: string; arguments?: Record<string, unknown> }>;
}

export interface InSessionNoiseItem {
  id: string;
  label: string;
  keywords: string[];
}

export interface NodeDetail extends NodesIndexItem {
  conclusions: string[];
  reusable_experience: string[];
  in_session_noise: InSessionNoiseItem[];
  resource: Array<{ session_id?: number; source_session?: string; messages: ResourceMessage[] }>;
  probes: Array<{
    probe_id: string;
    kind: "explicit" | "implicit";
    effective_topic: string;
    is_routed: boolean;
    question: string;
  }>;
}

export interface TopicMatrixCell {
  P: number;
  P_explicit: number;
  P_implicit: number;
  strict_pass_rate: number;
  probe_count: number;
  N_composite: number;
  N_in_topic?: number | null;
  N_global?: number | null;
  N_noise_write: number;
  N_cross_leak: number;
  N_neg_retrieve: number;
  N_correction: number;
}

export interface MixedSummary {
  probe_count: number;
  P: number;
  P_explicit: number;
  P_implicit: number;
  strict_pass_rate: number;
  N1_intra: number | null;
  N_cross_leak: number;
  N_correction: number;
}

export interface AdapterSummary {
  adapter: string;
  eval_llm: string;
  scores: Record<string, number>;
  topic_matrix?: Record<string, TopicMatrixCell> | null;
  mixed_summary?: MixedSummary | null;
  coding_balance_check?: { p_coding?: number } | null;
  performance: {
    memorize_latency_s?: number;
    retrieve_p50_ms?: number;
    retrieve_p95_ms?: number;
    answer_p50_ms?: number;
    answer_p95_ms?: number;
    avg_raw_chunks?: number;
    avg_retrieved_chunks?: number;
    avg_billed_context_tokens?: number | null;
  };
  whitebox_summary: {
    total_files: number;
    n_noise_write: number | null;
    n_intra_noise_write: number | null;
    leaked_no_rubrics_ids: string[];
    leaked_in_session_noise_ids: string[];
    coding_rubrics_captured: boolean;
    audit_summary: string;
  };
}

export interface MixBucketHealth {
  rubrics_nodes: number;
  no_rubrics_nodes: number;
  node_ratio_str: string;
  rubrics_turns: number;
  no_rubrics_turns: number;
  turn_noise_share_pct: number;
  rubrics_est_tokens: number;
  no_rubrics_est_tokens: number;
  token_noise_share_pct: number;
  meets_node_target: boolean;
  node_gap_to_target: number;
}

export interface BoardSummary {
  schema_version: string;
  board_id: string;
  version: string;
  label: string;
  topic: string;
  dir_rel: string;
  report_name: string;
  bm25_companion_board_id: string | null;
  meta: Record<string, unknown>;
  mix_plan: {
    topics?: string[];
    pool_counts?: {
      total_sessions?: number;
      total_rubrics?: number;
      total_no_rubrics?: number;
      total_mixed?: number;
      by_topic?: Record<string, { rubrics: number; no_rubrics: number; probes: number }>;
    };
    epochs?: Array<{ epoch: number; sessions_count: number; cumulative_sessions_sha256?: string }>;
    mix_health?: {
      global: MixBucketHealth;
      by_topic: Record<string, MixBucketHealth>;
      mixed?: { nodes: number; turns: number; est_tokens: number; in_session_noise_items: number };
    };
    schedule?: Array<{
      session_index: number;
      epoch: number;
      simulated_timestamp: string;
      topic: string;
      bucket: string;
      node_id: string;
      is_target_memory: boolean;
    }>;
  };
  results: AdapterSummary[];
}

export interface QaIndex {
  schema_version: string;
  board_id: string;
  probe_count: number;
  probes: Array<{
    probe_id: string;
    topic: string;
    kind: "explicit" | "implicit";
    node_id: string;
    question: string;
    has_gap: boolean;
    adapters: Record<
      string,
      {
        score: number;
        strict_pass: boolean;
        retrieved_chunks_count: number;
        leaked_retrieval_terms: string[];
      }
    >;
  }>;
}

export interface QaAnswerItem {
  adapter: string;
  eval_llm: string;
  score: number;
  strict_pass: boolean;
  any_must_not_violation: boolean;
  reason: string;
  answer: string;
  retrieved_chunks_count: number;
  raw_retrieved_chunks_count: number;
  retrieve_latency_ms?: number;
  answer_latency_ms?: number;
  leaked_retrieval_terms: string[];
  retrieved_sources: Array<{ source?: string; track?: string; score?: number; excerpt?: string }>;
}

export interface QaShard {
  schema_version: string;
  board_id: string;
  probe_id: string;
  topic: string;
  kind: "explicit" | "implicit";
  node_id: string;
  question: string;
  has_gap: boolean;
  answers: QaAnswerItem[];
}

export interface WhiteboxFileUnit {
  track: string;
  name: string;
  description: string;
  content: string;
  chars: number;
  bucket: string;
  topic: string;
  node_id: string;
  session_index: number | null;
  entities?: Array<{ name: string; entity_type?: string }>;
}

export interface WhiteboxAdapterData {
  adapter: string;
  title: string;
  kind_label: string;
  eval_llm: string;
  n_noise_write: number;
  n_intra_noise_write?: number;
  leaked_no_rubrics_ids: string[];
  leaked_in_session_noise_ids?: string[];
  in_session_noise_total?: number;
  audit_summary: string;
  total_files: number;
  total_chars: number;
  rubric_units: number;
  noise_units: number;
  cross_units: number;
  files: WhiteboxFileUnit[];
  graph?: {
    nodes: Array<{ name: string; count: number; rubrics: number; no_rubrics: number; entity_type?: string }>;
    edges: Array<{ source: string; target: string; weight: number }>;
  };
  entity_stats?: { total_entities: number; total_memory_links: number };
}

export interface WhiteboxPayload {
  board_id: string;
  version: string;
  label: string;
  adapters: WhiteboxAdapterData[];
}
