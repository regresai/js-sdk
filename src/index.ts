/**
 * Regres.ai SDK for spot auditing AI outputs.
 *
 * @example
 * ```typescript
 * import { RegresAI } from '@regresai/sdk';
 *
 * const client = new RegresAI({
 *   apiKey: process.env.REGRESAI_API_KEY!,
 *   projectId: process.env.REGRESAI_PROJECT_ID!,
 *   sampleRate: 0.10,
 * });
 *
 * await client.record({
 *   input: { query: 'What is the weather?' },
 *   output: { answer: 'Sunny, 72F' },
 *   modelVersion: 'gpt-4-0125',
 *   confidenceScore: 0.92,
 * });
 *
 * // On shutdown
 * await client.close();
 * ```
 */

const VERSION = '0.1.0';
const DEFAULT_BASE_URL = 'https://app.regres.ai';
const DEFAULT_SAMPLE_RATE = 0.05;
const DEFAULT_BATCH_SIZE = 50;
const DEFAULT_FLUSH_INTERVAL_MS = 5000;
const DEFAULT_MAX_RETRIES = 3;
const DEFAULT_RETRY_BACKOFF_MS = 1000;
const DEFAULT_RESERVOIR_SIZE = 10000;
const DEFAULT_RESERVOIR_WINDOW_MS = 3600000;
const MAX_BATCH_SIZE = 100;

export interface RegresAIConfig {
  /** Your Regres.ai API key (regres_live_xxx) */
  apiKey: string;
  /** The project UUID */
  projectId: string;
  /** API base URL (default: https://app.regres.ai) */
  baseUrl?: string;
  /** Sampling strategy: "random" | "confidence" | "stratified" | "composite" */
  samplingStrategy?: string;
  /** Probability of sampling each entry (0.0-1.0, default: 0.05) */
  sampleRate?: number;
  /** JSON path to confidence score in output */
  confidenceField?: string;
  /** Boost factor for low-confidence entries (default: 2.0) */
  confidenceAlpha?: number;
  /** Fields for stratified sampling */
  strataFields?: string[];
  /** Max entries per time window (default: 10000) */
  reservoirSize?: number;
  /** Window in ms (default: 3600000) */
  reservoirWindowMs?: number;
  /** Entries per API batch (default: 50) */
  batchSize?: number;
  /** Ms between automatic flushes (default: 5000) */
  flushIntervalMs?: number;
  /** Number of retry attempts (default: 3) */
  maxRetries?: number;
  /** Base retry backoff in ms (default: 1000) */
  retryBackoffMs?: number;
  /** Custom fetch implementation (for testing or Node < 18) */
  fetchFn?: typeof fetch;
}

export interface EntryInput {
  /** Arbitrary input data */
  input: unknown;
  /** Arbitrary output data */
  output: unknown;
  /** Model version (e.g. "gpt-4-0125") */
  modelVersion?: string;
  /** Agent version (e.g. "v2.3.1") */
  agentVersion?: string;
  /** Confidence score 0.0-1.0 */
  confidenceScore?: number;
  /** Execution time in milliseconds */
  executionTimeMs?: number;
  /** Session ID for multi-turn correlation */
  sessionId?: string;
  /** User-defined tags */
  tags?: Record<string, string>;
  /** When the interaction occurred (defaults to now) */
  occurredAt?: Date;
  /** Idempotency key for dedup */
  idempotencyKey?: string;
}

interface WireEntry {
  project_id: string;
  input: unknown;
  output: unknown;
  model_version?: string;
  agent_version?: string;
  confidence_score?: number;
  execution_time_ms?: number;
  session_id?: string;
  tags?: Record<string, string>;
  occurred_at?: string;
  idempotency_key?: string;
  sdk_metadata?: Record<string, unknown>;
}

class Reservoir {
  private maxSize: number;
  private windowMs: number;
  private count = 0;
  private windowStart = Date.now();

  constructor(maxSize: number, windowMs: number) {
    this.maxSize = maxSize;
    this.windowMs = windowMs;
  }

  tryAcquire(): boolean {
    const now = Date.now();
    if (now - this.windowStart >= this.windowMs) {
      this.count = 0;
      this.windowStart = now;
    }
    if (this.count >= this.maxSize) {
      return false;
    }
    this.count++;
    return true;
  }
}

class Sampler {
  private strategy: string;
  private sampleRate: number;
  private confidenceAlpha: number;
  private confidenceField: string;

  constructor(config: RegresAIConfig) {
    this.strategy = config.samplingStrategy || 'random';
    this.sampleRate = Math.max(0, Math.min(1, config.sampleRate ?? DEFAULT_SAMPLE_RATE));
    this.confidenceAlpha = config.confidenceAlpha ?? 2.0;
    this.confidenceField = config.confidenceField || '';
  }

  shouldSample(entry: EntryInput): boolean {
    switch (this.strategy) {
      case 'confidence':
        return this.confidenceSample(entry);
      case 'composite':
        return this.confidenceSample(entry) || Math.random() < this.sampleRate;
      default:
        return Math.random() < this.sampleRate;
    }
  }

  private confidenceSample(entry: EntryInput): boolean {
    let confidence = 1.0;

    if (entry.confidenceScore !== undefined) {
      confidence = entry.confidenceScore;
    } else if (this.confidenceField) {
      confidence = this.extractFloat(entry.output, this.confidenceField, 1.0);
    }

    const effectiveRate = Math.min(
      1.0,
      this.sampleRate * (1 + this.confidenceAlpha * (1 - confidence)),
    );
    return Math.random() < effectiveRate;
  }

  private extractFloat(obj: unknown, path: string, defaultVal: number): number {
    if (typeof obj !== 'object' || obj === null) return defaultVal;
    const parts = path.split('.');
    let current: unknown = obj;
    for (const part of parts) {
      if (typeof current !== 'object' || current === null) return defaultVal;
      current = (current as Record<string, unknown>)[part];
    }
    const num = Number(current);
    return isNaN(num) ? defaultVal : num;
  }
}

export class RegresAI {
  private config: Required<
    Pick<
      RegresAIConfig,
      | 'apiKey'
      | 'projectId'
      | 'baseUrl'
      | 'batchSize'
      | 'flushIntervalMs'
      | 'maxRetries'
      | 'retryBackoffMs'
    >
  >;
  private sampler: Sampler;
  private reservoir: Reservoir;
  private buffer: WireEntry[] = [];
  private closed = false;
  private flushTimer: ReturnType<typeof setInterval>;
  private fetchFn: typeof fetch;

  constructor(config: RegresAIConfig) {
    if (!config.apiKey) throw new Error('regresai: apiKey is required');
    if (!config.projectId) throw new Error('regresai: projectId is required');

    this.config = {
      apiKey: config.apiKey,
      projectId: config.projectId,
      baseUrl: (config.baseUrl || DEFAULT_BASE_URL).replace(/\/$/, ''),
      batchSize: Math.min(config.batchSize || DEFAULT_BATCH_SIZE, MAX_BATCH_SIZE),
      flushIntervalMs: config.flushIntervalMs || DEFAULT_FLUSH_INTERVAL_MS,
      maxRetries: config.maxRetries ?? DEFAULT_MAX_RETRIES,
      retryBackoffMs: config.retryBackoffMs || DEFAULT_RETRY_BACKOFF_MS,
    };

    this.sampler = new Sampler(config);
    this.reservoir = new Reservoir(
      config.reservoirSize || DEFAULT_RESERVOIR_SIZE,
      config.reservoirWindowMs || DEFAULT_RESERVOIR_WINDOW_MS,
    );
    this.fetchFn = config.fetchFn || globalThis.fetch.bind(globalThis);

    // Background flush
    this.flushTimer = setInterval(() => {
      this.flush().catch(() => {});
    }, this.config.flushIntervalMs);

    // Unref timer so it doesn't keep Node alive
    if (typeof this.flushTimer === 'object' && 'unref' in this.flushTimer) {
      (this.flushTimer as NodeJS.Timeout).unref();
    }
  }

  /**
   * Record an AI interaction for spot auditing.
   * The entry is sampled client-side — most calls return immediately.
   */
  async record(entry: EntryInput): Promise<void> {
    if (this.closed) throw new Error('regresai: client is closed');

    // Sampling
    if (!this.sampler.shouldSample(entry)) return;
    if (!this.reservoir.tryAcquire()) return;

    const wire: WireEntry = {
      project_id: this.config.projectId,
      input: entry.input,
      output: entry.output,
      sdk_metadata: {
        sdk: 'js',
        version: VERSION,
      },
    };

    if (entry.modelVersion) wire.model_version = entry.modelVersion;
    if (entry.agentVersion) wire.agent_version = entry.agentVersion;
    if (entry.confidenceScore !== undefined) wire.confidence_score = entry.confidenceScore;
    if (entry.executionTimeMs) wire.execution_time_ms = entry.executionTimeMs;
    if (entry.sessionId) wire.session_id = entry.sessionId;
    if (entry.tags && Object.keys(entry.tags).length > 0) wire.tags = entry.tags;
    wire.occurred_at = (entry.occurredAt || new Date()).toISOString();
    if (entry.idempotencyKey) wire.idempotency_key = entry.idempotencyKey;

    this.buffer.push(wire);

    if (this.buffer.length >= this.config.batchSize) {
      await this.flush();
    }
  }

  /** Send all buffered entries immediately. */
  async flush(): Promise<void> {
    if (this.buffer.length === 0) return;

    const entries = this.buffer.splice(0);

    for (let i = 0; i < entries.length; i += MAX_BATCH_SIZE) {
      const batch = entries.slice(i, i + MAX_BATCH_SIZE);
      try {
        await this.sendBatch(batch);
      } catch {
        // Re-buffer failed entries (best effort)
        this.buffer.unshift(...batch);
        return;
      }
    }
  }

  /** Flush remaining entries and release resources. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    clearInterval(this.flushTimer);
    await this.flush();
  }

  private async sendBatch(entries: WireEntry[]): Promise<void> {
    const url = `${this.config.baseUrl}/api/v1/audit/ingest/batch`;
    const body = JSON.stringify({ entries });

    let lastError: Error | undefined;

    for (let attempt = 0; attempt <= this.config.maxRetries; attempt++) {
      if (attempt > 0) {
        const backoff = this.config.retryBackoffMs * Math.pow(2, attempt - 1);
        await new Promise((r) => setTimeout(r, backoff));
      }

      try {
        const resp = await this.fetchFn(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${this.config.apiKey}`,
            'User-Agent': `regresai-js/${VERSION}`,
          },
          body,
        });

        if (resp.ok) return;
        if (resp.status >= 400 && resp.status < 500) return; // Don't retry client errors

        lastError = new Error(`API returned ${resp.status}`);
      } catch (e) {
        lastError = e instanceof Error ? e : new Error(String(e));
      }
    }

    if (lastError) throw lastError;
  }
}

export default RegresAI;
