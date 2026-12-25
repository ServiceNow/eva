import statsRaw from './leaderboardStats.json';

export type Domain = 'airline' | 'itsm' | 'medical_hr';
export type DomainOrPooled = Domain | 'pooled';
export const DOMAINS: Domain[] = ['airline', 'itsm', 'medical_hr'];

export const domainLabels: Record<DomainOrPooled, string> = {
  pooled: 'Pooled',
  airline: 'CSM',
  itsm: 'ITSM',
  medical_hr: 'HR',
};

export interface CIPoint {
  point: number;
  ci_lower: number;
  ci_upper: number;
  n?: number;
}

export interface CIPointWithSig extends CIPoint {
  corrected_p?: number;
  raw_p?: number;
  reject?: boolean;
}

export interface MetricBlock {
  pooled: CIPoint | null;
  per_domain: Partial<Record<Domain, CIPoint>>;
}

export interface PerturbationBlock {
  pooled: CIPointWithSig | null;
  per_domain: Partial<Record<Domain, CIPointWithSig>>;
}

export interface SystemStats {
  id: string;
  name: string;
  type: 'cascade' | 's2s' | '2-part';
  stt: string;
  llm: string;
  tts: string;
  clean: Record<string, MetricBlock>;
  perturbation_delta: Record<string, Record<string, PerturbationBlock>>;
  metric_values?: Record<string, Record<string, MetricBlock>>;
  /** Evaluated by an external organization and submitted to us (not run by the EVA team). */
  third_party?: boolean;
}

export const THIRD_PARTY_LABEL = 'Third-Party Evaluated';
export const THIRD_PARTY_NOTE =
  'This evaluation was conducted by an external organization. The results were submitted to us and verified, but not independently reproduced by our team.';

const stats = statsRaw as { systems: SystemStats[] };
export const systems: SystemStats[] = stats.systems;

/**
 * Order systems by architecture group (S2S → Hybrid → Cascade), then
 * alphabetically by name within each group. Used by the heatmaps and the
 * scatter plot so visual ordering is consistent across views.
 */
export function groupedSystems(input: SystemStats[]): SystemStats[] {
  const order: Record<SystemStats['type'], number> = {
    s2s: 0,
    '2-part': 1,
    cascade: 2,
  };
  return [...input].sort(
    (a, b) => order[a.type] - order[b.type] || a.name.localeCompare(b.name),
  );
}

/** Whether `system` has any clean-condition metric data at all. */
export function hasCleanData(system: SystemStats): boolean {
  return Object.keys(system.clean).length > 0;
}

/** Return the CIPoint for `metric` on `system` at `domain` (or pooled). */
export function getValue(system: SystemStats, metric: string, domain: DomainOrPooled): CIPoint | null {
  const block = system.clean[metric];
  if (!block) return null;
  if (domain === 'pooled') return block.pooled;
  return block.per_domain[domain] ?? null;
}

export function getPertValue(
  system: SystemStats,
  metric: string,
  perturbation: string,
  domain: DomainOrPooled,
): CIPointWithSig | null {
  const block = system.perturbation_delta[metric]?.[perturbation];
  if (!block) return null;
  if (domain === 'pooled') return block.pooled;
  return block.per_domain[domain] ?? null;
}

/** Metric-value (not delta) CIPoint for `metric`/`condition` on `system`. */
export function getPertMetricValue(
  system: SystemStats,
  metric: string,
  condition: string,
  domain: DomainOrPooled,
): CIPoint | null {
  const block = system.metric_values?.[metric]?.[condition];
  if (!block) return null;
  if (domain === 'pooled') return block.pooled;
  return block.per_domain[domain] ?? null;
}

// Metric keys (clean) used by the heatmap UI
export const accuracyMetricKeys = ['task_completion', 'agent_speech_fidelity', 'faithfulness'] as const;
export const experienceMetricKeys = ['turn_taking', 'conciseness', 'conversation_progression'] as const;
export const diagnosticMetricKeys = ['response_speed'] as const;

export const accuracyMetricLabels: Record<string, string> = {
  task_completion: 'Task Completion',
  agent_speech_fidelity: 'Speech Fidelity',
  faithfulness: 'Faithfulness',
};
export const experienceMetricLabels: Record<string, string> = {
  turn_taking: 'Turn Taking',
  conciseness: 'Conciseness',
  conversation_progression: 'Conversation Progression',
};
export const diagnosticMetricLabels: Record<string, string> = {
  response_speed: 'Response Speed (s)',
};

export const invertedMetrics = new Set(['response_speed']);

// List of perturbations available in the data (read once from the first system that has any).
export const perturbations: string[] = (() => {
  const seen = new Set<string>();
  for (const s of systems) {
    for (const m of Object.keys(s.perturbation_delta)) {
      for (const p of Object.keys(s.perturbation_delta[m])) {
        seen.add(p);
      }
    }
  }
  return Array.from(seen).sort();
})();

export const perturbationLabels: Record<string, string> = {
  accent: 'Accent',
  background_noise: 'Background Noise',
  both: 'Accent + Noise',
};
