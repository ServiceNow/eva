import { useState } from 'react';
import { Archive } from 'lucide-react';
import { Section } from '../layout/Section';
import { ScatterPlot } from './ScatterPlot';
import { MetricHeatmap } from './MetricHeatmap';
import { Perturbations } from './Perturbations';
import { SttTranscription } from './SttTranscription';
import type { AggregateColumn } from './MetricHeatmap';
import { englishSystems, ENGLISH_PASS_K } from '../../data/englishData';
import {
  systems as archivedSystems,
  accuracyMetricKeys, experienceMetricKeys,
  accuracyMetricLabels, experienceMetricLabels,
  domainLabels,
  type DomainOrPooled,
} from '../../data/leaderboardData';
import { useThemeColors } from '../../styles/theme';

const DOMAIN_TABS: DomainOrPooled[] = ['pooled', 'airline', 'itsm', 'medical_hr'];

const accuracyAggregates: AggregateColumn[] = [
  { key: 'eva_a_pass', label: 'EVA-A pass@1', metric: 'EVA-A_pass' },
  { key: 'eva_a_mean', label: 'EVA-A Mean',  metric: 'EVA-A_mean' },
];
const experienceAggregates: AggregateColumn[] = [
  { key: 'eva_x_pass', label: 'EVA-X pass@1', metric: 'EVA-X_pass' },
  { key: 'eva_x_mean', label: 'EVA-X Mean',  metric: 'EVA-X_mean' },
];

/** Trials per scenario behind pass@k and pass^k in the earlier release's English runs. */
const ARCHIVED_PASS_K = 5;

interface LeaderboardSectionProps {
  /**
   * Show the earlier EVA release's English results, with its perturbation and transcription analyses, instead of
   * the current English results.
   */
  archived?: boolean;
}

export function LeaderboardSection({ archived = false }: LeaderboardSectionProps) {
  const colors = useThemeColors();
  const [domain, setDomain] = useState<DomainOrPooled>('pooled');
  const systems = archived ? archivedSystems : englishSystems;

  return (
    <Section
      id="leaderboard"
      title={archived ? 'Archived English Results' : 'English Results'}
      subtitle="Results across three domains (CSM, ITSM, HR). Pooled by default; toggle to inspect a single domain."
    >
      <div className="space-y-8">
        {archived && (
          <div className="flex gap-3 rounded-xl border border-amber/30 bg-amber/5 p-4 text-sm text-text-secondary leading-relaxed">
            <Archive className="w-5 h-5 text-amber flex-shrink-0 mt-0.5" />
            <p>
              These are the English results from the earlier version of EVA-Bench described in the{' '}
              <a href="https://aclanthology.org/2026.findings-emnlp.2182/" target="_blank" rel="noopener noreferrer" className="underline hover:text-text-primary">paper</a>,
              kept here for reference. Scores are not directly comparable with the current English and multilingual results,
              which use an updated version of the benchmark.
            </p>
          </div>
        )}

        {/* Domain Toggle */}
        <div className="inline-flex rounded-lg border border-border-default bg-bg-secondary p-1">
          {DOMAIN_TABS.map(d => (
            <button
              key={d}
              onClick={() => setDomain(d)}
              className={`px-3 py-1.5 text-sm rounded-md transition-colors ${
                domain === d ? 'bg-bg-primary text-text-primary' : 'text-text-muted hover:text-text-secondary'
              }`}
            >
              {domainLabels[d]}
            </button>
          ))}
        </div>

        <ScatterPlot systems={systems} domain={domain} passK={archived ? ARCHIVED_PASS_K : ENGLISH_PASS_K} />

        <MetricHeatmap
          title="Accuracy Metrics (EVA-A)"
          description="Per-metric scores for accuracy. All values normalized to 0-1 (higher is better). 95% bootstrap confidence intervals shown for each value."
          metricKeys={accuracyMetricKeys}
          metricLabels={accuracyMetricLabels}
          baseColor={colors.accent.purple}
          aggregateColumns={accuracyAggregates}
          aggregateColor="#F59E0B"
          systems={systems}
          wrapNames={!archived}
        />

        <MetricHeatmap
          title="Experience Metrics (EVA-X)"
          description="Per-metric scores for conversational experience. All values normalized to 0-1 (higher is better). 95% bootstrap confidence intervals shown for each value."
          metricKeys={experienceMetricKeys}
          metricLabels={experienceMetricLabels}
          baseColor={colors.accent.blue}
          aggregateColumns={experienceAggregates}
          aggregateColor="#F59E0B"
          systems={systems}
          wrapNames={!archived}
        />

        {archived && (
          <>
            <Perturbations systems={systems} />
            <SttTranscription systems={systems} />
          </>
        )}
      </div>
    </Section>
  );
}
