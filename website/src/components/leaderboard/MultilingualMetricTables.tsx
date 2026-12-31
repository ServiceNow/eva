import { useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight } from 'lucide-react';
import { MetricHeatmap, type AggregateColumn } from './MetricHeatmap';
import { PairedGapChart, type GapSystem, type TestFamily } from './PairedGapChart';
import {
  accuracyMetricKeys, experienceMetricKeys,
  accuracyMetricLabels, experienceMetricLabels,
  type DomainOrPooled, type MetricBlock, type SystemStats,
} from '../../data/leaderboardData';
import { useThemeColors } from '../../styles/theme';

export interface TableSystem extends GapSystem {
  tables: Record<string, Record<string, MetricBlock>>;
  third_party?: boolean;
}

const DEFAULT_LANGUAGE = 'multilingual';
const MULTILINGUAL = 'multilingual';
const LANGUAGE_ORDER = [MULTILINGUAL, 'en', 'fr', 'es', 'it', 'de', 'nl', 'ja', 'ko', 'hi'];

function orderLanguages<T extends { code: string }>(languages: T[]): T[] {
  const rank = (code: string) => {
    const i = LANGUAGE_ORDER.indexOf(code);
    return i === -1 ? LANGUAGE_ORDER.length : i;
  };
  return [...languages].sort((a, b) => rank(a.code) - rank(b.code));
}

const accuracyAggregates: AggregateColumn[] = [
  { key: 'eva_a_pass', label: 'EVA-A pass@1', metric: 'EVA-A_pass' },
  { key: 'eva_a_mean', label: 'EVA-A Mean', metric: 'EVA-A_mean' },
];
const experienceAggregates: AggregateColumn[] = [
  { key: 'eva_x_pass', label: 'EVA-X pass@1', metric: 'EVA-X_pass' },
  { key: 'eva_x_mean', label: 'EVA-X Mean', metric: 'EVA-X_mean' },
];

const multilingualAccuracyAggregates: AggregateColumn[] = [
  { key: 'eva_a_pass', label: 'EVA-A pass@1', metric: 'EVA-A_pass' },
  { key: 'eva_a_pass_k', label: 'EVA-A pass^k', metric: 'EVA-A_pass_k' },
  { key: 'eva_a_mean', label: 'EVA-A Mean', metric: 'EVA-A_mean' },
];
const multilingualExperienceAggregates: AggregateColumn[] = [
  { key: 'eva_x_pass', label: 'EVA-X pass@1', metric: 'EVA-X_pass' },
  { key: 'eva_x_pass_k', label: 'EVA-X pass^k', metric: 'EVA-X_pass_k' },
  { key: 'eva_x_mean', label: 'EVA-X Mean', metric: 'EVA-X_mean' },
];

const accuracyGapMetrics = [
  { key: 'EVA-A_pass', label: 'EVA-A pass@1' },
  ...accuracyMetricKeys.map(key => ({ key, label: accuracyMetricLabels[key] })),
];
const experienceGapMetrics = [
  { key: 'EVA-X_pass', label: 'EVA-X pass@1' },
  ...experienceMetricKeys.map(key => ({ key, label: experienceMetricLabels[key] })),
];

/** The widest paired interval in a domain view, over every system, language and metric, so all charts share a scale. */
function gapRange(systems: TableSystem[], domain: DomainOrPooled): [number, number] {
  const gaps = systems.flatMap(s =>
    Object.values(s.gaps).flatMap(blocks =>
      Object.values(blocks).flatMap(block => {
        const gap = domain === 'pooled' ? block.pooled : block.per_domain[domain];
        return gap ? [gap] : [];
      }),
    ),
  );
  return [Math.min(0, ...gaps.map(g => g.ci_lower)), Math.max(0, ...gaps.map(g => g.ci_upper))];
}

/** Adapts one language's scores to the SystemStats shape MetricHeatmap expects (the name shows as the LLM). */
function systemsForLanguage(systems: TableSystem[], language: string): SystemStats[] {
  return systems.flatMap(s => {
    const clean = s.tables[language];
    if (!clean) return [];
    return [{ id: s.id, name: s.name, type: s.type, stt: '-', llm: s.name, tts: '-', clean, perturbation_delta: {}, third_party: s.third_party }];
  });
}

interface MultilingualMetricTablesProps {
  systems: TableSystem[];
  languages: { code: string; label: string }[];
  gapTests: Record<DomainOrPooled, TestFamily>;
}

export function MultilingualMetricTables({ systems, languages: scoredLanguages, gapTests }: MultilingualMetricTablesProps) {
  const colors = useThemeColors();
  const languages = orderLanguages([{ code: MULTILINGUAL, label: 'Multilingual' }, ...scoredLanguages]);
  const isMultilingual = (code: string) => code === MULTILINGUAL;
  const [language, setLanguage] = useState(
    languages.some(l => l.code === DEFAULT_LANGUAGE) ? DEFAULT_LANGUAGE : languages[0].code,
  );
  const [accuracyDomain, setAccuracyDomain] = useState<DomainOrPooled>('pooled');
  const [experienceDomain, setExperienceDomain] = useState<DomainOrPooled>('pooled');
  const tableSystems = systemsForLanguage(systems, language);
  const multilingual = isMultilingual(language);
  const label = languages.find(l => l.code === language)?.label ?? language;
  const multilingualNote = multilingual
    ? ` Multilingual: the average over all ${scoredLanguages.length} languages of each scenario's score, over scenarios scored in every language. Pass@1 averages a scenario's pass rate across languages and pass^k requires passing in every language.`
    : '';
  const step = (direction: 1 | -1) => {
    const index = languages.findIndex(l => l.code === language);
    setLanguage(languages[(index + direction + languages.length) % languages.length].code);
  };

  return (
    <div className="sm:bg-bg-secondary sm:rounded-xl sm:border sm:border-border-default sm:p-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-lg font-semibold text-text-primary">Per-language metrics</h3>
        <div className="flex items-center gap-2" role="group" aria-label="Language">
          <button
            onClick={() => step(-1)}
            className="p-2 rounded-lg border border-border-default bg-bg-primary text-text-muted hover:text-text-primary hover:border-purple/40 transition-colors"
            aria-label="Previous language"
          >
            <ChevronLeft className="w-5 h-5" />
          </button>
          <label className="relative inline-flex items-center">
            <span className="sr-only">Language</span>
            <select
              value={language}
              onChange={e => setLanguage(e.target.value)}
              className="appearance-none rounded-lg border border-purple/40 bg-bg-primary text-text-primary text-xl font-bold min-w-48 text-center pl-4 pr-10 py-2 cursor-pointer hover:border-purple/60 focus:outline-none focus:border-purple/60"
            >
              {languages.map(l => <option key={l.code} value={l.code}>{l.label}</option>)}
            </select>
            <ChevronDown className="w-5 h-5 absolute right-3 pointer-events-none text-text-muted" />
          </label>
          <button
            onClick={() => step(1)}
            className="p-2 rounded-lg border border-border-default bg-bg-primary text-text-muted hover:text-text-primary hover:border-purple/40 transition-colors"
            aria-label="Next language"
          >
            <ChevronRight className="w-5 h-5" />
          </button>
        </div>
      </div>

      <MetricHeatmap
        title={`Accuracy Metrics (EVA-A) — ${label}`}
        description={`Per-metric scores for accuracy. All values normalized to 0-1 (higher is better). 95% bootstrap confidence intervals shown for each value.${multilingualNote}`}
        metricKeys={accuracyMetricKeys}
        metricLabels={accuracyMetricLabels}
        baseColor={colors.accent.purple}
        aggregateColumns={multilingual ? multilingualAccuracyAggregates : accuracyAggregates}
        aggregateColor="#F59E0B"
        systems={tableSystems}
        domain={accuracyDomain}
        onDomainChange={setAccuracyDomain}
        wrapNames
      />

      {!multilingual && (
        <PairedGapChart
          title={`Accuracy paired differences (EVA-A) — ${label} vs English`}
          systems={systems}
          language={language}
          languageLabel={label}
          domain={accuracyDomain}
          family={gapTests[accuracyDomain]}
          range={gapRange(systems, accuracyDomain)}
          metrics={accuracyGapMetrics}
          color={colors.accent.purple}
        />
      )}

      <MetricHeatmap
        title={`Experience Metrics (EVA-X) — ${label}`}
        description={`Per-metric scores for conversational experience. All values normalized to 0-1 (higher is better). 95% bootstrap confidence intervals shown for each value.${multilingualNote}`}
        metricKeys={experienceMetricKeys}
        metricLabels={experienceMetricLabels}
        baseColor={colors.accent.blue}
        aggregateColumns={multilingual ? multilingualExperienceAggregates : experienceAggregates}
        aggregateColor="#F59E0B"
        systems={tableSystems}
        domain={experienceDomain}
        onDomainChange={setExperienceDomain}
        wrapNames
      />

      {!multilingual && (
        <PairedGapChart
          title={`Experience paired differences (EVA-X) — ${label} vs English`}
          systems={systems}
          language={language}
          languageLabel={label}
          domain={experienceDomain}
          family={gapTests[experienceDomain]}
          range={gapRange(systems, experienceDomain)}
          metrics={experienceGapMetrics}
          color={colors.accent.blue}
        />
      )}
    </div>
  );
}
