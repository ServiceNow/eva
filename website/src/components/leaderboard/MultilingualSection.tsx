import { useState } from 'react';
import { ChevronLeft, ChevronRight, Lightbulb } from 'lucide-react';
import { Section } from '../layout/Section';
import { EvaScatterChart, type ScatterPoint } from './ScatterPlot';
import { MultilingualMetricTables, type TableSystem } from './MultilingualMetricTables';
import type { TestFamily } from './PairedGapChart';
import multilingualRaw from '../../data/multilingualData.json';
import { domainLabels, type CIPoint, type Domain, type DomainOrPooled } from '../../data/leaderboardData';

const DOMAIN_TABS: DomainOrPooled[] = ['pooled', 'airline', 'itsm', 'medical_hr'];

type MetricPair = { 'EVA-A_pass': CIPoint; 'EVA-X_pass': CIPoint };

interface MultilingualSystem extends TableSystem {
  note?: string;
  languages: Record<string, { pooled?: MetricPair; per_domain: Partial<Record<Domain, MetricPair>> }>;
}

const multilingual = multilingualRaw as {
  snapshot_label: string;
  languages: { code: string; label: string }[];
  systems: MultilingualSystem[];
  gap_tests: Record<DomainOrPooled, TestFamily>;
};

const languageCount = multilingual.languages.filter(l => !l.code.startsWith('multilingual')).length;

const descriptions: Record<string, string> = {
  multilingual: `For each scenario, the fraction of the ${languageCount} languages in which it passes (all metrics in the category surpass their thresholds), averaged across scenarios. Only scenarios scored in every language are included.`,
  multilingual_all: `Each scenario passes only if it passes in all ${languageCount} languages (for English, a randomly drawn trial must pass), averaged across scenarios. Only scenarios scored in every language are included.`,
};

// Summaries of the four findings in the EVA-Bench Goes Multilingual blog post; numbers are pooled over the three domains.
const keyFindings = [
  {
    title: "English rankings don't hold in every language",
    description:
      'Cartesia Managed Agents and ElevenAgents lead on English accuracy (EVA-A pass@1 0.86 and 0.79) but fall to 0.32 and 0.26 in Japanese, behind Gemini 3.8 Live Extended Thinking (Low) at 0.50. In Korean, Cartesia Managed Agents falls from second to last on experience, from 0.96 to 0.35.',
  },
  {
    title: 'Some languages are much harder than others',
    description:
      'EVA-A pass@1 is 35 points below English on average in Japanese and 26 in Korean, significantly lower for all six systems in both, while German stays closest (6 points). Experience barely moves in German, French and Spanish but is 29 points lower in Korean and 18 in Hindi.',
  },
  {
    title: 'Systems struggle more on some metrics than others',
    description:
      'Conversation progression (−9.0 points), faithfulness (−8.5) and task completion (−8.3) have the largest average deltas with English. Speech fidelity and conciseness drop less but are significantly lower about as often, and turn taking barely changes (−0.7).',
  },
  {
    title: 'No system is accurate across all languages',
    description:
      'No system passes more than 12% of scenarios on accuracy in all nine languages (multilingual pass^k), even though the best English pass@1 is 0.86. On experience, only ElevenAgents stays consistent, passing 71% of scenarios in all nine.',
  },
];

const typeOrder: Record<ScatterPoint['type'], number> = { s2s: 0, '2-part': 1, cascade: 2 };

function pointsForLanguage(language: string, domain: DomainOrPooled): ScatterPoint[] {
  return [...multilingual.systems]
    .sort((a, b) => typeOrder[a.type] - typeOrder[b.type] || a.name.localeCompare(b.name))
    .flatMap(s => {
      const blocks = s.languages[language];
      const scores = domain === 'pooled' ? blocks?.pooled : blocks?.per_domain[domain];
      if (!scores) return [];
      const x = scores['EVA-A_pass'];
      const y = scores['EVA-X_pass'];
      return [{
        id: s.id,
        name: s.name,
        type: s.type,
        stt: '-',
        llm: '-',
        tts: '-',
        note: s.note,
        third_party: s.third_party,
        plotX: x.point,
        plotY: y.point,
        xLower: x.ci_lower,
        xUpper: x.ci_upper,
        yLower: y.ci_lower,
        yUpper: y.ci_upper,
        xErr: [x.point - x.ci_lower, x.ci_upper - x.point],
        yErr: [y.point - y.ci_lower, y.ci_upper - y.point],
      }];
    });
}

export function MultilingualSection() {
  const languages = multilingual.languages;
  const [index, setIndex] = useState(0);
  const [domain, setDomain] = useState<DomainOrPooled>('pooled');
  const [showEnglish, setShowEnglish] = useState(false);
  const language = languages[index];
  const data = pointsForLanguage(language.code, domain);
  const showsEnglishBaseline = language.code !== 'en' && !language.code.startsWith('multilingual');

  const prev = () => setIndex(i => (i - 1 + languages.length) % languages.length);
  const next = () => setIndex(i => (i + 1) % languages.length);

  return (
    <Section
      id="multilingual-results"
      title="Multilingual Results"
      subtitle="Results across three domains (CSM, ITSM, HR). Pooled by default, with equal weight on each domain; toggle to inspect a single domain."
    >
      <div className="space-y-8">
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
      <div className="bg-bg-secondary rounded-xl border border-border-default p-6">
        <div className="flex flex-col items-center gap-2 mb-6">
          {[true, false].map(isAggregate => (
            <div key={String(isAggregate)} className="flex flex-wrap justify-center gap-2">
              {languages.map((l, i) => l.code.startsWith('multilingual') === isAggregate && (
                <button
                  key={l.code}
                  onClick={() => setIndex(i)}
                  className={`px-3 py-1 rounded-full text-xs font-medium transition-colors ${i === index ? 'bg-purple/20 text-purple-light' : 'bg-bg-hover text-text-muted hover:text-text-secondary'}`}
                >
                  {l.label}
                </button>
              ))}
            </div>
          ))}
        </div>

        <div className="flex items-center justify-between mb-6">
          <button
            onClick={prev}
            className="p-2 rounded-lg hover:bg-bg-hover transition-colors text-text-muted hover:text-text-primary"
            aria-label="Previous language"
          >
            <ChevronLeft className="w-6 h-6" />
          </button>
          <div className="text-center flex-1 px-4">
            <h3 className="text-xl font-semibold text-text-primary mb-2">{language.label}</h3>
            <p className="text-sm text-text-muted leading-loose max-w-xl mx-auto">
              {descriptions[language.code] ?? 'Each sample scores 1 if all metrics in the category surpass their thresholds, else 0.'}
              {' '}Error bars are 95% bootstrap confidence intervals over scenarios.
              {showsEnglishBaseline && ' Hover over a system to see where it scored in English.'}
            </p>
          </div>
          <button
            onClick={next}
            className="p-2 rounded-lg hover:bg-bg-hover transition-colors text-text-muted hover:text-text-primary"
            aria-label="Next language"
          >
            <ChevronRight className="w-6 h-6" />
          </button>
        </div>

        <EvaScatterChart
          data={data}
          subscript={language.code === 'multilingual_all' ? 'pass^k' : 'pass@1'}
          domain={[0, 1]}
          baseline={showsEnglishBaseline ? pointsForLanguage('en', domain) : undefined}
          baselineLabel="English"
          showBaseline={showEnglish}
          onShowBaselineChange={setShowEnglish}
        />
      </div>
      <div className="rounded-xl border border-purple/20 bg-purple/5 p-6">
        <div className="flex items-center gap-3 mb-5">
          <div className="w-9 h-9 rounded-lg bg-purple/10 flex items-center justify-center">
            <Lightbulb className="w-5 h-5 text-purple-light" />
          </div>
          <h3 className="text-lg font-bold text-text-primary">Key Findings</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {keyFindings.map(finding => (
            <div key={finding.title} className="rounded-lg bg-bg-secondary border border-border-default p-4">
              <div className="text-sm font-semibold text-text-primary mb-2">{finding.title}</div>
              <p className="text-sm text-text-secondary leading-relaxed">{finding.description}</p>
            </div>
          ))}
        </div>
        <p className="text-xs text-text-muted mt-4">Numbers are pooled over the three domains, with the domains weighted equally.</p>
      </div>
      <MultilingualMetricTables
        systems={multilingual.systems}
        languages={languages.filter(l => !l.code.startsWith('multilingual'))}
        gapTests={multilingual.gap_tests}
      />
      </div>
    </Section>
  );
}
