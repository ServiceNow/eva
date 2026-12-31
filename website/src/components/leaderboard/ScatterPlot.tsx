import { useState, useEffect } from 'react';
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, ErrorBar, useXAxisScale, useYAxisScale } from 'recharts';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { SystemStats, DomainOrPooled } from '../../data/leaderboardData';
import { getValue, groupedSystems, THIRD_PARTY_LABEL, THIRD_PARTY_NOTE } from '../../data/leaderboardData';
import { useThemeColors } from '../../styles/theme';

function useIsMobile(breakpoint = 640) {
  const [isMobile, setIsMobile] = useState(false);
  useEffect(() => {
    const check = () => setIsMobile(window.innerWidth < breakpoint);
    check();
    window.addEventListener('resize', check);
    return () => window.removeEventListener('resize', check);
  }, [breakpoint]);
  return isMobile;
}

/** Renders "EVA-A" + subscript in HTML */
function Sub({ base, sub }: { base: string; sub: string }) {
  return <>{base}<sub className="text-[0.7em]">{sub}</sub></>;
}

export interface ScatterPoint {
  id: string;
  name: string;
  type: 'cascade' | 's2s' | '2-part';
  stt: string;
  llm: string;
  tts: string;
  note?: string;
  third_party?: boolean;
  plotX: number;
  plotY: number;
  xLower: number;
  xUpper: number;
  yLower: number;
  yUpper: number;
  xErr: [number, number];
  yErr: [number, number];
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: Array<{ payload: ScatterPoint }>;
  xSub: string;
  ySub: string;
  baseline?: Map<string, ScatterPoint>;
  baselineLabel?: string;
}

function CustomTooltip({ active, payload, xSub, ySub, baseline, baselineLabel }: CustomTooltipProps) {
  if (!active || !payload?.length) return null;
  const s = payload[0].payload;
  const reference = baseline?.get(s.id);
  const typeLabel = s.type === 'cascade' ? 'Cascade' : s.type === '2-part' ? 'Hybrid' : 'Speech-to-Speech';
  const typeColor = s.type === 'cascade' ? 'bg-purple/20 text-purple-light' : s.type === '2-part' ? 'bg-emerald-500/20 text-emerald-400' : 'bg-blue/20 text-blue-light';
  return (
    <div className="bg-bg-tertiary border border-border-default rounded-lg p-3 shadow-xl max-w-xs">
      <div className="text-sm font-semibold text-text-primary mb-1">{s.name}</div>
      <div className="flex flex-col gap-1 text-xs">
        <div>
          <span className="text-text-muted"><Sub base="EVA-A" sub={xSub} />:</span>{' '}
          <span className="text-purple-light font-mono">{s.plotX.toFixed(2)}</span>{' '}
          <span className="text-text-muted font-mono">[{s.xLower.toFixed(2)}, {s.xUpper.toFixed(2)}]</span>
        </div>
        <div>
          <span className="text-text-muted"><Sub base="EVA-X" sub={ySub} />:</span>{' '}
          <span className="text-blue-light font-mono">{s.plotY.toFixed(2)}</span>{' '}
          <span className="text-text-muted font-mono">[{s.yLower.toFixed(2)}, {s.yUpper.toFixed(2)}]</span>
        </div>
      </div>
      {reference && (
        <div className="text-xs mt-2 pt-2 border-t border-border-default">
          <div className="text-text-secondary mb-0.5">{baselineLabel} (faded point):</div>
          <div className="text-text-muted">
            <Sub base="EVA-A" sub={xSub} /> <span className="font-mono">{reference.plotX.toFixed(2)}</span>
            {' · '}
            <Sub base="EVA-X" sub={ySub} /> <span className="font-mono">{reference.plotY.toFixed(2)}</span>
          </div>
        </div>
      )}
      {s.type === 'cascade' && (s.stt !== '-' || s.tts !== '-') && (
        <div className="text-[10px] text-text-muted mt-1.5 space-y-0.5">
          <div>STT: {s.stt}</div>
          <div>LLM: {s.llm}</div>
          <div>TTS: {s.tts}</div>
        </div>
      )}
      {s.note && <div className="text-[10px] text-text-muted mt-1.5">{s.note}</div>}
      <div className="mt-1.5">
        <span className={`text-[10px] px-1.5 py-0.5 rounded-full font-medium ${typeColor}`}>
          {typeLabel}
        </span>
      </div>
      {s.third_party && (
        <div className="mt-1.5 text-[10px] text-amber">
          <span className="font-medium uppercase">{THIRD_PARTY_LABEL}</span>: {THIRD_PARTY_NOTE}
        </div>
      )}
    </div>
  );
}

/** SVG axis label with subscript via <tspan> */
function AxisLabel({ x, y, base, sub, suffix, fill, angle, small }: { x: number; y: number; base: string; sub: string; suffix?: string; fill: string; angle?: number; small?: boolean }) {
  const mainSize = small ? 12 : 20;
  const subSize = small ? 9 : 14;
  const dyOffset = small ? 3 : 5;
  return (
    <text
      x={x}
      y={y}
      fill={fill}
      fontSize={mainSize}
      fontWeight={600}
      textAnchor="middle"
      transform={angle ? `rotate(${angle}, ${x}, ${y})` : undefined}
    >
      {base}
      <tspan fontSize={subSize} dy={dyOffset}>{sub}</tspan>
      {suffix && <tspan fontSize={mainSize} dy={-dyOffset}>{suffix}</tspan>}
    </text>
  );
}

const axisTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

const cascadeColor = '#A78BFA';
const cascadeStroke = '#C4B5FD';
const s2sColor = '#F59E0B';
const s2sStroke = '#FBBF24';
const twoPartColor = '#34D399';
const twoPartStroke = '#6EE7B7';
const frontierColor = '#06B6D4';

function computeParetoFrontier(points: ScatterPoint[]): { plotX: number; plotY: number }[] {
  const frontier: ScatterPoint[] = [];
  for (const p of points) {
    const dominated = points.some(
      q => q.plotY >= p.plotY && q.plotX >= p.plotX && (q.plotY > p.plotY || q.plotX > p.plotX)
    );
    if (!dominated) frontier.push(p);
  }
  return frontier
    .sort((a, b) => a.plotX - b.plotX)
    .map(p => ({ plotX: p.plotX, plotY: p.plotY }));
}

/** Renders Pareto frontier as a raw SVG polyline using Recharts 3 scale hooks. */
function ParetoLine({ frontier }: { frontier: { plotX: number; plotY: number }[] }) {
  const xScale = useXAxisScale();
  const yScale = useYAxisScale();

  if (!xScale || !yScale || frontier.length < 2) return null;

  const points = frontier
    .map(p => `${xScale(p.plotX)},${yScale(p.plotY)}`)
    .join(' ');

  return (
    <polyline
      points={points}
      fill="none"
      stroke={frontierColor}
      strokeWidth={2}
      strokeDasharray="6 3"
      pointerEvents="none"
    />
  );
}

/** Faded reference points (English), each joined by a line to the same system's point; systems absent from the shown data are skipped. */
function BaselineLayer({ baseline, data }: { baseline: ScatterPoint[]; data: ScatterPoint[] }) {
  const xScale = useXAxisScale();
  const yScale = useYAxisScale();
  if (!xScale || !yScale) return null;
  const current = new Map(data.map(d => [d.id, d]));
  return (
    <g pointerEvents="none">
      {baseline.map(b => {
        const target = current.get(b.id);
        if (!target) return null;
        const { fill } = getPointColor(b.type);
        return (
          <g key={b.id}>
            <line
              x1={xScale(b.plotX)}
              y1={yScale(b.plotY)}
              x2={xScale(target.plotX)}
              y2={yScale(target.plotY)}
              stroke={fill}
              strokeOpacity={0.45}
              strokeWidth={1.5}
              strokeDasharray="3 3"
            />
            <circle cx={xScale(b.plotX)} cy={yScale(b.plotY)} r={6} fill={fill} fillOpacity={0.2} stroke={fill} strokeOpacity={0.5} />
          </g>
        );
      })}
    </g>
  );
}

interface PlotConfig {
  title: string;
  description: React.ReactNode;
  subscript: string;
  xMetric: string;
  yMetric: string;
  domain: [number, number];
}

/** The four scatter views; `k` is the number of trials per scenario behind pass@k and pass^k. */
function plotsFor(k: number): PlotConfig[] {
  return [
  {
    title: 'pass@1',
    description: (<>
      Average of per-sample scores, where each sample scores 1 if all metrics in category surpass metric-specific threshold, else 0. Error bars (95% confidence intervals) reflect stochastic model behavior rather than measurement noise (see paper section 4.2).
    </>),
    subscript: 'pass@1',
    xMetric: 'EVA-A_pass',
    yMetric: 'EVA-X_pass',
    domain: [0, 1],
  },
  {
    title: `pass@k (k=${k})`,
    description: (<>
      Percent of scenarios where at least 1 of k={k} trials surpasses metric-specific thresholds in all metrics in the category. Error bars (95% confidence intervals) reflect stochastic model behavior rather than measurement noise (see paper section 4.2).
    </>),
    subscript: 'pass@k',
    xMetric: 'EVA-A_pass_at_k',
    yMetric: 'EVA-X_pass_at_k',
    domain: [0, 1],
  },
  {
    title: `pass^k (k=${k})`,
    description: (<>
      Per-scenario probability of all k={k} trials succeeding (scenario pass rate raised to the k-th power) for that category, averaged across scenarios. Error bars (95% confidence intervals) reflect stochastic model behavior rather than measurement noise (see paper section 4.2).
    </>),
    subscript: 'pass^k',
    xMetric: 'EVA-A_pass_power_k',
    yMetric: 'EVA-X_pass_power_k',
    domain: [0, 1],
  },
  {
    title: 'Mean',
    description: (<>
      Average of per-sample scores, where each sample's score is the mean of the submetrics in that category. Error bars (95% confidence intervals) reflect stochastic model behavior rather than measurement noise (see paper section 4.2).
    </>),
    subscript: 'mean',
    xMetric: 'EVA-A_mean',
    yMetric: 'EVA-X_mean',
    domain: [0, 1],
  },
  ];
}

function getPointColor(type: string): { fill: string; stroke: string } {
  if (type === '2-part') return { fill: twoPartColor, stroke: twoPartStroke };
  if (type === 's2s') return { fill: s2sColor, stroke: s2sStroke };
  return { fill: cascadeColor, stroke: cascadeStroke };
}

interface ScatterPlotProps {
  systems: SystemStats[];
  domain: DomainOrPooled;
  /** Trials per scenario behind pass@k and pass^k. */
  passK?: number;
}

export function ScatterPlot({ systems, domain, passK = 5 }: ScatterPlotProps) {
  const [index, setIndex] = useState(0);
  const plots = plotsFor(passK);
  const plot = plots[index];

  const data: ScatterPoint[] = groupedSystems(systems).flatMap(s => {
    const x = getValue(s, plot.xMetric, domain);
    const y = getValue(s, plot.yMetric, domain);
    if (!x || !y) return [];
    return [{
      id: s.id,
      name: s.name,
      type: s.type,
      stt: s.stt,
      llm: s.llm,
      tts: s.tts,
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

  const prev = () => setIndex((i) => (i - 1 + plots.length) % plots.length);
  const next = () => setIndex((i) => (i + 1) % plots.length);

  return (
    <div className="bg-bg-secondary rounded-xl border border-border-default p-6">
      {/* Dots indicator at top */}
      <div className="flex flex-wrap justify-center gap-2 mb-6">
        {plots.map((p, i) => (
          <button
            key={i}
            onClick={() => setIndex(i)}
            className={`px-3 py-1 rounded-full text-xs font-medium transition-colors ${i === index ? 'bg-purple/20 text-purple-light' : 'bg-bg-hover text-text-muted hover:text-text-secondary'}`}
          >
            {p.title}
          </button>
        ))}
      </div>

      {/* Header with nav */}
      <div className="flex items-center justify-between mb-6">
        <button
          onClick={prev}
          className="p-2 rounded-lg hover:bg-bg-hover transition-colors text-text-muted hover:text-text-primary"
        >
          <ChevronLeft className="w-6 h-6" />
        </button>
        <div className="text-center flex-1 px-4">
          <h3 className="text-xl font-semibold text-text-primary mb-2">{plot.title}</h3>
          <p className="text-sm text-text-muted leading-loose max-w-xl mx-auto">{plot.description}</p>
        </div>
        <button
          onClick={next}
          className="p-2 rounded-lg hover:bg-bg-hover transition-colors text-text-muted hover:text-text-primary"
        >
          <ChevronRight className="w-6 h-6" />
        </button>
      </div>

      <EvaScatterChart data={data} subscript={plot.subscript} domain={plot.domain} />
    </div>
  );
}

interface EvaScatterChartProps {
  data: ScatterPoint[];
  subscript: string;
  domain: [number, number];
  /** Faded points to compare against (e.g. English), joined to the matching system in `data`. */
  baseline?: ScatterPoint[];
  baselineLabel?: string;
  /** Show every baseline point; otherwise only the hovered system's. */
  showBaseline?: boolean;
  onShowBaselineChange?: (show: boolean) => void;
}

const legendTypes: { type: ScatterPoint['type']; label: string; color: string }[] = [
  { type: 'cascade', label: 'Cascade', color: cascadeColor },
  { type: '2-part', label: 'Hybrid', color: twoPartColor },
  { type: 's2s', label: 'Speech-to-Speech', color: s2sColor },
];

/** EVA-A vs EVA-X scatter with CI error bars, Pareto frontier and a legend of the system types present. */
export function EvaScatterChart({
  data,
  subscript,
  domain,
  baseline,
  baselineLabel,
  showBaseline,
  onShowBaselineChange,
}: EvaScatterChartProps) {
  const colors = useThemeColors();
  const isMobile = useIsMobile();
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const visibleBaseline = showBaseline ? baseline : baseline?.filter(b => b.id === hoveredId);
  const frontierLine = computeParetoFrontier(data);
  const presentTypes = new Set(data.map(d => d.type));

  return (
    <div className="max-w-4xl mx-auto">
      {baseline && onShowBaselineChange && (
        <button
          type="button"
          role="switch"
          aria-checked={!!showBaseline}
          onClick={() => onShowBaselineChange(!showBaseline)}
          className="mb-4 inline-flex items-center gap-2.5 text-xs sm:text-sm text-text-secondary hover:text-text-primary select-none"
        >
          <span
            className={`relative inline-flex h-5 w-9 flex-shrink-0 rounded-full transition-colors ${showBaseline ? 'bg-purple' : 'bg-bg-hover border border-border-default'}`}
          >
            <span
              className={`absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-transform ${showBaseline ? 'translate-x-[18px]' : 'translate-x-0.5'}`}
            />
          </span>
          Show {baselineLabel} scores for reference
        </button>
      )}
      <div className="flex flex-col lg:flex-row lg:items-center gap-6">
        {/* Chart */}
        <div className="flex-1 min-w-0">
          <div style={{ width: '100%', aspectRatio: '1' }} className="[&_.recharts-surface]:overflow-visible min-h-[300px] sm:min-h-[400px]">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 15, right: 15, bottom: isMobile ? 45 : 60, left: isMobile ? 25 : 40 }} style={{ overflow: 'visible' }}>
                <CartesianGrid strokeDasharray="3 3" stroke={colors.bg.tertiary} />
                <XAxis
                  type="number"
                  dataKey="plotX"
                  domain={domain}
                  ticks={axisTicks}
                  allowDataOverflow={true}
                  tickFormatter={(v: number) => v.toFixed(1)}
                  stroke={colors.text.muted}
                  tick={{ fill: colors.text.secondary, fontSize: 11 }}
                  label={({ viewBox }) => {
                    const { x, y, width } = viewBox as { x: number; y: number; width: number };
                    return <AxisLabel x={x + width / 2} y={y + (isMobile ? 35 : 50)} base="Accuracy (EVA-A" sub={subscript} suffix=")" fill={colors.accent.purpleLight} small={isMobile} />;
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="plotY"
                  domain={domain}
                  ticks={axisTicks}
                  allowDataOverflow={true}
                  tickFormatter={(v: number) => v.toFixed(1)}
                  stroke={colors.text.muted}
                  tick={{ fill: colors.text.secondary, fontSize: 11 }}
                  label={({ viewBox }) => {
                    const { x, y, height } = viewBox as { x: number; y: number; height: number };
                    return <AxisLabel x={x - (isMobile ? 2 : 8)} y={y + height / 2} base="Experience (EVA-X" sub={subscript} suffix=")" fill={colors.accent.blueLight} angle={-90} small={isMobile} />;
                  }}
                />
                <Tooltip
                  content={
                    <CustomTooltip
                      xSub={subscript}
                      ySub={subscript}
                      baseline={baseline && new Map(baseline.map(b => [b.id, b]))}
                      baselineLabel={baselineLabel}
                    />
                  }
                  cursor={false}
                />
                {visibleBaseline && <BaselineLayer baseline={visibleBaseline} data={data} />}
                <ParetoLine frontier={frontierLine} />
                <Scatter
                  data={data}
                  fill={cascadeColor}
                  onMouseEnter={(_: unknown, index: number) => setHoveredId(data[index].id)}
                  onMouseLeave={() => setHoveredId(null)}
                >
                  <ErrorBar dataKey="xErr" direction="x" width={4} strokeWidth={1} stroke={colors.text.muted} />
                  <ErrorBar dataKey="yErr" direction="y" width={4} strokeWidth={1} stroke={colors.text.muted} />
                  {data.map((s) => {
                    const { fill, stroke } = getPointColor(s.type);
                    return (
                      <Cell
                        key={s.id}
                        fill={fill}
                        stroke={stroke}
                        strokeWidth={1.5}
                        r={8}
                      />
                    );
                  })}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Legend - horizontal wrap on mobile, vertical on desktop */}
        <div className="flex flex-wrap justify-center gap-x-4 gap-y-2 lg:flex-col lg:gap-3 lg:flex-shrink-0 lg:pr-2">
          {legendTypes.filter(t => presentTypes.has(t.type)).map(t => (
            <div key={t.type} className="flex items-center gap-2 text-xs sm:text-sm text-text-secondary">
              <div className="w-3 h-3 sm:w-3.5 sm:h-3.5 rounded-full flex-shrink-0" style={{ backgroundColor: t.color }} />
              <span className="whitespace-nowrap">{t.label}</span>
            </div>
          ))}
          <div className="flex items-center gap-2 text-xs sm:text-sm text-text-secondary">
            <div className="w-5 sm:w-6 h-0 border-t-2 border-dashed flex-shrink-0" style={{ borderColor: frontierColor }} />
            <span className="whitespace-nowrap">Pareto Frontier</span>
          </div>
        </div>
      </div>
    </div>
  );
}
