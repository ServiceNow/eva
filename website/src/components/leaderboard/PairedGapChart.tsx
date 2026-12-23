import { useCallback, useEffect, useRef, useState } from 'react';
import type { Domain, DomainOrPooled, SystemStats } from '../../data/leaderboardData';
import { useThemeColors } from '../../styles/theme';

export interface PairedGap {
  delta: number;
  ci_lower: number;
  ci_upper: number;
  english: number;
  localized: number;
  n: number;
  p_holm: number;
  significant: boolean;
}

export interface TestFamily {
  tests: number;
  systems: number;
  languages: number;
  metrics: number;
}

export interface GapBlock {
  pooled: PairedGap | null;
  per_domain: Partial<Record<Domain, PairedGap>>;
}

export interface GapSystem {
  id: string;
  name: string;
  type: SystemStats['type'];
  note?: string;
  gaps: Record<string, Record<string, GapBlock>>;
}

interface GapMetric {
  key: string;
  label: string;
}

interface PairedGapChartProps {
  title: string;
  systems: GapSystem[];
  language: string;
  languageLabel: string;
  domain: DomainOrPooled;
  family: TestFamily;
  /** Lowest CI lower bound and highest CI upper bound to fit, shared across charts so they are drawn to one scale. */
  range: [number, number];
  metrics: GapMetric[];
  color: string;
}

interface Row {
  system: GapSystem;
  metric: GapMetric;
  gap: PairedGap;
  primary: boolean;
  y: number;
}

interface Group {
  system: GapSystem;
  top: number;
  bottom: number;
  /** Top of the rows, below any name drawn above them. */
  rowsTop: number;
  /** Lines of the system name drawn above the rows; empty when the name sits beside them. */
  titleLines: string[];
}

interface Hover {
  row: Row;
  x: number;
  y: number;
}

const AXIS_LABEL_SPACE = 24;
const AXIS_HEIGHT = 34;
/** Chart widths below this draw each system's name above its rows so the plot can use the full width. */
const STACKED_BELOW = 520;
const STACKED_FONT = 12;
const STACKED_LINE_HEIGHT = 15;
/** Marker shape per metric, in the metrics' order: the first (the pass@1 aggregate) is a circle. */
const SHAPES = ['circle', 'triangle', 'square', 'diamond'] as const;
type Shape = (typeof SHAPES)[number];

/** A metric's marker, centered at (cx, cy) with nominal radius r. */
function Marker({ shape, cx, cy, r, fill }: { shape: Shape; cx: number; cy: number; r: number; fill: string }) {
  switch (shape) {
    case 'triangle':
      return <polygon points={`${cx},${cy - r * 1.2} ${cx - r * 1.1},${cy + r * 0.9} ${cx + r * 1.1},${cy + r * 0.9}`} fill={fill} />;
    case 'square':
      return <rect x={cx - r * 0.9} y={cy - r * 0.9} width={r * 1.8} height={r * 1.8} fill={fill} />;
    case 'diamond':
      return <polygon points={`${cx},${cy - r * 1.3} ${cx + r * 1.3},${cy} ${cx},${cy + r * 1.3} ${cx - r * 1.3},${cy}`} fill={fill} />;
    default:
      return <circle cx={cx} cy={cy} r={r} fill={fill} />;
  }
}

function ShapeIcon({ shape, fill, opacity = 1 }: { shape: Shape; fill: string; opacity?: number }) {
  return (
    <svg width={12} height={12} viewBox="0 0 12 12" aria-hidden="true" className="shrink-0" opacity={opacity}>
      <Marker shape={shape} cx={6} cy={6} r={4} fill={fill} />
    </svg>
  );
}
const typeOrder: Record<SystemStats['type'], number> = { s2s: 0, '2-part': 1, cascade: 2 };

/** Tracks the plot container's width. Observes through a state-held node because the container mounts later than
 * the chart (it is absent for English and when there are no rows), so a mount-time effect would miss it. */
function useWidth() {
  const ref = useRef<HTMLDivElement | null>(null);
  const [node, setNode] = useState<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(800);
  const setRef = useCallback((element: HTMLDivElement | null) => {
    ref.current = element;
    setNode(element);
  }, []);
  useEffect(() => {
    if (!node) return;
    const observer = new ResizeObserver(entries => setWidth(entries[0].contentRect.width));
    observer.observe(node);
    return () => observer.disconnect();
  }, [node]);
  return { ref, setRef, width };
}

function niceTicks(min: number, max: number): number[] {
  const span = max - min;
  const step = [2, 5, 10, 20, 25, 50].find(s => span / s <= 8) ?? 50;
  const ticks = [];
  for (let t = Math.floor(min / step) * step; t <= max + 1e-9; t += step) ticks.push(Math.round(t));
  return ticks;
}

function points(value: number): string {
  const v = value * 100;
  return `${v > 0 ? '+' : ''}${v.toFixed(1)}`;
}

/** Holm-adjusted significance as asterisks. Capped at **: with 100,000 permutation draws the adjusted p cannot go
 * below about 0.004, so a *** tier could never be reached. */
function stars(pHolm: number): string {
  if (pHolm < 0.01) return '**';
  if (pHolm < 0.05) return '*';
  return '';
}

/** Greedy word wrap for SVG labels, which cannot wrap on their own. */
function wrapWords(text: string, maxChars: number): string[] {
  const lines: string[] = [];
  for (const word of text.split(' ')) {
    const last = lines[lines.length - 1];
    if (last !== undefined && `${last} ${word}`.length <= maxChars) lines[lines.length - 1] = `${last} ${word}`;
    else lines.push(word);
  }
  return lines;
}

function gapFor(block: GapBlock | undefined, domain: DomainOrPooled): PairedGap | null {
  if (!block) return null;
  return domain === 'pooled' ? block.pooled : block.per_domain[domain] ?? null;
}

/** "384 tests (6 systems × 8 languages × 8 metrics, across the accuracy and experience charts)", or just the count
 * when some combinations lack a test. The metrics are those of both charts, so each chart shows half of them. */
function familyDescription({ tests, systems, languages, metrics }: TestFamily): string {
  const breakdown = `${systems} systems × ${languages} languages × ${metrics} metrics`;
  return systems * languages * metrics === tests
    ? `${tests} tests (${breakdown})`
    : `${tests} tests`;
}

/** Forest plot of localized-minus-English paired bootstrap gaps, for all of a category's metrics or one of them. */
export function PairedGapChart({
  title, systems, language, languageLabel, domain, family, range, metrics, color,
}: PairedGapChartProps) {
  const colors = useThemeColors();
  const { ref, setRef, width } = useWidth();
  const [hover, setHover] = useState<Hover | null>(null);
  const [selected, setSelected] = useState(() => new Set(metrics.map(m => m.key)));

  const toggle = (key: string) => {
    setSelected(current => {
      const next = new Set(current);
      if (!next.delete(key)) next.add(key);
      // Keep at least one metric on screen.
      return next.size ? next : current;
    });
  };

  const shownMetrics = metrics.filter(m => selected.has(m.key));
  const showAll = shownMetrics.length > 1;
  const rowHeight = showAll ? 24 : 36;
  const stacked = width < STACKED_BELOW;
  const groupGap = showAll ? 22 : stacked ? 8 : 0;
  const metricShape = (key: string): Shape => SHAPES[Math.max(metrics.findIndex(m => m.key === key), 0) % SHAPES.length];
  /** The pass@1 aggregate uses the chart's color; its metrics share a lighter tint of it and differ by shape. */
  const lighter = `color-mix(in srgb, ${color} 30%, white)`;
  const metricColor = (key: string) => (key === metrics[0].key ? color : lighter);

  const ordered = [...systems].sort((a, b) => typeOrder[a.type] - typeOrder[b.type] || a.name.localeCompare(b.name));
  const rows: Row[] = [];
  const groups: Group[] = [];
  let y = AXIS_LABEL_SPACE;
  for (const system of ordered) {
    const systemRows = shownMetrics.flatMap(metric => {
      const gap = gapFor(system.gaps[language]?.[metric.key], domain);
      return gap ? [{ system, metric, gap, primary: metric.key === metrics[0].key }] : [];
    });
    if (!systemRows.length) continue;
    const top = y;
    const titleLines = stacked ? wrapWords(system.name, Math.floor((width - 16) / (STACKED_FONT * 0.55))) : [];
    y += titleLines.length * STACKED_LINE_HEIGHT + (titleLines.length ? 4 : 0);
    const rowsTop = y;
    for (const row of systemRows) {
      rows.push({ ...row, y: y + rowHeight / 2 });
      y += rowHeight;
    }
    groups.push({ system, top, bottom: y, rowsTop, titleLines });
    y += groupGap;
  }

  const header = (
    <div className="flex flex-wrap items-start justify-between gap-3 mb-3">
      <div>
        <h3 className="text-lg font-semibold text-text-primary mb-1">{title}</h3>
        <p className="text-sm text-text-secondary">
          {languageLabel} minus English on the same scenarios, with 95% paired bootstrap intervals. Asterisks (
          <span className="text-amber-400">*</span>) mark measurements whose delta from English is significantly non-zero. Significance is determined via paired
          permutation tests, with p-values corrected for multiple comparisons using Holm&ndash;Bonferroni across the
          family of {familyDescription(family)}.
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Metrics shown">
        <span className="text-sm text-text-secondary mr-1">Metrics</span>
        {metrics.map(m => {
          const on = selected.has(m.key);
          return (
            <button
              key={m.key}
              type="button"
              onClick={() => toggle(m.key)}
              aria-pressed={on}
              className={`px-3 py-1 rounded-full text-xs font-medium border transition-colors ${
                on
                  ? 'text-text-primary'
                  : 'bg-bg-hover border-transparent text-text-muted hover:text-text-secondary'
              }`}
              style={on ? { backgroundColor: `color-mix(in srgb, ${metricColor(m.key)} 20%, transparent)`, borderColor: metricColor(m.key) } : undefined}
            >
              <span className="inline-flex items-center gap-1.5">
                <ShapeIcon shape={metricShape(m.key)} fill={metricColor(m.key)} />
                {m.label}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );

  const card = (body: React.ReactNode) => (
    <div className="bg-bg-secondary rounded-xl border border-border-default p-4 sm:p-6">
      {header}
      {body}
    </div>
  );

  if (language === 'en') return null;

  if (!rows.length) {
    return card(
      <div className="rounded-lg border border-dashed border-border-default p-6 text-center text-sm text-text-muted">
        No paired comparisons with English for {languageLabel} in this domain.
      </div>,
    );
  }

  const plotBottom = y - groupGap + 4;
  const wrapAxisTitle = width < 320;
  const height = plotBottom + AXIS_HEIGHT + (wrapAxisTitle ? 14 : 0);
  const isNarrow = width < 640;
  const labelWidth = stacked ? 0 : isNarrow ? 120 : 230;
  const labelFont = isNarrow ? 11 : 13;
  const labelLineHeight = labelFont * 1.25;
  const plotLeft = stacked ? 16 : labelWidth + 12;
  const plotWidth = Math.max(width - plotLeft - 16, 120);

  const low = Math.min(0, range[0]) * 100 - 1;
  const high = Math.max(0, range[1]) * 100 + 1;
  const ticks = niceTicks(low, high);
  const xMin = Math.min(ticks[0], low);
  const xMax = Math.max(ticks[ticks.length - 1], high);
  const x = (value: number) => plotLeft + ((value * 100 - xMin) / (xMax - xMin)) * plotWidth;
  const zero = x(0);
  /** Vertical extents of the gridlines: one span for the whole plot, or one per system so lines skip the names above the rows. */
  const verticalSpans: [number, number][] = stacked
    ? groups.map(g => [g.rowsTop - 2, g.bottom + 2])
    : [[AXIS_LABEL_SPACE, plotBottom]];

  return card(
    <>
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 mb-3 text-xs text-text-secondary">
        {showAll ? (
          <span className="inline-flex flex-wrap items-center gap-x-1.5 gap-y-1">
            Rows per system, top to bottom:
            {shownMetrics.map((m, i) => (
              <span key={m.key} className="inline-flex items-center gap-1">
                <ShapeIcon
                  shape={metricShape(m.key)}
                  fill={metricColor(m.key)}
                />
                <span>
                  {m.label}
                  {i < shownMetrics.length - 1 && ','}
                </span>
              </span>
            ))}
          </span>
        ) : (
          <span>
            Showing <span className="font-semibold text-text-primary">{shownMetrics[0].label}</span> for each system.
          </span>
        )}
        <span className="text-text-muted">
          <span className="text-amber-400 font-bold">*</span> gap differs from zero (Holm-adjusted):{' '}
          <span className="text-amber-400">*</span> p &lt; 0.05, <span className="text-amber-400">**</span> p &lt; 0.01
        </span>
      </div>

      <div ref={setRef} className="relative w-full" onMouseLeave={() => setHover(null)}>
        <svg width={width} height={height} role="img" aria-label={`${languageLabel} minus English paired differences`}>
          {ticks.map(t => (
            <g key={t}>
              {verticalSpans.map(([y1, y2]) => (
                <line key={y1} x1={x(t / 100)} x2={x(t / 100)} y1={y1} y2={y2} stroke={colors.bg.tertiary} strokeWidth={1} />
              ))}
              {[AXIS_LABEL_SPACE - 8, plotBottom + 16].map(ty => (
                <text key={ty} x={x(t / 100)} y={ty} textAnchor="middle" fontSize={11} fill={colors.text.muted}>
                  {t > 0 ? `+${t}` : t}
                </text>
              ))}
            </g>
          ))}
          {verticalSpans.map(([y1, y2]) => (
            <line key={y1} x1={zero} x2={zero} y1={y1} y2={y2} stroke={colors.text.muted} strokeWidth={1.5} />
          ))}
          <text x={width / 2} y={height - 2 - (wrapAxisTitle ? 14 : 0)} textAnchor="middle" fontSize={11} fill={colors.text.secondary}>
            {languageLabel} minus English
            {wrapAxisTitle ? (
              <tspan x={width / 2} dy={14}>(points, 0–100 scale)</tspan>
            ) : (
              ' (points, 0–100 scale)'
            )}
          </text>

          {groups.map((group, i) => (
            <g key={group.system.id}>
              {showAll && i > 0 && (
                <line
                  x1={0}
                  x2={width}
                  y1={group.top - groupGap / 2}
                  y2={group.top - groupGap / 2}
                  stroke={colors.bg.tertiary}
                  strokeWidth={1}
                />
              )}
              {stacked ? (
                <text x={0} fontSize={STACKED_FONT} fontWeight={500} fill={colors.text.primary}>
                  {group.titleLines.map((line, li) => (
                    <tspan key={li} x={0} y={group.top + STACKED_FONT + li * STACKED_LINE_HEIGHT}>
                      {line}
                    </tspan>
                  ))}
                </text>
              ) : (
              <text x={0} fontSize={labelFont} fontWeight={500} fill={colors.text.primary}>
                {(() => {
                  const lines = wrapWords(group.system.name, Math.floor(labelWidth / (labelFont * 0.55)));
                  const firstY = (group.top + group.bottom) / 2 + 4 - ((lines.length - 1) * labelLineHeight) / 2;
                  return lines.map((line, i) => (
                    <tspan key={i} x={0} y={firstY + i * labelLineHeight}>
                      {line}
                    </tspan>
                  ));
                })()}
              </text>
              )}
            </g>
          ))}

          {rows.map(row => {
            const stroke = metricColor(row.metric.key);
            const active = hover?.row === row;
            return (
              <g
                key={`${row.system.id}-${row.metric.key}`}
                onMouseMove={e => {
                  const box = ref.current?.getBoundingClientRect();
                  if (box) setHover({ row, x: e.clientX - box.left, y: e.clientY - box.top });
                }}
              >
                <rect
                  x={plotLeft - 4}
                  y={row.y - rowHeight / 2}
                  width={plotWidth + 8}
                  height={rowHeight}
                  fill={active ? colors.bg.hover : 'transparent'}
                  rx={3}
                />
                <line
                  x1={x(row.gap.ci_lower)}
                  x2={x(row.gap.ci_upper)}
                  y1={row.y}
                  y2={row.y}
                  stroke={stroke}
                  strokeWidth={row.primary ? 2.5 : 2}
                  strokeLinecap="round"
                />
                <g>
                  <Marker
                    shape={metricShape(row.metric.key)}
                    cx={x(row.gap.delta)}
                    cy={row.y}
                    r={row.primary ? 5 : 4.5}
                    fill={stroke}
                  />
                </g>
                {stars(row.gap.p_holm) && (
                  <text
                    x={x(row.gap.delta)}
                    y={row.y - 8}
                    textAnchor="middle"
                    fontSize={11}
                    fontWeight={700}
                    fill={colors.accent.amber}
                  >
                    {stars(row.gap.p_holm)}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        {hover && (
          <div
            className="pointer-events-none absolute z-20 bg-bg-tertiary border border-border-default rounded-lg p-3 shadow-xl text-xs w-64"
            style={{ left: Math.min(hover.x + 14, width - 264), top: hover.y + 14 }}
          >
            <div className="text-sm font-semibold text-text-primary">{hover.row.system.name}</div>
            <div className="text-text-secondary mb-1.5">{hover.row.metric.label}</div>
            <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 font-mono">
              <span className="text-text-muted font-sans">English</span>
              <span className="text-text-primary">{hover.row.gap.english.toFixed(3)}</span>
              <span className="text-text-muted font-sans">{languageLabel}</span>
              <span className="text-text-primary">{hover.row.gap.localized.toFixed(3)}</span>
              <span className="text-text-muted font-sans">Difference</span>
              <span className="text-text-primary">
                {points(hover.row.gap.delta)} [{points(hover.row.gap.ci_lower)}, {points(hover.row.gap.ci_upper)}]
              </span>
              <span className="text-text-muted font-sans">p</span>
              <span className="text-text-primary">
                {hover.row.gap.p_holm < 0.005 ? '< 0.005' : hover.row.gap.p_holm.toFixed(3)}
              </span>
              <span className="text-text-muted font-sans">Pairs</span>
              <span className="text-text-primary">{hover.row.gap.n}</span>
            </div>
            {hover.row.system.note && <div className="text-[10px] text-text-muted mt-1.5">{hover.row.system.note}</div>}
          </div>
        )}
      </div>
    </>,
  );
}
