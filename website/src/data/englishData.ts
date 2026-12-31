import multilingualRaw from './multilingualData.json';
import type { MetricBlock, SystemStats } from './leaderboardData';

/** Trials per scenario in the English runs behind pass@k and pass^k. */
export const ENGLISH_PASS_K = 3;

interface MultilingualSystem {
  id: string;
  name: string;
  type: SystemStats['type'];
  tables: Record<string, Record<string, MetricBlock>>;
  third_party?: boolean;
}

const multilingual = multilingualRaw as unknown as { systems: MultilingualSystem[] };

/**
 * Current English results, from each system's English table in the multilingual export, in leaderboardStats' shape.
 * The name goes in `llm` because MetricHeatmap labels a system without STT and TTS by its LLM.
 */
export const englishSystems: SystemStats[] = multilingual.systems
  .filter(system => system.tables.en)
  .map(system => ({
    id: system.id,
    name: system.name,
    type: system.type,
    stt: '-',
    llm: system.name,
    tts: '-',
    clean: system.tables.en,
    perturbation_delta: {},
    third_party: system.third_party,
  }));
