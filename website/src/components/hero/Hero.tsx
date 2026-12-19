import { motion } from 'framer-motion';
import { siSpacex, siMeta, siDeepmind, siNvidia, siAlibabadotcom } from 'simple-icons';
import { Github, ExternalLink, FileText, Database, Plane, Wrench, Stethoscope } from 'lucide-react';

const DOMAINS = [
  {
    id: 'airline',
    label: 'CSM',
    icon: Plane,
    blurb: 'Customers calling a customer-service line to rebook disrupted flights — IRROPS rebooking, voluntary changes, cancellations, and vouchers.',
    tools: 15,
    scenarios: 50,
  },
  {
    id: 'itsm',
    label: 'ITSM',
    icon: Wrench,
    blurb: 'Employees calling IT support to resolve enterprise IT and service-management issues.',
    tools: 59,
    scenarios: 80,
  },
  {
    id: 'medical-hr',
    label: 'HR',
    icon: Stethoscope,
    blurb: 'Healthcare workers calling HR for benefits, scheduling, leave, and policy questions.',
    tools: 47,
    scenarios: 83,
  },
];

const LANGUAGES = [
  { name: 'English', flag: '🇺🇸' },
  { name: 'French', flag: '🇫🇷' },
  { name: 'Spanish', flag: '🇪🇸' },
  { name: 'German', flag: '🇩🇪' },
  { name: 'Italian', flag: '🇮🇹' },
  { name: 'Dutch', flag: '🇳🇱' },
  { name: 'Japanese', flag: '🇯🇵' },
  { name: 'Korean', flag: '🇰🇷' },
  { name: 'Hindi', flag: '🇮🇳' },
];

const CARTESIA_MARK = 'M89.1256 28.6346V51.252H77.9183L76.4474 49.2161L72.9215 44.3358L70.5208 41.0131L66.4165 35.3331L67.6578 41.0131L69.4514 49.2161L69.8956 51.252L71.245 57.4192L72.9215 65.092L73.0376 65.6225L74.8301 73.8241L76.6237 82.0274H51.3153L49.5216 73.8241L48.6137 69.6692L47.7291 65.6225L45.9355 57.4192L44.5874 51.252L43.2394 57.4192L41.4457 65.6225L40.5122 69.8934L39.6532 73.8241L37.8595 82.0274H12.5021L14.2958 73.8241L16.0393 65.8445V65.8435L16.2042 65.7215L16.339 65.6225L24.3069 59.7214L27.4162 57.4192L32.4095 53.7207L35.7439 51.252H0V28.6346H24.1731L24.3069 28.0255L25.0544 24.6081L26.8469 16.405L28.6406 8.2019L30.4331 0H58.6925L60.485 8.2019L60.8605 9.9186L56.7162 12.9875L52.1007 16.405L48.6137 18.9878L41.0246 24.6081L40.5122 24.987L35.5868 28.6346H89.1256Z';

const ADOPTERS: { org: string; href: string; icon?: string; viewBox?: string }[] = [
  { org: 'Meta', icon: siMeta.path, href: 'https://research.meta.ai/blog/muse-realtime-voice' },
  { org: 'Google DeepMind', icon: siDeepmind.path, href: 'https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-8-live-gemini-3-8-live-extended-thinking/' },
  { org: 'SpaceX Super Intelligence', icon: siSpacex.path, href: 'https://grok.com/news/grok-voice-3' },
  { org: 'NVIDIA', icon: siNvidia.path, href: 'https://arxiv.org/abs/2609.19334' },
  { org: 'Alibaba', icon: siAlibabadotcom.path, href: 'https://arxiv.org/abs/2609.25176' },
  { org: 'Cartesia', icon: CARTESIA_MARK, viewBox: '0 0 92 83', href: 'https://www.cartesia.ai/blog/managed-agents' },
];

export function Hero() {
  return (
    <section id="hero" className="pt-32 pb-20 px-4 sm:px-6 lg:px-8">
      <div className="max-w-5xl mx-auto text-center">
        <div>
          <h1
            className="text-4xl sm:text-5xl lg:text-6xl font-extrabold mb-3 leading-tight bg-clip-text text-transparent"
            style={{ backgroundImage: 'linear-gradient(to right, #7C3AED, #818CF8, #60A5FA)' }}
          >
            EVA-Bench
          </h1>
          <p
            className="text-xl sm:text-2xl lg:text-[1.75rem] font-semibold max-w-3xl mx-auto mb-4 leading-tight bg-clip-text text-transparent"
            style={{ backgroundImage: 'linear-gradient(to right, #7C3AED, #818CF8, #60A5FA)' }}
          >
            A New End-to-end Framework for Evaluating Voice Agents
          </p>
          <p className="text-sm sm:text-base font-bold text-[#A78BFA] max-w-3xl mx-auto mb-2.5">
            Tara Bogavelli, Gabrielle Gauthier Melançon, Katrina Stankiewicz, Oluwanifemi Bamgbose, Fanny Riols, Hoang Nguyen, Raghav Mehndiratta, Lindsay Brin, Hari Subramani, Joseph Marinier*
          </p>
          <a
            href="https://aclanthology.org/2026.findings-emnlp.2182/"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-block mb-5 px-3 py-1 rounded-full text-sm font-semibold text-purple-light bg-purple/10 border border-purple/30 hover:bg-purple/20 transition-colors"
          >
            EMNLP 2026
          </a>
          <p className="text-base sm:text-lg text-text-muted max-w-3xl mx-auto mb-8 leading-relaxed">
            An open-source evaluation framework that measures voice agents over complete, multi-turn
            spoken conversations using a realistic bot-to-bot architecture.
          </p>
          <div className="mb-14">
            <p className="text-sm text-text-muted mb-3">Used in evaluations by</p>
            <div className="flex flex-wrap justify-center gap-2">
              {ADOPTERS.map(a => (
                <a
                  key={a.org}
                  href={a.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-sm text-text-primary bg-bg-secondary border border-border-default hover:bg-bg-hover transition-colors"
                >
                  {a.icon && (
                    <svg viewBox={a.viewBox ?? '0 0 24 24'} className="w-4 h-4 fill-current flex-shrink-0" aria-hidden="true">
                      <path d={a.icon} />
                    </svg>
                  )}
                  <span className="font-medium">{a.org}</span>
                </a>
              ))}
            </div>
          </div>
        </div>

        {/* Data & Evaluation Dimensions */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2 }}
          className="flex flex-col gap-10 max-w-5xl mx-auto mb-14"
        >
          {/* Data Section */}
          <div className="flex flex-col">
            <h3 className="text-xl font-bold text-text-primary text-center mb-5">Data</h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {DOMAINS.map(d => (
                <div key={d.id} className="rounded-xl border border-border-default bg-bg-secondary p-5 flex flex-col">
                  <div className="flex items-center justify-center gap-3 mb-3">
                    <div className="w-10 h-10 rounded-lg bg-amber/10 flex items-center justify-center flex-shrink-0">
                      <d.icon className="w-5 h-5 text-amber" />
                    </div>
                    <div className="text-base font-semibold text-text-primary">{d.label}</div>
                  </div>
                  <p className="text-xs text-text-secondary leading-relaxed mb-3 text-center">{d.blurb}</p>
                  <div className="grid grid-cols-2 gap-2 mt-auto">
                    <div className="rounded-lg bg-bg-primary px-2 py-2 text-center">
                      <div className="text-xl font-bold text-text-primary">{d.tools}</div>
                      <div className="text-[10px] text-text-muted">Tools</div>
                    </div>
                    <div className="rounded-lg bg-bg-primary px-2 py-2 text-center">
                      <div className="text-xl font-bold text-text-primary">{d.scenarios}</div>
                      <div className="text-[10px] text-text-muted">Scenarios</div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Evaluation Dimensions Section */}
          <div className="flex flex-col">
            <h3 className="text-xl font-bold text-text-primary text-center mb-5">Evaluation Dimensions</h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="rounded-xl border border-purple/30 bg-purple/5 p-7 flex flex-col items-center justify-center text-center">
                <div className="text-sm font-semibold text-purple-light tracking-wide uppercase mb-1">EVA-A</div>
                <div className="text-xl font-bold text-text-primary">Accuracy</div>
                <p className="text-sm text-text-secondary mt-2">Did the agent complete the task correctly?</p>
              </div>
              <div className="rounded-xl border border-blue/30 bg-blue/5 p-7 flex flex-col items-center justify-center text-center">
                <div className="text-sm font-semibold text-blue-light tracking-wide uppercase mb-1">EVA-X</div>
                <div className="text-xl font-bold text-text-primary">Experience</div>
                <p className="text-sm text-text-secondary mt-2">Was the conversational experience high quality?</p>
              </div>
            </div>
          </div>

          {/* Languages Section */}
          <div className="flex flex-col">
            <h3 className="text-xl font-bold text-text-primary text-center mb-2">Languages</h3>
            <p className="text-sm text-text-secondary text-center mb-4">
              Every scenario in all three domains is available in {LANGUAGES.length} languages.
            </p>
            <div className="flex flex-wrap justify-center gap-2">
              {LANGUAGES.map(language => (
                <span
                  key={language.name}
                  className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-sm text-text-primary bg-bg-secondary border border-border-default"
                >
                  <span aria-hidden="true">{language.flag}</span>
                  {language.name}
                </span>
              ))}
            </div>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.6, delay: 0.4 }}
          className="flex flex-wrap justify-center gap-3"
        >
          <a
            href="https://github.com/ServiceNow/eva"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-purple text-white font-medium text-sm hover:bg-purple-dim transition-colors"
          >
            <Github className="w-4 h-4" /> View on GitHub
          </a>
          <a
            href="https://huggingface.co/datasets/ServiceNow-AI/eva-bench"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-bg-tertiary text-text-primary font-medium text-sm hover:bg-bg-hover border border-border-default transition-colors"
          >
            <Database className="w-4 h-4" /> Dataset
          </a>
          <a
            href="https://arxiv.org/pdf/2605.13841"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-bg-tertiary text-text-primary font-medium text-sm hover:bg-bg-hover border border-border-default transition-colors"
          >
            <ExternalLink className="w-4 h-4" /> Arxiv
          </a>
          <a
            href="https://huggingface.co/papers/2605.13841"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-bg-tertiary text-text-primary font-medium text-sm hover:bg-bg-hover border border-border-default transition-colors"
          >
            <FileText className="w-4 h-4" /> Paper
          </a>
        </motion.div>

        <p className="text-xs text-text-muted mt-6">
          *Full list of contributors found in the Contributors tab
        </p>
        <p className="text-xs text-text-muted mt-1">
          Part of ServiceNow's NOWAI-Bench benchmark suite
        </p>
      </div>
    </section>
  );
}
