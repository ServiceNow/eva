import { useState } from 'react';
import { Sun, Moon, Menu, X, ChevronDown } from 'lucide-react';
import type { TabId } from '../../App';
import type { ThemeMode } from '../../styles/theme';

interface NavTab {
  id: TabId;
  label: string;
  children?: { id: TabId; label: string }[];
}

const tabs: NavTab[] = [
  { id: 'intro', label: 'Intro' },
  { id: 'architecture', label: 'Architecture' },
  { id: 'metrics', label: 'Methodology' },
  {
    id: 'results',
    label: 'Results',
    children: [
      { id: 'results', label: 'Multilingual' },
      { id: 'results-english', label: 'English' },
      { id: 'results-archived', label: 'Archived' },
    ],
  },
  { id: 'demo', label: 'Demo' },
  { id: 'limitations', label: 'Limitations & Future' },
  { id: 'acknowledgements', label: 'Contributors' },
];

const activeClass = 'text-purple-light bg-purple/15 border border-purple/30';
const inactiveClass = 'text-text-primary/80 hover:text-text-primary hover:bg-bg-hover border border-transparent';

function isTabActive(tab: NavTab, activeTab: TabId): boolean {
  return tab.id === activeTab || (tab.children?.some(c => c.id === activeTab) ?? false);
}

interface NavbarProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

export function Navbar({ activeTab, onTabChange, theme, onToggleTheme }: NavbarProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [openDropdown, setOpenDropdown] = useState<TabId | null>(null);

  const handleTabChange = (tab: TabId) => {
    onTabChange(tab);
    setMobileMenuOpen(false);
    setOpenDropdown(null);
  };

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 bg-bg-primary/80 backdrop-blur-xl border-b border-border-default">
      <div className="max-w-screen-2xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Mobile menu button */}
          <button
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="md:hidden w-9 h-9 rounded-lg flex items-center justify-center text-text-muted hover:text-text-primary hover:bg-bg-hover transition-colors"
            aria-label={mobileMenuOpen ? 'Close menu' : 'Open menu'}
          >
            {mobileMenuOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
          {/* Spacer for desktop */}
          <div className="hidden md:block w-0" />
          {/* Desktop navigation */}
          <div className="hidden md:flex items-center gap-4">
            {tabs.map(t => (
              <div
                key={t.id}
                className="relative"
                onMouseEnter={() => t.children && setOpenDropdown(t.id)}
                onMouseLeave={() => setOpenDropdown(null)}
              >
                <a
                  href={`#${t.children?.[0].id ?? t.id}`}
                  onClick={(e) => { e.preventDefault(); handleTabChange(t.children?.[0].id ?? t.id); }}
                  aria-haspopup={t.children ? 'menu' : undefined}
                  aria-expanded={t.children ? openDropdown === t.id : undefined}
                  className={`flex items-center gap-1 px-4 py-2 rounded-lg text-base font-semibold transition-colors no-underline ${
                    isTabActive(t, activeTab) ? activeClass : inactiveClass
                  }`}
                >
                  {t.label}
                  {t.children && <ChevronDown className="w-4 h-4" />}
                </a>
                {t.children && openDropdown === t.id && (
                  <div className="absolute left-0 top-full pt-2 min-w-full" role="menu">
                    <div className="rounded-lg border border-border-default bg-bg-secondary shadow-xl p-1">
                      {t.children.map(c => (
                        <a
                          key={c.id}
                          href={`#${c.id}`}
                          role="menuitem"
                          onClick={(e) => { e.preventDefault(); handleTabChange(c.id); }}
                          className={`block px-4 py-2 rounded-md text-sm font-semibold whitespace-nowrap transition-colors no-underline ${
                            activeTab === c.id ? 'text-purple-light bg-purple/15' : 'text-text-primary/80 hover:text-text-primary hover:bg-bg-hover'
                          }`}
                        >
                          {c.label}
                        </a>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
          <button
            onClick={onToggleTheme}
            className="w-9 h-9 rounded-lg flex items-center justify-center text-text-muted hover:text-text-primary hover:bg-bg-hover transition-colors"
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
          >
            {theme === 'dark' ? <Sun className="w-4.5 h-4.5" /> : <Moon className="w-4.5 h-4.5" />}
          </button>
        </div>
      </div>
      {/* Mobile menu dropdown */}
      {mobileMenuOpen && (
        <div className="md:hidden border-t border-border-default bg-bg-primary/95 backdrop-blur-xl">
          <div className="px-4 py-3 space-y-1">
            {tabs.flatMap(t => (t.children ?? [t]).map(item => ({
              id: item.id,
              label: t.children ? `${t.label}: ${item.label}` : item.label,
            }))).map(item => (
              <a
                key={item.id}
                href={`#${item.id}`}
                onClick={(e) => { e.preventDefault(); handleTabChange(item.id); }}
                className={`block px-4 py-3 rounded-lg text-base font-semibold transition-colors no-underline ${
                  activeTab === item.id ? activeClass : inactiveClass
                }`}
              >
                {item.label}
              </a>
            ))}
          </div>
        </div>
      )}
    </nav>
  );
}
