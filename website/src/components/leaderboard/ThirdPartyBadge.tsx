import { THIRD_PARTY_LABEL, THIRD_PARTY_NOTE } from '../../data/leaderboardData';

/** Marks a system whose results were evaluated by an external organization, with the explanation on hover. */
export function ThirdPartyBadge() {
  return (
    <span
      className="ml-2 text-[10px] px-1.5 py-0.5 rounded-full bg-amber/10 text-amber border border-amber/20 font-medium uppercase align-middle whitespace-nowrap cursor-help"
      title={THIRD_PARTY_NOTE}
      aria-label={`${THIRD_PARTY_LABEL}: ${THIRD_PARTY_NOTE}`}
    >
      {THIRD_PARTY_LABEL}
    </span>
  );
}
