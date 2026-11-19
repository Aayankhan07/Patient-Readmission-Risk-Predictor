import { asRiskTier, RISK_BANDS, TIER_HEX, TIER_RANGES } from "@/lib/risk";

/** Places the score on the same Low / Medium / High scale used everywhere else. */
export function TierScale({ score, tier }: { score: number; tier: string }) {
  const known = asRiskTier(tier);
  const color = known ? TIER_HEX[known] : "#6B6B6E";
  const position = Math.min(100, Math.max(0, score * 100));

  return (
    <div className="panel p-5">
      <p className="eyebrow">Risk classification scale</p>
      <div className="relative mt-3 h-7">
        <div className="absolute inset-x-0 top-0 flex h-3 overflow-hidden rounded-sm border border-rule">
          <div className="flex-[35] bg-teal/15 border-r border-dashed border-teal/50" />
          <div className="flex-[30] bg-gold/15 border-r border-dashed border-gold/50" />
          <div className="flex-[35] bg-amber/15" />
        </div>
        <div
          className="absolute top-[-4px] h-8 w-0.5"
          style={{ left: `${position}%`, backgroundColor: color }}
          aria-hidden="true"
        />
      </div>
      <div className="relative mt-3 h-4 font-mono text-[10px] text-ink-soft">
        <span className="absolute left-0">0% (Low)</span>
        <span
          className="absolute -translate-x-1/2 text-gold"
          style={{ left: `${RISK_BANDS.lowMaxPercent}%` }}
        >
          {RISK_BANDS.lowMaxPercent}%
        </span>
        <span
          className="absolute -translate-x-1/2 text-amber"
          style={{ left: `${RISK_BANDS.highMinPercent}%` }}
        >
          {RISK_BANDS.highMinPercent}%
        </span>
        <span className="absolute right-0">100% (High)</span>
      </div>
      <dl className="mt-4 grid gap-2 border-t border-rule pt-3 text-xs sm:grid-cols-3">
        {(["low", "medium", "high"] as const).map((band) => (
          <div key={band} className="flex items-center gap-2">
            <span
              className="size-2.5 rounded-full"
              style={{ backgroundColor: TIER_HEX[band] }}
              aria-hidden="true"
            />
            <dt className="font-medium capitalize">{band}</dt>
            <dd className="text-ink-soft">{TIER_RANGES[band]}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
