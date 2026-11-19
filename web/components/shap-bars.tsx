/**
 * Feature contributions rendered directly from the API's SHAP payload.
 * The browser does not derive or approximate these values.
 */
export function ShapBars({ values }: { values: Record<string, number> }) {
  const entries = Object.entries(values).sort(
    ([, a], [, b]) => Math.abs(b) - Math.abs(a),
  );
  const top = entries.slice(0, 10);

  if (top.length === 0) {
    return <p className="text-sm text-ink-soft">No contributions were returned.</p>;
  }

  const maxAbs = Math.max(...top.map(([, value]) => Math.abs(value)), 1e-9);

  return (
    <div className="space-y-2">
      {top.map(([feature, value]) => {
        const width = (Math.abs(value) / maxAbs) * 50;
        const positive = value >= 0;
        return (
          <div
            key={feature}
            className="grid grid-cols-[minmax(0,9rem)_1fr_3.5rem] items-center gap-2"
          >
            <span className="truncate text-xs" title={feature}>
              {feature}
            </span>
            <span
              className="relative block h-3 rounded-sm bg-[#f1efe9]"
              aria-hidden="true"
            >
              <span
                className="absolute top-0 h-3"
                style={{
                  left: positive ? "50%" : `${50 - width}%`,
                  width: `${width}%`,
                  backgroundColor: positive ? "#E76F51" : "#2A9D8F",
                }}
              />
              <span className="absolute left-1/2 top-[-2px] h-4 w-px bg-rule" />
            </span>
            <span className="tabular text-right text-[11px] text-ink-soft">
              {value >= 0 ? "+" : ""}
              {value.toFixed(3)}
            </span>
          </div>
        );
      })}
      <p className="pt-1 text-[11px] text-ink-soft">
        Positive values push the estimate up (amber); negative values pull it down
        (teal). Longest bar = strongest influence for this patient.
      </p>
    </div>
  );
}
