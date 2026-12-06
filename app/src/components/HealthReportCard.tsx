import type { AssetHealthReport, HealthCheck, HealthStatus } from "@/lib/api";

const STATUS_STYLE: Record<HealthStatus, string> = {
  Ok: "text-laurel border-laurel/30 bg-laurel/10",
  Fixed: "text-laurel border-laurel/30 bg-laurel/10",
  Warning: "text-gold-light border-gold/30 bg-gold/10",
  Fail: "text-crimson-light border-crimson-light/30 bg-crimson/15",
  NotChecked: "text-stone border-white/10 bg-white/[0.03]",
};

const STATUS_LABEL: Record<HealthStatus, string> = {
  Ok: "OK",
  Fixed: "Fixed",
  Warning: "Warning",
  Fail: "Fail",
  NotChecked: "Not checked",
};

function scoreColor(score: number) {
  if (score >= 80) return "border-laurel/60 text-laurel";
  if (score >= 50) return "border-gold/60 text-gold-light";
  return "border-crimson-light/60 text-crimson-light";
}

/** Asset Doctor report: score and the six checks (PRD §21). */
export function HealthReportCard({ report }: { report: AssetHealthReport | null }) {
  if (!report) {
    return (
      <div className="rounded-md border border-white/[0.07] bg-obsidian p-3.5 text-xs leading-relaxed text-marble-dim">
        Not inspected yet. Run Inspect to check geometry, normals, transforms, UVs, materials and triangle budget.
      </div>
    );
  }
  const rows: [string, HealthCheck | undefined][] = [
    ["Geometry", report.geometry],
    ["Normals", report.normals],
    ["Transform", report.transform],
    ["UV", report.uv],
    ["Materials", report.materials],
    ["Polycount", report.polycount],
  ];
  const analyzer = report.metrics?.["analyzer"];
  return (
    <div className="space-y-3 rounded-md border border-white/[0.07] bg-obsidian p-3.5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-marble">Mesh health score</span>
        <div
          className={`flex h-8 w-8 items-center justify-center rounded-full border-2 text-xs font-semibold tabular-nums ${scoreColor(report.overall_score)}`}
          aria-label={`Health score ${report.overall_score} of 100`}
        >
          {report.overall_score}
        </div>
      </div>
      <ul className="space-y-2">
        {rows.map(([label, check]) => {
          const status: HealthStatus = check?.status ?? "NotChecked";
          return (
            <li key={label} className="space-y-0.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-marble">{label}</span>
                <span className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${STATUS_STYLE[status]}`}>
                  {STATUS_LABEL[status]}
                </span>
              </div>
              <p className="leading-snug text-marble-dim">{check?.details ?? "Not checked"}</p>
            </li>
          );
        })}
      </ul>
      {typeof analyzer === "string" && analyzer !== "blender" && (
        <p className="text-[10px] leading-relaxed text-stone">
          Measured without Blender ({analyzer} file data only). Install Blender for full topology, transform and texture checks.
        </p>
      )}
    </div>
  );
}
