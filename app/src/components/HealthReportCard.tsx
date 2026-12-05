import type { AssetHealthReport, HealthCheck, HealthStatus } from "@/lib/api";

const STATUS_STYLE: Record<HealthStatus, string> = {
  Ok: "text-laurel border-laurel/50",
  Fixed: "text-laurel border-laurel/50",
  Warning: "text-gold border-gold/50",
  Fail: "text-crimson border-crimson/60",
  NotChecked: "text-marble-dim border-bronze/30",
};

const STATUS_LABEL: Record<HealthStatus, string> = {
  Ok: "OK",
  Fixed: "Fixed",
  Warning: "Warning",
  Fail: "Fail",
  NotChecked: "Not checked",
};

function scoreColor(score: number) {
  if (score >= 80) return "border-laurel text-laurel";
  if (score >= 50) return "border-gold text-gold";
  return "border-crimson text-crimson";
}

/** Asset Doctor report: score and the six checks (PRD §21). */
export function HealthReportCard({ report }: { report: AssetHealthReport | null }) {
  if (!report) {
    return (
      <div className="p-3.5 rounded bg-obsidian border border-bronze/30 text-xs text-marble-dim">
        Not inspected yet. Run Inspect to check geometry, normals, transforms, UVs, materials and the
        triangle budget.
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
    <div className="p-3.5 rounded bg-obsidian border border-bronze/30 space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-marble">Mesh Health Score</span>
        <div
          className={`h-9 w-9 rounded-full border-2 font-bold text-xs flex items-center justify-center ${scoreColor(report.overall_score)}`}
          aria-label={`Health score ${report.overall_score} of 100`}
        >
          {report.overall_score}
        </div>
      </div>
      <ul className="space-y-2">
        {rows.map(([label, check]) => {
          const status: HealthStatus = check?.status ?? "NotChecked";
          return (
            <li key={label} className="text-[11px] space-y-0.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-marble font-medium">{label}</span>
                <span className={`px-1.5 rounded border text-[10px] ${STATUS_STYLE[status]}`}>
                  {STATUS_LABEL[status]}
                </span>
              </div>
              <p className="text-marble-dim leading-snug">{check?.details ?? "Not checked"}</p>
            </li>
          );
        })}
      </ul>
      {typeof analyzer === "string" && analyzer !== "blender" && (
        <p className="text-[10px] text-stone">
          Measured without Blender ({analyzer} file data only). Install Blender for topology, transform and texture checks.
        </p>
      )}
    </div>
  );
}
