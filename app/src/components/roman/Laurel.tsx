import { useId, type ReactElement } from 'react';

interface LaurelProps {
  className?: string;
  /** Leaves per branch (fewer reads better at small sizes) */
  leaves?: number;
}

/** Laurel wreath: two mirrored branches of paired, tangent-aligned leaves, open at the top. */
export function Laurel({ className, leaves = 7 }: LaurelProps) {
  const id = useId().replace(/:/g, '');
  const start = 100;
  const end = 235;
  const r = 34;
  const cy = 54;
  const len = 17;
  const wid = 5;
  const leaf = `M0 0C${len * 0.25} ${-wid} ${len * 0.7} ${-wid} ${len} 0 ${len * 0.7} ${wid} ${len * 0.25} ${wid} 0 0Z`;
  const at = (deg: number) => {
    const t = (deg * Math.PI) / 180;
    return [50 + r * Math.cos(t), cy + r * Math.sin(t)] as const;
  };

  const branch: ReactElement[] = [];
  for (let i = 0; i < leaves; i++) {
    const deg = start + ((end - start) * i) / (leaves - 1);
    const [x, y] = at(deg);
    const s = 0.7 + 0.4 * Math.sin((Math.PI * (i + 0.5)) / leaves);
    branch.push(
      <path key={`o${i}`} d={leaf} transform={`translate(${x} ${y}) rotate(${deg + 60}) scale(${s})`} />,
      <path key={`i${i}`} d={leaf} transform={`translate(${x} ${y}) rotate(${deg + 125}) scale(${s * 0.9})`} />
    );
  }
  const [sx, sy] = at(start - 8);
  const [ex, ey] = at(end);

  return (
    <svg viewBox="0 0 100 100" className={className} aria-hidden="true">
      <defs>
        <linearGradient id={`lg${id}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#F8E7A8" />
          <stop offset="0.45" stopColor="#D4AF37" />
          <stop offset="1" stopColor="#8E6C1E" />
        </linearGradient>
      </defs>
      <g fill={`url(#lg${id})`} stroke={`url(#lg${id})`} strokeLinecap="round">
        {[false, true].map((mirror) => (
          <g key={String(mirror)} transform={mirror ? 'translate(100 0) scale(-1 1)' : undefined}>
            <path d={`M${sx} ${sy}A${r} ${r} 0 0 1 ${ex} ${ey}`} fill="none" strokeWidth="2" />
            <g stroke="none">{branch}</g>
          </g>
        ))}
      </g>
    </svg>
  );
}
