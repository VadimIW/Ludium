import { useId } from 'react';

interface RomanSceneProps {
  className?: string;
  /** How the scene is cropped when the box has another aspect ratio */
  align?: 'xMaxYMid' | 'xMidYMid' | 'xMaxYMax' | 'xMidYMax';
  /** Region of the 1200x420 scene to show (e.g. a close-up of the arch) */
  viewBox?: string;
}

const SHADOW = '#140b0d';
const MID = '#2a1518';
const FAR = '#4a2523';

/** Columns of a temple facade: shaft rectangles with a lit left edge. */
function Colonnade({ x, y, count, gap, width, height, fill, rim }: {
  x: number; y: number; count: number; gap: number; width: number; height: number; fill: string; rim: string;
}) {
  return (
    <g>
      {Array.from({ length: count }, (_, i) => {
        const cx = x + i * gap;
        return (
          <g key={i}>
            <rect x={cx} y={y} width={width} height={height} fill={fill} />
            <rect x={cx} y={y} width={Math.max(1, width * 0.18)} height={height} fill={rim} />
            <rect x={cx - width * 0.2} y={y - 4} width={width * 1.4} height={4} fill={fill} />
          </g>
        );
      })}
    </g>
  );
}

/** Tall Mediterranean cypress silhouette. */
function Cypress({ x, base, h, w = 16, fill = SHADOW }: { x: number; base: number; h: number; w?: number; fill?: string }) {
  return (
    <path
      d={`M${x} ${base}C${x - w * 0.55} ${base - h * 0.35} ${x - w * 0.5} ${base - h * 0.75} ${x} ${base - h}C${x + w * 0.5} ${base - h * 0.75} ${x + w * 0.55} ${base - h * 0.35} ${x} ${base}Z`}
      fill={fill}
    />
  );
}

/**
 * Sunset over the Forum: a triumphal arch framing the sun, a hilltop temple, cypresses and a
 * foreground portico with a senate banner. Pure SVG, so it is crisp at any size and weighs
 * nothing compared with a photograph.
 */
export function RomanScene({ className, align = 'xMaxYMid', viewBox = '0 0 1200 420' }: RomanSceneProps) {
  const id = useId().replace(/:/g, '');
  const u = (name: string) => `url(#${name}${id})`;
  return (
    <svg
      viewBox={viewBox}
      preserveAspectRatio={`${align} slice`}
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id={`sky${id}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#150d15" />
          <stop offset="0.34" stopColor="#4a2027" />
          <stop offset="0.6" stopColor="#a4552c" />
          <stop offset="0.8" stopColor="#e39c4a" />
          <stop offset="1" stopColor="#f6cb7c" />
        </linearGradient>
        <radialGradient id={`sun${id}`} cx="720" cy="318" r="340" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#ffe3a6" stopOpacity="0.85" />
          <stop offset="0.1" stopColor="#ffc46e" stopOpacity="0.55" />
          <stop offset="0.45" stopColor="#e08a3c" stopOpacity="0.22" />
          <stop offset="1" stopColor="#e08a3c" stopOpacity="0" />
        </radialGradient>
        <linearGradient id={`haze${id}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#f3b766" stopOpacity="0" />
          <stop offset="0.6" stopColor="#f3b766" stopOpacity="0.28" />
          <stop offset="1" stopColor="#f3b766" stopOpacity="0" />
        </linearGradient>
        <linearGradient id={`banner${id}`} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#5a0f1c" />
          <stop offset="0.5" stopColor="#9b1c31" />
          <stop offset="1" stopColor="#4b0e17" />
        </linearGradient>
        <linearGradient id={`rim${id}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#f1c76e" stopOpacity="0.55" />
          <stop offset="1" stopColor="#f1c76e" stopOpacity="0.05" />
        </linearGradient>
        <filter id={`soft${id}`} x="-20%" y="-50%" width="140%" height="200%">
          <feGaussianBlur stdDeviation="10" />
        </filter>
      </defs>

      {/* Sky, sun and clouds */}
      <rect width="1200" height="420" fill={u('sky')} />
      <circle cx="720" cy="318" r="340" fill={u('sun')} />
      <g filter={u('soft')}>
        <ellipse cx="300" cy="120" rx="220" ry="18" fill="#c27a4a" opacity="0.22" />
        <ellipse cx="560" cy="170" rx="180" ry="14" fill="#f2b36a" opacity="0.25" />
        <ellipse cx="980" cy="140" rx="240" ry="20" fill="#b0603c" opacity="0.22" />
        <ellipse cx="860" cy="215" rx="150" ry="10" fill="#ffd28a" opacity="0.3" />
        <ellipse cx="160" cy="230" rx="160" ry="12" fill="#e09a55" opacity="0.18" />
      </g>
      <circle cx="720" cy="318" r="24" fill="#ffe9b8" opacity="0.8" />

      {/* Far hills and the distant city */}
      <path d="M0 318Q140 282 300 306T600 296T900 304T1200 288V420H0Z" fill="#6a3429" opacity="0.55" />
      <g fill={FAR} opacity="0.85">
        <path d="M70 312h60v-14h-60z M86 298l14-10 14 10z" />
        <path d="M160 316v-22a18 18 0 0 1 36 0v22z" />
        <rect x="210" y="282" width="10" height="34" />
        <path d="M240 316h80v-18h-80z M236 298l44-16 44 16z" />
        <path d="M350 314v-16a14 14 0 0 1 28 0v16z" />
        <path d="M400 312h46v-24h-46z M396 288l27-12 27 12z" />
        <rect x="470" y="290" width="8" height="24" />
        <path d="M500 312h70v-12h-70z" />
      </g>
      <rect y="250" width="1200" height="110" fill={u('haze')} />

      {/* Hill with the temple */}
      <path d="M840 352Q960 296 1200 300V420H840Z" fill={MID} />
      <g>
        <rect x="914" y="300" width="232" height="6" fill={MID} />
        <rect x="922" y="294" width="216" height="6" fill={MID} />
        <Colonnade x={934} y={232} count={8} gap={27.5} width={10} height={62} fill={MID} rim="#c77f45" />
        <rect x="922" y="214" width="216" height="16" fill={MID} />
        <rect x="922" y="214" width="216" height="2" fill="#e7b066" opacity="0.5" />
        <path d="M916 214L1030 176L1144 214Z" fill={MID} />
        <path d="M916 214L1030 176" stroke="#f0c070" strokeOpacity="0.55" strokeWidth="2" />
      </g>

      {/* Cypresses around the arch and the temple */}
      <Cypress x={548} base={372} h={150} w={20} />
      <Cypress x={574} base={372} h={110} w={16} />
      <Cypress x={866} base={360} h={160} w={22} />
      <Cypress x={892} base={356} h={118} w={16} />
      <Cypress x={1150} base={330} h={120} w={18} fill={MID} />
      <Cypress x={430} base={360} h={80} w={14} fill={MID} />

      {/* Triumphal arch framing the sun */}
      <g>
        <path
          fillRule="evenodd"
          fill={SHADOW}
          d="M632 372V232H808V372ZM692 372V292A28 28 0 0 1 748 292V372Z"
        />
        <rect x="622" y="204" width="196" height="30" fill={SHADOW} />
        <rect x="616" y="198" width="208" height="7" fill={SHADOW} />
        <rect x="622" y="204" width="196" height="1.5" fill="#f0c070" opacity="0.6" />
        <text
          x="720"
          y="225"
          textAnchor="middle"
          fontFamily="'Cinzel Variable', Cinzel, serif"
          fontSize="14"
          letterSpacing="6"
          fill="#d4af37"
          opacity="0.75"
        >
          S·P·Q·R
        </text>
        {/* Lit inner edge of the opening */}
        <path d="M748 372V292A28 28 0 0 0 692 292" fill="none" stroke={u('rim')} strokeWidth="2" />
        {[644, 668, 772, 796].map((x) => (
          <rect key={x} x={x - 4} y="240" width="8" height="132" fill="#1d1013" />
        ))}
        {/* Senate banners */}
        {[656, 784].map((x) => (
          <g key={x}>
            <path d={`M${x - 12} 240h24v84l-12-10-12 10z`} fill={u('banner')} />
            <circle cx={x} cy="266" r="6" fill="none" stroke="#d4af37" strokeWidth="1.4" opacity="0.85" />
            <rect x={x - 12} y="240" width="24" height="2" fill="#d4af37" opacity="0.8" />
          </g>
        ))}
      </g>

      {/* Ground */}
      <path d="M0 372Q300 352 620 368T1200 362V420H0Z" fill="#0d090b" />

      {/* Foreground portico on the right edge, with a hanging banner */}
      <g>
        <rect x="1078" y="0" width="140" height="34" fill="#0b080a" />
        <rect x="1078" y="34" width="140" height="2" fill="#d4af37" opacity="0.35" />
        {[1094, 1168].map((x) => (
          <g key={x}>
            <rect x={x - 6} y="36" width="40" height="10" fill="#0b080a" />
            <rect x={x} y="46" width="28" height="374" fill="#0b080a" />
            <rect x={x} y="46" width="3" height="374" fill="#e2a55a" opacity="0.32" />
            {[8, 14, 20].map((dx) => (
              <rect key={dx} x={x + dx} y="46" width="1" height="374" fill="#ffffff" opacity="0.04" />
            ))}
          </g>
        ))}
        <path d="M1128 36h34v150l-17-14-17 14z" fill={u('banner')} />
        <rect x="1128" y="36" width="34" height="3" fill="#d4af37" opacity="0.8" />
        <circle cx="1145" cy="84" r="9" fill="none" stroke="#d4af37" strokeWidth="1.6" />
        <path d="M1139 84l6-6 6 6-6 6z" fill="#d4af37" opacity="0.8" />
      </g>
    </svg>
  );
}
