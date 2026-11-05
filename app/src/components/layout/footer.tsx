import { Laurel } from '@/components/roman/Laurel';
import { MOTTO, toRoman } from '@/lib/roman';

/** Status line in the style of an inscription: brand, creed, motto and the year in numerals. */
export function Footer() {
  return (
    <footer className="flex h-9 shrink-0 items-center gap-5 border-t border-gold/15 bg-obsidian/90 px-6 text-stone">
      <span className="font-display text-sm font-bold text-gold-metal">Ludium</span>
      <span className="h-4 w-px bg-gold/25" />
      <span className="engraved hidden text-[9px] tracking-[0.4em] md:inline">Imagine / Iterate / Build worlds</span>
      <span className="h-px flex-1 bg-gradient-to-r from-transparent via-gold/25 to-transparent" />
      <span className="engraved hidden text-[9px] tracking-[0.4em] text-gold/80 lg:inline">{MOTTO}</span>
      <span className="h-px w-16 bg-gradient-to-r from-gold/25 to-transparent" />
      <span className="engraved text-[10px] tracking-[0.3em] text-gold/80">{toRoman(new Date().getFullYear())}</span>
      <Laurel className="h-5 w-5" leaves={6} />
    </footer>
  );
}
