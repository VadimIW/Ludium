import type { ReactNode } from 'react';
import { cn } from '@/lib/utils';

/** Inline markdown: **bold**, *italic* / _italic_, `code`. Builds React nodes (no HTML injection). */
function inline(text: string, keyPrefix: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*|_[^_\s][^_]*_)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  let i = 0;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(text.slice(last, m.index));
    const tok = m[0];
    const key = `${keyPrefix}-${i++}`;
    if (tok.startsWith('**')) out.push(<strong key={key} className="font-semibold text-gold-light">{tok.slice(2, -2)}</strong>);
    else if (tok.startsWith('`')) out.push(<code key={key} className="rounded bg-obsidian px-1 py-0.5 font-mono text-[0.85em] text-gold-light">{tok.slice(1, -1)}</code>);
    else out.push(<em key={key} className="italic text-marble">{tok.slice(1, -1)}</em>);
    last = m.index + tok.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

/**
 * Small markdown renderer for assistant answers: headings, bullet and numbered lists, code
 * fences, paragraphs and inline emphasis. Enough for LLM output without an HTML parser.
 */
export function Markdown({ text, className }: { text: string; className?: string }) {
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const blocks: ReactNode[] = [];
  let i = 0;
  let k = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (!trimmed) {
      i++;
      continue;
    }
    if (trimmed.startsWith('```')) {
      const code: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith('```')) code.push(lines[i++]);
      i++;
      blocks.push(
        <pre key={k++} className="overflow-x-auto rounded-sm border border-gold/15 bg-obsidian p-3 font-mono text-xs text-marble-dim">
          {code.join('\n')}
        </pre>
      );
      continue;
    }
    const heading = /^(#{1,4})\s+(.*)$/.exec(trimmed);
    if (heading) {
      blocks.push(
        <p key={k++} className={cn('font-display font-semibold text-gold-light', heading[1].length <= 2 ? 'text-base' : 'text-sm')}>
          {inline(heading[2], `h${k}`)}
        </p>
      );
      i++;
      continue;
    }
    if (/^([-*•])\s+/.test(trimmed) || /^\d+[.)]\s+/.test(trimmed)) {
      const ordered = /^\d+[.)]\s+/.test(trimmed);
      const items: string[] = [];
      while (i < lines.length) {
        const t = lines[i].trim();
        const match = ordered ? /^\d+[.)]\s+(.*)$/.exec(t) : /^[-*•]\s+(.*)$/.exec(t);
        if (!match) break;
        items.push(match[1]);
        i++;
      }
      const List = ordered ? 'ol' : 'ul';
      blocks.push(
        <List key={k++} className="space-y-1.5">
          {items.map((item, j) => (
            <li key={j} className="flex gap-2.5">
              {ordered ? (
                <span className="mt-px grid h-5 w-5 shrink-0 place-items-center rounded-full border border-gold/45 font-display text-[10px] text-gold">
                  {j + 1}
                </span>
              ) : (
                <span className="mt-[7px] h-1.5 w-1.5 shrink-0 rotate-45 bg-gold/80" />
              )}
              <span>{inline(item, `l${k}-${j}`)}</span>
            </li>
          ))}
        </List>
      );
      continue;
    }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,4}\s|```|[-*•]\s|\d+[.)]\s)/.test(lines[i].trim())) {
      para.push(lines[i].trim());
      i++;
    }
    blocks.push(<p key={k++}>{inline(para.join(' '), `p${k}`)}</p>);
  }
  return <div className={cn('space-y-2.5', className)}>{blocks}</div>;
}
