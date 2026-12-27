import { Info } from 'lucide-react';

interface InfoTooltipProps {
  title: string;
  body: string;
  docSection?: string;
  align?: 'left' | 'right';
}

/**
 * Unobtrusive hover/focus info popover that keeps studio surfaces clean
 * while giving instant context and a direct deep-link into the full Docs Portal.
 */
export function InfoTooltip({ title, body, docSection, align = 'left' }: InfoTooltipProps) {
  return (
    <span className="group relative inline-flex items-center align-middle">
      <button
        type="button"
        aria-label={`About ${title}`}
        className="inline-flex h-5 w-5 items-center justify-center rounded-full text-slate-400 transition hover:bg-slate-100 hover:text-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
      >
        <Info className="h-3.5 w-3.5" />
      </button>
      <span
        role="tooltip"
        className={`pointer-events-none absolute top-full z-50 mt-2 w-72 rounded-xl border border-slate-200 bg-white p-3.5 text-left shadow-xl opacity-0 invisible transition-all duration-150 group-hover:pointer-events-auto group-hover:visible group-hover:opacity-100 group-focus-within:pointer-events-auto group-focus-within:visible group-focus-within:opacity-100 sm:w-80 ${
          align === 'right' ? 'right-0' : 'left-0'
        }`}
      >
        <span className="block text-xs font-semibold text-slate-900">{title}</span>
        <span className="mt-1 block text-[11px] leading-relaxed font-normal text-slate-600">{body}</span>
        {docSection && (
          <a
            href={`/docs-portal/docs.html#${encodeURIComponent(docSection)}`}
            target="_blank"
            rel="noreferrer"
            className="mt-2 inline-flex items-center gap-1 text-[11px] font-semibold text-indigo-600 hover:underline"
          >
            Read full guide in Docs ↗
          </a>
        )}
      </span>
    </span>
  );
}
