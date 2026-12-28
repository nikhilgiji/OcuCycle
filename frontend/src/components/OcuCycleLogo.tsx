/** Adaptive 4-dot progressive-scale geometric emblem for OcuCycle. */
export function OcuCycleLogo({ className = 'h-8 w-8' }: { className?: string }) {
  return (
    <svg viewBox="0 0 512 512" fill="none" className={className} aria-label="OcuCycle logo">
      <defs>
        <linearGradient id="ocuUiDot1" x1="90" y1="90" x2="220" y2="220" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#38BDF8" />
          <stop offset="100%" stopColor="#0284C7" />
        </linearGradient>
        <linearGradient id="ocuUiDot2" x1="270" y1="70" x2="440" y2="240" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#34D399" />
          <stop offset="100%" stopColor="#0D9488" />
        </linearGradient>
        <linearGradient id="ocuUiDot3" x1="75" y1="280" x2="235" y2="435" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#60A5FA" />
          <stop offset="100%" stopColor="#4F46E5" />
        </linearGradient>
        <linearGradient id="ocuUiDot4" x1="255" y1="255" x2="455" y2="455" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#818CF8" />
          <stop offset="55%" stopColor="#6366F1" />
          <stop offset="100%" stopColor="#7C3AED" />
        </linearGradient>
      </defs>
      <circle cx="152" cy="152" r="56" fill="url(#ocuUiDot1)" />
      <circle cx="354" cy="152" r="82" fill="url(#ocuUiDot2)" />
      <circle cx="152" cy="354" r="76" fill="url(#ocuUiDot3)" />
      <circle cx="354" cy="354" r="96" fill="url(#ocuUiDot4)" />
    </svg>
  );
}
