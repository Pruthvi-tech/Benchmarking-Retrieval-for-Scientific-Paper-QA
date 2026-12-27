import { HelpCircle } from "lucide-react";
import { useState } from "react";

interface InfoTooltipProps {
  label: string;
  explanation: string;
}

export function InfoTooltip({ label, explanation }: InfoTooltipProps) {
  const [open, setOpen] = useState(false);

  return (
    <span className="relative inline-flex items-center">
      <button
        type="button"
        aria-label={`Explain ${label}`}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={() => setOpen((v) => !v)}
        className="ml-1 inline-flex items-center justify-center rounded-full text-[#748079] hover:text-[#287963] focus:outline-none focus:ring-2 focus:ring-[#287963]"
      >
        <HelpCircle className="h-3.5 w-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className="absolute bottom-full left-1/2 z-40 mb-2 w-64 -translate-x-1/2 rounded-lg border border-[#DCE1D8] bg-[#283B35] px-3 py-2 text-xs font-normal leading-relaxed text-[#FFFEFA] shadow-sm"
        >
          <span className="mb-0.5 block font-semibold text-[#E6F1E9]">{label}</span>
          {explanation}
        </span>
      )}
    </span>
  );
}
