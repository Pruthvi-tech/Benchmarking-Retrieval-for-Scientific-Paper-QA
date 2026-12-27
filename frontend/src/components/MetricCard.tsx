import type { ReactNode } from "react";
import { InfoTooltip } from "./InfoTooltip";

interface MetricCardProps {
  label: string;
  value: string | number;
  subtitle?: string;
  icon?: ReactNode;
  tooltip?: string;
  highlight?: boolean;
}

export function MetricCard({
  label,
  value,
  subtitle,
  icon,
  tooltip,
  highlight = false,
}: MetricCardProps) {
  return (
    <div
      className={`min-w-0 rounded-xl border p-4 shadow-[0_1px_2px_rgba(40,59,53,0.03)] transition-colors ${
        highlight
          ? "border-[#B8D4C4] bg-[#E6F1E9]/60"
          : "border-[#DCE1D8] bg-[#FFFEFA]"
      }`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0 flex-1">
          <div className="flex items-center text-[11px] font-semibold uppercase tracking-wider text-[#748079]">
            <span className="truncate">{label}</span>
            {tooltip && <InfoTooltip label={label} explanation={tooltip} />}
          </div>
          <div className="mt-1.5 font-sans text-2xl font-semibold tabular-nums tracking-tight text-[#283B35]">
            {value}
          </div>
          {subtitle && (
            <p className="mt-1 break-words text-xs leading-snug text-[#748079]">{subtitle}</p>
          )}
        </div>
        {icon && (
          <div className="shrink-0 rounded-lg border border-[#DCE1D8] bg-[#E6F1E9] p-2 text-[#287963]">
            {icon}
          </div>
        )}
      </div>
    </div>
  );
}
