import { AlertTriangle, ChevronRight, Inbox, Info, RefreshCw } from "lucide-react";
import type { ReactNode } from "react";

export function SkeletonCard({ rows = 3 }: { rows?: number }) {
  return (
    <div className="animate-pulse rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-4 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
      <div className="mb-3 h-4 w-1/3 rounded bg-[#E6ECE5]" />
      <div className="space-y-2">
        {Array.from({ length: rows }).map((_, i) => (
          <div key={i} className="h-3.5 w-full rounded bg-[#EFF2EC]" />
        ))}
      </div>
    </div>
  );
}

export function SkeletonGrid({ count = 4 }: { count?: number }) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {Array.from({ length: count }).map((_, i) => (
        <SkeletonCard key={i} rows={2} />
      ))}
    </div>
  );
}

export function ErrorAlert({
  title = "Unable to complete request",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-col gap-3 rounded-xl border border-[#D8B4A6] bg-[#FDF5F2] p-4 text-[#6B2D1E] sm:flex-row sm:items-center sm:justify-between"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#A8422B]" />
        <div>
          <h4 className="text-sm font-semibold">{title}</h4>
          <p className="mt-0.5 text-xs leading-relaxed text-[#7F3928]">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-[#D8B4A6] bg-[#FFFEFA] px-3 py-1.5 text-xs font-medium text-[#6B2D1E] hover:bg-[#FAF0EC] focus:outline-none focus:ring-2 focus:ring-[#287963]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-[#DCE1D8] bg-[#FFFEFA] px-6 py-8 text-center">
      <Inbox className="mb-2.5 h-7 w-7 text-[#748079]" />
      <h4 className="text-sm font-semibold text-[#283B35]">{title}</h4>
      <p className="mt-1 max-w-md text-xs leading-relaxed text-[#748079]">{description}</p>
      {action && <div className="mt-3">{action}</div>}
    </div>
  );
}

export function DisclosureBanner({
  title,
  children,
  tone = "green",
}: {
  title: string;
  children: ReactNode;
  tone?: "green" | "amber" | "blue";
}) {
  const isAmber = tone === "amber";
  const styles = isAmber
    ? "border-[#D8C79B] bg-[#FAF6E8] text-[#4E3B16]"
    : "border-[#C5DACD] bg-[#E6F1E9] text-[#1E4B3E]";
  const iconStyle = isAmber ? "text-[#9A7120]" : "text-[#287963]";

  return (
    <div className={`flex items-start gap-3 rounded-xl border px-4 py-3 text-sm ${styles}`}>
      <Info className={`mt-0.5 h-4 w-4 shrink-0 ${iconStyle}`} />
      <div className="min-w-0">
        <div className="text-xs font-semibold tracking-wide">{title}</div>
        <div className="mt-0.5 text-xs leading-relaxed opacity-95">{children}</div>
      </div>
    </div>
  );
}

export function CollapsiblePanel({
  title,
  subtitle,
  children,
  defaultOpen = false,
}: {
  title: string;
  subtitle?: string;
  children: ReactNode;
  defaultOpen?: boolean;
}) {
  return (
    <details
      open={defaultOpen}
      className="group rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] shadow-[0_1px_2px_rgba(40,59,53,0.03)]"
    >
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 px-5 py-3.5 text-left select-none">
        <div className="min-w-0">
          <div className="font-serif text-sm font-bold text-[#283B35]">{title}</div>
          {subtitle && <div className="mt-0.5 text-xs text-[#748079]">{subtitle}</div>}
        </div>
        <ChevronRight className="h-4 w-4 shrink-0 text-[#748079] transition-transform group-open:rotate-90" />
      </summary>
      <div className="border-t border-[#DCE1D8] p-5">{children}</div>
    </details>
  );
}
