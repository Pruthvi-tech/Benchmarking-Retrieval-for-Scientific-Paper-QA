import {
  Activity,
  BookOpen,
  Menu,
  X,
} from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { apiClient } from "../api/client";
import type { HealthStatusResponse } from "../types/api";

interface NavItem {
  to: string;
  label: string;
}

export const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Overview" },
  { to: "/ask", label: "Ask Research AI" },
  { to: "/corpus", label: "Corpus" },
  { to: "/retrieval", label: "Retrieval" },
  { to: "/answers", label: "Answers" },
  { to: "/faithfulness", label: "Faithfulness" },
  { to: "/experiments", label: "Experiments" },
];

export function Layout({ children }: { children: ReactNode }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<HealthStatusResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  const location = useLocation();

  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    const ctrl = new AbortController();
    apiClient
      .getHealth(ctrl.signal)
      .then((res) => {
        setHealth(res);
        setBackendOffline(false);
      })
      .catch((err) => {
        if (!err?.isAborted) {
          setBackendOffline(true);
        }
      });
    return () => ctrl.abort();
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-[#F4F3ED] text-[#283B35]">
      {/* Scholar Desk Top Header & Horizontal Navigation */}
      <header className="sticky top-0 z-30 border-b border-[#DCE1D8] bg-[#FFFEFA]">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="flex h-16 items-center justify-between gap-4">
            {/* Brand */}
            <NavLink to="/" className="flex items-center gap-3 focus:outline-none">
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[#C5DACD] bg-[#E6F1E9] text-[#287963]">
                <BookOpen className="h-5 w-5" />
              </div>
              <div className="min-w-0">
                <div className="font-serif text-lg font-bold tracking-tight text-[#283B35]">
                  ResearchQA
                </div>
                <div className="hidden text-[11px] text-[#748079] sm:block">
                  Scholar Desk · Scientific Retrieval Benchmarking
                </div>
              </div>
            </NavLink>

            {/* Right Status Indicator & Mobile Menu Toggle */}
            <div className="flex items-center gap-2.5">
              {backendOffline ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#D8B4A6] bg-[#FDF5F2] px-3 py-1 text-xs font-medium text-[#6B2D1E]">
                  <span className="h-2 w-2 rounded-full bg-[#A8422B]" />
                  Backend Offline
                </span>
              ) : health ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#C5DACD] bg-[#E6F1E9] px-3 py-1 text-xs font-medium text-[#287963]">
                  <Activity className="h-3.5 w-3.5" />
                  <span>API Connected</span>
                  <span className="hidden text-[#748079] sm:inline">
                    · {health.database_counts.papers} papers
                  </span>
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#DCE1D8] bg-[#F4F3ED] px-3 py-1 text-xs text-[#748079]">
                  Checking API...
                </span>
              )}

              <button
                type="button"
                onClick={() => setMobileOpen((v) => !v)}
                aria-label={mobileOpen ? "Close navigation menu" : "Open navigation menu"}
                aria-expanded={mobileOpen}
                className="rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] p-2 text-[#283B35] hover:bg-[#E6F1E9] focus:outline-none focus:ring-2 focus:ring-[#287963] md:hidden"
              >
                {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
              </button>
            </div>
          </div>

          {/* Desktop Horizontal Navigation Bar */}
          <nav
            aria-label="Primary Navigation"
            className="-mb-px hidden items-center gap-1 overflow-x-auto md:flex"
          >
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  `whitespace-nowrap border-b-2 px-3.5 py-2.5 text-sm font-medium transition-colors focus:outline-none focus:ring-2 focus:ring-inset focus:ring-[#287963] ${
                    isActive
                      ? "border-[#287963] bg-[#E6F1E9]/55 text-[#287963]"
                      : "border-transparent text-[#748079] hover:border-[#DCE1D8] hover:text-[#283B35]"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          {/* Mobile Dropdown Navigation */}
          {mobileOpen && (
            <nav
              aria-label="Mobile Navigation"
              className="border-t border-[#DCE1D8] py-2 md:hidden"
            >
              <div className="flex flex-col gap-1">
                {NAV_ITEMS.map((item) => (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.to === "/"}
                    className={({ isActive }) =>
                      `rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                        isActive
                          ? "bg-[#E6F1E9] text-[#287963]"
                          : "text-[#748079] hover:bg-[#F4F3ED] hover:text-[#283B35]"
                      }`
                    }
                  >
                    {item.label}
                  </NavLink>
                ))}
              </div>
            </nav>
          )}
        </div>
      </header>

      {/* Main Content Workspace */}
      <main className="flex-1 py-6">
        <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">{children}</div>
      </main>

      {/* Subtle Scholarly Footer */}
      <footer className="border-t border-[#DCE1D8] bg-[#FFFEFA] py-3 text-xs text-[#748079]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 sm:px-6 lg:px-8">
          <span>ResearchQA · QASPER 175-Paper Scientific Retrieval &amp; RAG Benchmark</span>
          <span>Offline &amp; rate-limited live Gemini modes supported · Historical data preserved</span>
        </div>
      </footer>
    </div>
  );
}
