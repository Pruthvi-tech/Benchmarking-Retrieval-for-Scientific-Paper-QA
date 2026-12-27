import { ArrowRight, BookOpen, ChevronLeft, ChevronRight, FileText, Search } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { apiClient } from "../api/client";
import {
  CollapsiblePanel,
  EmptyState,
  ErrorAlert,
  SkeletonCard,
} from "../components/StatePanels";
import type {
  PaperDetailResponse,
  PaperQuestionsResponse,
  PaperSummary,
} from "../types/api";

export function CorpusExplorerPage() {
  const navigate = useNavigate();
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [split, setSplit] = useState("");
  const [totalPages, setTotalPages] = useState(1);
  const [totalPapers, setTotalPapers] = useState(0);
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  const [selectedPaperId, setSelectedPaperId] = useState<string | null>(null);
  const [paperDetail, setPaperDetail] = useState<PaperDetailResponse | null>(null);
  const [paperQuestions, setPaperQuestions] = useState<PaperQuestionsResponse | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoadingList(true);
    setListError(null);
    const t = window.setTimeout(() => {
      apiClient
        .getPapers({ page, pageSize: 12, search, split }, ctrl.signal)
        .then((res) => {
          setPapers(res.items);
          setTotalPages(res.total_pages);
          setTotalPapers(res.total);
          setLoadingList(false);
          if (!selectedPaperId && res.items.length > 0) {
            setSelectedPaperId(res.items[0].paper_id);
          }
        })
        .catch((err) => {
          if (!err?.isAborted) {
            setListError(err?.message || "Failed to load papers.");
            setLoadingList(false);
          }
        });
    }, 200);
    return () => {
      window.clearTimeout(t);
      ctrl.abort();
    };
  }, [page, search, split]);

  useEffect(() => {
    if (!selectedPaperId) return;
    const ctrl = new AbortController();
    setLoadingDetail(true);
    Promise.all([
      apiClient.getPaperDetail(selectedPaperId, ctrl.signal),
      apiClient.getPaperQuestions(selectedPaperId, ctrl.signal),
    ])
      .then(([detail, qs]) => {
        setPaperDetail(detail);
        setPaperQuestions(qs);
        setLoadingDetail(false);
      })
      .catch(() => setLoadingDetail(false));
    return () => ctrl.abort();
  }, [selectedPaperId]);

  const totalPaperChunks = paperDetail
    ? Object.values(paperDetail.chunk_counts_by_strategy).reduce((sum, n) => sum + n, 0)
    : 0;

  return (
    <div className="space-y-5">
      <div className="border-b border-[#DCE1D8] pb-4">
        <h1 className="font-serif text-2xl font-bold tracking-tight text-[#283B35]">
          Corpus Explorer
        </h1>
        <p className="mt-1 text-sm text-[#748079]">
          Search across {totalPapers} scientific papers, read abstracts and benchmark questions, or open a paper in Ask Research AI.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Searchable Paper Cards Column */}
        <section className="flex flex-col rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-4 shadow-[0_1px_2px_rgba(40,59,53,0.03)] lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-serif text-base font-bold text-[#283B35]">
              Papers ({totalPapers})
            </h2>
            <select
              aria-label="Filter dataset split"
              value={split}
              onChange={(e) => {
                setSplit(e.target.value);
                setPage(1);
              }}
              className="rounded-lg border border-[#DCE1D8] bg-[#FFFEFA] px-2.5 py-1 text-xs text-[#283B35]"
            >
              <option value="">All Splits</option>
              <option value="test">test</option>
              <option value="dev">dev</option>
            </select>
          </div>

          <div className="relative mt-3">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[#748079]" />
            <input
              type="text"
              aria-label="Search papers"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setPage(1);
              }}
              placeholder="Search title or arXiv ID..."
              className="w-full rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 py-2 pl-9 pr-3 text-sm text-[#283B35] focus:border-[#287963] focus:bg-[#FFFEFA] focus:outline-none focus:ring-2 focus:ring-[#287963]/20"
            />
          </div>

          <div className="mt-3 flex-1 space-y-2 overflow-y-auto">
            {listError && <ErrorAlert message={listError} />}
            {loadingList ? (
              <SkeletonCard rows={5} />
            ) : papers.length === 0 ? (
              <EmptyState
                title="No matching papers"
                description="Clear the search query or switch the dataset split."
              />
            ) : (
              papers.map((p) => (
                <button
                  key={p.paper_id}
                  type="button"
                  onClick={() => setSelectedPaperId(p.paper_id)}
                  className={`w-full rounded-lg border p-3 text-left transition-colors ${
                    selectedPaperId === p.paper_id
                      ? "border-[#287963] bg-[#E6F1E9]/70"
                      : "border-[#DCE1D8] bg-[#FFFEFA] hover:bg-[#F4F3ED]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px] text-[#748079]">
                    <span className="font-mono font-semibold text-[#287963]">{p.paper_id}</span>
                    <span>{p.split} · {p.question_count} questions</span>
                  </div>
                  <div className="mt-1 line-clamp-2 text-xs font-semibold text-[#283B35]">{p.title}</div>
                </button>
              ))
            )}
          </div>

          {/* Pagination */}
          <div className="mt-3 flex items-center justify-between border-t border-[#DCE1D8] pt-3 text-xs">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-[#DCE1D8] px-2.5 py-1.5 font-medium text-[#283B35] hover:bg-[#E6F1E9] disabled:opacity-40"
            >
              <ChevronLeft className="h-3.5 w-3.5" /> Prev
            </button>
            <span className="text-[#748079]">
              Page {page} of {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 rounded-lg border border-[#DCE1D8] px-2.5 py-1.5 font-medium text-[#283B35] hover:bg-[#E6F1E9] disabled:opacity-40"
            >
              Next <ChevronRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </section>

        {/* Paper Detail Column */}
        <section className="space-y-4 lg:col-span-7">
          {loadingDetail ? (
            <SkeletonCard rows={8} />
          ) : !paperDetail ? (
            <EmptyState
              title="Select a scientific paper"
              description="Choose a paper from the listing to inspect its abstract and benchmark questions."
            />
          ) : (
            <>
              <div className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <div className="text-xs text-[#748079]">
                      <span className="font-mono font-semibold text-[#287963]">{paperDetail.paper_id}</span>
                      {" · "}
                      <span>{paperDetail.split}</span>
                      {" · "}
                      <span>{totalPaperChunks} indexed chunks</span>
                    </div>
                    <h2 className="mt-1.5 font-serif text-lg font-bold text-[#283B35]">
                      {paperDetail.title}
                    </h2>
                  </div>

                  <button
                    type="button"
                    onClick={() => navigate(`/ask?paperId=${encodeURIComponent(paperDetail.paper_id)}`)}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[#287963] px-3.5 py-2 text-xs font-semibold text-[#FFFEFA] hover:bg-[#1F614F]"
                  >
                    Ask Research AI
                    <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="mt-4">
                  <h3 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[#748079]">
                    <BookOpen className="h-3.5 w-3.5 text-[#287963]" /> Abstract
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#283B35]">{paperDetail.abstract}</p>
                </div>
              </div>

              {/* Associated Benchmark Questions */}
              {paperQuestions && (
                <div className="rounded-xl border border-[#DCE1D8] bg-[#FFFEFA] p-5 shadow-[0_1px_2px_rgba(40,59,53,0.03)]">
                  <h2 className="font-serif text-base font-bold text-[#283B35]">
                    Benchmark Questions ({paperQuestions.total_questions})
                  </h2>
                  <div className="mt-3 space-y-2.5">
                    {paperQuestions.questions.map((q) => (
                      <div key={q.question_id} className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-[11px] font-medium uppercase text-[#748079]">
                            {q.question_type}
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              navigate(
                                `/ask?paperId=${encodeURIComponent(q.paper_id)}&questionId=${encodeURIComponent(q.question_id)}&questionText=${encodeURIComponent(q.question_text)}`
                              )
                            }
                            className="text-xs font-semibold text-[#287963] hover:underline"
                          >
                            Open in Ask Research AI &rarr;
                          </button>
                        </div>
                        <p className="mt-1 text-xs font-semibold text-[#283B35]">{q.question_text}</p>
                        {q.ground_truths.length > 0 && (
                          <div className="mt-1.5 text-[11px] text-[#748079]">
                            <span className="font-semibold text-[#283B35]">Reference:</span>{" "}
                            {q.ground_truths[0].reference_answer}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Collapsed Paper Sections & Chunk Details */}
              <CollapsiblePanel
                title={`Full Paper Sections & Chunk Breakdown (${paperDetail.full_sections.length} sections)`}
                subtitle={`Fixed: ${paperDetail.chunk_counts_by_strategy.fixed ?? 0} · Section-aware: ${paperDetail.chunk_counts_by_strategy.section_aware ?? 0} · Semantic: ${paperDetail.chunk_counts_by_strategy.semantic ?? 0}`}
              >
                <div className="max-h-96 space-y-2.5 overflow-y-auto pr-1">
                  {paperDetail.full_sections.map((sec, i) => (
                    <details key={i} className="rounded-lg border border-[#DCE1D8] bg-[#F4F3ED]/60 p-3">
                      <summary className="flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-[#283B35]">
                        <FileText className="h-3.5 w-3.5 text-[#287963]" />
                        {sec.section_name || `Section ${i + 1}`} ({sec.paragraphs?.length ?? 0} paragraphs)
                      </summary>
                      <div className="mt-2 space-y-2 border-t border-[#DCE1D8] pt-2 text-xs leading-relaxed text-[#283B35]">
                        {(sec.paragraphs || []).map((para, pi) => (
                          <p key={pi}>{para}</p>
                        ))}
                      </div>
                    </details>
                  ))}
                </div>
              </CollapsiblePanel>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
