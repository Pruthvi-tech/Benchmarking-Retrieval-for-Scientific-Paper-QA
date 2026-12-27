import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AnswerEvaluationPage } from "./pages/AnswerEvaluationPage";
import { AskResearchAIPage } from "./pages/AskResearchAIPage";
import { CorpusExplorerPage } from "./pages/CorpusExplorerPage";
import { ExperimentComparisonPage } from "./pages/ExperimentComparisonPage";
import { FaithfulnessAnalysisPage } from "./pages/FaithfulnessAnalysisPage";
import { OverviewPage } from "./pages/OverviewPage";
import { RetrievalAnalysisPage } from "./pages/RetrievalAnalysisPage";

export function AppRoutes() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/ask" element={<AskResearchAIPage />} />
        <Route path="/corpus" element={<CorpusExplorerPage />} />
        <Route path="/retrieval" element={<RetrievalAnalysisPage />} />
        <Route path="/answers" element={<AnswerEvaluationPage />} />
        <Route path="/faithfulness" element={<FaithfulnessAnalysisPage />} />
        <Route path="/experiments" element={<ExperimentComparisonPage />} />
        {/* Safe redirect for removed Phase-1 Human Validation route */}
        <Route path="/human-validation" element={<Navigate to="/faithfulness" replace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
    </BrowserRouter>
  );
}
