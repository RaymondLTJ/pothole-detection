import { Route, Routes } from "react-router-dom";

import { Layout } from "./components/Layout";
import { DashboardPage } from "./pages/Dashboard";
import { ImageDetectionPage } from "./pages/ImageDetection";
import { NotFoundPage } from "./pages/NotFound";
import { VideoDetectionPage } from "./pages/VideoDetection";

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<DashboardPage />} />
        <Route path="image" element={<ImageDetectionPage />} />
        <Route path="video" element={<VideoDetectionPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}
