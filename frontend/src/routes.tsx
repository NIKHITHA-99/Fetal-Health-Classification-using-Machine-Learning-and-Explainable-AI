import {
  Activity,
  BarChart3,
  Gauge,
  Layers,
  Microscope,
  type LucideIcon,
} from "lucide-react";
import { BatchPage } from "@/pages/BatchPage";
import { CalibrationPage } from "@/pages/CalibrationPage";
import { ExplainPage } from "@/pages/ExplainPage";
import { MetricsPage } from "@/pages/MetricsPage";
import { PredictPage } from "@/pages/PredictPage";

export interface AppRoute {
  path: string;
  /** Sidebar nav label. */
  label: string;
  /** Page heading / document title. */
  title: string;
  icon: LucideIcon;
  element: React.ReactNode;
}

export const routes: AppRoute[] = [
  {
    path: "/",
    label: "Predict",
    title: "Single Prediction",
    icon: Activity,
    element: <PredictPage />,
  },
  {
    path: "/batch",
    label: "Batch",
    title: "Batch Prediction",
    icon: Layers,
    element: <BatchPage />,
  },
  {
    path: "/explain",
    label: "Explainability",
    title: "Global Explainability",
    icon: Microscope,
    element: <ExplainPage />,
  },
  {
    path: "/metrics",
    label: "Model Metrics",
    title: "Model Metrics",
    icon: BarChart3,
    element: <MetricsPage />,
  },
  {
    path: "/calibration",
    label: "Calibration",
    title: "Calibration",
    icon: Gauge,
    element: <CalibrationPage />,
  },
];
