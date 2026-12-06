import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EquiLab AI: class imbalance detection and benchmarking",
  description: "Detect class imbalance and benchmark SMOTE, ADASYN, random oversampling and cost-sensitive learning.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (<html lang="en"><body>{children}</body></html>);
}
