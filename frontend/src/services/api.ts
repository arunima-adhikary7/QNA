
import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
  timeout: 120000,
});

export type ApiResponse = Record<string, unknown>;

export async function extractFull(file: File): Promise<ApiResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await api.post("/extract/full", formData);
  return response.data;
}

export async function extractPages(
  file: File,
  pages: string
): Promise<ApiResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("pages", pages);

  const response = await api.post("/extract/page-wise", formData);
  return response.data;
}

export async function vectorize(): Promise<ApiResponse> {
  const response = await api.post("/vectorize");
  return response.data;
}

export async function askQuestion(question: string): Promise<ApiResponse> {
  const response = await api.post("/ask", { question });
  return response.data;
}
